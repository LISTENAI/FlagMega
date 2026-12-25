# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for independent format, launch, and transport dimensions."""

from pathlib import Path

import pytest


@pytest.mark.parametrize("encoding,k,size,alignment", [
    ("IQ4_XS", 256, 136, 8), ("Q4_K", 256, 144, 16),
    ("Q5_K", 256, 176, 16), ("Q6_K", 256, 210, 2),
    ("Q8_0", 32, 34, 2), ("FP8", 128, 128, 16), ("BF16", 1, 2, 2),
])
def test_block_format_traits(encoding, k, size, alignment):
    from flagmega.codegen.triton.formats import require_block_format_trait

    trait = require_block_format_trait(encoding)
    assert (trait.superblock_k, trait.block_bytes, trait.min_word_alignment_bytes) == (k, size, alignment)
    assert trait.row_bytes(k * 3) == size * 3
    assert trait.stage_bytes(7, k * 3) == size * 21
    assert trait.supports_shape(7, k * 3)
    assert not trait.supports_shape(0, k)


@pytest.mark.parametrize("profile,heads,slices", [
    ("nvidia-rtx5060ti", 32, 1), ("nvidia-h800-sxm", 32, 4),
    ("nvidia-rtx5090", 32, 4), ("nvidia-rtx5090", 16, 4),
])
def test_gdn_slice_planner(profile, heads, slices):
    from flagmega.codegen.triton.families.adaptive_gdn_recurrent import adaptive_gdn_recurrent_family
    from flagmega.targets.core.topology import resolve_device_topology

    plan = adaptive_gdn_recurrent_family(resolve_device_topology(profile), heads, 128)
    assert plan.value_slices == slices
    assert plan.ctas == heads * slices
    assert plan.num_warps == 4


def test_gdn_arithmetic_generalizes():
    from flagmega.codegen.triton.candidates.recurrent.gdn_head_cta import matches_arithmetic

    assert matches_arithmetic(dict(num_key_heads=8, num_value_heads=16,
                                  key_head_dim=128, value_head_dim=128,
                                  value_head_order="tiled", epsilon=0.0002))


def test_routed_bank_geometry():
    from flagmega.codegen.triton.families.routed_expert_bank import routed_expert_bank_family

    bank = routed_expert_bank_family(num_layers=12, num_experts=64, top_k=4,
                                    hidden_dim=1024, intermediate_dim=768,
                                    gate_weight_encoding="IQ4_XS", up_weight_encoding="IQ4_XS",
                                    down_weight_encoding="Q6_K")
    assert bank.expert_bytes == 2 * 768 * 4 * 136 + 1024 * 3 * 210
    assert bank.stage_bytes >= 4 * bank.expert_bytes


def test_routed_hidden_q8_shape():
    from types import SimpleNamespace
    from flagmega.ir import tensor_type
    from flagmega.ir.ops.nn.moe.routed_experts import RoutedExpertsHiddenQ8

    assert RoutedExpertsHiddenQ8.infer_type(
        (SimpleNamespace(type=tensor_type("float32", (1, 2048))),), {}
    ) == tensor_type("uint8", (1, 64, 36))


def test_nvfp4_routed_stages_share_one_buffer_owner_on_sm120():
    from flagmega import ir
    from flagmega.ir.bufferization.memory_pool import NVFP4ExpertLayout
    from flagmega.ir.schemas.execution_mesh import ExecutionMesh, node_execution_mesh, placement_for_execution_mesh
    from flagmega.ir.ops.core import construction_scope
    from flagmega.passes.distributed.search.independent_task_domain import apply_independent_task_domains
    from flagmega.targets import NvidiaSm120Target

    layout = NVFP4ExpertLayout(1, 3, 2, 256, 32, 1)
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    cold = builder.var("cold", ir.tensor_type("uint8", (layout.slot_bytes * 2,)))
    resident = builder.var("resident", ir.tensor_type("uint8", (layout.slot_bytes,)))
    layers = builder.var("layers", ir.tensor_type("int64", (1, 18)))
    offsets = builder.var("offsets", ir.tensor_type("int64", (1, 3, 2)))
    ids = builder.var("ids", ir.tensor_type("int32", (1, 2)))
    hidden = builder.var("hidden", ir.tensor_type("float32", (1, 256)))
    scores = builder.var("scores", ir.tensor_type("float32", (1, 2)))
    with construction_scope(builder):
        stage = ir.F.nn.routed_experts_gather(
            cold, layers, offsets, ids, layer_id=0, stage_slot_bytes=layout.slot_bytes,
            hidden_dim=256, intermediate_dim=32, gate_weight_encoding="NVFP4", down_weight_encoding="NVFP4",
        )
        common = (resident, stage, layers, offsets, ids)
        gate_up = ir.F.nn.routed_experts_nvfp4_gate_up(*common, hidden, layer_id=0, intermediate_dim=32)
        down = ir.F.nn.routed_experts_nvfp4_down(*common, gate_up, layer_id=0, hidden_dim=256)
        result = ir.F.nn.routed_experts_combine(down, scores)
    builder.function("main", (cold, resident, layers, offsets, ids, hidden, scores), (result,))

    target = NvidiaSm120Target()
    placement, = target.options.placements
    assert placement.physical_level_size("b") > 1
    module = apply_independent_task_domains(builder.build(entry="main"), target)
    for routed in (stage, gate_up, down, result):
        node = module.node_map[routed.id]
        mesh = node_execution_mesh(node)
        assert mesh == ExecutionMesh.dynamic()
        assert node.metadata["kernel_program_kind"] == "ordinary"
        assert placement_for_execution_mesh(placement, mesh).physical_level_size("b") == 1


def test_channel_driven_template():
    from flagmega.codegen.triton.programs.pipeline_geometry import phase_alignment

    assert phase_alignment(2720) == dict(phase_step_bytes=32, phase_count=4, arena_phase_pad_bytes=96)
    assert phase_alignment(2640) == dict(phase_step_bytes=16, phase_count=8, arena_phase_pad_bytes=112)
    root = Path(__file__).resolve().parents[3]
    source = (root / "src/flagmega/codegen/triton/entrypoints/call_graph.py.jinja").read_text()
    assert "('gate','up')" not in source
    assert '/gate_up"' not in source
    assert "arrive_count=160" not in source
    assert "phase_step_bytes" in source


def test_routed_expert_program_uses_connected_shapes():
    from math import prod

    from flagmega import ir
    from flagmega.codegen.triton.renderers.moe import routed
    from flagmega.errors import CodegenError, IRSchemaError
    from flagmega.ir.ops.core import construction_scope

    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    hidden = builder.var("hidden", ir.tensor_type("float32", (1, 1024)))
    layers = builder.var("layers", ir.tensor_type("int64", (8, 18)))
    offsets = builder.var("offsets", ir.tensor_type("int64", (8, 64, 2)))
    ids = builder.var("ids", ir.tensor_type("int32", (1, 4)))
    weights = builder.var("weights", ir.tensor_type("uint8", (1000000,)))
    lut = builder.var("lut", ir.tensor_type("int32", (512,)))
    scores = builder.var("scores", ir.tensor_type("float32", (1, 4)))
    extent = 2 * 256 * 4 * 136 + 1024 * 210
    slot = extent + 128

    nn = ir.F.nn
    with construction_scope(builder):
        packets = nn.routed_experts_hidden_q8(hidden)
        stage = nn.routed_experts_gather(
            weights, layers, offsets, ids, layer_id=5, stage_slot_bytes=slot,
            hidden_dim=1024, intermediate_dim=256, gate_weight_encoding="IQ4_XS",
            down_weight_encoding="Q6_K",
        )
        gate_up = nn.routed_experts_gate_up(
            weights, stage, layers, offsets, ids, packets, lut, layer_id=5,
            gate_weight_encoding="IQ4_XS", up_weight_encoding="IQ4_XS", intermediate_dim=256,
        )
        product = nn.routed_experts_swiglu_q8(gate_up)
        parts = nn.routed_experts_down(
            weights, stage, layers, offsets, ids, product, layer_id=5,
            down_weight_encoding="Q6_K", hidden_dim=1024,
        )
        result = nn.routed_experts_combine(parts, scores)
        with pytest.raises(IRSchemaError):
            nn.routed_experts_gather(weights, layers, offsets, ids, layer_id=8)
        with pytest.raises(IRSchemaError):
            nn.routed_experts_gate_up(
                weights, stage, layers, offsets, ids, packets, lut, layer_id=5,
                gate_weight_encoding="IQ4_XS", up_weight_encoding="Q6_K",
            )

    def binding(name, node):
        shape = tuple(dim.fixed_value for dim in node.type.shape)
        dtype = node.type.dtype
        return {"formal": name, "buffers": [{"runtime_argument": node.id, "abi": {
            "local_capacity_shape": shape, "logical_shape": shape,
            "active_shape_expressions": tuple(map(str, shape)), "scalar_dtype": dtype.value,
            "storage_coordinate_expressions": tuple(f"local_coord_{i}" for i in range(len(shape))),
            "scalar_itemsize": dtype.itemsize, "scalar_lane_count": 1, "alignment_bytes": 128,
            "scalar_storage_strides": tuple(prod(shape[i + 1:]) for i in range(len(shape))),
        }}]}

    implementations = {impl.id: impl for impl in routed.implementations()}
    for node, inputs, shape, grid, expected_constants in (
        (packets, (hidden,), (1, 32, 36), [8, 1, 1], {}),
        (stage, (weights, layers, offsets, ids), (4 * slot,), [121, 4, 1],
         {"LAYER": 5, "NUM_EXPERTS": 64, "STAGE_SLOT_BYTES": slot}),
        (gate_up, (weights, stage, layers, offsets, ids, packets, lut), (2, 4, 256), [64, 4, 2],
         {"LAYER": 5, "NUM_EXPERTS": 64, "STAGE_SLOT_BYTES": slot, "TOP_K": 4,
          "HIDDEN_DIM": 1024, "INTERMEDIATE_DIM": 256, "GATE_UP": True, "FORMAT": 23}),
        (product, (gate_up,), (4, 8, 36), [2, 4, 1], {"TOP_K": 4, "INTERMEDIATE_DIM": 256}),
        (parts, (weights, stage, layers, offsets, ids, product), (4, 1024), [256, 4, 1],
         {"LAYER": 5, "NUM_EXPERTS": 64, "STAGE_SLOT_BYTES": slot, "TOP_K": 4,
          "HIDDEN_DIM": 1024, "INTERMEDIATE_DIM": 256, "GATE_UP": False, "FORMAT": 14}),
        (result, (parts, scores), (1, 1024), [8, 1, 1], {"TOP_K": 4, "HIDDEN_DIM": 1024}),
    ):
        assert tuple(dim.fixed_value for dim in node.type.shape) == shape
        family = node.op.removeprefix("nn.")
        variant = routed.PROGRAMS[family][0]
        encoding = routed.encoding_for(family, node.attrs)
        suffix = f".{encoding.lower()}" if encoding else ""
        impl = implementations[f"tir.{family}.{variant}{suffix}"]
        formals = routed.NATIVE_FAMILIES[family].input_parameters
        raw = dict(
            family=family, semantic_op=node.op, variant=variant, semantic_attrs=node.attrs,
            execution_kind="local_shard", parameters=impl.parameters,
            inputs=[binding(param.name, arg) for param, arg in zip(formals, inputs, strict=True)],
            outputs=[binding("result", node)],
        )
        routed._validate(raw)
        encoded = routed._encode(raw)
        assert encoded["schema"] == "flagmega.routed-expert-program/v1"
        assert encoded["routed_grid"] == grid
        assert encoded["constexprs"] == expected_constants
        raw["outputs"][0]["buffers"][0]["abi"]["scalar_storage_strides"] = (0,) * len(shape)
        with pytest.raises(CodegenError):
            routed._validate(raw)
