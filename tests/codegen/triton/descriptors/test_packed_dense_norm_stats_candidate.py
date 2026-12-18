# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Candidate legality for packed projection/residual/RMS-statistics fusion."""

from dataclasses import replace

import pytest

from flagmega import ir as fm
from flagmega.targets import NvidiaSm90Target

_IMPLEMENTATION = ("tir.dense_matmul."
                   "packed_tensor_descriptor_smem_pipeline_gemv_norm_stats")
_TABLE_IMPLEMENTATION = ("tir.dense_matmul."
                         "packed_tensor_descriptor_table_smem_pipeline_gemv_norm_stats")
_SHORT_IMPLEMENTATION = _TABLE_IMPLEMENTATION + "_bk512_lhs2048"
_PORTABLE_IMPLEMENTATION = ("tir.dense_matmul.packed_k_major_gemv_norm_stats")
_STAGED_IMPLEMENTATION = ("tir.dense_matmul."
                          "packed_tensor_descriptor_table_smem_pipeline_gemv_norm_stats_lhs8192")


def _module(
        *,
        rows: int = 1,
        reduction_extent: int = 2048,
        output_extent: int = 2048,
        output_mesh_axes: tuple[int, ...] = (0, 1),
        output_block: int | None = None,
) -> fm.IRModule:
    if reduction_extent % 16 or output_extent % 8:
        raise ValueError("Test shapes must preserve the K16/N8 packing atoms.")
    placement = fm.Placement((8, 16), "yx", "bb")
    broadcast = fm.SBP.broadcast()
    output_policy = (fm.SBP.split_contiguous(output_mesh_axes) if output_mesh_axes else broadcast)
    if output_block is not None:
        output_policy = fm.SBP.split_block_cyclic(output_mesh_axes, output_block)
    lhs_type = fm.DistributedType(
        fm.tensor_type("bfloat16", (rows, reduction_extent)),
        (broadcast, broadcast),
        placement,
    )
    rhs_type = fm.DistributedType(
        fm.tensor_type(
            fm.vector_type("bfloat16", (8, 2, 8)),
            (reduction_extent // 16, output_extent // 8),
        ),
        (broadcast, output_policy),
        placement,
    )
    value_type = fm.DistributedType(
        fm.tensor_type(
            fm.vector_type("bfloat16", (8, )),
            (rows, output_extent // 8),
        ),
        (broadcast, output_policy),
        placement,
    )
    stats_type = fm.DistributedType(
        fm.tensor_type("float32", (1, rows, 1)),
        (broadcast, broadcast, broadcast),
        placement,
        partial=(fm.SBP.partial(output_mesh_axes) if output_mesh_axes else None),
    )
    lhs = fm.Node("lhs", "builtin.var", (), lhs_type)
    rhs = fm.Node("rhs", "builtin.var", (), rhs_type)
    addend = fm.Node("addend", "builtin.var", (), value_type)
    residual_add = fm.Node(
        "residual_add",
        "math.add",
        (addend.id, addend.id),
        value_type,
        metadata={
            "selected_vectorization": "vectorization.last_axis",
            "selected_vector_axes": (1, ),
            "selected_vector_lanes": (8, ),
        },
    )
    norm_consumer = fm.Node(
        "norm_consumer",
        "nn.norm_apply",
        (addend.id, addend.id, addend.id, addend.id),
        value_type,
        attrs={"axis": 1, "epsilon": 1e-6, "use_mean": False},
        metadata={
            "selected_vectorization": "vectorization.norm_apply.reduction_axis",
            "selected_vector_axes": (1, ),
            "selected_vector_lanes": (8, ),
        },
    )
    result = fm.Node(
        "result",
        "ftt.matmul_norm_stats",
        (lhs.id, rhs.id, addend.id),
        fm.TupleType((value_type, stats_type)),
        attrs={
            "transpose_a": False,
            "transpose_b": False,
            "rhs_layout": "k_major",
            "axis": 1,
            "use_mean": False,
        },
        metadata={
            "matmul_vectorization": {
                "selected_vectorization": "vectorization.matmul.n",
                "selected_vector_axes": (1, ),
                "selected_vector_lanes": (8, ),
            },
            "residual_add": residual_add.id,
            "residual_input": addend.id,
            "norm_consumer": norm_consumer.id,
            "projection_adapters": ("projection_view", ),
        },
    )
    return fm.IRModule(
        dialect="distributed",
        stage="add_norm_stats_lowered",
        nodes=(lhs, rhs, addend, residual_add, norm_consumer, result),
        functions=(),
        entry="main",
    )


def _candidate_ids(module: fm.IRModule) -> set[str]:
    proposed = NvidiaSm90Target().propose_tir(module)
    point = next(
        (value for value in proposed.selection_points if value.id == "tir.result"),
        None,
    )
    return set() if point is None else {candidate.id for candidate in point.candidates}


def test_packed_norm_stats_short_owner_table_is_the_default_for_full_mesh_n_tiles():
    proposed = NvidiaSm90Target().propose_tir(_module())
    point = next(value for value in proposed.selection_points if value.id == "tir.result")

    assert point.default_candidate == _SHORT_IMPLEMENTATION
    candidate = next(value for value in point.candidates if value.id == _SHORT_IMPLEMENTATION)
    assert candidate.parameters["packed_layout"] == "k_major_n8_k16"
    assert candidate.parameters["epilogue"] == "residual_norm_stats"
    assert candidate.parameters["owner_count"] == 128
    assert candidate.parameters["explicit_results"] == ("value", "norm_stats")
    assert candidate.facts["explicit_norm_stats_result"] is True
    assert candidate.facts["materializes_residual"] is True
    assert candidate.facts["owner_local_stats"] is True
    assert candidate.facts["internal_grid_barriers"] == 0
    assert candidate.facts["host_tensor_descriptor_table"] is True


def test_long_reduction_prefers_three_slot_owner_descriptor_table():
    proposed = NvidiaSm90Target().propose_tir(_module(reduction_extent=8192))
    point = next(value for value in proposed.selection_points if value.id == "tir.result")

    assert point.default_candidate == _TABLE_IMPLEMENTATION + "_three_stage"
    selected = next(candidate for candidate in point.candidates if candidate.id == point.default_candidate)
    assert selected.parameters["retain_activations"] is True
    model = NvidiaSm90Target().triton_implementation_model
    assert model.implementation(selected.id).transfer_pipeline.capacity == 3
    assert model.implementation(_TABLE_IMPLEMENTATION).transfer_pipeline.capacity == 4


def test_long_reduction_prefers_async_staging_for_an_internal_lhs():
    module = _module(reduction_extent=8192)
    lhs = replace(module.node_map["lhs"], op="builtin.weight",
                  attrs={"name": "lhs", "source": "memory", "key": "lhs"})
    module = replace(module, nodes=(lhs, *module.nodes[1:]))
    proposed = NvidiaSm90Target().propose_tir(module)
    point = next(value for value in proposed.selection_points if value.id == "tir.result")

    assert point.default_candidate == _TABLE_IMPLEMENTATION + "_three_stage_async"
    selected = next(candidate for candidate in point.candidates if candidate.id == point.default_candidate)
    assert selected.parameters["lhs_copy_kind"] == "prefer_async"
    assert selected.parameters["lhs_stage_extent"] == 8192
    assert selected.parameters["lhs_copy_tile"] == selected.parameters["lhs_stage_extent"]


def test_packed_norm_stats_owner_descriptor_table_is_a_typed_candidate():
    proposed = NvidiaSm90Target().propose_tir(_module())
    point = next(value for value in proposed.selection_points if value.id == "tir.result")
    candidate = next(value for value in point.candidates if value.id == _TABLE_IMPLEMENTATION)

    assert point.default_candidate == _SHORT_IMPLEMENTATION
    assert candidate.parameters["descriptor_kind"] == "table"
    assert candidate.facts["host_tensor_descriptor_table"] is True
    assert candidate.facts["owner_local_stats"] is True


@pytest.mark.parametrize("extent", [2048, 4096, 8192])
def test_table_supports_affine_cyclic_n_without_enabling_global_descriptor(extent):
    ids = _candidate_ids(_module(output_extent=extent, output_block=1))
    assert _TABLE_IMPLEMENTATION in ids
    assert _STAGED_IMPLEMENTATION in ids
    assert _IMPLEMENTATION not in ids


def test_table_rejects_non_affine_cyclic_n_but_keeps_local_simt_candidate():
    ids = _candidate_ids(_module(output_extent=8192, output_block=2))
    assert _TABLE_IMPLEMENTATION not in ids
    assert _PORTABLE_IMPLEMENTATION in ids


def test_packed_norm_stats_pipeline_rejects_an_incomplete_k_tile():
    assert _IMPLEMENTATION not in _candidate_ids(_module(reduction_extent=1536))


def test_packed_norm_stats_pipeline_requires_every_placement_owner_to_own_n():
    assert _IMPLEMENTATION not in _candidate_ids(_module(output_mesh_axes=(0, )))


def test_packed_norm_stats_has_portable_local_shard_candidate_for_broadcast_output():
    proposed = NvidiaSm90Target().propose_tir(_module(output_mesh_axes=()))
    point = next(value for value in proposed.selection_points if value.id == "tir.result")

    assert point.default_candidate == _PORTABLE_IMPLEMENTATION
    candidate = next(value for value in point.candidates if value.id == _PORTABLE_IMPLEMENTATION)
    assert candidate.parameters["statistics_kind"] == "local_shard"
    assert candidate.parameters["output_partition_axes"] == ()
    assert candidate.facts["portable_triton"] is True


def test_packed_norm_stats_pipeline_rejects_multiple_outer_rows():
    assert _IMPLEMENTATION not in _candidate_ids(_module(rows=2))


@pytest.mark.parametrize("reduction_extent", [1024, 2048, 4096, 6144, 8192])
def test_packed_norm_stats_lhs_staging_is_capacity_bounded_not_shape_specific(reduction_extent):
    proposed = NvidiaSm90Target().propose_tir(_module(reduction_extent=reduction_extent))
    point = next(value for value in proposed.selection_points if value.id == "tir.result")
    candidate = next((value for value in point.candidates if value.id == _STAGED_IMPLEMENTATION), None)
    assert candidate is not None
    assert candidate.parameters["lhs_stage_extent"] == 8192
    assert candidate.parameters["lhs_copy_tile"] == 1024
    if reduction_extent <= 2048:
        expected = _SHORT_IMPLEMENTATION
    elif reduction_extent >= 8192:
        expected = _TABLE_IMPLEMENTATION + "_three_stage"
    else:
        expected = _TABLE_IMPLEMENTATION
    assert point.default_candidate == expected


@pytest.mark.parametrize("reduction_extent", [1536, 9216, 16384])
def test_packed_norm_stats_lhs_staging_rejects_unsupported_capacity_or_transfer_tile(reduction_extent):
    assert _STAGED_IMPLEMENTATION not in _candidate_ids(_module(reduction_extent=reduction_extent))


@pytest.mark.parametrize("reduction_extent", [512, 2048, 8192])
def test_sm90_prefers_bounded_short_reduction_pipeline(reduction_extent):
    proposed = NvidiaSm90Target().propose_tir(_module(reduction_extent=reduction_extent))
    point = next(value for value in proposed.selection_points if value.id == "tir.result")
    if reduction_extent <= 2048:
        assert point.default_candidate == _SHORT_IMPLEMENTATION
        candidate = next(value for value in point.candidates if value.id == _SHORT_IMPLEMENTATION)
        assert candidate.parameters["block_k"] == 512
        assert candidate.parameters["lhs_stage_extent"] == 2048
    else:
        assert point.default_candidate == _TABLE_IMPLEMENTATION + "_three_stage"
        assert _SHORT_IMPLEMENTATION not in {candidate.id for candidate in point.candidates}


@pytest.mark.parametrize("extent", [2048, 8192])
def test_internal_bf16_row_uses_one_vectorized_async_copy(extent):
    from flagmega.codegen.triton import describe_tir_package, render_tir_package
    from flagmega.compiler import Compiler

    module = _module(reduction_extent=extent)
    nodes = module.node_map
    source = replace(nodes["lhs"], id="source", attrs={"name": "source"})
    prepared = fm.get_definition("math.add").prepare((source, source), {})
    lhs = fm.Node("lhs", "math.add", ("source", "source"),
                  prepared.result_type, prepared.effect, prepared.attrs)
    rhs = replace(nodes["rhs"], attrs={"name": "rhs"})
    addend = replace(nodes["addend"], attrs={"name": "addend"})
    prepared = fm.get_definition("ftt.matmul_norm_stats").prepare(
        (lhs, rhs, addend), nodes["result"].attrs,
    )
    result = replace(nodes["result"], attrs=prepared.attrs, type=prepared.result_type, effect=prepared.effect)
    module = fm.verify_module(replace(
        module, stage="tuple_boxing_lowered", nodes=(source, lhs, rhs, addend, result),
        functions=(fm.Function("main", ("source", "rhs", "addend"), ("result",)),),
        metadata={"auto_distribution": {"placement": lhs.type.placement.to_data()}},
    ))

    package = describe_tir_package(Compiler().compile(module).module)
    call = next(call for call in package["render_calls"] if call["semantic_op"] == "ftt.matmul_norm_stats")
    assert call["lhs_copy_kind"] == "async"
    assert call["input_copy_size_per_thread"] == 8
    source = render_tir_package(package, "full-row-staging")
    consumer = source.split(f'def {call["symbol"]}__consumer(', 1)[1].split("@triton.jit", 1)[0]
    assert consumer.count("tle.gpu.copy(") == 1
    assert "is_async=True" in consumer
    assert ".subslice(" not in consumer
