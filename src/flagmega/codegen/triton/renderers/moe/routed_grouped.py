# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Render the stream-ordered phases of the SM120 grouped NVFP4 program."""

from math import prod
from types import SimpleNamespace

from flagmega.abi.programs.routed_experts import (
    GROUPED_FP4_PLANES,
    GROUPED_ROUTE_BLOCK,
    NATIVE_FAMILIES,
    grouped_workspace_shapes,
)
from flagmega.errors import CodegenError, IRSchemaError
from flagmega.ir import tensor_type

VARIANT = "grouped_mma"


def _tensor(binding, dtype, alignment):
    from flagmega.codegen.triton.renderers.common import _logical_dimensions

    abi = binding["abi"]
    dimensions = _logical_dimensions(abi)
    shape = tuple(dim.maximum for dim in dimensions)
    if (tuple(abi["local_capacity_shape"]) != shape
            or abi["scalar_dtype"] != dtype.value
            or tuple(abi["scalar_storage_strides"]) != tuple(prod(shape[i + 1:]) for i in range(len(shape)))
            or abi["scalar_lane_count"] != 1 or abi.get("owner_count", 1) != 1
            or abi.get("memory_sharing_scope", "chip") != "chip" or binding.get("address_arguments")
            or abi["alignment_bytes"] % alignment or abi["pool_byte_offset"] % alignment):
        raise CodegenError("Grouped NVFP4 requires dense, aligned, single-owner buffers.")
    return tensor_type(dtype, dimensions)


def _next_power_of_two(value):
    return 1 << (value - 1).bit_length()


def validate_grouped(raw):
    stage = NATIVE_FAMILIES[raw["family"]]
    if (raw["variant"] != VARIANT or raw["semantic_op"] != stage.op_name
            or raw["execution_kind"] != "local_shard" or raw["parameters"].get("num_warps") != 4
            or raw["parameters"].get("enable_fp_fusion") is not False):
        raise CodegenError("Grouped NVFP4 requires the SM120 grouped implementation.")


def encode_grouped(raw, schema):
    from flagmega.codegen.triton.renderers.common import _buffer, _pointer

    stage = NATIVE_FAMILIES[raw["family"]]
    inputs = {p.name: _buffer(raw, "inputs", p.name) for p in stage.input_parameters}
    output = _buffer(raw, "outputs", "result")
    types = {name: _tensor(buffer, dtype, alignment) for (name, buffer), (dtype, _, alignment)
             in zip(inputs.items(), stage.operands, strict=True)}
    try:
        inferred = stage.infer_type(tuple(SimpleNamespace(type=t) for t in types.values()), raw["semantic_attrs"])
    except IRSchemaError as error:
        raise CodegenError(f"Invalid grouped NVFP4 geometry: {error}") from error
    if _tensor(output, stage.result_dtype, stage.result_alignment) != inferred:
        raise CodegenError("Grouped NVFP4 output differs from its inferred type.")
    tokens, top_k = types["ids"].shape
    hidden = types["hidden"].shape[1].fixed_value
    experts = types["expert_offsets"].shape[1].fixed_value
    layer = raw["semantic_attrs"]["layer_id"]
    intermediate = raw["semantic_attrs"]["intermediate_dim"]
    shapes = grouped_workspace_shapes(tokens.maximum, top_k.fixed_value, experts, hidden, intermediate)
    allocations = {name: _buffer(raw, "workspaces", name) for name in shapes}
    for name, (dtype, shape) in shapes.items():
        expected = tensor_type(dtype, shape)
        if _tensor(allocations[name], expected.dtype, 256) != expected:
            raise CodegenError(f"Grouped NVFP4 workspace {name!r} differs from its expected shape.")
    buffers = {**inputs, **allocations, "result": output}
    active = inputs["ids"]["abi"]["active_shape_expressions"][0]
    phases = grouped_phases(tokens.maximum, top_k.fixed_value, experts, hidden, intermediate, layer)
    return {
        "schema": schema, "routed_grid": list(phases[0][0]),
        "grouped_phases": tuple(
            (grid, entry, [_pointer(buffers[name]) if name in buffers else
                           str(active if name == "active" else name) for name in args], constants, guard)
            for grid, entry, args, constants, guard in phases
        ),
        "grouped_active_tokens": str(active),
        "grouped_expert_offsets": _pointer(inputs["expert_offsets"]),
        "grouped_offsets": _pointer(allocations["offsets"]),
        "grouped_layer": layer,
        "grouped_experts": experts,
    }


def grouped_phases(tokens, top_k, experts, hidden, intermediate, layer):
    """Shared capacity grids and operand order for emitted and standalone launches."""
    routes = tokens * top_k
    block = GROUPED_ROUTE_BLOCK
    blocks = (routes + block - 1) // block
    sort = dict(TOP_K=top_k, BLOCK=block, BLOCKS=blocks)
    prefix = dict(sort, EXPERTS=experts, EXPERT_TILE=_next_power_of_two(experts))
    bank = ("resident_base", "cold_mapped_base", "layer_desc", "expert_offsets", "offsets",
            "sorted_tokens", "sorted_routes")
    dot = dict(EXPERTS=experts, TOP_K=top_k, BM=32, BN=128, PLANES=GROUPED_FP4_PLANES,
               STAGES=1, WARPS_M=2, WARPS_N=2)
    gate = dict(dot, GATE_UP=True, N=intermediate, K=hidden, BK=min(hidden, 128), SPLIT_M=1)
    if (hidden, intermediate) == (2048, 512):
        gate.update(BN=64, BK=256, WARPS_M=1, WARPS_N=4, SPLIT_M=4)
    return (
        ((blocks, 1, 1), "count_routes", ("ids", "counts", "active"), prefix, None),
        ((1, 1, 1), "prefix_routes", ("counts", "offsets", "block_offsets", "active"),
         dict(prefix, SCAN_BLOCKS=_next_power_of_two(blocks)), None),
        ((blocks, 1, 1), "scatter_routes",
         ("ids", "block_offsets", "sorted_tokens", "sorted_routes", "active"), sort, None),
        ((tokens, 1, 1), "quantize_rows", ("hidden", "hidden_codes", "hidden_scales", "hidden_globals"),
         dict(WIDTH=hidden, PLANES=GROUPED_FP4_PLANES), 1),
        (((intermediate + gate["BN"] - 1) // gate["BN"], experts, gate["SPLIT_M"]), "grouped_project",
         (*bank, "hidden_codes", "hidden_scales", "hidden_globals", "activated", layer),
         gate, None),
        ((routes, 1, 1), "quantize_rows", ("activated", "route_codes", "route_scales", "route_globals"),
         dict(WIDTH=intermediate, PLANES=GROUPED_FP4_PLANES), top_k),
        (((hidden + dot["BN"] - 1) // dot["BN"], experts, 1), "grouped_project",
         (*bank, "route_codes", "route_scales", "route_globals", "parts", layer),
         dict(dot, GATE_UP=False, BM=64, N=hidden, K=intermediate, BK=min(intermediate, 256)), None),
        (((hidden + 255) // 256, tokens, 1), "combine_routes", ("parts", "scores", "result"),
         dict(TOP_K=top_k, WIDTH=hidden, BLOCK=256), 0),
    )


def expand_grouped(program, launch):
    calls = program["render_calls"]
    if len(calls) != 1 or "grouped_phases" not in calls[0]:
        yield program, launch
        return
    if (len(program["entry_events"]) != 1 or program["device_functions"]
            or program["pipeline_schedule"] is not None or launch["requires_grid_wide_sync"]):
        raise CodegenError("Grouped NVFP4 requires an isolated stream-ordered program.")
    call, = calls
    parent = program["symbol"]
    for index, (grid, entry, pointers, constants, guard) in enumerate(call["grouped_phases"]):
        geometry = dict(symbol=parent if index == 0 else f"{parent}_grouped_{index}", grid=list(grid))
        phase = dict(call, jit_entry=entry, pointers=pointers, constexprs=constants, grouped_guard=guard)
        if index in (1, 4, 5, 6):
            phase["cold_stage_phase"] = index
        yield ({**program, **geometry, "phased_parent": parent, "render_calls": [phase]},
               {**launch, **geometry})
