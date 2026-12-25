# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Render the stream-ordered phases of the SM120 grouped NVFP4 program."""

from math import prod
from types import SimpleNamespace

from flagmega.abi.programs.routed_experts import (
    COMPACT_GROUPED_FORK,
    COMPACT_GROUPED_PROJECTIONS,
    COMPACT_STAGE_SLOTS,
    GROUPED_ACTIVATION_ROWS,
    GROUPED_FP4_PLANES,
    GROUPED_ROUTE_BLOCK,
    NATIVE_FAMILIES,
    compact_down_config,
    compact_gate_config,
    compact_gate_flags,
    compact_gather_warps,
    compact_grouped_grids,
    compact_grouped_streams,
    compact_grouped_workspace_shapes,
    compact_register_limit,
    grouped_activation_stripe,
    grouped_workspace_shapes,
)
from flagmega.errors import CodegenError, IRSchemaError
from flagmega.ir import DType, tensor_type
from flagmega.ir.bufferization.memory_pool import NVFP4ExpertLayout
from flagmega.ir.ops.nn.moe.routed_experts import ROUTED_ACC_SCALE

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
    from flagmega.codegen.triton.renderers.common import _buffer, _pointer, _scalar_expression

    stage = NATIVE_FAMILIES[raw["family"]]
    inputs = {p.name: _buffer(raw, "inputs", p.name) for p in stage.input_parameters[:len(stage.operands)]}
    layer = raw["semantic_attrs"].get("layer_id")
    layer_binding = None if layer is not None else _buffer(raw, "inputs", "layer_index")
    output = _buffer(raw, "outputs", "result")
    types = {
        name: _tensor(buffer, DType.BFLOAT16 if name == "hidden" and buffer["abi"]["scalar_dtype"] == "bfloat16"
                      else dtype, alignment)
        for (name, buffer), (dtype, _, alignment) in zip(inputs.items(), stage.operands, strict=True)
    }
    try:
        type_inputs = tuple(SimpleNamespace(type=t) for t in types.values())
        if layer_binding is not None:
            type_inputs += (SimpleNamespace(type=tensor_type("int32", ())),)
        inferred = stage.infer_type(type_inputs, raw["semantic_attrs"])
    except IRSchemaError as error:
        raise CodegenError(f"Invalid grouped NVFP4 geometry: {error}") from error
    if _tensor(output, inferred.dtype, stage.result_alignment) != inferred:
        raise CodegenError("Grouped NVFP4 output differs from its inferred type.")
    tokens, top_k = types["ids"].shape
    hidden = types["hidden"].shape[1].fixed_value
    experts = types["expert_offsets"].shape[1].fixed_value
    layer_argument = layer if layer_binding is None else _scalar_expression(layer_binding)
    intermediate = raw["semantic_attrs"]["intermediate_dim"]
    compact = any(arg["formal"] == "compact_stage" for arg in raw["workspaces"])
    fixed_point = raw["semantic_attrs"].get("fixed_point", False)
    if compact:
        layers = types["expert_offsets"].shape[0].fixed_value
        layout = NVFP4ExpertLayout(layers, experts, top_k.fixed_value, hidden, intermediate, 0)
        shapes = compact_grouped_workspace_shapes(layout.slot_bytes, tokens.maximum)
        phases = compact_grouped_phases(layer_argument, layers, layout.slot_bytes, raw["parameters"])
    else:
        shapes = grouped_workspace_shapes(
            tokens, top_k.fixed_value, experts, hidden, intermediate,
        )
        phases = grouped_phases(
            tokens.maximum, top_k.fixed_value, experts, hidden, intermediate, layer_argument, fixed_point=fixed_point,
        )
    return_parts = raw["semantic_attrs"].get("return_parts", False)
    if return_parts:
        if compact != raw["semantic_attrs"].get("preweighted_parts", False):
            raise CodegenError("Grouped NVFP4 route part storage does not match the projection schedule.")
        del shapes["parts"]
    if fixed_point:
        del shapes["parts"]
    allocations = {name: _buffer(raw, "workspaces", name) for name in shapes}
    for name, (dtype, shape) in shapes.items():
        expected = tensor_type(dtype, shape)
        if _tensor(allocations[name], expected.dtype, 256) != expected:
            raise CodegenError(f"Grouped NVFP4 workspace {name!r} differs from its expected shape.")
    buffers = {**inputs, **allocations, "result": output}
    if return_parts:
        phases = phases[:-1]
        buffers["parts"] = output
    active = inputs["ids"]["abi"]["active_shape_expressions"][0]
    return {
        "schema": schema, "routed_grid": list(phases[0][0]),
        **({"compact_grouped": True,
            "compact_overlap_cold": raw["parameters"].get("compact_overlap_cold", False),
            "compact_register_limits": {
                phase: compact_register_limit(raw["parameters"], phase)
                for phase in COMPACT_GROUPED_PROJECTIONS
            }}
           if compact else {}),
        "grouped_phases": tuple(
            (grid, entry, [_pointer(buffers[name]) if name in buffers else
                           str(active if name == "active" else name) for name in args],
             {key: _pointer(buffers[value]) if key in {"RouteScales", "RouteGlobals"} else value
              for key, value in constants.items()}, guard)
            for grid, entry, args, constants, guard in phases
        ),
        "grouped_active_tokens": str(active),
        "grouped_expert_offsets": _pointer(inputs["expert_offsets"]),
        "grouped_offsets": _pointer(allocations["offsets"]),
        "grouped_layer": layer_argument,
        "grouped_layer_operand": layer_binding is not None,
        "grouped_experts": experts,
        "grouped_counts": _pointer(allocations["counts"]) if not compact else None,
        "flat_resident_gate": (not compact and not fixed_point and experts == 256 and top_k.fixed_value == 8
                               and (hidden, intermediate, tokens.maximum) == (2048, 512, 16384)),
    }


def compact_grouped_phases(layer, layers, slot_bytes, parameters):
    """Plan, fork the DMA, run resident projections, then join for cold rows."""
    route = ("offsets", "sorted_tokens", "sorted_routes", "experts", "groups", "counts", "cold_rows", "cold_dest")
    bank = ("resident_base", "layer_desc", "expert_offsets", *route[:6], "cold_dest")
    hidden_q = ("hidden_codes", "hidden_scales", "hidden_globals")
    inner_q = ("route_codes", "route_scales", "route_globals")
    capacity = parameters.get("compact_tokens")
    active = ("active",) if capacity is not None else ()
    cap = {"ROUTE_CAP": capacity * 8} if capacity is not None else {}
    planner = {"HISTOGRAM_VICTIMS": True} if parameters.get("compact_histogram_victims") else {}
    copy_warps = compact_gather_warps(parameters)
    phases = [
        ("route_compact_plan_m8",
         ("ids", "layer_desc", "expert_offsets", "compact_stage", *route, layer, "cold_mapped_base", *active),
         dict(NUM_LAYERS=layers, SLOT_BYTES=slot_bytes, STAGE_SLOTS=COMPACT_STAGE_SLOTS, PROJECT_TILES=True,
              **cap, **planner)),
        ("gather_cold_compact_m8",
         ("cold_mapped_base", "layer_desc", "expert_offsets", "experts", "counts", "cold_dest", layer),
         dict(SLOT_BYTES=slot_bytes, COPY_WARPS=copy_warps, **cap,
              **({"FLAT_COPY": True} if parameters.get("compact_flat_gather") else {}))),
        ("quantize_rows", ("hidden", *hidden_q), dict(WIDTH=2048, PLANES=1)),
    ]
    for cold in (False, True):
        _, bn, bk, warps, stages = compact_gate_config(parameters, cold=cold)
        _, down_bn, down_bk, down_warps, down_stages = compact_down_config(parameters, cold=cold)
        fused_gate, paired_gate = compact_gate_flags(parameters, cold=cold)
        gate_options = {"FUSED_GATE": True} if fused_gate else {"PAIRED_GATE": True} if paired_gate else {}
        projection = dict(COLD=cold, BN=64, BK=512, WARPS_N=4, **cap)
        # Pipeline the K loop alone for the tuned 32-column resident down tile.
        down_options = {"OUTER_STAGES": 1} if down_bn == 32 else {}
        phases.extend((
            ("grouped_project_compact_m8", (*bank, *hidden_q, "activated", "scores", layer),
             dict(projection, GATE_UP=True, BN=bn, BK=bk, WARPS_N=warps, STAGES=stages,
                  **gate_options)),
            ("quantize_activated_m8", ("activated", *inner_q, "cold_rows", "counts", *active), dict(COLD=cold)),
            ("grouped_project_compact_m8", (*bank, *inner_q, "parts", "scores", layer),
             dict(projection, GATE_UP=False, BN=down_bn, BK=down_bk, WARPS_N=down_warps, STAGES=down_stages,
                  **down_options)),
        ))
    phases.append(("combine_compact_m8", ("parts", "result"), {}))
    return tuple(((grid, 1, 1), entry, args, constants, (1 if entry == "quantize_rows" else 8)
                  if capacity is not None and entry in ("quantize_rows", "combine_compact_m8") else None)
                 for grid, (entry, args, constants) in zip(compact_grouped_grids(parameters), phases, strict=True))


def grouped_phases(tokens, top_k, experts, hidden, intermediate, layer, *, fixed_point=False):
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
        # Place the gate and up column tiles side by side in one native FP4 MMA.
        gate.update(BM=64, BN=32, BK=256, STAGES=2, PAIRED_GATE=True)
    striped = grouped_activation_stripe(routes, hidden, intermediate)
    down = dict(dot, GATE_UP=False, BM=64, N=hidden, K=intermediate, BK=min(intermediate, 256))
    if striped:
        gate.update(BM=64, BN=64, BK=128, STAGES=2, PAIRED_GATE=False)
        down.update(STAGES=2)
    stripe_rows = GROUPED_ACTIVATION_ROWS if striped else routes
    projections = []
    for start in range(0, routes, stripe_rows):
        stripe = {"STRIPE_START": start, "STRIPE_ROWS": stripe_rows} if striped else {}
        projections.extend((
            (((intermediate + gate["BN"] - 1) // gate["BN"], experts, gate["SPLIT_M"]), "grouped_project",
             (*bank, "hidden_codes", "hidden_scales", "hidden_globals", "activated", layer),
             dict(gate, **stripe), None),
            ((min(stripe_rows, routes - start), 1, 1), "quantize_rows",
             ("activated", "route_codes", "route_scales", "route_globals"),
             dict(WIDTH=intermediate, PLANES=GROUPED_FP4_PLANES, **stripe), top_k),
        ))
    hidden_quantize = ("hidden", "hidden_codes", "hidden_scales", "hidden_globals")
    down_inputs = (*bank, "route_codes", "route_scales", "route_globals")
    combine = (
        (((hidden + 255) // 256, tokens, 1), "combine_routes", ("parts", "scores", "result"),
         dict(TOP_K=top_k, WIDTH=hidden, BLOCK=256), 0),
    )
    if fixed_point:
        hidden_quantize += ("result",)
        down_inputs += ("result", layer, "scores")
        down["FIXED_POINT_SCALE"] = ROUTED_ACC_SCALE
        combine = ()
    else:
        down_inputs += ("parts", layer)
    return (
        ((blocks, 1, 1), "count_routes", ("ids", "counts", "active"), prefix, None),
        ((1, 1, 1), "prefix_routes", ("counts", "offsets", "block_offsets", "active"),
         dict(prefix, SCAN_BLOCKS=_next_power_of_two(blocks)), None),
        ((blocks, 1, 1), "scatter_routes",
         ("ids", "block_offsets", "sorted_tokens", "sorted_routes", "active"), sort, None),
        ((tokens, 1, 1), "quantize_rows", hidden_quantize,
         dict(WIDTH=hidden, PLANES=GROUPED_FP4_PLANES), 1),
        *projections,
        (((hidden + dot["BN"] - 1) // dot["BN"], experts, 1), "grouped_project",
         down_inputs, down, None),
        *combine,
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
        launch_options = {}
        if call.get("compact_grouped"):
            if call["parameters"].get("compact_resident_down_prefetch") and index in (4, 5):
                phase["compact_resident_down_prefetch"] = True
            if index in COMPACT_GROUPED_PROJECTIONS:
                launch_options["compile_options"] = {"num_stages": constants.get("STAGES", 1)}
                geometry["num_warps"] = constants["WARPS_N"]
                limit = call["compact_register_limits"][index]
                if limit is not None:
                    launch_options["maxnreg"] = limit
            if index == COMPACT_GROUPED_FORK:
                geometry["num_warps"] = constants["COPY_WARPS"]
            launch_options.update(compact_grouped_streams(call, index))
        else:
            if index == 1:
                phase["cold_stage_phase"] = 1
            elif entry == "grouped_project":
                stage = 4 if constants["GATE_UP"] else 6
                phase["cold_stage_phase"] = stage
                if constants["GATE_UP"] and constants.get("STRIPE_ROWS") and constants["EXPERTS"] == 256:
                    phase["packed_activation_stage"] = True
                    if call.get("flat_resident_gate"):
                        rows = constants["STRIPE_ROWS"]
                        phase["resident_gate_grid"] = (grid[0], (rows + 63) // 64 + constants["EXPERTS"], 1)
                geometry["num_warps"] = constants["WARPS_M"] * constants["WARPS_N"]
                if constants.get("STRIPE_ROWS") or (not constants["GATE_UP"] and constants["STAGES"] == 2):
                    launch_options["compile_options"] = {"num_stages": constants["STAGES"]}
            elif entry == "quantize_rows" and index > 3:
                phase["cold_stage_phase"] = 5
                if constants.get("STRIPE_ROWS") and call["grouped_experts"] == 256:
                    phase["packed_activation_stage"] = True
        yield ({**program, **geometry, "phased_parent": parent, "render_calls": [phase]},
               {**launch, **geometry, **launch_options})
