# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Launch geometry for native routed expert programs."""

from flagmega.errors import CodegenError
from flagmega.ir import logical_type
from flagmega.ir.ops.nn.moe.routed_experts import (
    DOWN_ENCODINGS,
    ENCODING_IDS,
    GATHER_TILE_BYTES,
    PACKET_K,
    ROUTED_STAGES,
    gather_extent,
)

NATIVE_FAMILIES = {op.removeprefix("nn."): stage for op, stage in ROUTED_STAGES.items()}
PROJECTIONS = {
    "routed_experts_gate_up": ("gate_weight_encoding", tuple(ENCODING_IDS)),
    "routed_experts_down": ("down_weight_encoding", DOWN_ENCODINGS),
}
NVFP4_TILE_ROWS = {
    "routed_experts_nvfp4_gate_up": 4,
    "routed_experts_nvfp4_down": 8,
}
NVFP4_COPY_TILE_BYTES = 16384
GROUPED_FAMILY = "routed_experts_nvfp4_grouped"
GROUPED_ROUTE_BLOCK = 512
GROUPED_FP4_PLANES = 1


GROUPED_ACTIVATION_ROWS = 32768


def grouped_activation_stripe(max_routes, hidden, intermediate):
    return max_routes > GROUPED_ACTIVATION_ROWS and (hidden, intermediate) == (2048, 512)


def grouped_workspace_shapes(tokens, top_k, experts, hidden, intermediate):
    max_tokens = tokens if isinstance(tokens, int) else tokens.maximum
    routes = tokens * top_k
    blocks = (max_tokens * top_k + GROUPED_ROUTE_BLOCK - 1) // GROUPED_ROUTE_BLOCK
    activation_rows = GROUPED_ACTIVATION_ROWS if grouped_activation_stripe(
        max_tokens * top_k, hidden, intermediate,
    ) else routes
    return {
        "counts": ("int32", (experts, blocks)),
        "offsets": ("int32", (experts + 1,)),
        "block_offsets": ("int32", (experts, blocks)),
        "sorted_tokens": ("int32", (routes,)),
        "sorted_routes": ("int32", (routes,)),
        "hidden_codes": ("uint8", (tokens, GROUPED_FP4_PLANES, hidden // 2)),
        "hidden_scales": ("uint8", (tokens, GROUPED_FP4_PLANES, hidden // 16)),
        "hidden_globals": ("float32", (tokens,)),
        "activated": ("bfloat16", (activation_rows, intermediate)),
        "route_codes": ("uint8", (routes, GROUPED_FP4_PLANES, intermediate // 2)),
        "route_scales": ("uint8", (routes, GROUPED_FP4_PLANES, intermediate // 16)),
        "route_globals": ("float32", (routes,)),
        "parts": ("bfloat16", (routes, hidden)),
    }


COMPACT_STAGE_SLOTS = 24
COMPACT_GROUPED_GRIDS = (1, 8, 8, 144, 16, 144, 36, 16, 36, 64)
COMPACT_GROUPED_FORK = 1
COMPACT_GROUPED_JOIN = 6
COMPACT_GROUPED_PROJECTIONS = (3, 5, 6, 8)
COMPACT_GATE_PHASES = (3, 6)
COMPACT_DOWN_PHASES = (5, 8)
COMPACT_GATHER_CTAS = 4
COMPACT_FUSED_GATE_SCHEDULE = 3
COMPACT_PAIRED_GATE_SCHEDULE = 4
COMPACT_NARROW_PAIRED_GATE_SCHEDULE = 5
COMPACT_PAIRED_GATE_MAXNREG = 168
COMPACT_TWO_WARP_DOWN_SCHEDULE = 3
COMPACT_PIPELINED_DOWN_SCHEDULE = 4
COMPACT_REGISTER_LIMITS = {3: 112, 5: 128, 6: 128}
COMPACT_GATE_CONFIG = (144, 64, 256, 4, 2)
COMPACT_PAIRED_GATE_CONFIG = (288, 32, 512, 4, 3)


def compact_grouped_streams(parameters, phase):
    """Describe the gather fork and the ordered publication of its inputs and outputs."""
    overlap = parameters.get("compact_overlap_cold") is True
    if phase == COMPACT_GROUPED_FORK:
        return {"stream_index": 1, "fork_gather": True}
    if overlap:
        if phase == 2:
            return {"publish_gather_inputs": True}
        if COMPACT_GROUPED_JOIN <= phase <= COMPACT_DOWN_PHASES[1]:
            return {"stream_index": 1, **({"join_gather": True} if phase == COMPACT_DOWN_PHASES[1] else {})}
    elif phase == COMPACT_GROUPED_JOIN:
        return {"join_gather": True}
    return {}


def compact_gate_config(parameters, *, cold=False):
    schedule = parameters.get("compact_gate_schedule", 1)
    if type(schedule) is not int or schedule not in (
        1, 2, COMPACT_FUSED_GATE_SCHEDULE, COMPACT_PAIRED_GATE_SCHEDULE, COMPACT_NARROW_PAIRED_GATE_SCHEDULE,
    ):
        raise CodegenError("Invalid compact NVFP4 gate schedule.")
    cold = cold and parameters.get("compact_match_residency") is not True
    if schedule == COMPACT_NARROW_PAIRED_GATE_SCHEDULE and not cold:
        return (648, 16, 512, 2, 3)
    if schedule == COMPACT_PAIRED_GATE_SCHEDULE and not cold:
        return COMPACT_PAIRED_GATE_CONFIG
    if schedule >= COMPACT_FUSED_GATE_SCHEDULE:
        return COMPACT_GATE_CONFIG
    return (72, 128, 256, 4, 2) if schedule == 2 else (144, 64, 512, 4, 1)


def compact_gate_flags(parameters, *, cold):
    schedule = parameters.get("compact_gate_schedule", 1)
    paired = schedule in (COMPACT_PAIRED_GATE_SCHEDULE, COMPACT_NARROW_PAIRED_GATE_SCHEDULE)
    cold = cold and parameters.get("compact_match_residency") is not True
    return schedule == COMPACT_FUSED_GATE_SCHEDULE or (paired and cold), paired and not cold


def compact_register_limit(parameters, phase):
    if parameters.get("compact_match_residency") is True:
        if phase == COMPACT_GATE_PHASES[1]:
            phase = COMPACT_GATE_PHASES[0]
        elif phase == COMPACT_DOWN_PHASES[1]:
            phase = COMPACT_DOWN_PHASES[0]
    schedule = parameters.get("compact_gate_schedule", 1)
    if schedule == COMPACT_PAIRED_GATE_SCHEDULE and phase == COMPACT_GATE_PHASES[0]:
        limit = parameters.get("compact_paired_gate_maxnreg")
        if limit is not None and (type(limit) is not int or limit != COMPACT_PAIRED_GATE_MAXNREG):
            raise CodegenError("Invalid compact NVFP4 paired gate register limit.")
        return limit
    if schedule == COMPACT_NARROW_PAIRED_GATE_SCHEDULE and phase == COMPACT_GATE_PHASES[0]:
        return None
    if phase == COMPACT_DOWN_PHASES[0] and parameters.get("compact_down_schedule") in (
        COMPACT_TWO_WARP_DOWN_SCHEDULE, COMPACT_PIPELINED_DOWN_SCHEDULE,
    ):
        return None
    if schedule in (COMPACT_FUSED_GATE_SCHEDULE, COMPACT_PAIRED_GATE_SCHEDULE, COMPACT_NARROW_PAIRED_GATE_SCHEDULE):
        return COMPACT_REGISTER_LIMITS.get(phase)
    return None


def compact_down_config(parameters, *, cold=False):
    schedule = parameters.get("compact_down_schedule", 1)
    if type(schedule) is not int or schedule not in (1, 2, COMPACT_TWO_WARP_DOWN_SCHEDULE,
                                                     COMPACT_PIPELINED_DOWN_SCHEDULE):
        raise CodegenError("Invalid compact NVFP4 down schedule.")
    grid = COMPACT_GROUPED_GRIDS[COMPACT_DOWN_PHASES[cold]]
    cold = cold and parameters.get("compact_match_residency") is not True
    if schedule == COMPACT_TWO_WARP_DOWN_SCHEDULE and not cold:
        return (216, 64, 512, 2, 1)
    if schedule == COMPACT_PIPELINED_DOWN_SCHEDULE and not cold:
        return (216, 32, 256, 2, 3)
    bk, stages = (256, 2) if schedule == 2 else (512, 1)
    return grid, 64, bk, 4, stages


def compact_gather_warps(parameters):
    default = 8 if compact_grouped_grids(parameters)[COMPACT_GROUPED_FORK] >= 16 else 4
    warps = parameters.get("compact_gather_warps", default)
    if type(warps) is not int or warps not in (4, 8):
        raise CodegenError("Invalid compact NVFP4 gather warp count.")
    return warps


def compact_grouped_grids(parameters):
    """Resolve the saved compact launch geometry, including earlier artifacts."""
    gather_ctas = parameters.get("compact_gather_ctas", 4)
    if type(gather_ctas) is not int or gather_ctas not in (4, 8, 12, 16, 24):
        raise CodegenError("Invalid compact NVFP4 gather CTA count.")
    grids = list(COMPACT_GROUPED_GRIDS)
    grids[COMPACT_GROUPED_FORK] = gather_ctas
    default_ctas = compact_gate_config(parameters)[0], compact_down_config(parameters)[0]
    resident_ctas = parameters.get("compact_resident_ctas", default_ctas)
    if (not isinstance(resident_ctas, (tuple, list)) or len(resident_ctas) != 2
            or any(type(ctas) is not int or ctas < 1 for ctas in resident_ctas)):
        raise CodegenError("Compact NVFP4 resident CTA counts must be two positive integers.")
    grids[COMPACT_GATE_PHASES[0]], grids[COMPACT_DOWN_PHASES[0]] = resident_ctas
    tokens = parameters.get("compact_tokens", 8)
    grids[2], grids[4], grids[7], grids[9] = tokens, 2 * tokens, 2 * tokens, 8 * tokens
    return tuple(grids)


def compact_grouped_workspace_shapes(slot_bytes, tokens=8):
    """Scratch for the compact top-eight routes at token capacity."""
    routes = tokens * 8
    return {
        "compact_stage": ("uint8", (COMPACT_STAGE_SLOTS * slot_bytes,)),
        "offsets": ("int32", (routes + 1,)),
        "sorted_tokens": ("int32", (routes,)),
        "sorted_routes": ("int32", (routes,)),
        "experts": ("int32", (2 * routes,)),
        "groups": ("int32", (4 * routes + 2,)),
        "counts": ("int32", (3,)),
        "cold_rows": ("int32", (routes,)),
        "cold_dest": ("int64", (routes,)),
        "hidden_codes": ("uint8", (tokens, 1024)),
        "hidden_scales": ("uint8", (tokens, 128)),
        "hidden_globals": ("float32", (tokens,)),
        "activated": ("float32", (routes, 512)),
        "route_codes": ("uint8", (routes, 256)),
        "route_scales": ("uint8", (routes, 32)),
        "route_globals": ("float32", (routes,)),
        "parts": ("float32", (routes, 2048)),
    }


def encoding_for(family, attrs):
    return attrs[PROJECTIONS[family][0]] if family in PROJECTIONS else None



def routed_launch(family, attrs, inputs, output, parameters):
    if family == GROUPED_FAMILY:
        return ((inputs["ids"][0] * inputs["ids"][1] + GROUPED_ROUTE_BLOCK - 1) // GROUPED_ROUTE_BLOCK, 1, 1), {}
    if family == "routed_experts_hidden_q8":
        return (inputs["hidden"][1] // 128, 1, 1), {}
    if family == "routed_experts_swiglu_q8":
        _, top_k, intermediate = inputs["gate_up"]
        return (intermediate // 128, top_k, 1), dict(TOP_K=top_k, INTERMEDIATE_DIM=intermediate)
    if family == "routed_experts_combine":
        rows, top_k = inputs["scores"]
        hidden = output[1]
        return (rows * (-(-hidden // 128)), 1, 1), dict(TOP_K=top_k, HIDDEN_DIM=hidden)

    top_k = inputs["ids"][1]
    common = dict(LAYER=attrs["layer_id"], NUM_EXPERTS=inputs["expert_offsets"][1])
    if family == "routed_experts_gather":
        copy_tile = parameters.get("copy_tile_bytes")
        if attrs.get("gate_weight_encoding") == "NVFP4" and copy_tile is not None:
            common["COPY_TILE_BYTES"] = copy_tile
        tile_bytes = common.get("COPY_TILE_BYTES", GATHER_TILE_BYTES)
        tiles = (gather_extent(attrs) + tile_bytes - 1) // tile_bytes
        return (tiles, top_k, 1), dict(common, STAGE_SLOT_BYTES=attrs["stage_slot_bytes"])

    if family in NVFP4_TILE_ROWS:
        gate_up = family == "routed_experts_nvfp4_gate_up"
        preactivated = attrs.get("preactivated", False) if gate_up else inputs["gate_up"][0] == 1
        rows, width = (output[2], inputs["hidden"][1]) if gate_up else (output[1], inputs["gate_up"][2])
        tile_rows = 4
        if parameters.get("vectorized"):
            tile_rows = NVFP4_TILE_ROWS[family]
            common["VECTORIZED"] = True
            common["BLOCK_K"] = 512 if gate_up else 128
            common["NATIVE_UNPACK"] = True
        if preactivated:
            if not parameters.get("vectorized"):
                raise CodegenError("Fused NVFP4 SwiGLU requires the native tiled projection.")
            common["PREACTIVATED"] = True
            if not gate_up and (rows, width) == (2048, 512):
                tile_rows = 16
                common["BLOCK_K"] = 512
        grid = ((rows + tile_rows - 1) // tile_rows, top_k, 2 if gate_up and not preactivated else 1)
        return grid, dict(common, GATE_UP=gate_up, TOP_K=top_k, ROWS=rows, WIDTH=width, TILE_ROWS=tile_rows,
                          TILE_WIDTH=1 << (width - 1).bit_length(),
                          STAGE_SLOT_BYTES=inputs["stage_base"][0] // top_k)

    gate_up = family == "routed_experts_gate_up"
    packed_width = inputs["packets"][1] * PACKET_K
    hidden, intermediate = (packed_width, output[2]) if gate_up else (output[1], packed_width)
    grid = (intermediate // 4, top_k, 2) if gate_up else (hidden // 4, top_k, 1)
    return grid, dict(
        common, GATE_UP=gate_up, FORMAT=ENCODING_IDS[encoding_for(family, attrs)], TOP_K=top_k,
        HIDDEN_DIM=hidden, INTERMEDIATE_DIM=intermediate, STAGE_SLOT_BYTES=inputs["stage_base"][0] // top_k,
    )



def launch_grid(family, dispatch, node, nodes):
    stage = NATIVE_FAMILIES[family]

    def shape(value):
        return tuple(dim.maximum if family in (GROUPED_FAMILY, "routed_experts_combine") else dim.fixed_value
                     for dim in logical_type(value).shape)

    count = len(stage.operands)
    inputs = {parameter.name: shape(nodes[value].type)
              for parameter, value in zip(stage.input_parameters[:count], node.inputs[:count], strict=True)}
    grid, _ = routed_launch(family, stage.normalize_attrs(dispatch.semantic_attrs), inputs, shape(node.type),
                      dispatch.resolved_parameters)
    return grid
