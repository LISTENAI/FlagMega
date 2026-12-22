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


def grouped_workspace_shapes(tokens, top_k, experts, hidden, intermediate):
    max_tokens = tokens if isinstance(tokens, int) else tokens.maximum
    routes = tokens * top_k
    blocks = (max_tokens * top_k + GROUPED_ROUTE_BLOCK - 1) // GROUPED_ROUTE_BLOCK
    return {
        "counts": ("int32", (experts, blocks)),
        "offsets": ("int32", (experts + 1,)),
        "block_offsets": ("int32", (experts, blocks)),
        "sorted_tokens": ("int32", (routes,)),
        "sorted_routes": ("int32", (routes,)),
        "hidden_codes": ("uint8", (tokens, GROUPED_FP4_PLANES, hidden // 2)),
        "hidden_scales": ("uint8", (tokens, GROUPED_FP4_PLANES, hidden // 16)),
        "hidden_globals": ("float32", (tokens,)),
        "activated": ("bfloat16", (routes, intermediate)),
        "route_codes": ("uint8", (routes, GROUPED_FP4_PLANES, intermediate // 2)),
        "route_scales": ("uint8", (routes, GROUPED_FP4_PLANES, intermediate // 16)),
        "route_globals": ("float32", (routes,)),
        "parts": ("bfloat16", (routes, hidden)),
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
        top_k, hidden = inputs["parts"]
        return ((hidden + 127) // 128, 1, 1), dict(TOP_K=top_k, HIDDEN_DIM=hidden)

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
        return tuple(dim.maximum if family == GROUPED_FAMILY else dim.fixed_value
                     for dim in logical_type(value).shape)

    inputs = {parameter.name: shape(nodes[value].type)
              for parameter, value in zip(stage.input_parameters, node.inputs, strict=True)}
    grid, _ = routed_launch(family, stage.normalize_attrs(dispatch.semantic_attrs), inputs, shape(node.type),
                      dispatch.resolved_parameters)
    return grid
