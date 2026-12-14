# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Implementation catalog and task geometry for SM120 tensor-core projections."""

from math import prod

from flagmega.codegen.triton.families.static_tensor import NVFP4_FAMILIES, _ceil
from flagmega.ir.distributed_inference import tensor_of
from flagmega.ir.ops.nn.quantized.nvfp4 import AMAX_TILE


def mma_warps(bm, bn, warps):
    """Match FlagTree MMA v2's warp tiling for independent two-dimensional dots."""
    reps = [bm // 16, bn // 8]
    layout = [1, 1]
    while prod(layout) < warps:
        axis = int(reps[1] > reps[0])
        layout[axis] *= 2
        reps[axis] = max(1, reps[axis] // 2)
    return layout


def implementations():
    from flagmega.codegen.triton.implementation import TritonImplementation

    return tuple(TritonImplementation(
        f"tir.{family}.sm120_mma", family, "sm120_mma", {}, {"indexing": "local"},
        facts={"compact_tensor_tasks": True, "sm120_projection": True, "required_codegen_backend": "triton"},
    ) for family in (*NVFP4_FAMILIES, "dense_projection"))


def _shape(value_type):
    return tuple(dim.fixed_value for dim in tensor_of(value_type).shape)


def nvfp4_tile_bucket(m, n, k):
    if m <= 128:
        return "nvfp4_small"
    if n > 4096:
        return "nvfp4_wide"
    if k > 4096:
        return "nvfp4_long_k"
    return "nvfp4"


def candidate_parameters(family, node, module):
    from flagmega.targets.nvidia_sm120 import SM120_PROJECTION_TILES

    if family == "nvfp4_amax_partials":
        return {"num_warps": 4}
    if family == "nvfp4_quantize_activation":
        return dict(SM120_PROJECTION_TILES["quantize"])
    m, n = _shape(node.type)
    _, width = _shape(module.node_map[node.inputs[0]].type)
    if family == "dense_projection":
        if m == 1:
            return dict(tile_m=1, tile_n=4, tile_k=256, num_warps=4, stages=1)
        if n % 8 or width % 16:
            return None
        bm, bn, bk, warps, stages, group_m = SM120_PROJECTION_TILES["dense_small" if m <= 16 else "dense"]
    else:
        k = width * 2
        bucket = nvfp4_tile_bucket(m, n, k)
        bm, bn, bk, warps, stages, group_m = SM120_PROJECTION_TILES[bucket]
    return dict(tile_m=bm, tile_n=bn, tile_k=bk, num_warps=warps, stages=stages,
                group_m=group_m, mma_warps=mma_warps(bm, bn, warps))


def _quantize_geometry(groups, params):
    num_tiles = _ceil(groups, params["groups_per_cta"])
    max_ctas = params.get("max_ctas")
    tasks = min(num_tiles, max_ctas) if max_ctas else num_tiles
    return tasks, _ceil(groups, tasks) * 16


def task_geometry(family, params, input_types):
    shape = _shape(input_types[0])
    if family == "nvfp4_amax_partials":
        return params["partials"], AMAX_TILE
    if family == "nvfp4_quantize_activation":
        groups = prod(shape) // 16
        return _quantize_geometry(groups, params)
    bm, bn = params["tile_m"], params["tile_n"]
    w = input_types[3 if family == "nvfp4_dot_scaled_matmul" else 1]
    return _ceil(shape[0], bm) * _ceil(_shape(w)[0], bn), bm * bn
