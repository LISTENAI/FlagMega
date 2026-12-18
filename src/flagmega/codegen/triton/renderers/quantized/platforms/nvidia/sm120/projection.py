# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compact operand encoding for SM120 tensor-core projections."""

from flagmega.codegen.triton.families.platforms.nvidia.sm120.projection import _quantize_geometry
from flagmega.codegen.triton.families.static_tensor import _ceil
from flagmega.codegen.triton.renderers.common import _flattened_buffers
from flagmega.codegen.triton.renderers.distributed.boxing import _tensor_output_writer_active
from flagmega.codegen.triton.renderers.tensor.static_tensor import compact_tensor, static_tensor_call
from flagmega.dialects.quantized.nvfp4.ops.ops import AMAX_TILE


def sm120_projection_call(raw):
    family = raw["family"]
    params = {**raw["parameters"], **raw["semantic_attrs"]}
    inputs = tuple(binding for operand in raw["inputs"] for binding in operand["buffers"])
    outputs = _flattened_buffers(raw, "outputs")
    shapes, pointers = zip(*(compact_tensor(value) for value in inputs), strict=True)
    output_shapes, output_pointers = zip(*(compact_tensor(value) for value in outputs), strict=True)
    m, width = shapes[0]
    if family == "nvfp4_amax_partials":
        tasks, extent = params["partials"], AMAX_TILE
        args = (m * width, tasks, extent)
    elif family == "nvfp4_quantize_activation":
        groups, bg = m * width // 16, params["groups_per_cta"]
        tasks, extent = _quantize_geometry(groups, params)
        args = (groups, shapes[1][0], bg, params["num_warps"], params.get("store_multiplier", False), tasks)
    elif family == "dense_projection" and params["tile_m"] == 1:
        n = output_shapes[0][1]
        bn, bk = params["tile_n"], params["tile_k"]
        tasks, extent = _ceil(n, bn), bn
        args = (n, width, bn, bk, params.get("apply_silu", False))
    else:
        n = output_shapes[0][1]
        bm, bn, bk = (params[f"tile_{axis}"] for axis in "mnk")
        tasks, extent = _ceil(m, bm) * _ceil(n, bn), bm * bn
        k = width * 2 if family == "nvfp4_dot_scaled_matmul" else width
        args = (m, n, k, bm, bn, bk, *params["mma_warps"])
        if family == "nvfp4_dot_scaled_matmul":
            args += (params["stages"], params["group_m"], params["swizzled"], m % bm == 0, n % bn == 0,
                     params.get("activation_scale_is_multiplier", False))
        else:
            args += (params.get("apply_silu", False),)
    writers = {_tensor_output_writer_active(value["abi"]).replace("block_index", "shard_index")
               for value in outputs if value["abi"]["placement_owner_count"] > 1}
    return {
        "quantize_contiguous": bool(params.get("contiguous", False)),
        "dense_gemv": family == "dense_projection" and params["tile_m"] == 1,
        "projection_writer": " & ".join(f"({writer})" for writer in sorted(writers)) or "True",
        "projection_args": ", ".join((*pointers, *output_pointers, *(repr(arg) for arg in args))),
        "tasks": tasks,
        "task_partition": {"tasks_per_owner": tasks, "disjoint_writes": True,
                           "owner_extent": tasks * extent, "task_extent": extent},
    }


def dense_projection_call(raw):
    if raw["facts"].get("sm120_projection"):
        return sm120_projection_call(raw)
    return static_tensor_call(raw)
