# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind one replicated gate dot and disjoint stream output tiles."""

from math import ceil

from flagmega.codegen.triton.renderers.common import dense_row_abi
from flagmega.errors import CodegenError


def gated_residual_inject_call(raw):
    from flagmega.codegen.triton.renderers.common import _buffer, _next_power_of_two, _pointer

    names = ("streams", "activation", "gate_weight", "shared_down", "routed_out", "inject_gate")
    inputs = tuple(_buffer(raw, "inputs", name) for name in names)
    result = _buffer(raw, "outputs", "result")
    full, k, kw, hidden, d, gates, output = (dense_row_abi(binding["abi"], "float32")[1]
                                       for binding in (*inputs, result))
    params, attrs = raw["parameters"], raw["semantic_attrs"]
    planar = raw["variant"] == "q4_0_planar"
    if k != kw or output != full or full % d or attrs["inject_offset"] + full // d > gates:
        raise CodegenError("Invalid gated residual injection buffer dimensions.")
    tasks = params["inject_ctas"]
    if planar:
        weight = _buffer(raw, "inputs", "down_projection")
        layout = params.get("planar_q4_0_layout", "matrix")
        tile_n = params.get("planar_q4_0_tile_n")
        tiled = layout != "matrix"
        fp16_codes = layout == "tiled_transposed_f16_codes"
        if (dense_row_abi(weight["abi"], "uint8") != (d, hidden // 32 * (34 if fp16_codes else 18))
                or (tiled and (not tile_n or d % tile_n))):
            raise CodegenError("Gated residual injection requires a dense planar Q4_0 down projection.")
        extent = ceil(d / tasks)
        compact_wave = (tiled and not fp16_codes and d // tile_n > tasks
                        and hidden & (hidden - 1) == 0 and hidden * tile_n <= 16384)
        block_k_limit = (16384 if fp16_codes or compact_wave else 8192) // tile_n if tiled else 128
        stream_count = full // d
        return {
            **dict(zip((*names, "result"), map(_pointer, (*inputs, result)), strict=True)),
            "down_weight": _pointer(weight), "tasks": tasks, "chunk": extent,
            "k": k, "d": d, "hidden": hidden, "stream_count": stream_count,
            "stream_tile": _next_power_of_two(stream_count) if (fp16_codes or compact_wave) and stream_count <= 8 else None,
            "compact_wave": compact_wave,
            "tile_n": tile_n if tiled else min(64, _next_power_of_two(extent)),
            "tiled": tiled, "fp16_codes": fp16_codes, "block_k": min(hidden & -hidden, block_k_limit),
            "gate_block_k": min(2048, _next_power_of_two(k)),
            "inject_offset": attrs["inject_offset"], "apply_inject_scale": attrs["apply_inject_scale"],
            "inject_pre_scale": attrs["inject_pre_scale"], "inject_post_scale": attrs["inject_post_scale"],
            "task_partition": {"tasks_per_owner": tasks, "disjoint_writes": True,
                               "owner_extent": tasks * extent, "task_extent": extent},
        }
    if hidden != d:
        raise CodegenError("Shared and routed projection widths must match.")
    extent = ceil(full / tasks)
    streams, activation, gate_weight, shared_down, routed_out, _ = inputs
    vector_dot = k % 4 == 0 and all(
        binding["abi"]["alignment_bytes"] % 16 == 0 for binding in (activation, gate_weight)
    )
    vector_output = d % 4 == 0 and extent % 4 == 0 and all(
        binding["abi"]["alignment_bytes"] % 16 == 0
        for binding in (streams, shared_down, routed_out, result)
    )
    return {
        **dict(zip((*names, "result"), map(_pointer, (*inputs, result)), strict=True)),
        "k": k, "d": d, "full": full, "chunk": extent, "warps": params["compute_num_warps"],
        "block_k": min(2048, _next_power_of_two(k)), "block_d": min(512, _next_power_of_two(extent)),
        "inject_offset": attrs["inject_offset"], "apply_inject_scale": attrs["apply_inject_scale"],
        "inject_pre_scale": attrs["inject_pre_scale"], "inject_post_scale": attrs["inject_post_scale"],
        "vector_dot": vector_dot, "vector_output": vector_output,
        "task_partition": {"tasks_per_owner": tasks, "disjoint_writes": True, "owner_extent": tasks * extent,
                           "task_extent": extent},
    }
