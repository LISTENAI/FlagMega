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
    full, k, kw, d, rw, gates, output = (dense_row_abi(binding["abi"], "float32")[1]
                                       for binding in (*inputs, result))
    params, attrs = raw["parameters"], raw["semantic_attrs"]
    if k != kw or d != rw or output != full or full % d or attrs["inject_offset"] + full // d > gates:
        raise CodegenError("Invalid gated residual injection buffer dimensions.")
    tasks = params["inject_ctas"]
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
