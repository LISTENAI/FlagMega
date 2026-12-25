# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind one replicated gate dot and disjoint stream output tiles."""

from math import ceil

from flagmega.codegen.triton.renderers.common import dense_row_abi
from flagmega.errors import CodegenError


def gated_residual_inject_call(raw):
    from flagmega.codegen.triton.renderers.common import _buffer, _next_power_of_two, _pointer

    if raw["parameters"].get("precomputed"):
        return _precomputed_call(raw)
    names = ("streams", "activation", "gate_weight", "shared_down", "routed_out", "inject_gate")
    inputs = tuple(_buffer(raw, "inputs", name) for name in names)
    routed_abi = inputs[4]["abi"]
    routes, rw = routed_abi["local_capacity_shape"]
    route_fields = {}
    attrs = raw["semantic_attrs"]
    score_formal = next((binding["formal"] for binding in raw["inputs"]
                         if binding["formal"] in ("route_scores", "down_projection")
                         and binding.get("buffers")), None)
    if not attrs.get("down_activation_quantization") and score_formal:
        scores = _buffer(raw, "inputs", score_formal)
        if dense_row_abi(scores["abi"], "float32")[1] != routes:
            raise CodegenError("Invalid gated residual route scores.")
        shape = tuple(routed_abi["local_capacity_shape"])
        if (routed_abi["scalar_dtype"] != "float32" or tuple(routed_abi["logical_shape"]) != shape
                or tuple(routed_abi["scalar_storage_strides"]) != (rw, 1)):
            raise CodegenError("Invalid gated residual route parts.")
        route_fields = {"route_scores": _pointer(scores), "routes": routes}
    else:
        dense_row_abi(routed_abi, "float32")
    result = _buffer(raw, "outputs", "result")
    full, k, hidden, gates, output = (dense_row_abi(binding["abi"], "float32")[1]
                                 for binding in (inputs[0], inputs[1], inputs[3], inputs[5], result))
    weight_abi = inputs[2]["abi"]
    weight_dtype = weight_abi["scalar_dtype"]
    if weight_dtype not in ("float32", "bfloat16"):
        raise CodegenError("Gated residual injection requires FP32 or BF16 gate weights.")
    _, kw = dense_row_abi(weight_abi, weight_dtype)
    d = rw
    params = raw["parameters"]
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
            "stream_tile": _next_power_of_two(stream_count)
            if (fp16_codes or compact_wave) and stream_count <= 8 else None,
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
        **route_fields,
        **dict(zip((*names, "result"), map(_pointer, (*inputs, result)), strict=True)),
        "k": k, "d": d, "full": full, "chunk": extent, "warps": params["compute_num_warps"],
        "block_k": min(2048, _next_power_of_two(k)), "block_d": min(512, _next_power_of_two(extent)),
        "inject_offset": attrs["inject_offset"], "apply_inject_scale": attrs["apply_inject_scale"],
        "inject_pre_scale": attrs["inject_pre_scale"], "inject_post_scale": attrs["inject_post_scale"],
        "vector_dot": vector_dot, "vector_output": vector_output,
        "round_output_bf16": attrs.get("round_output_bf16", False),
        "task_partition": {"tasks_per_owner": tasks, "disjoint_writes": True, "owner_extent": tasks * extent,
                           "task_extent": extent},
    }

def _precomputed_call(raw):
    from flagmega.codegen.triton.renderers.common import _buffer, _logical_dimensions, _pointer, dense_token_abi

    names = ("activation", "shared_down", "routed_out")
    logit, shared, routed = inputs = tuple(_buffer(raw, "inputs", name) for name in names)
    result = _buffer(raw, "outputs", "result")
    shared_dtype = shared["abi"]["scalar_dtype"]
    if shared_dtype not in ("float32", "bfloat16"):
        raise CodegenError("Precomputed shared projections require FP32 or BF16 storage.")
    rows, width = dense_token_abi(shared["abi"], shared_dtype)
    attrs = raw["semantic_attrs"]
    injection_fields = {}
    full = width
    if any(binding["formal"] == "streams" and binding.get("buffers") for binding in raw["inputs"]):
        streams = _buffer(raw, "inputs", "streams")
        injection = _buffer(raw, "inputs", "inject_gate")
        stream_rows, full = dense_token_abi(streams["abi"], "float32")
        injection_rows, inject_width = dense_token_abi(injection["abi"], "float32")
        gates, remainder = divmod(full, width)
        if (stream_rows != rows or injection_rows != rows
                or remainder or attrs["inject_offset"] + gates > inject_width):
            raise CodegenError("Invalid precomputed gated residual injection ABI.")
        injection_fields = {"streams": _pointer(streams), "inject_gate": _pointer(injection),
                            "gates": gates, "inject_width": inject_width}
    if (dense_token_abi(result["abi"], "float32") != (rows, full)
            or dense_token_abi(logit["abi"], "float32") != (rows, 1)):
        raise CodegenError("Invalid precomputed gated residual projection ABI.")
    score_formal = next((binding["formal"] for binding in raw["inputs"]
                         if binding["formal"] in ("route_scores", "down_projection")
                         and binding.get("buffers")), None)
    route_fields = {}
    if attrs.get("preweighted_parts"):
        parts = dense_token_abi(routed["abi"], "float32")
        if score_formal is not None or len(parts) != 3 or (parts[0], parts[2]) != (rows, width):
            raise CodegenError("Invalid preweighted gated residual route ABI.")
        route_fields = {"preweighted_parts": True, "routes": parts[1]}
    elif score_formal is not None:
        scores = _buffer(raw, "inputs", score_formal)
        score_rows, routes = dense_token_abi(scores["abi"], "float32")
        parts_dtype = routed["abi"]["scalar_dtype"]
        if parts_dtype not in ("float32", "bfloat16"):
            raise CodegenError("Gated residual route parts require FP32 or BF16 storage.")
        parts = dense_token_abi(routed["abi"], parts_dtype)
        tokens = _logical_dimensions(shared["abi"])[0]
        parts_shape = _logical_dimensions(routed["abi"])
        if (score_rows != rows or parts[-1] != width
                or (parts != (rows, routes, width)
                    and (len(parts) != 2 or parts_shape[0] != tokens * routes))):
            raise CodegenError("Invalid precomputed gated residual route ABI.")
        route_fields = {"route_scores": _pointer(scores), "routes": routes, "zero_start": parts_dtype == "bfloat16"}
    else:
        from flagmega.ir.ops.nn.moe.routed_experts import ROUTED_ACC_SCALE

        routed_dtype = routed["abi"]["scalar_dtype"]
        if routed_dtype not in ("float32", "int32") or dense_token_abi(routed["abi"], routed_dtype) != (rows, width):
            raise CodegenError("Invalid materialized routed projection ABI.")
        if routed_dtype == "int32":
            route_fields["routed_acc_inverse"] = 1.0 / ROUTED_ACC_SCALE
    block = raw["parameters"]["block_w"]
    tiles = -(-width // block)
    partition = {}
    if tasks := raw["parameters"].get("inject_ctas"):
        if rows != 1 or tasks != tiles:
            raise CodegenError("Fixed gated residual tasks must cover exactly one row.")
        partition["task_partition"] = {"tasks_per_owner": tasks, "disjoint_writes": True,
                                       "owner_extent": tasks * block, "task_extent": block}
    return {
        **partition,
        **dict(zip((*names, "result"), map(_pointer, (*inputs, result)), strict=True)),
        **route_fields,
        **injection_fields,
        "precomputed": True, "full": full, "width": width,
        "block_w": block, "tiles_w": tiles,
        "inject_offset": attrs["inject_offset"], "apply_inject_scale": attrs["apply_inject_scale"],
        "inject_pre_scale": attrs["inject_pre_scale"], "inject_post_scale": attrs["inject_post_scale"],
        "round_output_bf16": attrs.get("round_output_bf16", False),
    }
