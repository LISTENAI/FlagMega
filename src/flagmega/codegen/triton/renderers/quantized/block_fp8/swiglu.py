# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind the separate projection operands with the native dense row ABI."""

from math import ceil

from flagmega.codegen.triton.renderers.common import dense_row_abi, dense_token_abi
from flagmega.errors import CodegenError


def swiglu_block_scaled_matmul_call(raw):
    from flagmega.codegen.triton.renderers.common import _buffer, _next_power_of_two, _pointer, _static_shape
    from flagmega.codegen.triton.renderers.quantized.block_fp8.matmul import _iq4_projection_alignment

    activation = _buffer(raw, "inputs", "activation")
    result = _buffer(raw, "outputs", "result")
    rows, k = dense_token_abi(activation["abi"], "float32")
    result_rows, n = dense_token_abi(result["abi"], "float32")
    if rows != result_rows:
        raise CodegenError("SwiGLU requires matching activation and result rows.")
    weights = tuple(_buffer(raw, "inputs", f"{kind}_weight") for kind in ("gate", "up"))
    params = raw["parameters"]
    pointers = tuple(map(_pointer, (activation, *weights, result)))
    if raw["variant"] == "q4_0_planar":
        layout = params.get("planar_q4_0_layout", "matrix")
        tile_n = params.get("planar_q4_0_tile_n")
        tiled = layout != "matrix"
        fp16_codes = layout == "tiled_transposed_f16_codes"
        if any(dense_row_abi(weight["abi"], "uint8") != (n, k // 32 * (34 if fp16_codes else 18))
               for weight in weights) or (tiled and (not tile_n or n % tile_n)):
            raise CodegenError("SwiGLU requires two dense planar Q4_0 projections.")
        tasks = min(n // tile_n if fp16_codes else n, params["vector_cores"])
        chunk = ceil(n / tasks)
        tile = min(16, _next_power_of_two(chunk))
        split_k = {}
        if "swiglu_splits" in params:
            splits = params["swiglu_splits"]
            scratch = _buffer(raw, "workspaces", "swiglu_partials")
            if (not fp16_codes or k % 32 or type(splits) is not int or not 1 <= splits <= k // 32
                    or 2 * tasks * splits > params["vector_cores"]
                    or _static_shape(scratch["abi"], "logical_shape") != (2, splits, n)
                    or scratch["abi"]["scalar_dtype"] != "float32"):
                raise CodegenError("SwiGLU split-K requires aligned tiles and a compatible FP32 workspace.")
            shared_base = None
            weight_offsets = tuple(weight["abi"].get("pool_byte_offset", 0) for weight in weights)
            if weights[0]["runtime_argument"] == weights[1]["runtime_argument"] and all(
                weight["abi"]["storage"] == "rdata" and not weight["abi"].get("pool_scope_stride_bytes")
                and "view_byte_offset" not in weight["abi"] and not weight["abi"].get("address_cast")
                and not offset % 2 for weight, offset in zip(weights, weight_offsets, strict=True)
            ):
                shared_base = weights[0]["runtime_argument"]
            split_k = {"swiglu_split_k": {
                "splits": splits, "tiles": tasks, "partials": _pointer(scratch), "weight_base": shared_base,
                "weight_offsets": tuple(offset // 2 for offset in weight_offsets),
            }}
        return {
            "pointers": pointers, "k": k, "n": n, "tile": tile, "tasks": tasks, "chunk": chunk,
            "block_k": min(k & -k, 8192 // tile_n if tiled else 512),
            "tiled": tiled, "tile_n": tile_n, "fp16_codes": fp16_codes,
            "swiglu_phase": None,
            **split_k,
            "task_partition": {"tasks_per_owner": tasks, "disjoint_writes": True,
                               "owner_extent": tasks * chunk, "task_extent": chunk},
        }
    for name, weight in zip(("gate_scale", "up_scale"), weights, strict=True):
        scale = _buffer(raw, "inputs", name)
        if (dense_row_abi(weight["abi"], "uint8") != (n, k // 256 * 136)
                or dense_row_abi(scale["abi"], "float32") != (n, k // 256)):
            raise CodegenError("SwiGLU requires two dense native IQ4_XS projections.")
    gate, up = (_iq4_projection_alignment(activation["abi"], weight["abi"]) for weight in weights)
    tile = params["tile_n"]
    return {
        "pointers": pointers, "k": k, "n": n, "batched": rows != 1,
        "tile": tile, "warps": params["compute_num_warps"],
        "gate_alignment": gate["iq4_weight_alignment"], "up_alignment": up["iq4_weight_alignment"],
        "wide_source": gate["iq4_wide_source"], "exact_div": params["iq4_exact_div"],
        "task_partition": {"tasks_per_owner": n // tile, "disjoint_writes": True,
                           "owner_extent": n, "task_extent": tile},
    }
