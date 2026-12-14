# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind the separate projection operands with the native dense row ABI."""

from flagmega.codegen.triton.renderers.common import dense_row_abi
from flagmega.errors import CodegenError


def swiglu_block_scaled_matmul_call(raw):
    from flagmega.codegen.triton.renderers.common import _buffer, _pointer
    from flagmega.codegen.triton.renderers.quantized.quantized import _iq4_projection_alignment

    activation = _buffer(raw, "inputs", "activation")
    result = _buffer(raw, "outputs", "result")
    _, k = dense_row_abi(activation["abi"], "float32")
    _, n = dense_row_abi(result["abi"], "float32")
    weights = tuple(_buffer(raw, "inputs", f"{kind}_weight") for kind in ("gate", "up"))
    for name, weight in zip(("gate_scale", "up_scale"), weights, strict=True):
        scale = _buffer(raw, "inputs", name)
        if (dense_row_abi(weight["abi"], "uint8") != (n, k // 256 * 136)
                or dense_row_abi(scale["abi"], "float32") != (n, k // 256)):
            raise CodegenError("SwiGLU requires two dense native IQ4_XS projections.")
    pointers = tuple(map(_pointer, (activation, *weights, result)))
    gate, up = (_iq4_projection_alignment(activation["abi"], weight["abi"]) for weight in weights)
    params = raw["parameters"]
    tile = params["tile_n"]
    return {
        "pointers": pointers, "k": k, "tile": tile, "warps": params["compute_num_warps"],
        "gate_alignment": gate["iq4_weight_alignment"], "up_alignment": up["iq4_weight_alignment"],
        "wide_source": gate["iq4_wide_source"], "exact_div": params["iq4_exact_div"],
        "task_partition": {"tasks_per_owner": n // tile, "disjoint_writes": True,
                           "owner_extent": n, "task_extent": tile},
    }
