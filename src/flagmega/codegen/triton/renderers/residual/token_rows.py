# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense chunk rows of the joined per-token prefill steps."""

from math import prod

from flagmega.codegen.triton.renderers.common import _buffer, _pointer, _static_shape
from flagmega.errors import CodegenError

_NAMES = {
    "query_norm_rope": ("projection", "scale", "cosine", "sine"),
    "gated_attention": ("attention", "projection"),
    "gate_dot": ("value", "weight"),
}
TOKEN_ROWS_VARIANTS = frozenset(_NAMES)


def _dense_elements(abi, dtype):
    shape, lanes = _static_shape(abi, "logical_shape"), int(abi.get("scalar_lane_count", 1))
    strides = tuple(lanes * prod(shape[axis + 1:]) for axis in range(len(shape)))
    if (_static_shape(abi, "local_capacity_shape") != shape or abi["scalar_dtype"] != dtype
            or tuple(abi["scalar_storage_strides"]) != strides):
        raise CodegenError("Token rows need dense storage.")
    return lanes * prod(shape)


def token_rows_call(raw):
    """Whole dense rows of a prefill chunk; a CTA owns tokens_per_cta tokens."""
    variant, parameters = raw["variant"], raw["parameters"]
    buffers = {name: _buffer(raw, "inputs", name) for name in _NAMES[variant]}
    result = _buffer(raw, "outputs", "result")
    sizes = {name: _dense_elements(item["abi"], "float32") for name, item in buffers.items()}
    output = _dense_elements(result["abi"], "float16" if variant == "gated_attention" else "float32")
    tokens = _static_shape(next(iter(buffers.values()))["abi"], "logical_shape")[0]
    call = {
        **{name: _pointer(item) for name, item in buffers.items()},
        "result": _pointer(result),
        "tokens": tokens,
        "tokens_per_cta": parameters["tokens_per_cta"],
        "cpp_task_mapping": "independent-cta",
    }
    if variant == "gate_dot":
        width, expected = sizes["weight"], {"value": tokens * sizes["weight"], "weight": sizes["weight"]}
        valid = output == tokens
    else:
        row = output // tokens
        heads = raw["semantic_attrs"]["heads"] if variant == "query_norm_rope" else _static_shape(
            buffers["attention"]["abi"], "logical_shape")[1]
        width, call["heads"] = row // heads, heads
        expected = {"projection": 2 * output}
        if variant == "query_norm_rope":
            rotary = raw["semantic_attrs"]["rotary_dim"]
            expected.update(scale=width, cosine=tokens * rotary, sine=tokens * rotary)
            call.update(rotary_dim=rotary, epsilon=raw["semantic_attrs"]["epsilon"])
        else:
            expected["attention"] = output
        valid = output == tokens * heads * width and heads % 8 == 0 and width == 256
    if not parameters.get("task_mapping") or not valid or width % 32 or sizes != expected:
        raise CodegenError("Token rows need matching dense chunk rows.")
    return {**call, "width": width}
