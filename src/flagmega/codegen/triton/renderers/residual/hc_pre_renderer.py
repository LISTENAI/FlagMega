# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense one-owner ABI bindings for grouped stream mixing."""

from collections.abc import Mapping
from math import prod

from flagmega.codegen.triton.renderers.common import dense_row_abi
from flagmega.errors import CodegenError


def _is_dynamic_task(raw):
    mapping = raw.get("parameters", {}).get("task_mapping")
    return isinstance(mapping, Mapping) and "work_size" in mapping


def hc_pre_norm_call(raw):
    from flagmega.codegen.triton.renderers.common import _buffer, _pointer, _static_shape

    attrs = raw["semantic_attrs"]
    streams = _buffer(raw, "inputs", "streams")
    weight = _buffer(raw, "inputs", "norm_weight")
    tokens, packed = dense_row_abi(streams["abi"], "float32")
    width = packed // attrs["hc_count"]
    residual = any(value["formal"] == "result_1" for value in raw["outputs"])
    result = _buffer(raw, "outputs", "result_1" if residual else "result")
    if dense_row_abi(result["abi"], attrs["output_dtype"]) != (tokens, packed):
        raise CodegenError("HcPreNorm requires a full packed stream output.")
    weight_abi = weight["abi"]
    weight_shape = _static_shape(weight_abi, "logical_shape")
    weight_elements = prod(weight_shape)
    strides = tuple(prod(weight_shape[i + 1:]) for i in range(len(weight_shape)))
    if (weight_elements not in (packed, tokens * packed)
            or _static_shape(weight_abi, "local_capacity_shape") != weight_shape
            or tuple(weight_abi["scalar_storage_strides"]) != strides
            or weight_abi["scalar_dtype"] not in ("float32", "bfloat16")):
        raise CodegenError("HcPreNorm requires dense packed normalization weights.")
    optional = {}
    if residual:
        delta = _buffer(raw, "inputs", "residual")
        updated = _buffer(raw, "outputs", "result_0")
        if any(dense_row_abi(binding["abi"], "float32") != (tokens, packed) for binding in (delta, updated)):
            raise CodegenError("HcPreNorm requires full residual and updated stream rows.")
        optional = {"residual": _pointer(delta), "updated": _pointer(updated)}
    return {
        **attrs, **optional, "streams": _pointer(streams), "weight": _pointer(weight), "result": _pointer(result),
        "tokens": tokens, "packed": packed, "width": width,
        "block_width": 1 << (width - 1).bit_length(), "dynamic_grid": _is_dynamic_task(raw),
        "weight_stride": 0 if weight_elements == packed else packed, "tile": raw["parameters"]["elements_per_program"],
    }


def hc_pre_down_gate_call(raw):
    from flagmega.codegen.triton.renderers.common import _buffer, _pointer

    attrs = raw["semantic_attrs"]
    down = _buffer(raw, "inputs", "down")
    tokens, rank = dense_row_abi(down["abi"], "float32")
    head = attrs["up_rank"]
    has_injection = rank > head
    up = _buffer(raw, "outputs", "result_0" if has_injection else "result")
    if dense_row_abi(up["abi"], "float32") != (tokens, head):
        raise CodegenError("HcPreDownGate requires a dense head output.")
    optional = {}
    if has_injection:
        inject = _buffer(raw, "outputs", "result_1")
        if dense_row_abi(inject["abi"], "float32") != (tokens, rank - head):
            raise CodegenError("HcPreDownGate requires a dense injection output.")
        optional["inject"] = _pointer(inject)
    return {
        **attrs, **optional, "down": _pointer(down), "result": _pointer(up), "tokens": tokens, "rank": rank,
        "tile": raw["parameters"]["elements_per_program"],
    }


def hc_pre_collapse_call(raw):
    from flagmega.codegen.triton.renderers.common import _buffer, _pointer

    attrs = raw["semantic_attrs"]
    norm = _buffer(raw, "inputs", "norm_x")
    up = _buffer(raw, "inputs", "up")
    result = _buffer(raw, "outputs", "result")
    tokens, packed = dense_row_abi(norm["abi"], "float32")
    width = packed // attrs["hc_count"]
    tile = raw["parameters"]["elements_per_program"]
    if (dense_row_abi(up["abi"], "float32") != (tokens, packed)
            or dense_row_abi(result["abi"], "float32") != (tokens, width)):
        raise CodegenError("HcPreCollapse requires matched dense stream and output rows.")
    return {
        **attrs, "norm": _pointer(norm), "up": _pointer(up), "result": _pointer(result),
        "tokens": tokens, "packed": packed, "width": width, "tile": tile,
        "tiles_per_token": (width + tile - 1) // tile, "dynamic_grid": _is_dynamic_task(raw),
    }
