# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from math import prod

from flagmega.codegen.triton.renderers.common import (
    _buffer,
    _logical_dimensions,
    _next_power_of_two,
    _pointer,
    _static_shape,
    _triton_dtype,
    dense_token_abi,
)
from flagmega.codegen.triton.renderers.distributed.boxing import _tensor_output_writer_active
from flagmega.errors import CodegenError
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe


def _ple_short_conv_call(raw) -> dict[str, object]:
    channel_tile = raw["parameters"].get("channel_tile")
    value = _buffer(raw, "inputs", "value")
    history = _buffer(raw, "inputs", "history")
    weight = _buffer(raw, "inputs", "weight")
    result = _buffer(raw, "outputs", "result_0")
    updated = _buffer(raw, "outputs", "result_1")
    residuals = tuple(
        buf for item in raw["inputs"]
        if item["formal"] == "residuals" or item["formal"].startswith("residuals_")
        for buf in item["buffers"]
    )
    if "epsilon" in raw["semantic_attrs"]:
        return _ple_gated_short_conv_prefill(raw, value, history, weight, result, updated)
    if raw["variant"] == "prefill":
        return _ple_short_conv_prefill(raw, value, history, weight, result, updated, residuals)
    for binding in (value, history, weight, result, updated):
        abi = binding["abi"]
        if _static_shape(abi, "logical_shape") != _static_shape(abi, "local_capacity_shape"):
            raise CodegenError("PLE dilated convolution requires complete owner-local tensors.")
    rows, width = _static_shape(history["abi"], "logical_shape")
    _, _, taps = _static_shape(weight["abi"], "logical_shape")
    value_shape = _static_shape(value["abi"], "logical_shape")
    if len(value_shape) != 2 or value_shape[1] != width or value_shape[0] < 1:
        raise CodegenError("PLE convolution requires matching token rows and channel width.")
    if value_shape[0] != 1 and raw.get("platform") != "amd":
        raise CodegenError("PLE decode convolution supports multi-token rows on AMD C++ codegen only.")
    for binding in residuals:
        abi = binding["abi"]
        if (_static_shape(abi, "logical_shape") != value_shape
                or _static_shape(abi, "local_capacity_shape") != value_shape
                or _static_shape(abi, "scalar_storage_strides") != (width, 1)
                or int(abi.get("scalar_lane_count", 1)) != 1
                or abi["scalar_dtype"] != value["abi"]["scalar_dtype"]):
            raise CodegenError("PLE convolution residuals must match the contiguous owner-local stream value.")
    return {"value": _pointer(value), "history": _pointer(history), "weight": _pointer(weight),
            "result": _pointer(result), "updated": _pointer(updated), "rows": rows, "width": width,
            "residuals": tuple(map(_pointer, residuals)),
            "tokens": value_shape[0] if len(value_shape) == 2 else 1,
            "result_dtype": _triton_dtype(str(result["abi"]["scalar_dtype"])),
            "tile": min(256, _next_power_of_two(width)) if channel_tile is None else channel_tile,
            "channel_sharded": channel_tile is not None, "taps": taps,
            "dilation": int(raw["semantic_attrs"]["dilation"]),
            "writer_active": _tensor_output_writer_active(result["abi"])}


def _ple_short_conv_prefill(raw, value, history, weight, result, updated, residuals):
    dtype = value["abi"]["scalar_dtype"]
    tokens, width = dense_token_abi(value["abi"], dtype)
    rows, history_width = dense_token_abi(history["abi"], dtype)
    weight_shape = dense_token_abi(weight["abi"], dtype)
    tap_major = len(weight_shape) == 2
    taps = weight_shape[0] if tap_major else weight_shape[-1]
    dilation = raw["semantic_attrs"]["dilation"]
    if (tokens == 1 or width != history_width
            or weight_shape != ((taps, width) if tap_major else (width, 1, taps))
            or dense_token_abi(updated["abi"], dtype) != (rows, width)
            or any(dense_token_abi(binding["abi"], dtype) != (tokens, width) for binding in (result, *residuals))):
        raise CodegenError("PLE prefill requires dense, compatible token, weight and history buffers.")
    tile = raw["parameters"]["channel_tile"]
    return {
        "transactional_verify": bool(raw["parameters"].get("transactional_verify")),
        "value": _pointer(value), "history": _pointer(history), "weight": _pointer(weight),
        "result": _pointer(result), "updated": _pointer(updated), "rows": rows, "tokens": tokens,
        "width": width, "tile": tile, "channel_tiles": (width + tile - 1) // tile, "taps": taps,
        "tap_major": tap_major, "dilation": dilation, "first_tap": rows - (taps - 1) * dilation,
        "result_dtype": _triton_dtype(dtype), "residuals": tuple(map(_pointer, residuals)),
    }


def _ple_gated_short_conv_prefill(raw, value, history, weight, result, updated):
    tokens, group_width = dense_token_abi(value["abi"], "float32")
    rows, width = dense_token_abi(history["abi"], "float32")
    gate = _buffer(raw, "inputs", "gate")
    scale = _buffer(raw, "inputs", "conv_scale")
    residual = _buffer(raw, "inputs", "residual")
    weight_shape = dense_token_abi(weight["abi"], "float32")
    tap_major = len(weight_shape) == 2
    taps = weight_shape[0] if tap_major else weight_shape[-1]
    dilation = raw["semantic_attrs"]["dilation"]
    groups = width // group_width
    scale_rows, _, _ = dense_token_abi(scale["abi"], "float32")
    return {
        "grouped_gated": True, "width": width, "tile": _next_power_of_two(group_width),
        "group_width": group_width, "channel_tiles": groups, "tokens": tokens, "rows": rows,
        "tap_major": tap_major, "taps": taps, "dilation": dilation,
        "first_tap": rows - (taps - 1) * dilation,
        "epsilon": repr(float(raw["semantic_attrs"]["epsilon"])),
        "scale_broadcast": scale_rows == 1,
        "value": _pointer(value), "history": _pointer(history), "weight": _pointer(weight),
        "gate": _pointer(gate), "scale": _pointer(scale), "residual": _pointer(residual),
        "result": _pointer(result), "updated": _pointer(updated),
    }


def _ple_group_call(raw, inputs, outputs, group_shape):
    bindings = {name: _buffer(raw, "inputs", name) for name in inputs}
    bindings.update((name, _buffer(raw, "outputs", name)) for name in outputs)
    prefill = raw["variant"] == "prefill"
    for name, binding in bindings.items():
        abi = binding["abi"]
        if prefill:
            dtype = "bfloat16" if name == "query" and abi["scalar_dtype"] == "bfloat16" else "float32"
            dense_token_abi(abi, dtype)
            continue
        shape = _static_shape(abi, "logical_shape")
        strides = tuple(prod(shape[i + 1:]) for i in range(len(shape)))
        if (shape != _static_shape(abi, "local_capacity_shape")
                or _static_shape(abi, "scalar_storage_strides") != strides):
            raise CodegenError("Grouped PLE requires complete contiguous tensors.")
    batch, groups, width = group_shape
    minimum_tile = raw["parameters"]["tile_d"]
    return {
        **{name: _pointer(binding) for name, binding in bindings.items()},
        "groups": groups, "tasks": f"({batch}) * {groups}" if isinstance(batch, str) else batch * groups,
        "width": width,
        "tile": _next_power_of_two(max(minimum_tile, width)),
        "independent": "task_mapping" in raw["parameters"],
        "writer_active": _tensor_output_writer_active(bindings[outputs[0]]["abi"]),
    }


def _ple_grouped_gate_call(raw):
    inputs = ("key", "query", "key_scale", "query_scale")
    prefill = raw["variant"] == "prefill"

    def shape_for(name):
        abi = _buffer(raw, "inputs", name)["abi"]
        return dense_token_abi(abi, "float32") if prefill else _static_shape(abi, "logical_shape")

    shape = shape_for("key")
    call = _ple_group_call(raw, inputs, ("result",), shape)
    for name in ("key_scale", "query_scale"):
        call[f"{name}_broadcast"] = shape_for(name)[0] == 1
    for name in ("key_epsilon", "query_epsilon", "dot_scale"):
        call[name] = repr(float(raw["semantic_attrs"][name]))
    return call


def _ple_gated_norm_call(raw):
    inputs = ("gate", "value", "conv_scale")
    def shape_for(name):
        abi = _buffer(raw, "inputs", name)["abi"]
        if raw["variant"] == "prefill":
            return dense_token_abi(abi, "float32")
        return _static_shape(abi, "logical_shape")

    batch, groups = shape_for("gate")
    _, width = shape_for("value")
    call = _ple_group_call(raw, inputs, ("result_0", "result_1"), (batch, groups, width))
    call["conv_scale_broadcast"] = shape_for("conv_scale")[0] == 1
    call["epsilon"] = repr(float(raw["semantic_attrs"]["epsilon"]))
    return call


def _ple_gate_call(raw) -> dict[str, object]:
    value = _buffer(raw, "inputs", "value")
    result = _buffer(raw, "outputs", "result")
    if raw["variant"] == "prefill":
        dtype = value["abi"]["scalar_dtype"]
        tokens, width = dense_token_abi(value["abi"], dtype)
        if dense_token_abi(result["abi"], dtype) != (tokens, width):
            raise CodegenError("PLE gate requires matching input and output rows.")
        shape = _logical_dimensions(value["abi"])
        if _logical_dimensions(result["abi"]) != shape or raw["parameters"].get("elements_per_program") != 128:
            raise CodegenError("PLE prefill gate requires matching dimensions and 128 elements per program.")
        recipe = TaskLaunchRecipe(shape[0] * width, 128, "ordinary").to_data()
        if "task_mapping" not in raw["parameters"]:
            raise CodegenError("PLE prefill gate requires an explicit task mapping.")
        return {"value": _pointer(value), "result": _pointer(result), "count": f"({tokens}) * {width}",
                "tile": 128, "task_launch_recipe": recipe, "requires_task_launch": True}
    shape = _static_shape(value["abi"], "logical_shape")
    for binding in (value, result):
        if shape != _static_shape(binding["abi"], "local_capacity_shape"):
            raise CodegenError("PLE scalar gates require complete owner-local tensors.")
    count = prod(shape)
    return {"value": _pointer(value), "result": _pointer(result), "count": count,
            "tile": _next_power_of_two(count), "writer_active": _tensor_output_writer_active(result["abi"])}
