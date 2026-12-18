# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from math import prod

from flagmega.codegen.triton.renderers.common import _buffer, _next_power_of_two, _pointer, _static_shape, _triton_dtype
from flagmega.codegen.triton.renderers.distributed.boxing import _tensor_output_writer_active
from flagmega.errors import CodegenError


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
    for binding in (value, history, weight, result, updated):
        abi = binding["abi"]
        if _static_shape(abi, "logical_shape") != _static_shape(abi, "local_capacity_shape"):
            raise CodegenError("PLE dilated convolution requires complete owner-local tensors.")
    rows, width = _static_shape(history["abi"], "logical_shape")
    _, _, taps = _static_shape(weight["abi"], "logical_shape")
    value_shape = _static_shape(value["abi"], "logical_shape")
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
            "result_dtype": _triton_dtype(str(result["abi"]["scalar_dtype"])),
            "tile": min(256, _next_power_of_two(width)) if channel_tile is None else channel_tile,
            "channel_sharded": channel_tile is not None, "taps": taps,
            "dilation": int(raw["semantic_attrs"]["dilation"]),
            "writer_active": _tensor_output_writer_active(result["abi"])}


def _ple_group_call(raw, inputs, outputs, group_shape):
    bindings = {name: _buffer(raw, "inputs", name) for name in inputs}
    bindings.update((name, _buffer(raw, "outputs", name)) for name in outputs)
    for binding in bindings.values():
        abi = binding["abi"]
        shape = _static_shape(abi, "logical_shape")
        strides = tuple(prod(shape[i + 1:]) for i in range(len(shape)))
        if (shape != _static_shape(abi, "local_capacity_shape")
                or _static_shape(abi, "scalar_storage_strides") != strides):
            raise CodegenError("Grouped PLE requires complete contiguous tensors.")
    batch, groups, width = group_shape
    minimum_tile = raw["parameters"]["tile_d"]
    return {
        **{name: _pointer(binding) for name, binding in bindings.items()},
        "groups": groups, "tasks": batch * groups, "width": width,
        "tile": _next_power_of_two(max(minimum_tile, width)),
        "independent": "task_mapping" in raw["parameters"],
        "writer_active": _tensor_output_writer_active(bindings[outputs[0]]["abi"]),
    }


def _ple_grouped_gate_call(raw):
    inputs = ("key", "query", "key_scale", "query_scale")
    shape = _static_shape(_buffer(raw, "inputs", "key")["abi"], "logical_shape")
    call = _ple_group_call(raw, inputs, ("result",), shape)
    for name in ("key_scale", "query_scale"):
        call[f"{name}_broadcast"] = _static_shape(_buffer(raw, "inputs", name)["abi"], "logical_shape")[0] == 1
    for name in ("key_epsilon", "query_epsilon", "dot_scale"):
        call[name] = repr(float(raw["semantic_attrs"][name]))
    return call


def _ple_gated_norm_call(raw):
    inputs = ("gate", "value", "conv_scale")
    batch, groups = _static_shape(_buffer(raw, "inputs", "gate")["abi"], "logical_shape")
    _, width = _static_shape(_buffer(raw, "inputs", "value")["abi"], "logical_shape")
    call = _ple_group_call(raw, inputs, ("result_0", "result_1"), (batch, groups, width))
    call["conv_scale_broadcast"] = _static_shape(_buffer(raw, "inputs", "conv_scale")["abi"], "logical_shape")[0] == 1
    call["epsilon"] = repr(float(raw["semantic_attrs"]["epsilon"]))
    return call


def _ple_gate_call(raw) -> dict[str, object]:
    value = _buffer(raw, "inputs", "value")
    result = _buffer(raw, "outputs", "result")
    shape = _static_shape(value["abi"], "logical_shape")
    for binding in (value, result):
        if shape != _static_shape(binding["abi"], "local_capacity_shape"):
            raise CodegenError("PLE scalar gates require complete owner-local tensors.")
    count = prod(shape)
    return {"value": _pointer(value), "result": _pointer(result), "count": count,
            "tile": _next_power_of_two(count), "writer_active": _tensor_output_writer_active(result["abi"])}
