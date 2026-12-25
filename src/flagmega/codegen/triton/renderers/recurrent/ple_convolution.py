# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_local_scalar_offset,
    emit_logical_coordinate,
)
from flagmega.codegen.triton.renderers.common import _buffer, _pointer, _static_shape
from flagmega.codegen.triton.renderers.distributed.boxing import _distributed_unique_writer_active
from flagmega.errors import CodegenError


def _ple_convolution_call(raw) -> dict[str, object]:
    normalized = _buffer(raw, "inputs", "normalized")
    state = _buffer(raw, "inputs", "state", 0)
    weight = _buffer(raw, "inputs", "conv_weight")
    result = _buffer(raw, "outputs", "result_0")
    result_abi = result["abi"]
    local_shape = _static_shape(result_abi, "local_capacity_shape")
    if len(local_shape) != 2:
        raise CodegenError("TIR PLE convolution requires a rank-two local output.")
    local_channel = "local_channels"
    global_channel = emit_logical_coordinate(
        result_abi, 1, ("0", local_channel)
    )
    attrs = raw.get("semantic_attrs", {})
    kernel = int(attrs["conv_kernel_size"])
    dilation = int(attrs.get("dilation", 1))
    history = (kernel - 1) * dilation
    state_abi = state["abi"]
    return {
        "normalized": _pointer(normalized),
        "state": _pointer(state),
        "weight": _pointer(weight),
        "result": _pointer(result),
        "source_offset": emit_local_scalar_offset(normalized["abi"], ("token_index", local_channel)),
        "result_offset": emit_local_scalar_offset(result_abi, ("token_index", local_channel)),
        "weight_offset": emit_local_scalar_offset(
            weight["abi"], (local_channel, *("0" for _ in weight["abi"]["logical_shape"][1:]))
        ),
        "weight_kernel_stride": int(weight["abi"]["scalar_storage_strides"][-1]),
        # The state view is (1, history, channels): row stride is the channel
        # extent, and the channel offset is constant along the history walk.
        "state_base": emit_local_scalar_offset(state_abi, ("0", "0", local_channel)),
        "state_history_stride": int(state_abi["scalar_storage_strides"][1]),
        "tokens": local_shape[0],
        "local_capacity": local_shape[-1],
        "active_channels": emit_active_extent(result_abi, 1),
        "global_channel": global_channel,
        "history": history,
        "kernel": kernel,
        "dilation": dilation,
        "tile": int(raw["parameters"]["tile_channels"]),
        # Mutable state is shared across broadcast replicas. Elect one
        # representative for every distinct result shard so replicas do not
        # apply the recurrence repeatedly to the same state coordinates.
        "writer_active": _distributed_unique_writer_active(result_abi),
    }