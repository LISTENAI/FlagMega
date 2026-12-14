# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind contiguous one-owner buffers to the routed down kernel."""

from math import prod

from flagmega.errors import CodegenError


def routed_bank_down_call(raw):
    from flagmega.codegen.triton.renderers.common import _buffer, _pointer, _static_shape

    names = ("value", "router_expert_ids", "down_weight", "router_expert_weights", "result")
    buffers = tuple(_buffer(raw, "outputs" if name == "result" else "inputs", name) for name in names)
    shapes = tuple(_static_shape(buffer["abi"], "logical_shape") for buffer in buffers)
    for name, shape, buffer in zip(names, shapes, buffers, strict=True):
        abi = buffer["abi"]
        strides = tuple(prod(shape[i + 1:]) for i in range(len(shape)))
        if (tuple(abi["local_capacity_shape"]) != shape or tuple(abi["scalar_storage_strides"]) != strides
                or abi["scalar_lane_count"] != 1 or abi["owner_count"] != 1 or abi["memory_sharing_scope"] != "chip"):
            raise CodegenError(f"Routed down {name!r} requires contiguous chip storage with one owner.")
    parameters = raw["parameters"]
    return {
        "pointers": [_pointer(buffer) for buffer in buffers],
        "hidden_size": shapes[0][1],
        "expert_rows": shapes[-1][1],
        "tile_n": parameters["tile_n"],
        "exact_div": parameters.get("exact_div", False),
        "weight_cache": parameters.get("weight_cache", 0),
        "num_warps": parameters["compute_num_warps"],
        "pre_load": parameters.get("pre_load", False),
        "vector_source": buffers[0]["abi"]["alignment_bytes"] % 16 == 0,
        "vector_result": buffers[-1]["abi"]["alignment_bytes"] % 16 == 0,
        "bank_aligned": buffers[2]["abi"]["alignment_bytes"] % 8 == 0,
    }
