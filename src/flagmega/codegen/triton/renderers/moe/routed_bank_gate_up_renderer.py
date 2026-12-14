# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check the direct-bank kernel's contiguous CHIP buffer contract."""

from math import prod

from flagmega.errors import CodegenError


def routed_bank_gate_up_call(raw):
    from flagmega.codegen.triton.renderers.common import _buffer, _pointer, _static_shape

    names = ("value", "router_expert_ids", "gate_weight", "up_weight", "result")
    buffers = tuple(_buffer(raw, "outputs" if name == "result" else "inputs", name) for name in names)
    shapes = tuple(_static_shape(buffer["abi"], "logical_shape") for buffer in buffers)
    for name, shape, buffer in zip(names, shapes, buffers, strict=True):
        abi = buffer["abi"]
        strides = tuple(prod(shape[i + 1:]) for i in range(len(shape)))
        if (tuple(abi["local_capacity_shape"]) != shape or tuple(abi["scalar_storage_strides"]) != strides
                or abi["scalar_lane_count"] != 1 or abi["owner_count"] != 1
                or abi["memory_sharing_scope"] != "chip"):
            raise CodegenError(f"Routed gate/up {name!r} requires contiguous chip storage with one owner.")
    parameters = raw["parameters"]
    value_abi = buffers[0]["abi"]
    return {
        "pointers": [_pointer(buffer) for buffer in buffers],
        "hidden_size": shapes[0][1],
        "expert_rows": shapes[-1][1],
        "tile_n": parameters["tile_n"],
        "compute_num_warps": parameters["compute_num_warps"],
        "pair_unroll": parameters.get("pair_unroll"),
        "prefetch": parameters.get("prefetch"),
        "v3": parameters.get("v3", False),
        "v4": parameters.get("v4", False),
        "fp32_simt": parameters.get("fp32_simt", False),
        "cache": parameters.get("cache", ""),
        "pre_load": parameters.get("pre_load", False),
        "pipeline": parameters.get("pipeline", False),
        "vector_source": (value_abi["alignment_bytes"] % 16 == 0
                          and value_abi["pool_byte_offset"] % 16 == 0),
        "gate_aligned": buffers[2]["abi"]["alignment_bytes"] % 8 == 0,
        "up_aligned": buffers[3]["abi"]["alignment_bytes"] % 8 == 0,
    }
