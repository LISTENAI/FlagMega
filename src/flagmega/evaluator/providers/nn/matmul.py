# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for matmul operators."""

from __future__ import annotations

from math import prod

from flagmega.ir.core.model import DType
from flagmega.ir.formats.block_scaled import block_scaled_linear
from flagmega.ir.ops.compute_profile import require_host_reference
from flagmega.ir.ops.nn.matmul.qkv_parallel_linear import _project
from flagmega.ir.ops.tensors.k_major import unpack_k_major_weight
from flagmega.ir.types.distributed_inference import tensor_of


def evaluate_dense_mat_mul_glu(cls, node, arguments, context):
    value = cls.value.read(arguments)
    gate = context.torch.nn.functional.linear(value, cls.gate_weight.read(arguments))
    up = context.torch.nn.functional.linear(value, cls.up_weight.read(arguments))
    if node.attrs.get("gate_clamp_max") is not None:
        gate = context.torch.clamp(gate, max=node.attrs["gate_clamp_max"])
    if node.attrs.get("up_clamp") is not None:
        limit = node.attrs["up_clamp"]
        up = context.torch.clamp(up, min=-limit, max=limit)
    if not node.attrs.get("round_activation", True):
        return (context.torch.nn.functional.silu(gate.float()) * up.float()).to(value.dtype)
    return context.torch.nn.functional.silu(gate) * up


def evaluate_interleaved_projection(cls, node, arguments, context):
    projected = block_scaled_linear(
        *arguments,
        block_n=node.attrs["weight_block_n"],
        block_k=node.attrs["weight_block_k"],
        weight_encoding=node.attrs["weight_encoding"],
        activation_quantization=node.attrs.get("activation_quantization", "none"),
        output_dtype=context.torch.float32
        if node.attrs.get("output_data_type") == "float32"
        else context.torch.bfloat16,
    )
    heads, width = node.attrs["feature_shape"]
    projected = projected.reshape(projected.shape[0], heads, 2, width)
    return tuple(projected[:, :, index, :].contiguous().reshape(projected.shape[0], heads,
                width//prod(lanes), *lanes) for index, lanes in enumerate(node.attrs.get("output_lanes", ((), ()))))


def evaluate_packed_dense_mat_mul_glu(cls, node, arguments, context):
    value = cls.value.read(arguments)
    layout = str(node.attrs["packed_layout"])
    gate_weight = unpack_k_major_weight(cls.gate_weight.read(arguments), layout)
    up_weight = unpack_k_major_weight(cls.up_weight.read(arguments), layout)
    gate = context.torch.nn.functional.linear(value, gate_weight)
    up = context.torch.nn.functional.linear(value, up_weight)
    if node.attrs.get("gate_clamp_max") is not None:
        gate = context.torch.clamp(gate, max=node.attrs["gate_clamp_max"])
    if node.attrs.get("up_clamp") is not None:
        limit = node.attrs["up_clamp"]
        up = context.torch.clamp(up, min=-limit, max=limit)
    if not node.attrs.get("round_activation", True):
        return (context.torch.nn.functional.silu(gate.float()) * up.float()).to(value.dtype)
    return context.torch.nn.functional.silu(gate) * up


def evaluate_partitioned_linear(cls, node, arguments, context):
    x, w = arguments[0].reshape(1, -1).float(), arguments[1].float()
    parts, span = node.attrs["partitions"], w.shape[1] // node.attrs["partitions"]
    total = context.torch.zeros((1, w.shape[0]), dtype=context.torch.float32, device=x.device)
    for part in range(parts):
        start, end = part * span, (part + 1) * span
        if node.attrs.get("accumulation_splits", 1) == 1:
            rounded = (x[:, start:end] @ w[:, start:end].T).bfloat16()
        else:
            splits = node.attrs["accumulation_splits"]
            inner_span = span // splits
            partial = context.torch.zeros_like(total)
            for split in range(splits):
                lower = start + split * inner_span
                upper = lower + inner_span
                partial = partial + x[:, lower:upper] @ w[:, lower:upper].T
            rounded = partial.bfloat16()
        total = total + rounded.float()
    kind = tensor_of(node.type)
    return total.bfloat16().reshape(*(d.fixed_value for d in kind.shape), *getattr(kind.dtype, "lanes", ()))


def evaluate_qkv_parallel_linear(cls, node, arguments, context):
    require_host_reference(node, key="native_compute_profile", default="f32")
    output_dtype = context.torch_dtype(DType(node.attrs["output_data_type"]))
    return tuple(
        _project(
            cls.input.read(arguments),
            weight.read(arguments),
            bias.read(arguments),
            input_scale.read(arguments),
            weight_scale.read(arguments),
            output_dtype=output_dtype,
            torch=context.torch,
        )
        for weight, bias, input_scale, weight_scale in zip(
            (cls.q_weight, cls.k_weight, cls.v_weight),
            (cls.q_bias, cls.k_bias, cls.v_bias),
            (cls.q_input_scale, cls.k_input_scale, cls.v_input_scale),
            (cls.q_weight_scale, cls.k_weight_scale, cls.v_weight_scale), strict=False,
        )
    )


HANDLERS = {
    "nn.dense_matmul_glu": evaluate_dense_mat_mul_glu,
    "nn.interleaved_projection": evaluate_interleaved_projection,
    "nn.packed_dense_matmul_glu": evaluate_packed_dense_mat_mul_glu,
    "nn.partitioned_linear": evaluate_partitioned_linear,
    "nn.qkv_parallel_linear": evaluate_qkv_parallel_linear,
}
