# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for math operators."""

from __future__ import annotations

from math import prod

from flagmega.errors import EvaluationError
from flagmega.ir.formats.block_scaled import block_scaled_linear
from flagmega.ir.ops.math.matmul import matmul_value
from flagmega.ir.ops.math.vectorized_binary import operand_pack_axes
from flagmega.ir.ops.tensors.k_major import unpack_k_major_weight
from flagmega.ir.ops.tensors.pack import pack_physical
from flagmega.ir.ops.tensors.unpack import unpack_physical
from flagmega.ir.types import VectorType
from flagmega.ir.types.axis import normalize_axis
from flagmega.ir.types.distributed_inference import tensor_of


def evaluate_add(cls, node, arguments, context):
    return cls.lhs.read(arguments) + cls.rhs.read(arguments)


def evaluate_pack_int8_projection_weight(cls, node, arguments, context):
    codes, scales = arguments
    torch = context.torch
    dequantized = (
        codes.reshape(-1, 4, 64, 32).view(torch.int8).float() * scales.reshape(-1, 4, 64, 1).float()
    ).reshape(-1, 4, 2048)
    amax = dequantized.abs().amax(dim=-1)
    scales = torch.where(amax > 0, amax / 127, 1.0)
    quantized = (dequantized / scales[:, :, None]).round().to(torch.int8)
    return torch.cat((quantized.reshape(-1, 8192).view(torch.uint8), scales.view(torch.uint8)), dim=1)


def evaluate_block_scaled_mat_mul(cls, node, arguments, context):
    profile = node.attrs.get("native_compute_profile", "f32")
    if profile != "f32":
        raise EvaluationError(
            f"BlockScaledMatMul native_compute_profile={profile!r} requires a validated hardware reference; "
            "no software evaluator is registered."
        )
    dtype = tensor_of(node.type).dtype
    weight = cls.weight.read(arguments)
    screen_mode = node.attrs.get("int8_plane_screen")
    if screen_mode == "dp4a_3_3_2":
        torch = context.torch
        n, k = weight.shape
        nb = k // 32
        packed = weight.flatten()
        hi2, b5, b4, mid2, lo2 = packed.split((n * k // 4, n * k // 8, n * k // 8, n * k // 4, n * k // 4))
        b_shifts = torch.arange(4, dtype=torch.int32, device=weight.device).reshape(1, 1, 1, 4) * 8
        g2_shifts = torch.arange(4, dtype=torch.int32, device=weight.device).reshape(1, 1, 1, 4, 1) * 2
        g1_shifts = torch.arange(8, dtype=torch.int32, device=weight.device).reshape(1, 1, 8, 1)

        def _unpack2(seg):
            words = seg.view(torch.int32).reshape(n, nb, 2, 1)
            by = (words >> b_shifts) & 0xFF
            return ((by.unsqueeze(3) >> g2_shifts) & 3).reshape(n, nb, 8, 4)

        def _unpack1(seg):
            words = seg.view(torch.int32).reshape(n, nb, 1)
            by = (words >> b_shifts.reshape(1, 1, 4)) & 0xFF
            return (by.unsqueeze(2) >> g1_shifts) & 1

        decoded = (
            (_unpack2(hi2) << 6) | (_unpack1(b5) << 5) | (_unpack1(b4) << 4)
            | (_unpack2(mid2) << 2) | _unpack2(lo2)
        ).to(torch.uint8).reshape(n, k)
        weight = decoded
    elif screen_mode:
        n, k = weight.shape
        packed = weight.flatten()
        segments = packed.split((n * k // 2, n * k // 4, n * k // 4))
        decoded = context.torch.zeros_like(weight)
        for segment, bits, shift in zip(segments, (4, 2, 2), (4, 2, 0), strict=True):
            group = 8 // bits
            shifts = context.torch.arange(group, dtype=context.torch.uint8, device=weight.device) * bits
            fields = (segment.reshape(n, k // group, 1) >> shifts) & ((1 << bits) - 1)
            decoded |= fields.reshape(n, k) << shift
        weight = decoded
    output = block_scaled_linear(
        cls.value.read(arguments),
        weight,
        cls.weight_scale.read(arguments),
        block_n=int(cls.weight_block_n.read(arguments, node.attrs)),
        block_k=int(cls.weight_block_k.read(arguments, node.attrs)),
        output_dtype=context.torch_dtype(dtype.elem_type if isinstance(dtype, VectorType) else dtype),
        activation_quantization=node.attrs.get("activation_quantization", "dynamic_fp8"),
        weight_dequant_dtype=node.attrs.get("weight_dequant_dtype"),
        weight_encoding=node.attrs.get("weight_encoding"),
    )
    if node.attrs.get("paired_swiglu"):
        gate, up = output.chunk(2, dim=-1)
        output = context.torch.nn.functional.silu(gate) * up
    lanes = tuple(node.attrs.get("output_lanes", ()))
    return output.reshape(output.shape[0], output.shape[1] // prod(lanes), *lanes)


def evaluate_div(cls, node, arguments, context):
    return cls.lhs.read(arguments) / cls.rhs.read(arguments)


def evaluate_exp(cls, node, arguments, context):
    value = cls.value.read(arguments)
    return value.float().exp().to(value.dtype)


def evaluate_mat_mul(cls, node, arguments, context):
    lhs = cls.lhs.read(arguments)
    rhs = cls.rhs.read(arguments)
    if node.attrs.get("round_product"):
        return (lhs * rhs.to(lhs.dtype)).float().sum(dim=1).to(lhs.dtype).unsqueeze(0)
    if node.attrs["transpose_a"]:
        lhs = lhs.transpose(-2, -1)
    if node.attrs["transpose_b"]:
        rhs = rhs.transpose(-2, -1)
    return matmul_value(lhs, rhs, node.attrs.get("output_data_type"), context,
                        reduction_order=node.attrs.get("reduction_order"))


def evaluate_mul(cls, node, arguments, context):
    return cls.lhs.read(arguments) * cls.rhs.read(arguments)


def evaluate_packed_block_scaled_mat_mul(cls, node, arguments, context):
    weight = cls.weight.read(arguments)
    logical_weight = weight.reshape(weight.shape[0], -1)
    dtype = tensor_of(node.type).dtype
    output = block_scaled_linear(
        cls.value.read(arguments),
        logical_weight,
        cls.weight_scale.read(arguments),
        block_n=int(cls.weight_block_n.read(arguments, node.attrs)),
        block_k=int(cls.weight_block_k.read(arguments, node.attrs)),
        output_dtype=context.torch_dtype(dtype.elem_type if isinstance(dtype, VectorType) else dtype),
        activation_quantization=node.attrs.get("activation_quantization", "dynamic_fp8"),
        weight_dequant_dtype=node.attrs.get("weight_dequant_dtype"),
    )
    lanes = tuple(node.attrs.get("output_lanes", ()))
    return output.reshape(output.shape[0], output.shape[1] // prod(lanes), *lanes)


def evaluate_packed_dense_mat_mul(cls, node, arguments, context):
    lhs = cls.lhs.read(arguments)
    packed = cls.weight.read(arguments)
    weight = unpack_k_major_weight(
        packed,
        str(node.attrs["packed_layout"]),
        node.attrs.get("logical_n"),
    )
    return matmul_value(lhs, weight.transpose(-2, -1), node.attrs.get("output_data_type"), context,
                          reduction_order=node.attrs.get("reduction_order"))


def evaluate_reduce_sum(cls, node, arguments, context):
    value = cls.value.read(arguments)
    source = tensor_of(context.types[cls.value.read(node.inputs)])
    packed = isinstance(source.dtype, VectorType)
    axes = tuple(normalize_axis(axis, source.rank) for axis in node.attrs["axes"])
    output = (value.float().sum(dim=axes, keepdim=node.attrs["keep_dims"]).to(value.dtype)
              if node.attrs["axes"] else value)
    lanes = tuple(node.attrs.get("output_lanes", ()))
    if not lanes:
        return output
    if not packed:
        return output.reshape(*output.shape[:-1], output.shape[-1] // prod(lanes), *lanes)
    groups = prod(lanes[:len(lanes) - len(source.dtype.lanes)])
    if lanes == source.dtype.lanes:
        return output
    rank = output.ndim - len(source.dtype.lanes)
    if rank == 0:
        return output.reshape(*lanes)
    return output.reshape(*output.shape[:rank - 1], output.shape[rank - 1] // groups, *lanes)


def evaluate_sigmoid(cls, node, arguments, context):
    value = cls.value.read(arguments)
    return value.float().sigmoid().to(value.dtype)


def evaluate_vectorized_binary(cls, node, arguments, context):
    values = list(arguments)
    for index, name in enumerate(('lhs_pack', 'rhs_pack')):
        packing = node.attrs.get(name)
        if packing is not None:
            source = tensor_of(context.types[node.inputs[index]])
            if 'padding' in packing:
                shape = list(values[index].shape)
                for axis, pad in enumerate(packing['padding']['pad_end']):
                    shape[axis] += pad
                padded = values[index].new_full(shape, packing['padding']['pad_value'])
                padded[tuple(slice(0, extent) for extent in values[index].shape)] = values[index]
                values[index] = padded
            values[index] = pack_physical(values[index], source.rank, tuple(packing['lanes']),
                                          operand_pack_axes(packing, source.rank),
                                          source.dtype.lanes if isinstance(source.dtype, VectorType) else ())
    lhs, rhs = values
    value = lhs + rhs if node.attrs["binary_op"] == "add" else lhs * rhs
    output = node.attrs.get('result_unpack')
    if output is not None:
        working = tensor_of(cls.operand_representation(context.types[node.inputs[0]], 0, node.attrs))
        value = unpack_physical(value, working.rank, working.dtype.lanes, operand_pack_axes(output, working.rank))
        if 'shape' in output:
            value = value[tuple(slice(0, size) for size in output['shape'])].contiguous()
    return value


def evaluate_vectorized_mat_mul(cls, node, arguments, context):
    lhs = cls.lhs.read(arguments)
    rhs = cls.rhs.read(arguments)
    lhs_type = tensor_of(context.types[cls.lhs.read(node.inputs)])
    rhs_type = tensor_of(context.types[cls.rhs.read(node.inputs)])
    if isinstance(lhs_type.dtype, VectorType):
        lhs = unpack_physical(lhs, lhs_type.rank, lhs_type.dtype.lanes, tuple(node.attrs["lhs_axes"]))
    if isinstance(rhs_type.dtype, VectorType):
        rhs = unpack_physical(rhs, rhs_type.rank, rhs_type.dtype.lanes, tuple(node.attrs["rhs_axes"]))
    if node.attrs["transpose_a"]:
        lhs = lhs.transpose(-2, -1)
    if node.attrs["transpose_b"]:
        rhs = rhs.transpose(-2, -1)
    result = matmul_value(lhs, rhs, node.attrs.get("output_data_type"), context,
                          reduction_order=node.attrs.get("reduction_order"))
    lanes = tuple(node.attrs["output_lanes"])
    return result if not lanes else pack_physical(result, 2, lanes, tuple(node.attrs["output_axes"]))


def evaluate_vectorized_unary(cls, node, arguments, context):
    # Reuse the op-local scalar contract, including Sigmoid's FP32
    # computation followed by its declared BF16/FP32 output rounding.
    return cls.scalar_definitions[str(node.attrs["unary_op"])].evaluate(node, arguments, context)


def evaluate_silu(cls, node, arguments, context):
    value = cls.value.read(arguments)
    if value.is_cuda and context.torch.version.hip is None and node.attrs.get("math_mode") == "accurate":
        from flagmega.evaluator.math_ref.fp_emulation.activation import accurate_silu
        return accurate_silu(value)
    return context.torch.nn.functional.silu(value)


def evaluate_iq4_q8_common(cls,node,arguments,context):
    from flagmega.evaluator.math_ref.quantized.iq4_xs_q8_1 import evaluate_consumer
    return evaluate_consumer(node,arguments,context)


def evaluate_q8_1_prepare(cls,node,arguments,context):
    from flagmega.evaluator.math_ref.quantized.iq4_xs_q8_1 import evaluate_prepare
    return evaluate_prepare(node,arguments[0],context)


def evaluate_q6_k_q8_1_prepare(cls, node, arguments, context):
    """Pack signed Q8 codes followed by the half-rounded FP32 scales."""
    torch = context.torch
    value = cls.value.read(arguments)
    groups = value.reshape(value.shape[0], -1, 32)
    scale = groups.abs().amax(dim=-1, keepdim=True) * (1.0 / 127.0)
    normalized = groups / torch.where(scale > 0, scale, 1.0)
    magnitude = normalized.abs()
    integer = magnitude.floor()
    rounded = torch.copysign(integer + (magnitude - integer >= 0.5), normalized)
    codes = rounded.to(torch.int8).reshape_as(value).view(torch.uint8)
    scales = scale.squeeze(-1).half().float().contiguous().view(torch.uint8)
    return torch.cat((codes, scales), dim=-1)


def evaluate_scale(cls, node, arguments, context):
    value = cls.value.read(arguments)
    return (value.float() * float(node.attrs["scale"])).to(value.dtype)


def evaluate_signed_root_sigmoid(cls, node, arguments, context):
    value = cls.value.read(arguments)
    wide = value.float()
    signed_root = wide.sign() * wide.abs().clamp_min(1e-6).sqrt()
    return signed_root.sigmoid().to(value.dtype)


HANDLERS = {
    "math.add": evaluate_add,
    "math.block_scaled_matmul": evaluate_block_scaled_mat_mul,
    "math.pack_int8_projection_weight": evaluate_pack_int8_projection_weight,
    "math.div": evaluate_div,
    "math.exp": evaluate_exp,
    "math.matmul": evaluate_mat_mul,
    "math.mul": evaluate_mul,
    "math.packed_block_scaled_matmul": evaluate_packed_block_scaled_mat_mul,
    "math.packed_dense_matmul": evaluate_packed_dense_mat_mul,
    "math.reduce_sum": evaluate_reduce_sum,
    "math.scale": evaluate_scale,
    "math.sigmoid": evaluate_sigmoid,
    "math.signed_root_sigmoid": evaluate_signed_root_sigmoid,
    "math.vectorized_binary": evaluate_vectorized_binary,
    "math.vectorized_matmul": evaluate_vectorized_mat_mul,
    "math.vectorized_unary": evaluate_vectorized_unary,
    "math.iq4_xs_q8_1_matmul": evaluate_iq4_q8_common,
    "math.q6_k_q8_1_prepare": evaluate_q6_k_q8_1_prepare,
    "math.q8_1_prepare": evaluate_q8_1_prepare,
    "math.silu": evaluate_silu,
    "nn.iq4_xs_q8_1_glu": evaluate_iq4_q8_common,
    "nn.iq4_xs_q8_1_interleaved_projection": evaluate_iq4_q8_common,
}
