# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline symmetric INT8 weight packing for block-scaled projections."""

from flagmega.errors import IRSchemaError, IRVerificationError
from flagmega.ir import DType, TensorType, TupleType, tensor_type
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, get_definition, input_parameter, op_definition
from flagmega.ir.type_pattern import is_tensor


def quantize_int8_blocks(values, scale_dtype, rounding):
    """Quantize FP32 blocks and return signed codes with their stored scales."""
    import torch

    amax = values.abs().amax(dim=-1, keepdim=True)
    if rounding == "default":
        scale = amax / 127.0
        scale = torch.where(scale > 0, scale, 1.0)
        codes = (values / scale).round().clamp(-127, 127)
        return codes.to(torch.int8), scale.to(scale_dtype)

    # Use FP32 division as in the converter, including at rounding ties.
    scale = amax / values.new_full((), 127.0)
    stored = scale.to(scale_dtype)
    if rounding == "hc8":
        scale = stored.float()
    safe_scale = torch.where(scale > 0, scale, 1.0)
    if rounding == "ggml_q8_0":
        normalized = values * torch.reciprocal(safe_scale)
        codes = normalized.sign() * (normalized.abs() + 0.5).floor()
    else:
        codes = (values / safe_scale).round().clamp(-127, 127)
    codes = torch.where(scale > 0, codes, 0.0)
    return codes.to(torch.int8), stored


@op_definition("nn.pack_int8_weight", namespace="nn", functional_name="pack_int8_weight",
               display_name="NN.PackInt8Weight")
class PackInt8Weight(OpDefinition):
    const_evaluable = True
    supports_broadcast_lifting = False
    weight = input_parameter(is_tensor())
    block_k = attribute_parameter()
    scale_dtype = attribute_parameter(default="float32")
    bit_planes = attribute_parameter(default=False)
    rounding = attribute_parameter(default="default")

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        block = attrs["block_k"]
        if type(block) is not int or block <= 0 or block & (block - 1):
            raise IRSchemaError("PackInt8Weight block_k must be a positive power of two.")
        if attrs["scale_dtype"] == "float32":
            del attrs["scale_dtype"]
        elif attrs["scale_dtype"] != "float16":
            raise IRSchemaError("PackInt8Weight scale_dtype must be float32 or float16.")
        if type(attrs["bit_planes"]) is not bool:
            raise IRSchemaError("PackInt8Weight bit_planes must be boolean.")
        if not attrs["bit_planes"]:
            del attrs["bit_planes"]
        rounding = attrs["rounding"]
        if rounding == "default":
            del attrs["rounding"]
        elif rounding not in ("hc8", "ggml_q8_0") or block != 32 or attrs.get("scale_dtype") != "float16":
            raise IRSchemaError("Sub-block INT8 rounding ('hc8' or 'ggml_q8_0') requires FP16 K32 scales.")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        weight = cls.weight.type_of(inputs)
        if (not isinstance(weight, TensorType) or weight.rank != 2 or weight.dtype != DType.BFLOAT16
                or any(not dim.is_fixed or dim.fixed_value <= 0 for dim in weight.shape)):
            raise IRSchemaError("PackInt8Weight requires a fixed, nonempty rank-two BF16 weight.")
        n, k = (dim.fixed_value for dim in weight.shape)
        block = attrs["block_k"]
        if attrs.get("bit_planes") and (k % 256 or block not in (32, 128) or attrs.get("scale_dtype") != "float16"):
            raise IRSchemaError("INT8 bit planes require complete K256 groups and FP16 K32 or K128 scales.")
        return TupleType((tensor_type(DType.UINT8, (n, k)),
                          tensor_type(attrs.get("scale_dtype", "float32"), (n, -(-k // block)))))

    @classmethod
    def verify(cls, node, module):
        super().verify(node, module)
        source = module.node_map[node.inputs[0]]
        if not get_definition(source.op).constant_source or source.inputs or not source.effect.is_pure:
            raise IRVerificationError("PackInt8Weight requires a constant weight source.", node_id=node.id)

    @classmethod
    def evaluate(cls, node, arguments, context):
        torch = context.torch
        weight = cls.weight.read(arguments)
        n, k = weight.shape
        block = node.attrs["block_k"]
        groups = -(-k // block)
        codes = torch.empty((n, k), dtype=torch.uint8, device=weight.device)
        scales = torch.empty((n, groups), dtype=getattr(torch, node.attrs.get("scale_dtype", "float32")),
                             device=weight.device)
        rows = max(1, (1 << 20) // (groups * block))
        for first in range(0, n, rows):
            last = min(n, first + rows)
            source = weight[first:last].float()
            if k % block:
                source = torch.nn.functional.pad(source, (0, groups * block - k))
            values = source.reshape(last - first, groups, block)
            quantized, scale = quantize_int8_blocks(values, scales.dtype, node.attrs.get("rounding", "default"))
            codes[first:last].copy_(quantized.view(torch.uint8).reshape(last - first, -1)[:, :k])
            scales[first:last].copy_(scale.squeeze(-1))
        if node.attrs.get("bit_planes"):
            planes = []
            for bits, shift in ((4, 4), (2, 2), (2, 0)):
                group = 8 // bits
                shifts = torch.arange(group, dtype=torch.uint8, device=weight.device) * bits
                fields = (codes.reshape(n, k // group, group) >> shift) & ((1 << bits) - 1)
                planes.append((fields << shifts).sum(-1, dtype=torch.int32).to(torch.uint8).flatten())
            codes = torch.cat(planes).reshape(n, k)
        return codes, scales
