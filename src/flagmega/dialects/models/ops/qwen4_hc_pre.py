# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Qwen4's grouped, low-rank hyper-connection before a decoder sublayer."""

from math import isfinite

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DType, NoneType, TensorType, TupleType, tensor_type
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_nbytes,
)
from flagmega.ir.types.type_pattern import is_none, is_tensor


@op_definition("nn.qwen4_hc_pre", namespace="nn", functional_name="qwen4_hc_pre", display_name="NN.Qwen4HcPre")
class Qwen4HcPre(OpDefinition):
    """Collapse normalized BF16 streams and optionally emit BF16 injection coefficients.

    This boundary carries grouped RMS, a BF16 down projection, scaled SiLU,
    a BF16 up projection and sigmoid, then a per-stream BF16 product.
    `mix_product_cast_dtype` widens that rounded product immediately before
    the stream sum. `collapsed_dtype` applies immediately after scaling the
    FP32 sum. `stream_scale` also applies before SiLU and before the injection
    sigmoid. `injection_scale` applies to the rounded sigmoid result.
    The eager evaluator uses the primitive graph's eager arithmetic.
    """
    @classmethod
    def construct_functional(cls, streams, norm_weight, down_weight, up_weight, injection_weight=None, **kwargs):
        from flagmega.ir.ops.builtin.none import NoneValue

        return cls.construct(streams, norm_weight, down_weight, up_weight,
                             NoneValue.construct() if injection_weight is None else injection_weight, **kwargs)


    const_evaluable = True
    streams = input_parameter(is_tensor())
    norm_weight = input_parameter(is_tensor())
    down_weight = input_parameter(is_tensor())
    up_weight = input_parameter(is_tensor())
    injection_weight = input_parameter(is_tensor() | is_none())
    hc_count = attribute_parameter()
    epsilon = attribute_parameter()
    stream_scale = attribute_parameter()
    mix_product_cast_dtype = attribute_parameter()
    collapsed_dtype = attribute_parameter()
    injection_scale = attribute_parameter()

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        count = attrs["hc_count"]
        if type(count) is not int or count <= 0:
            raise IRSchemaError("Qwen4HcPre hc_count must be a positive integer.")
        for key in ("epsilon", "stream_scale", "injection_scale"):
            value = attrs[key]
            if type(value) not in (float, int) or not isfinite(value) or value <= 0:
                raise IRSchemaError(f"Qwen4HcPre {key} must be positive and finite.")
        if attrs["stream_scale"] != 1 / count:
            raise IRSchemaError("Qwen4HcPre stream_scale must equal 1 / hc_count.")
        for key, dtype in (("mix_product_cast_dtype", DType.FLOAT32), ("collapsed_dtype", DType.BFLOAT16)):
            if attrs[key] != dtype:
                raise IRSchemaError(f"Qwen4HcPre {key} must be {dtype.value}.")
            attrs[key] = dtype.value
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        streams = cls.streams.type_of(inputs)
        norm = cls.norm_weight.type_of(inputs)
        down = cls.down_weight.type_of(inputs)
        up = cls.up_weight.type_of(inputs)
        injection = cls.injection_weight.type_of(inputs)
        tensors = (streams, norm, down, up)
        if not isinstance(injection, NoneType):
            tensors = (*tensors, injection)
        if any(not isinstance(value, TensorType) or value.dtype != DType.BFLOAT16
               or not all(dim.is_fixed for dim in value.shape) for value in tensors):
            raise IRSchemaError("Qwen4HcPre requires static scalar BF16 tensors.")
        if streams.rank != 2 or streams.shape[0].fixed_value != 1 or down.rank != 2:
            raise IRSchemaError("Qwen4HcPre requires single-token flat streams and a matrix down weight.")
        width = streams.shape[1].fixed_value
        count = attrs["hc_count"]
        rank = down.shape[0].fixed_value
        if (width % count or norm != tensor_type("bfloat16", (width,))
                or down != tensor_type("bfloat16", (rank, width))
                or up != tensor_type("bfloat16", (width, rank))):
            raise IRSchemaError("Qwen4HcPre norm and projection shapes must match the stream and rank extents.")
        mixed = tensor_type(attrs["collapsed_dtype"], (1, width // count))
        if isinstance(injection, NoneType):
            return mixed
        if injection != tensor_type("bfloat16", (count, width)):
            raise IRSchemaError("Qwen4HcPre injection weight must have shape (hc_count, hc_width).")
        return TupleType((mixed, tensor_type("bfloat16", (1, count))))

    @classmethod
    def evaluate(cls, node, arguments, context):
        streams, norm_weight, down_weight, up_weight, injection_weight = arguments
        attrs = node.attrs
        torch = context.torch
        dtype = streams.dtype
        shape = (1, attrs["hc_count"], -1)
        values = streams.reshape(shape).float()
        variance = values.square().sum(dim=-1, keepdim=True) / values.shape[-1]
        normalized = values * (variance.clamp_min(0.0) + attrs["epsilon"]).rsqrt()
        normalized = (normalized * 1.0 + 0.0) * (norm_weight.reshape(shape).float() + 1.0)
        norm = normalized.to(dtype)
        flat = norm.reshape_as(streams)
        scale = attrs["stream_scale"]

        def sigmoid(value):
            return value.float().sigmoid().to(dtype)

        def scaled(value, factor):
            return value * torch.full_like(value, factor)

        down = torch.nn.functional.silu(scaled(flat @ down_weight.t(), scale))
        gate = sigmoid(down @ up_weight.t()).reshape(shape)
        weighted = (norm * gate).to(context.torch_dtype(attrs["mix_product_cast_dtype"]))
        mixed = scaled(weighted.sum(dim=1), scale).to(context.torch_dtype(attrs["collapsed_dtype"]))
        if injection_weight is None:
            return mixed
        injection = scaled(sigmoid(scaled(flat @ injection_weight.t(), scale)), attrs["injection_scale"])
        return mixed, injection

    @classmethod
    def cost(cls, node):
        fields = node.type.fields if isinstance(node.type, TupleType) else (node.type,)
        sizes = tuple(tensor_nbytes(field) for field in fields)
        return OpCost(bytes_written=None if None in sizes else sum(sizes), notes=("qwen4-hc-pre",))


__all__ = ["Qwen4HcPre"]
