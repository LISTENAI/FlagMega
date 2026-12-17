# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Final-axis RMS normalization followed by rotary position embedding."""

from dataclasses import replace
from math import prod

from flagmega.errors import IRSchemaError, NumpyMaterializationUnsupported
from flagmega.ir.distributed_inference import all_broadcast, placement_of, tensor_of
from flagmega.ir.distributed_type import SBPBroadCast
from flagmega.ir.model import DistributedType, tensor_type
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition, variadic_input_parameter
from flagmega.ir.ops.nn.attention._head_window import head_window_type, head_window_view, normalize_head_window
from flagmega.ir.ops.nn.norm._norm import is_float_dtype, repack_default_vector, scalar_dtype, unpack_default_vector
from flagmega.ir.ops.nn.attention.rope import RoPE
from flagmega.ir.type_pattern import has_rank, is_tensor
from flagmega.ir.types import DType, VectorType


def scalar_tensor(value_type):
    """Expand the final-axis vector payload without changing tensor rank."""
    value = tensor_of(value_type)
    if not isinstance(value.dtype, VectorType):
        return value
    return tensor_type(value.dtype.elem_type, (*value.shape[:-1], value.shape[-1] * value.dtype.lane_count))


@op_definition("nn.rms_norm_rope", namespace="nn", functional_name="rms_norm_rope", display_name="NN.RMSNormRoPE")
class RMSNormRoPE(OpDefinition):
    value = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    cos = input_parameter(is_tensor() & has_rank(3))
    sin = input_parameter(is_tensor() & has_rank(3))
    bias = variadic_input_parameter(is_tensor())
    epsilon = attribute_parameter()
    rotary_dim = attribute_parameter(default=None)
    weight_bias = attribute_parameter(default=0.0)
    compute_profile = attribute_parameter(default="default")
    output_dtype = attribute_parameter(default=None)
    norm_dtype = attribute_parameter(default=None)
    input_round_dtype = attribute_parameter(default=None)
    rope_input_dtype = attribute_parameter(default=None)
    value_window = attribute_parameter(default=None)
    output_lanes = attribute_parameter(default=())
    round_before_scale = attribute_parameter(default=False)
    math_mode = attribute_parameter(default="fast")
    numpy_materializable = True

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        RoPE.validate_rotary_dim(attrs["rotary_dim"])
        attrs["epsilon"] = float(attrs["epsilon"])
        attrs["weight_bias"] = float(attrs["weight_bias"])
        attrs["output_lanes"] = tuple(attrs["output_lanes"])
        if attrs["epsilon"] <= 0 or attrs["math_mode"] not in {"fast", "accurate"}:
            raise IRSchemaError("RMSNormRoPE requires positive epsilon and a supported math mode.")
        if attrs["compute_profile"] not in {"default", "ggml_f32_v1"}:
            raise IRSchemaError("Unsupported RMSNormRoPE compute profile.")
        if attrs["compute_profile"] == "ggml_f32_v1" and attrs["weight_bias"]:
            raise IRSchemaError("RMSNormRoPE ggml_f32_v1 requires weight_bias=0.")
        attrs["value_window"] = normalize_head_window(attrs["value_window"])
        for field in ("output_dtype", "norm_dtype", "input_round_dtype", "rope_input_dtype"):
            if attrs[field] is not None:
                dtype = DType(attrs[field])
                if dtype != DType.FLOAT16 and not is_float_dtype(dtype):
                    raise IRSchemaError(f"RMSNormRoPE {field} must be floating point.")
                attrs[field] = dtype.value
        return attrs

    @classmethod
    def ir_attrs(cls, attrs):
        return {key: value for key, value in attrs.items() if value is not None}

    @classmethod
    def infer_type(cls, inputs, attrs):
        if len(inputs) not in (4, 5):
            raise IRSchemaError("RMSNormRoPE accepts at most one affine bias tensor.")
        value_type = head_window_type(inputs[0].type, attrs.get("value_window"))
        value = tensor_of(value_type)
        logical = scalar_tensor(value_type)
        if logical.rank != 3:
            raise IRSchemaError("RMSNormRoPE expects a sequence, head and feature dimension.")
        weight, cosine, sine, *bias = (scalar_tensor(node.type) for node in inputs[1:])
        if any(not is_float_dtype(tensor_of(node.type).dtype) for node in inputs):
            raise IRSchemaError("RMSNormRoPE operands must be floating point.")
        if any(item.rank != 1 or item.shape[0] != logical.shape[-1] for item in (weight, *bias)):
            raise IRSchemaError("RMSNormRoPE affine parameters must match the head dimension.")
        if cosine.shape != sine.shape or cosine.shape[-1] != RoPE.rotary_extent(logical.shape[-1], attrs):
            raise IRSchemaError("RMSNormRoPE tables must match the rotary dimension.")
        if any(source != target and source.value != 1 for source, target in zip(cosine.shape[:-1], logical.shape[:-1])):
            raise IRSchemaError("RMSNormRoPE tables are not broadcastable to the input.")
        placement = placement_of(*(node.type for node in inputs))
        if placement is not None and (
            not all(isinstance(node.type, DistributedType) and node.type.partial is None for node in inputs)
            or not isinstance(value_type.axis_policies[-1], SBPBroadCast)
            or not all(all_broadcast(node.type) for node in inputs[1:])
        ):
            raise IRSchemaError("RMSNormRoPE requires complete features and broadcast affine and rotary parameters.")
        dtype = DType(attrs.get("output_dtype") or scalar_dtype(value.dtype))
        lanes = attrs.get("output_lanes", ()) or getattr(value.dtype, "lanes", ())
        if lanes:
            extent = logical.shape[-1]
            if not extent.is_fixed or extent.fixed_value % prod(lanes):
                raise IRSchemaError("RMSNormRoPE output lanes must divide the head dimension.")
            result = tensor_type(VectorType(dtype, lanes), (*logical.shape[:-1], extent.fixed_value // prod(lanes)),
                                 layout=value.layout)
        else:
            result = tensor_type(dtype, logical.shape, layout=value.layout)
        return replace(value_type, tensor=result) if isinstance(value_type, DistributedType) else result

    @classmethod
    def evaluate(cls, node, arguments, context):
        value, weight, cos, sin, *bias = (
            unpack_default_vector(arg, tensor_of(context.types[source]))
            for arg, source in zip(arguments, node.inputs, strict=True)
        )
        attrs = node.attrs
        value = head_window_view(value, node.attrs.get("value_window"))
        if "input_round_dtype" in attrs:
            value = value.to(getattr(context.torch, attrs["input_round_dtype"]))
        squares = value.float().square()
        if attrs.get("compute_profile") == "ggml_f32_v1":
            variance = squares.double().mean(-1, keepdim=True).float()
            rstd = (variance + attrs["epsilon"]).sqrt().reciprocal()
        else:
            rstd = (squares.mean(-1, keepdim=True) + attrs["epsilon"]).rsqrt()
        norm = value.float() * rstd
        if attrs.get("round_before_scale"):
            norm = norm.to(value.dtype).float()
        norm = norm * (weight.float() + attrs.get("weight_bias", 0.0))
        if bias:
            norm = norm + bias[0].float()
        result_type = tensor_of(node.type)
        dtype = getattr(context.torch, scalar_dtype(result_type.dtype).value)
        rope_dtype = getattr(context.torch, attrs.get("norm_dtype") or attrs.get("rope_input_dtype") or scalar_dtype(result_type.dtype).value)
        result = RoPE.apply_rotary(norm.to(rope_dtype), cos, sin, attrs.get("rotary_dim"), context.torch).to(dtype)
        return repack_default_vector(result, result_type)

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        np = context.numpy
        types = [tensor_of(context.types[source]) for source in node.inputs]
        result = tensor_of(node.type)
        if (any(scalar_dtype(value.dtype) != DType.FLOAT32 for value in (*types, result))
                or any(node.attrs.get(field) not in (None, "float32")
                       for field in ("norm_dtype", "input_round_dtype", "rope_input_dtype"))):
            raise NumpyMaterializationUnsupported("RMSNormRoPE NumPy materialization requires FP32 storage.")
        value, weight, cos, sin, *bias = (
            arg.reshape(tuple(dim.fixed_value for dim in scalar_tensor(ty).shape))
            for arg, ty in zip(arguments, types, strict=True)
        )
        attrs = node.attrs
        value = head_window_view(value, attrs.get("value_window"))
        reduction_dtype = np.float64 if attrs.get("compute_profile") == "ggml_f32_v1" else np.float32
        variance = np.mean(value * value, axis=-1, dtype=reduction_dtype, keepdims=True).astype(np.float32)
        norm = value * np.reciprocal(np.sqrt(variance + np.float32(attrs["epsilon"])))
        norm *= weight + attrs.get("weight_bias", 0.0)
        if bias:
            norm += bias[0]
        extent = attrs.get("rotary_dim") or value.shape[-1]
        prefix = norm[..., :extent]
        first, second = np.split(prefix, 2, axis=-1)
        rotated = prefix * cos + np.concatenate((-second, first), axis=-1) * sin
        output = np.concatenate((rotated, norm[..., extent:]), axis=-1)
        return np.ascontiguousarray(output.reshape(
            *(dim.fixed_value for dim in result.shape), *getattr(result.dtype, "lanes", ())))
