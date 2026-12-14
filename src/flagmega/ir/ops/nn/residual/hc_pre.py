# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Grouped stream normalization and low-rank gating."""

from math import isfinite, prod

from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import all_broadcast, broadcast_ir_type, placement_of, tensor_of
from flagmega.ir.model import DistributedType, NoneType, TupleType, tensor_type
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition
from flagmega.ir.type_pattern import has_rank, is_none, is_tensor
from flagmega.ir.types import DType


def _broadcast_result(inputs, result):
    types = tuple(node.type for node in inputs)
    placement = placement_of(*types)
    if placement is not None:
        if any(not all_broadcast(t) for t in types if isinstance(t, DistributedType)):
            raise IRSchemaError("Grouped stream operations require complete replicated inputs.")
        return broadcast_ir_type(result, placement)
    return result


def _f32_matrix(value):
    tensor = tensor_of(value)
    if tensor.rank != 2 or tensor.dtype != DType.FLOAT32 or not tensor.shape[1].is_fixed:
        raise IRSchemaError("Grouped stream operations require FP32 matrices with fixed feature width.")
    return tensor


def _positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise IRSchemaError(f"{name} must be a positive integer.")
    return value


def _finite(attrs, names):
    for name in names:
        value = attrs[name]
        if type(value) not in (int, float) or not isfinite(value):
            raise IRSchemaError(f"{name} must be a finite number.")
        attrs[name] = float(value)
    return attrs


def _numpy_f32(value, np):
    if value.dtype == np.uint16:
        return (value.astype(np.uint32) << 16).view(np.float32)
    return value.astype(np.float32, copy=False)


def _numpy_sigmoid(value, np):
    # Use a bounded exponential for both signs.
    magnitude = np.exp(-np.abs(value))
    inverse = 1 / (1 + magnitude)
    return np.where(value >= 0, inverse, magnitude * inverse)


@op_definition("nn.hc_pre_norm", namespace="nn", functional_name="hc_pre_norm", display_name="NN.HcPreNorm")
class HcPreNorm(OpDefinition):
    streams = input_parameter(is_tensor() & has_rank(2))
    residual = input_parameter((is_tensor() & has_rank(2)) | is_none())
    norm_weight = input_parameter(is_tensor())
    hc_count = attribute_parameter()
    epsilon = attribute_parameter()
    weight_bias = attribute_parameter(default=0.0)
    output_dtype = attribute_parameter(default="float32")
    const_evaluable = True
    numpy_materializable = True

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = _finite(super().normalize_attrs(attributes), ("epsilon", "weight_bias"))
        _positive_int(attrs["hc_count"], "hc_count")
        if attrs["epsilon"] <= 0 or attrs["output_dtype"] not in (DType.FLOAT32, DType.BFLOAT16):
            raise IRSchemaError("HcPreNorm requires positive epsilon and FP32 or BF16 output.")
        attrs["output_dtype"] = DType(attrs["output_dtype"]).value
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        streams = _f32_matrix(cls.streams.type_of(inputs))
        residual_type = cls.residual.type_of(inputs)
        residual = not isinstance(residual_type, NoneType)
        if residual and tensor_of(residual_type) != streams:
            raise IRSchemaError("HcPreNorm residual must match streams.")
        weight = tensor_of(cls.norm_weight.type_of(inputs))
        tokens, extent = streams.shape
        width = extent.fixed_value
        count = attrs["hc_count"]
        sizes = {width}
        if tokens.is_fixed:
            sizes.add(tokens.fixed_value * width)
        if (width < count or width % count or weight.dtype not in (DType.FLOAT32, DType.BFLOAT16)
                or not all(d.is_fixed for d in weight.shape)
                or prod(d.fixed_value for d in weight.shape) not in sizes):
            raise IRSchemaError("HcPreNorm weights must cover the packed stream width.")
        output = tensor_type(attrs["output_dtype"], streams.shape)
        return _broadcast_result(inputs, TupleType((streams, output)) if residual else output)

    @classmethod
    def evaluate(cls, node, arguments, context):
        streams, residual, weight = arguments
        attrs = node.attrs
        updated = streams if residual is None else streams + residual
        groups = updated.reshape(updated.shape[0], attrs["hc_count"], -1)
        variance = groups.square().sum(dim=-1, keepdim=True) / groups.shape[-1]
        normalized = groups * (variance + attrs["epsilon"]).rsqrt()
        flat = normalized.reshape_as(updated) * (weight.float().reshape(-1, updated.shape[-1]) + attrs["weight_bias"])
        output = flat.to(context.torch_dtype(attrs["output_dtype"]))
        return output if residual is None else (updated, output)

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        streams, residual, weight = arguments
        attrs, np = node.attrs, context.numpy
        updated = streams if residual is None else streams + residual
        groups = updated.reshape(updated.shape[0], attrs["hc_count"], -1)
        variance = np.sum(groups * groups, axis=-1, keepdims=True) / groups.shape[-1]
        normalized = groups * np.reciprocal(np.sqrt(variance + attrs["epsilon"]))
        affine = _numpy_f32(weight, np).reshape(-1, updated.shape[-1]) + attrs["weight_bias"]
        output = normalized.reshape(updated.shape) * affine
        if attrs["output_dtype"] == "bfloat16":
            bits = output.view(np.uint32)
            output = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
        return output if residual is None else (updated, output)


@op_definition("nn.hc_pre_down_gate", namespace="nn", functional_name="hc_pre_down_gate", display_name="NN.HcPreDownGate")
class HcPreDownGate(OpDefinition):
    down = input_parameter(is_tensor() & has_rank(2))
    up_rank = attribute_parameter()
    down_scale = attribute_parameter(default=0.25)
    inject_in_scale = attribute_parameter(default=0.25)
    inject_out_scale = attribute_parameter(default=2.0)
    const_evaluable = True
    numpy_materializable = True

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = _finite(super().normalize_attrs(attributes), ("down_scale", "inject_in_scale", "inject_out_scale"))
        _positive_int(attrs["up_rank"], "up_rank")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        down = _f32_matrix(inputs[0].type)
        tokens, rank = down.shape
        up_rank = attrs["up_rank"]
        if rank.fixed_value < up_rank:
            raise IRSchemaError("HcPreDownGate up_rank exceeds the down projection rank.")
        up = tensor_type("float32", (tokens, up_rank))
        if rank.fixed_value > up_rank:
            inject = tensor_type("float32", (tokens, rank.fixed_value - up_rank))
            up = TupleType((up, inject))
        return _broadcast_result(inputs, up)

    @classmethod
    def evaluate(cls, node, arguments, context):
        down, = arguments
        attrs = node.attrs
        up_rank = attrs["up_rank"]
        up = context.torch.nn.functional.silu(down[:, :up_rank] * attrs["down_scale"])
        if down.shape[1] == up_rank:
            return up
        return up, (down[:, up_rank:] * attrs["inject_in_scale"]).sigmoid() * attrs["inject_out_scale"]

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        down, = arguments
        attrs = node.attrs
        up_rank = attrs["up_rank"]
        scaled = down[:, :up_rank] * attrs["down_scale"]
        up = scaled * _numpy_sigmoid(scaled, context.numpy)
        if down.shape[1] == up_rank:
            return up
        inject = _numpy_sigmoid(down[:, up_rank:] * attrs["inject_in_scale"], context.numpy)
        return up, inject * attrs["inject_out_scale"]


@op_definition("nn.hc_pre_collapse", namespace="nn", functional_name="hc_pre_collapse", display_name="NN.HcPreCollapse")
class HcPreCollapse(OpDefinition):
    norm_x = input_parameter(is_tensor() & has_rank(2))
    up = input_parameter(is_tensor() & has_rank(2))
    hc_count = attribute_parameter()
    stream_scale = attribute_parameter()
    const_evaluable = True
    numpy_materializable = True

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = _finite(super().normalize_attrs(attributes), ("stream_scale",))
        _positive_int(attrs["hc_count"], "hc_count")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        norm, up = (_f32_matrix(node.type) for node in inputs)
        tokens, extent = norm.shape
        width = extent.fixed_value
        count = attrs["hc_count"]
        if norm != up or width < count or width % count:
            raise IRSchemaError("HcPreCollapse requires matching inputs with one equal-width group per stream.")
        return _broadcast_result(inputs, tensor_type("float32", (tokens, width // count)))

    @classmethod
    def evaluate(cls, node, arguments, context):
        norm, up = arguments
        shape = (norm.shape[0], node.attrs["hc_count"], -1)
        return (norm * up.sigmoid()).reshape(shape).sum(dim=1) * node.attrs["stream_scale"]

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        norm, up = arguments
        shape = (norm.shape[0], node.attrs["hc_count"], -1)
        return (norm * _numpy_sigmoid(up, context.numpy)).reshape(shape).sum(axis=1) * node.attrs["stream_scale"]
