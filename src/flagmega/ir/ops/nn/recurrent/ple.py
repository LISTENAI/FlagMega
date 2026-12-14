# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""PLE gating and stateful dilated depthwise convolution."""

from math import isfinite

from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import all_broadcast, broadcast_ir_type, placement_of, tensor_of
from flagmega.ir.model import DType, TupleType, tensor_type
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition, variadic_input_parameter
from flagmega.ir.type_pattern import has_rank, is_tensor


@op_definition("nn.ple_gate", namespace="nn", functional_name="ple_gate", display_name="NN.PLEGate")
class PleGate(OpDefinition):
    value = input_parameter(is_tensor() & has_rank(2))

    @classmethod
    def infer_type(cls, inputs, attrs):
        value = cls.value.type_of(inputs)
        if tensor_of(value).dtype not in {DType.BFLOAT16, DType.FLOAT32}:
            raise IRSchemaError("PLE gate requires BF16 or F32.")
        if placement_of(value) is not None and not all_broadcast(value):
            raise IRSchemaError("PLE gate requires replicated stream scores.")
        return value

    @classmethod
    def evaluate(cls, node, arguments, context):
        value = arguments[0]
        wide = value.float()
        root = wide.sign() * wide.abs().clamp_min(1e-6).sqrt()
        return root.to(value.dtype).sigmoid()



@op_definition("nn.ple_short_conv", namespace="nn", functional_name="ple_short_conv", display_name="NN.PLEShortConv")
class PleShortConv(OpDefinition):
    value = input_parameter(is_tensor() & has_rank(2))
    history = input_parameter(is_tensor() & has_rank(2))
    weight = input_parameter(is_tensor() & has_rank(3))
    residuals = variadic_input_parameter(is_tensor() & has_rank(2))
    dilation = attribute_parameter()

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        if type(attrs["dilation"]) is not int or attrs["dilation"] <= 0:
            raise IRSchemaError("PLE convolution dilation must be positive.")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        value_type, history_type, weight_type = (param.type_of(inputs) for param in (cls.value, cls.history, cls.weight))
        types = (value_type, history_type, weight_type, *cls.residuals.type_of(inputs))
        if placement_of(*types) is not None and not all(all_broadcast(item) for item in types):
            raise IRSchemaError("PLE convolution requires replicated inputs.")
        tensors = tuple(map(tensor_of, types))
        value, history, weight, *residuals = tensors
        if value.dtype not in {DType.BFLOAT16, DType.FLOAT32} or any(t.dtype != value.dtype for t in tensors[1:]):
            raise IRSchemaError("PLE convolution requires a common BF16 or F32 dtype.")
        if not all(d.is_fixed for tensor in tensors for d in tensor.shape):
            raise IRSchemaError("PLE convolution requires static shapes.")
        width, one, taps = (d.fixed_value for d in weight.shape)
        if (tuple(d.fixed_value for d in value.shape) != (1, width)
                or tuple(d.fixed_value for d in history.shape) != ((taps - 1) * attrs["dilation"], width)
                or taps < 2 or one != 1):
            raise IRSchemaError("PLE convolution requires one token and a matching dilated history.")
        if any(residual.shape != value.shape for residual in residuals):
            raise IRSchemaError("PLE convolution residuals must match the stream value shape.")
        return TupleType((value_type, history_type))

    @classmethod
    def evaluate(cls, node, arguments, context):
        torch = context.torch
        value, history, weight, *residuals = arguments
        window = torch.cat((history, value), dim=0)
        tapped = window[::node.attrs["dilation"]].float().T
        weighted = (tapped * weight[:, 0].float()).sum(dim=-1).to(value.dtype)
        activated = torch.nn.functional.silu(weighted[None])
        for residual in residuals:
            activated = residual + activated
        return activated, window[1:].contiguous()


def _f32_shape(value):
    tensor = tensor_of(value)
    if tensor.dtype != DType.FLOAT32 or any(not d.is_fixed for d in tensor.shape):
        raise IRSchemaError("Grouped PLE requires statically shaped FP32 tensors.")
    return tuple(d.fixed_value for d in tensor.shape)


def _ple_result(inputs, *shapes):
    placement = placement_of(*inputs)
    if placement is not None and not all(all_broadcast(value) for value in inputs):
        raise IRSchemaError("Grouped PLE requires replicated tensors.")
    results = tuple(tensor_type("float32", shape) for shape in shapes)
    result = results[0] if len(results) == 1 else TupleType(results)
    return broadcast_ir_type(result, placement) if placement is not None else result


def _ple_attrs(attrs, *epsilons):
    for name, value in attrs.items():
        if (type(value) not in (int, float) or not isfinite(value)
                or (name in epsilons and value <= 0)):
            raise IRSchemaError(f"Invalid grouped PLE attribute {name}.")
    return {name: float(value) for name, value in attrs.items()}


@op_definition("nn.ple_grouped_gate", namespace="nn", functional_name="ple_grouped_gate",
               display_name="NN.PLEGroupedGate")
class PleGroupedGate(OpDefinition):
    key = input_parameter(is_tensor() & has_rank(3))
    query = input_parameter(is_tensor() & has_rank(3))
    key_scale = input_parameter(is_tensor() & has_rank(3))
    query_scale = input_parameter(is_tensor() & has_rank(3))
    key_epsilon = attribute_parameter()
    query_epsilon = attribute_parameter()
    dot_scale = attribute_parameter()
    const_evaluable = True
    numpy_materializable = True

    @classmethod
    def normalize_attrs(cls, attributes):
        return _ple_attrs(super().normalize_attrs(attributes), "key_epsilon", "query_epsilon")

    @classmethod
    def infer_type(cls, inputs, attrs):
        types = tuple(p.type_of(inputs) for p in (cls.key, cls.query, cls.key_scale, cls.query_scale))
        shape, query, key_scale, query_scale = map(_f32_shape, types)
        batch, groups, width = shape
        allowed_scales = {(1, groups, width), shape}
        if query != shape or key_scale not in allowed_scales or query_scale not in allowed_scales:
            raise IRSchemaError("Grouped PLE gate key, query and scale shapes are incompatible.")
        return _ple_result(types, (batch, groups))

    @classmethod
    def evaluate(cls, node, arguments, context):
        key, query, key_scale, query_scale = arguments
        key = key * (key.square().mean(dim=-1, keepdim=True) + node.attrs["key_epsilon"]).rsqrt()
        query = query * (query.square().mean(dim=-1, keepdim=True) + node.attrs["query_epsilon"]).rsqrt()
        dot = ((key * key_scale) * (query * query_scale)).sum(dim=-1) * node.attrs["dot_scale"]
        return (dot.sign() * dot.abs().clamp_min(1e-6).sqrt()).sigmoid()

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        np = context.numpy
        key, query, key_scale, query_scale = arguments
        key = key / np.sqrt(np.mean(key * key, axis=-1, keepdims=True) + node.attrs["key_epsilon"])
        query = query / np.sqrt(np.mean(query * query, axis=-1, keepdims=True) + node.attrs["query_epsilon"])
        dot = np.sum((key * key_scale) * (query * query_scale), axis=-1) * node.attrs["dot_scale"]
        signed_root = np.sign(dot) * np.sqrt(np.maximum(np.abs(dot), 1e-6))
        magnitude = np.exp(-np.abs(signed_root))
        return np.where(signed_root >= 0, np.float32(1), magnitude) / (1 + magnitude)


@op_definition("nn.ple_gated_norm", namespace="nn", functional_name="ple_gated_norm",
               display_name="NN.PLEGatedNorm")
class PleGatedNorm(OpDefinition):
    gate = input_parameter(is_tensor() & has_rank(2))
    value = input_parameter(is_tensor() & has_rank(2))
    conv_scale = input_parameter(is_tensor() & has_rank(3))
    epsilon = attribute_parameter()
    const_evaluable = True
    numpy_materializable = True

    @classmethod
    def normalize_attrs(cls, attributes):
        return _ple_attrs(super().normalize_attrs(attributes), "epsilon")

    @classmethod
    def infer_type(cls, inputs, attrs):
        types = tuple(p.type_of(inputs) for p in (cls.gate, cls.value, cls.conv_scale))
        (batch, groups), (value_batch, width), scale = map(_f32_shape, types)
        if value_batch != batch or scale not in {(1, groups, width), (batch, groups, width)}:
            raise IRSchemaError("Grouped PLE norm gate, value and scale shapes are incompatible.")
        shape = (batch, groups * width)
        return _ple_result(types, shape, shape)

    @classmethod
    def evaluate(cls, node, arguments, context):
        gate, value, conv_scale = arguments
        gated = gate.unsqueeze(-1) * value.unsqueeze(1)
        norm = gated * (gated.square().mean(dim=-1, keepdim=True) + node.attrs["epsilon"]).rsqrt()
        return gated.flatten(1), (norm * conv_scale).flatten(1)

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        np = context.numpy
        gate, value, conv_scale = arguments
        gated = gate[..., None] * value[:, None, :]
        norm = gated / np.sqrt(np.mean(gated * gated, axis=-1, keepdims=True) + node.attrs["epsilon"])
        return gated.reshape(gate.shape[0], -1), (norm * conv_scale).reshape(gate.shape[0], -1)
