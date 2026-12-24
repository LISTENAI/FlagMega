# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Top-k routed experts over native GGUF expert stacks, as one operator.

The staged ``nn.routed_experts_*`` operators of ``routed_experts.py`` split this work for a tiered
GPU/host bank. A target that keeps every expert mapped (Hexagon) runs it as one kernel."""

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DistributedType, DType, NoneType, tensor_type
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_nbytes,
)
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.type_pattern import has_rank, is_none, is_tensor

_ROUTED_ENCODINGS = ("Q4_K", "Q5_K", "Q6_K", "Q8_0")


@op_definition("nn.routed_experts", namespace="nn", functional_name="routed_experts", display_name="NN.RoutedExperts")
class RoutedExperts(OpDefinition):
    """Top-k routed experts over native GGUF expert stacks, plus the shared expert."""

    supports_broadcast_lifting = False

    @classmethod
    def construct_functional(
        cls,
        value,
        router_weight,
        gate_weight,
        up_weight,
        down_weight,
        shared,
        shared_gate_weight=None,
        router_bias=None,
        **kwargs,
    ):
        from flagmega.ir.ops.builtin.none import NoneValue

        return cls.construct(
            value,
            router_weight,
            gate_weight,
            up_weight,
            down_weight,
            shared,
            NoneValue.construct() if shared_gate_weight is None else shared_gate_weight,
            NoneValue.construct() if router_bias is None else router_bias,
            **kwargs,
        )

    value = input_parameter(is_tensor() & has_rank(2))
    router_weight = input_parameter(is_tensor() & has_rank(2))
    gate_weight = input_parameter(is_tensor() & has_rank(3))
    up_weight = input_parameter(is_tensor() & has_rank(3))
    down_weight = input_parameter(is_tensor() & has_rank(3))
    shared = input_parameter(is_tensor() & has_rank(2))
    shared_gate_weight = input_parameter((is_tensor() & has_rank(1)) | is_none())
    router_bias = input_parameter((is_tensor() & has_rank(1)) | is_none())
    top_k = attribute_parameter()
    intermediate_size = attribute_parameter()
    gate_encoding = attribute_parameter()
    up_encoding = attribute_parameter()
    down_encoding = attribute_parameter()
    activation_quantization = attribute_parameter(default=None)
    normalize = attribute_parameter(default=True)
    scoring = attribute_parameter(default="softmax")
    scaling = attribute_parameter(default=1.0)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        for name in ("top_k", "intermediate_size"):
            if isinstance(attrs[name], bool) or not isinstance(attrs[name], int) or attrs[name] <= 0:
                raise IRSchemaError(f"RoutedExperts {name} must be a positive integer.")
        for name in ("gate_encoding", "up_encoding", "down_encoding"):
            if attrs[name] not in _ROUTED_ENCODINGS:
                raise IRSchemaError(f"RoutedExperts {name} must be one of {_ROUTED_ENCODINGS}.")
        if attrs["activation_quantization"] not in (None, "int16_block32", "int8_block32"):
            raise IRSchemaError("RoutedExperts activation_quantization must be None, int16_block32 or int8_block32.")
        if attrs["scoring"] not in ("softmax", "sigmoid"):
            raise IRSchemaError("RoutedExperts scoring must be 'softmax' or 'sigmoid'.")
        scaling = attrs["scaling"]
        if isinstance(scaling, bool) or not isinstance(scaling, (int, float)) or not scaling > 0:
            raise IRSchemaError("RoutedExperts scaling must be a positive finite number.")
        attrs["scaling"] = float(scaling)
        attrs["normalize"] = bool(attrs["normalize"])
        return attrs

    @classmethod
    def ir_attrs(cls, attrs):
        return {
            key: value for key, value in attrs.items()
            if not (key == "scoring" and value == "softmax")
            and not (key == "scaling" and value == 1.0)
        }

    @classmethod
    def infer_type(cls, inputs, attrs):
        source = cls.value.type_of(inputs)
        value, router = tensor_of(source), tensor_of(cls.router_weight.type_of(inputs))
        shared = tensor_of(cls.shared.type_of(inputs))
        shared_gate_type = cls.shared_gate_weight.type_of(inputs)
        shared_gate = None if isinstance(shared_gate_type, NoneType) else tensor_of(shared_gate_type)
        router_bias_type = cls.router_bias.type_of(inputs)
        router_bias = None if isinstance(router_bias_type, NoneType) else tensor_of(router_bias_type)
        gate, up, down = (tensor_of(p.type_of(inputs)) for p in (cls.gate_weight, cls.up_weight, cls.down_weight))
        if value.dtype not in {DType.BFLOAT16, DType.FLOAT32} or router.dtype != DType.FLOAT32 \
                or (shared_gate is not None and shared_gate.dtype != DType.FLOAT32) \
                or (router_bias is not None and router_bias.dtype != DType.FLOAT32) \
                or shared.dtype not in {DType.BFLOAT16, DType.FLOAT32}:
            raise IRSchemaError("RoutedExperts requires BF16/FP32 values and FP32 router/bias/shared-gate weights.")
        if router.shape[1] != value.shape[1] or shared.shape != value.shape \
                or (shared_gate is not None and shared_gate.shape[0] != value.shape[1]):
            raise IRSchemaError("RoutedExperts router, shared output and shared gate must match the hidden size.")
        if any(w.dtype != DType.UINT8 for w in (gate, up, down)):
            raise IRSchemaError("RoutedExperts expert stacks are native UINT8 GGUF rows.")
        experts = router.shape[0]
        if router_bias is not None and router_bias.shape[0] != experts:
            raise IRSchemaError("RoutedExperts router_bias must match the router's expert count.")
        if not all(w.shape[0] == experts for w in (gate, up, down)) or gate.shape[:2] != up.shape[:2]:
            raise IRSchemaError("RoutedExperts expert stacks must agree with the router's expert count.")
        if not (experts.is_fixed and attrs["top_k"] <= experts.fixed_value):
            raise IRSchemaError("RoutedExperts top_k must not exceed the expert count.")
        if gate.shape[1].fixed_value != attrs["intermediate_size"] or down.shape[1] != value.shape[1]:
            raise IRSchemaError("RoutedExperts gate/up rows are the intermediate size, down rows the hidden size.")
        result = tensor_type(DType.FLOAT32, value.shape)
        if isinstance(source, DistributedType):
            return DistributedType(result, source.axis_policies, source.placement)
        return result

    @classmethod
    def cost(cls, node):
        return OpCost(bytes_written=tensor_nbytes(node.type), notes=("routed-experts", "top-k"))
