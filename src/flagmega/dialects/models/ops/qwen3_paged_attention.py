# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen3 QK-normalized RoPE paged attention and reference semantics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from flagmega.errors import IRSchemaError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import DType, Effect, IRType, Node, TensorType, TupleType, effect
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    ParameterKind,
    attribute_parameter,
    input_parameter,
    op_definition,
)
from flagmega.ir.types.type_pattern import has_dtype, has_rank, is_ref, is_tensor


@op_definition(
    "nn.qwen3_paged_attention",
    namespace="nn",
    functional_name="qwen3_paged_attention",
    display_name="NN.Qwen3PagedAttention",
)
class Qwen3PagedAttention(OpDefinition):
    value = input_parameter(is_tensor() & has_rank(2))
    state = input_parameter(
        is_ref(), parameter_kind=ParameterKind.ATTRIBUTE,
        memory_effect=MemoryEffect.CHIP_READ_WRITE.partitioned_by_argument(8),
    )
    q_weight = input_parameter(is_tensor() & has_rank(2))
    k_weight = input_parameter(is_tensor() & has_rank(2))
    v_weight = input_parameter(is_tensor() & has_rank(2))
    q_norm_weight = input_parameter(is_tensor() & has_rank(1))
    k_norm_weight = input_parameter(is_tensor() & has_rank(1))
    output_weight = input_parameter(is_tensor() & has_rank(2))
    layer_id = input_parameter(
        is_tensor() & has_rank(0) & has_dtype(DType.INT32),
        parameter_kind=ParameterKind.ATTRIBUTE,
    )
    advance_sequence = input_parameter(
        is_tensor() & has_rank(0) & has_dtype(DType.BOOL),
        parameter_kind=ParameterKind.ATTRIBUTE,
    )
    num_attention_heads = attribute_parameter()
    num_key_value_heads = attribute_parameter()
    head_dim = attribute_parameter()
    epsilon = attribute_parameter()
    rope_theta = attribute_parameter()

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        integer_names = ("num_attention_heads", "num_key_value_heads", "head_dim")
        for name in integer_names:
            value = attrs[name]
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise IRSchemaError(f"Qwen3PagedAttention {name} is invalid: {value!r}.")
        if attrs["num_attention_heads"] % attrs["num_key_value_heads"]:
            raise IRSchemaError("Qwen3 attention heads must be divisible by KV heads.")
        epsilon = float(attrs["epsilon"])
        rope_theta = float(attrs["rope_theta"])
        if epsilon <= 0 or rope_theta <= 0:
            raise IRSchemaError("Qwen3 attention epsilon and rope_theta must be positive.")
        attrs["epsilon"] = epsilon
        attrs["rope_theta"] = rope_theta
        return attrs

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        value = cls.value.type_of(inputs)
        state = cls.state.type_of(inputs)
        assert isinstance(value, TensorType)
        hidden_size = value.shape[-1]
        query_size = int(attrs["num_attention_heads"]) * int(attrs["head_dim"])
        kv_size = int(attrs["num_key_value_heads"]) * int(attrs["head_dim"])
        q_weight = cls.q_weight.type_of(inputs)
        k_weight = cls.k_weight.type_of(inputs)
        v_weight = cls.v_weight.type_of(inputs)
        output_weight = cls.output_weight.type_of(inputs)
        hidden_extent = hidden_size.fixed_value
        if _fixed_shape(q_weight) != (query_size, hidden_extent):
            raise IRSchemaError("Qwen3 q_proj weight shape does not match attention dimensions.")
        if _fixed_shape(k_weight) != (kv_size, hidden_extent) or _fixed_shape(v_weight) != (kv_size, hidden_extent):
            raise IRSchemaError("Qwen3 k_proj/v_proj weight shape does not match attention dimensions.")
        if _fixed_shape(output_weight) != (hidden_extent, query_size):
            raise IRSchemaError("Qwen3 o_proj weight shape does not match attention dimensions.")
        if _fixed_shape(cls.q_norm_weight.type_of(inputs)) != (int(attrs["head_dim"]), ):
            raise IRSchemaError("Qwen3 q_norm weight must match head_dim.")
        if _fixed_shape(cls.k_norm_weight.type_of(inputs)) != (int(attrs["head_dim"]), ):
            raise IRSchemaError("Qwen3 k_norm weight must match head_dim.")
        return TupleType((value, state))

    @classmethod
    def infer_effect(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> Effect:
        return effect("read_write", "paged_attention_kv_cache")

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        return OpCost(flops=None, bytes_read=None, bytes_written=None, notes=("stateful-qwen3-paged-attention",))


def qwen3_paged_attention(
    hidden,
    state,
    q_weight,
    k_weight,
    v_weight,
    q_norm_weight,
    k_norm_weight,
    output_weight,
    *,
    layer_id: int,
    num_attention_heads: int,
    num_key_value_heads: int,
    head_dim: int,
    epsilon: float,
    rope_theta: float,
    advance_sequence: bool = True,
    torch=None,
):
    from flagmega.ir.ops.core import get_evaluation_helper

    return get_evaluation_helper("qwen3_paged_attention")(
        hidden,
        state,
        q_weight,
        k_weight,
        v_weight,
        q_norm_weight,
        k_norm_weight,
        output_weight,
        layer_id=layer_id,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        epsilon=epsilon,
        rope_theta=rope_theta,
        advance_sequence=advance_sequence,
        torch=torch,
    )





def _fixed_shape(value: TensorType) -> tuple[int | None, ...]:
    return tuple(dimension.value for dimension in value.shape)


__all__ = ["Qwen3PagedAttention", "qwen3_paged_attention"]
