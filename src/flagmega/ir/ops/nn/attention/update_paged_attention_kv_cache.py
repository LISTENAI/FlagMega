# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Write a semantic K or V token chunk into a paged-attention cache."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from inspect import signature

from flagmega.errors import IRSchemaError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import DistributedType, DType, Effect, IRType, Node, effect
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    ParameterKind,
    attribute_parameter,
    input_parameter,
    op_definition,
)
from flagmega.ir.ops.nn.attention.attention_layout import normalize_attention_layout
from flagmega.ir.schemas.states.paged_attention import is_ragged_paged_type, paged_attention_state_config_from_type
from flagmega.ir.types import VectorType
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.type_pattern import has_dtype, has_rank, is_ref, is_tensor


@op_definition(
    "nn.update_paged_attention_kv_cache",
    namespace="nn",
    functional_name="update_paged_attention_kv_cache",
    display_name="NN.UpdatePagedAttentionKVCache",
)
class UpdatePagedAttentionKVCache(OpDefinition):
    slots = input_parameter(is_tensor() & has_rank(3))
    state = input_parameter(
        is_ref(), parameter_kind=ParameterKind.ATTRIBUTE,
        memory_effect=MemoryEffect.CHIP_READ_WRITE.partitioned_by_argument(2),
    )
    layer_id = input_parameter(
        is_tensor() & has_rank(0) & has_dtype(DType.INT32),
        parameter_kind=ParameterKind.ATTRIBUTE,
    )
    advance_sequence = input_parameter(
        is_tensor() & has_rank(0) & has_dtype(DType.BOOL),
        parameter_kind=ParameterKind.ATTRIBUTE,
    )
    cache_kind = attribute_parameter()
    layout = attribute_parameter()

    @classmethod
    def construct_functional(cls, slots: Node, state: Node, layer_id: Node, advance_sequence: Node | None = None,
                             *, cache_kind, layout, name: str | None = None, metadata=None) -> Node:
        advance = paged_update_advance(state, advance_sequence)
        return cls.construct(slots, state, layer_id, advance, cache_kind=cache_kind, layout=layout,
                             name=name, metadata=metadata)

    functional_signature = signature(construct_functional.__func__)
    functional_signature = functional_signature.replace(parameters=tuple(functional_signature.parameters.values())[1:])

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        cache_kind = str(attrs["cache_kind"]).lower()
        if cache_kind not in {"key", "value"}:
            raise IRSchemaError("UpdatePagedAttentionKVCache cache_kind must be key or value.")
        return {
            "cache_kind": cache_kind,
            "layout": normalize_attention_layout(attrs["layout"]),
        }

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        slots_type = cls.slots.type_of(inputs)
        # layer_id/advance_sequence are nncase-style Attribute operands.  They
        # remain scalar values at the launch ABI and do not participate in the
        # distributed type relation.
        if isinstance(slots_type, DistributedType) and slots_type.partial is not None:
            raise IRSchemaError(
                "UpdatePagedAttentionKVCache requires materialized slots.")
        state = cls.state.type_of(inputs)
        if is_ragged_paged_type(state):
            verify_ragged_slots(slots_type, state, attrs["layout"], fields=1)
        return state

    @classmethod
    def input_memory_effect(cls, parameter, value_type):
        if parameter is cls.state and is_ragged_paged_type(value_type):
            return MemoryEffect.for_fields(
                kv_caches=MemoryEffect.CHIP_READ_WRITE.partitioned_by_argument(2),
                slot_mapping=MemoryEffect.CHIP_READ,
            )
        return super().input_memory_effect(parameter, value_type)

    @classmethod
    def infer_effect(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> Effect:
        return effect("read_write", "paged_attention_kv_cache")

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        return OpCost(notes=(f"paged-cache-{node.attrs['cache_kind']}-write",))


__all__ = ["UpdatePagedAttentionKVCache"]


def verify_ragged_slots(slots_type, state, layout, *, fields):
    config = paged_attention_state_config_from_type(state)
    slots = tensor_of(slots_type)
    lanes = slots.dtype.lane_count if isinstance(slots.dtype, VectorType) else 1
    dtype = slots.dtype.elem_type if isinstance(slots.dtype, VectorType) else slots.dtype
    tokens, heads, width = (slots.shape[layout.index(axis)] for axis in ("seq", "head", "dim"))
    if (layout[0] != "seq" or tokens != config.tokens or heads.fixed_value != config.num_kv_heads
            or width.fixed_value is None or width.fixed_value * lanes != fields * config.head_dim
            or dtype not in {DType.BFLOAT16, DType.FLOAT16, DType.FLOAT32}):
        raise IRSchemaError(
            "Ragged KV slots require a leading token axis matching slot_mapping and the cache geometry.")


def paged_update_advance(state, advance_sequence):
    if advance_sequence is not None:
        return advance_sequence
    if not is_ragged_paged_type(state.type):
        raise IRSchemaError("Legacy paged KV updates require advance_sequence.")
    from flagmega.ir.core.model import tensor_type
    from flagmega.ir.functional import F

    return F.builtin.scalar_const(tensor_type(DType.BOOL, ()), False)
