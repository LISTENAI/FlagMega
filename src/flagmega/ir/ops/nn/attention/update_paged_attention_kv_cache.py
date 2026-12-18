# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Write a semantic K or V token chunk into a paged-attention cache."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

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
        return cls.state.type_of(inputs)

    @classmethod
    def infer_effect(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> Effect:
        return effect("read_write", "paged_attention_kv_cache")

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        return OpCost(notes=(f"paged-cache-{node.attrs['cache_kind']}-write",))


__all__ = ["UpdatePagedAttentionKVCache"]
