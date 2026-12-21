# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Publish distinct [K | V] fields or one shared latent in one cache epoch."""

from inspect import signature
from math import prod

from flagmega.errors import IRSchemaError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import DistributedType, DType, Node, effect, tensor_type
from flagmega.ir.ops.core import (
    OpCost,
    OpCostFactors,
    OpDefinition,
    ParameterKind,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_nbytes,
)
from flagmega.ir.ops.nn.attention.attention_layout import normalize_attention_layout
from flagmega.ir.ops.nn.attention.update_paged_attention_kv_cache import paged_update_advance, verify_ragged_slots
from flagmega.ir.schemas.states.paged_attention import is_ragged_paged_type, paged_attention_state_config_from_type
from flagmega.ir.types import VectorType
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.distributed_type import SBPSplit, local_shape
from flagmega.ir.types.type_pattern import has_dtype, has_rank, is_ref, is_tensor


@op_definition(
    "nn.update_paged_attention_kv_cache_pair", namespace="nn",
    functional_name="update_paged_attention_kv_cache_pair",
    display_name="NN.UpdatePagedAttentionKVCachePair",
)
class UpdatePagedAttentionKVCachePair(OpDefinition):
    @classmethod
    def pattern_condition(cls, attrs, condition):
        shared_kv = attrs.pop("shared_kv", None)
        if shared_kv is None:
            return condition
        return lambda node: node.attrs.get("shared_kv", False) is shared_kv and (
            condition is None or condition(node)
        )

    slots = input_parameter(is_tensor() & has_rank(3))
    state = input_parameter(
        is_ref(), parameter_kind=ParameterKind.ATTRIBUTE,
        memory_effect=MemoryEffect.CHIP_READ_WRITE.partitioned_by_argument(2),
    )
    layer_id = input_parameter(is_tensor() & has_rank(0) & has_dtype(DType.INT32),
                               parameter_kind=ParameterKind.ATTRIBUTE)
    advance_sequence = input_parameter(is_tensor() & has_rank(0) & has_dtype(DType.BOOL),
                                       parameter_kind=ParameterKind.ATTRIBUTE)
    layout = attribute_parameter()
    shared_kv = attribute_parameter(default=False)

    @classmethod
    def construct_functional(cls, slots: Node, state: Node, layer_id: Node, advance_sequence: Node | None = None,
                             *, layout, shared_kv=False, name: str | None = None, metadata=None) -> Node:
        advance = paged_update_advance(state, advance_sequence)
        return cls.construct(slots, state, layer_id, advance, layout=layout, shared_kv=shared_kv,
                             name=name, metadata=metadata)

    functional_signature = signature(construct_functional.__func__)
    functional_signature = functional_signature.replace(parameters=tuple(functional_signature.parameters.values())[1:])

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        if type(attrs["shared_kv"]) is not bool:
            raise IRSchemaError("UpdatePagedAttentionKVCachePair shared_kv must be a bool.")
        return {"layout": normalize_attention_layout(attrs["layout"]), "shared_kv": attrs["shared_kv"]}

    @classmethod
    def ir_attrs(cls, attrs):
        return {key: value for key, value in attrs.items() if key != "shared_kv" or value}

    @classmethod
    def infer_type(cls, inputs, attrs):
        slots_type = cls.slots.type_of(inputs)
        slots = tensor_of(slots_type)
        config = paged_attention_state_config_from_type(cls.state.type_of(inputs))
        scalar = slots.dtype.elem_type if isinstance(slots.dtype, VectorType) else slots.dtype
        lanes = prod(slots.dtype.lanes) if isinstance(slots.dtype, VectorType) else 1
        layout = tuple(attrs["layout"])
        fields = 1 if attrs.get("shared_kv", False) else 2
        if config.is_ragged:
            verify_ragged_slots(slots_type, cls.state.type_of(inputs), layout, fields=fields)
        else:
            if scalar != DType.BFLOAT16:
                raise IRSchemaError("UpdatePagedAttentionKVCachePair requires bfloat16 slots.")
            if any(not dim.is_fixed for dim in slots.shape):
                raise IRSchemaError("UpdatePagedAttentionKVCachePair requires static chunk geometry.")
            if (slots.shape[layout.index("seq")].fixed_value <= 0
                    or slots.shape[layout.index("head")].fixed_value != config.num_kv_heads
                    or slots.shape[layout.index("dim")].fixed_value * lanes != fields * config.head_dim):
                width = "D" if fields == 1 else "2D"
                raise IRSchemaError(
                    f"UpdatePagedAttentionKVCachePair slots must have scalar shape [T, H, {width}] matching the cache."
                )
        if isinstance(slots_type, DistributedType):
            if slots_type.partial is not None:
                raise IRSchemaError("UpdatePagedAttentionKVCachePair requires materialized slots.")
            # Every CHIP-scoped cache allocation must receive the whole chunk.
            # Block owners may partition any input axis; a chip partition
            # requires publication/Boxing before this stateful consumer.
            split_axes = {axis for policy in slots_type.axis_policies if isinstance(policy, SBPSplit)
                          for axis in policy.hierarchy_axes}
            exclusive_axes = () if slots_type.exclusive is None else slots_type.exclusive.axes
            if any(slots_type.placement.hierarchy_levels[axis] == "c"
                   for axis in (*split_axes, *exclusive_axes)):
                raise IRSchemaError("UpdatePagedAttentionKVCachePair requires complete slots on every chip.")
        return cls.state.type_of(inputs)

    @classmethod
    def input_memory_effect(cls, parameter, value_type):
        if parameter is cls.state and is_ragged_paged_type(value_type):
            return MemoryEffect.for_fields(
                kv_caches=MemoryEffect.CHIP_READ_WRITE.partitioned_by_argument(2),
                slot_mapping=MemoryEffect.CHIP_READ,
            )
        return super().input_memory_effect(parameter, value_type)

    @classmethod
    def infer_effect(cls, inputs, attrs):
        return effect("read_write", "paged_attention_kv_cache")

    @classmethod
    def cost(cls, node):
        return OpCost(notes=("paged-cache-pair-direct-write",))

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        value = cls.slots.type_of(inputs)
        tensor = tensor_of(value)
        shape = local_shape(value) if isinstance(value, DistributedType) else tensor.shape
        size = tensor_nbytes(tensor_type(tensor.dtype, shape))
        if size is None:
            return None
        return OpCostFactors(block_local_memory_load_bytes=size,
                             block_local_memory_store_bytes=size * (2 if attrs.get("shared_kv", False) else 1),
                             grid_synchronizations=1)


__all__ = ["UpdatePagedAttentionKVCachePair"]
