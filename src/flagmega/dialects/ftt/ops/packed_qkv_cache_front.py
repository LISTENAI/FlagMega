# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reduce packed projection partials and publish rotary Q and paged K/V."""

from types import SimpleNamespace

from flagmega.dialects.ftt.ops.gather_reduce_qkv_rope_with_cache import (
    _reshape_physical_value,
    _validate_partial_and_view_types,
)
from flagmega.dialects.ftt.ops.packed_qkv_parallel_linear_combine import can_materialize_packed_qkv
from flagmega.dialects.ftt.ops.vectorized_rope import VectorizedRoPE
from flagmega.errors import IRSchemaError
from flagmega.ir import DType, Node, TupleType
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.ops.core import (
    OpDefinition,
    ParameterKind,
    attribute_parameter,
    input_parameter,
    op_definition,
)
from flagmega.ir.ops.nn.attention.update_paged_attention_kv_cache import UpdatePagedAttentionKVCache
from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type
from flagmega.ir.types import VectorType
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.type_pattern import has_dtype, has_rank, is_ref, is_tensor, is_tuple


@op_definition("ftt.packed_qkv_cache_front", namespace="ftt",
               functional_name="packed_qkv_cache_front", display_name="FTT.PackedQKVCacheFront")
class PackedQKVCacheFront(OpDefinition):
    """Reduce in FP32, round once to projection precision, then rotate and append."""

    qkv = input_parameter(is_tuple(), memory_effect=MemoryEffect.CHIP_READ.across_partial_owners())
    cos = input_parameter(is_tensor())
    sin = input_parameter(is_tensor())
    state = input_parameter(is_ref(), parameter_kind=ParameterKind.ATTRIBUTE,
                            memory_effect=MemoryEffect.CHIP_READ_WRITE.partitioned_by_argument(4))
    layer_id = input_parameter(is_tensor() & has_rank(0) & has_dtype(DType.INT32),
                               parameter_kind=ParameterKind.ATTRIBUTE)
    advance_sequence = input_parameter(is_tensor() & has_rank(0) & has_dtype(DType.BOOL),
                                       parameter_kind=ParameterKind.ATTRIBUTE)
    materialized_qkv_type = attribute_parameter()
    logical_qkv_type = attribute_parameter()
    rotary_dim = attribute_parameter(default=None)
    reuse_slot_mapping = attribute_parameter(default=False)
    result_memory_effects = (MemoryEffect.CHIP_WRITE, MemoryEffect.NONE)
    supports_broadcast_lifting = False

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        for name in ("materialized_qkv_type", "logical_qkv_type"):
            if not isinstance(attrs[name], TupleType):
                raise IRSchemaError(f"PackedQKVCacheFront {name} must be a TupleType.")
        if not isinstance(attrs["reuse_slot_mapping"], bool):
            raise IRSchemaError("PackedQKVCacheFront reuse_slot_mapping must be boolean.")
        return {**attrs, **VectorizedRoPE.normalize_attrs({"rotary_dim": attrs["rotary_dim"]})}

    @classmethod
    def infer_type(cls, inputs, attrs):
        partial, cosine, sine, state, _, _ = inputs
        materialized = attrs["materialized_qkv_type"]
        logical = attrs["logical_qkv_type"]
        if not can_materialize_packed_qkv(partial.type, materialized):
            raise IRSchemaError("PackedQKVCacheFront requires materializable QKV projections.")
        _validate_partial_and_view_types(partial.type, materialized, logical, allow_local_subview=True)
        if any(value.exclusive is not None for value in (*partial.type.fields, *materialized.fields, *logical.fields)):
            raise IRSchemaError("PackedQKVCacheFront requires ordinary split or replicated owners.")
        cache = paged_attention_state_config_from_type(state.type)
        for index, field in enumerate(logical.fields):
            tensor = tensor_of(field)
            if (tensor.rank != 3 or tensor.shape[0].value != 1
                    or tensor.dtype != VectorType(cache.cache_dtype, (cache.lanes,))
                    or tensor.shape[2].value != cache.head_dim // cache.lanes
                    or attrs["rotary_dim"] not in (None, cache.head_dim)
                    or (index > 0 and tensor.shape[1].value != cache.num_kv_heads)):
                raise IRSchemaError("PackedQKVCacheFront requires cache-native decode heads.")
            if index < 2:
                value = Node("__rotary_input", "builtin.var", (), field)
                VectorizedRoPE.infer_type((value, cosine, sine), {"rotary_dim": attrs["rotary_dim"]})
        return TupleType((logical.fields[0], state.type))

    @classmethod
    def infer_effect(cls, inputs, attrs):
        return UpdatePagedAttentionKVCache.infer_effect(inputs, attrs)

    @classmethod
    def evaluate(cls, node, arguments, context):
        partial_values, cosine, sine, state, layer, advance = arguments
        fields = node.attrs["logical_qkv_type"].fields
        projections = []
        for index, (value, field) in enumerate(zip(partial_values, fields, strict=True)):
            value = _reshape_physical_value(value.to(context.torch_dtype(tensor_of(field).dtype)), field)
            if index < 2:
                tables = node.inputs[1:3]
                rotary = Node("__rotary", VectorizedRoPE.op_name, ("__projection", *tables), field,
                              attrs={"rotary_dim": node.attrs["rotary_dim"]})
                types = {**context.types, "__projection": field}
                value = VectorizedRoPE.evaluate(rotary, (value, cosine, sine),
                                               SimpleNamespace(types=types, torch=context.torch))
            projections.append(value)
        for index, kind, update_sequence in ((1, "key", False), (2, "value", advance)):
            update = Node("__write", UpdatePagedAttentionKVCache.op_name,
                          ("__slots", *node.inputs[3:]), node.type.fields[1],
                          attrs={"layout": ("seq", "head", "dim"), "cache_kind": kind})
            types = {**context.types, "__slots": fields[index]}
            UpdatePagedAttentionKVCache.evaluate(
                update, (projections[index], state, layer, update_sequence), SimpleNamespace(types=types))
        return projections[0], state
