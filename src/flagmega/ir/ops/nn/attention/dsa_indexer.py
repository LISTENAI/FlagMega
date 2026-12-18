# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference DSA indexer with packed per-layer state."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from flagmega.errors import IRSchemaError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import DistributedType, DType, Effect, IRType, Node, RefType, TensorType, effect
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    ParameterKind,
    attribute_parameter,
    input_parameter,
    op_definition,
)
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.distributed_type import SBPBroadCast
from flagmega.ir.types.type_pattern import has_dtype, has_rank, is_ref, is_tensor


def _dsa_broadcast_choices(choices, tensor_indices):
    """Keep tensor operands either plain or one common fully-broadcast mesh."""
    tensor_indices = frozenset(tensor_indices)

    def product(index=0, current=(), mode=None, placement=None):
        if index == len(choices):
            yield current
            return
        for value in choices[index]:
            next_mode, next_placement = mode, placement
            if index in tensor_indices:
                distributed = isinstance(value, DistributedType)
                if mode is not None and distributed != mode:
                    continue
                if distributed:
                    if (value.partial is not None or value.exclusive is not None
                            or any(not isinstance(policy, SBPBroadCast) for policy in value.axis_policies)
                            or (placement is not None and value.placement != placement)):
                        continue
                    next_placement = value.placement
                next_mode = distributed
            yield from product(index + 1, current + (value,), next_mode, next_placement)

    yield from product()


@op_definition(
    "nn.dsa_indexer",
    namespace="nn",
    functional_name="dsa_indexer",
    display_name="NN.DSAIndexer",
)
class DsaIndexer(OpDefinition):
    q = input_parameter(is_tensor() & has_rank(2))
    key = input_parameter(is_tensor() & has_rank(2))
    gate = input_parameter(is_tensor() & has_rank(2))
    weights = input_parameter(is_tensor() & has_rank(2))
    state = input_parameter(is_ref(), parameter_kind=ParameterKind.ATTRIBUTE,
                             memory_effect=MemoryEffect.CHIP_READ_WRITE.partitioned_by_argument(4))
    layer_id = input_parameter(is_tensor() & has_rank(0) & has_dtype(DType.INT32),
                               parameter_kind=ParameterKind.ATTRIBUTE)
    advance_sequence = input_parameter(is_tensor() & has_rank(0) & has_dtype(DType.BOOL),
                                       parameter_kind=ParameterKind.ATTRIBUTE)
    k_norm_weight = input_parameter(is_tensor() & has_rank(1))
    k_norm_bias = input_parameter(is_tensor() & has_rank(1))
    compress_ape = input_parameter(is_tensor() & has_rank(2))
    index_topk = attribute_parameter()
    index_head_dim = attribute_parameter()
    index_n_heads = attribute_parameter()
    index_kpool = attribute_parameter()
    always_select_tail = attribute_parameter(default=True)
    epsilon = attribute_parameter(default=1e-6)
    state_layer_ids = attribute_parameter(default=())

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        for name in ("index_topk", "index_head_dim", "index_n_heads", "index_kpool"):
            value = attrs[name]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise IRSchemaError(f"DSA indexer {name} must be positive.")
        if attrs["index_topk"] % attrs["index_kpool"]:
            raise IRSchemaError("DSA index_topk must be divisible by index_kpool.")
        if not isinstance(attrs["always_select_tail"], bool):
            raise IRSchemaError("DSA always_select_tail must be boolean.")
        epsilon = float(attrs["epsilon"])
        if epsilon <= 0:
            raise IRSchemaError("DSA indexer epsilon must be positive.")
        attrs["epsilon"] = epsilon
        layer_ids = attrs["state_layer_ids"]
        if (not isinstance(layer_ids, (tuple, list))
                or any(isinstance(value, bool) or not isinstance(value, int) or value < 0
                       for value in layer_ids)
                or len(set(layer_ids)) != len(layer_ids)):
            raise IRSchemaError("DSA state_layer_ids must be unique non-negative integers.")
        attrs["state_layer_ids"] = tuple(layer_ids)
        return attrs

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        q_source = cls.q.type_of(inputs)
        q = tensor_of(q_source)
        state = cls.state.type_of(inputs)
        if not isinstance(q_source, (TensorType, DistributedType)) or not isinstance(state, RefType):
            raise IRSchemaError("DSA indexer requires tensor q input and a state reference.")
        if attrs["state_layer_ids"]:
            packed = dict(state.fields).get("packed_states")
            if (not isinstance(packed, TensorType) or len(packed.shape) != 3
                    or not packed.shape[0].is_fixed
                    or packed.shape[0].fixed_value != len(attrs["state_layer_ids"])):
                raise IRSchemaError("DSA state_layer_ids must describe every packed cache layer.")
        tokens = q.shape[0]
        width = int(attrs["index_topk"]) + (int(attrs["index_kpool"]) - 1 if attrs["always_select_tail"] else 0)
        plain = TensorType(DType.INT32, (tokens, width))
        topk = (DistributedType(plain, q_source.axis_policies, q_source.placement,
                                q_source.partial, q_source.exclusive)
                if isinstance(q_source, DistributedType) else plain)
        # The reference is mutated in place, matching paged/KDA state ops;
        # carrying it as a separate function result would make ref tuple
        # extraction an artificial compiler boundary.
        return topk

    @classmethod
    def distributed_input_type_tuples(cls, choices, attrs):
        yield from _dsa_broadcast_choices(choices, (0, 1, 2, 3, 7, 8, 9))

    @classmethod
    def infer_effect(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> Effect:
        return effect("read_write", "dsa_indexer_state")

    @classmethod
    def cost(cls, node):
        return OpCost(notes=("dsa-indexer-stateful",))


__all__ = ["DsaIndexer"]
