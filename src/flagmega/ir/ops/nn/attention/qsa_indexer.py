# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""QSA selection over complete groups of raw paged indexer keys."""

from math import isfinite

from flagmega.errors import IRSchemaError
from flagmega.ir.bufferization.memory import (
    AllocationPolicy,
    AllocationStrategy,
    MemoryAllocationScope,
    MemorySharingScope,
    MemorySpace,
)
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import DType, effect, tensor_type
from flagmega.ir.ops.core import OpDefinition, ParameterKind, attribute_parameter, input_parameter, op_definition
from flagmega.ir.ops.nn.attention.rope import RoPE
from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type
from flagmega.ir.tir.memory.workspace_requirement import WorkspaceRequirement, register_auxiliary_workspace_memory_space
from flagmega.ir.types.distributed_inference import all_broadcast, broadcast_type, placement_of, tensor_of
from flagmega.ir.types.type_pattern import has_dtype, has_rank, is_ref, is_tensor

QSA_RANK_MEMORY_SPACE = "qsa_rank_workspace"
# Rank keys use a chip-global arena with independent merge and reuse epochs.
register_auxiliary_workspace_memory_space(MemorySpace(
    QSA_RANK_MEMORY_SPACE, "device", 256, (1 << 62) - 1,
    AllocationStrategy.REUSE, AllocationPolicy.GRANULARITY_ALIGNED,
    MemoryAllocationScope.FUNCTION, MemorySharingScope.CHIP,
))


@op_definition("nn.qsa_indexer", namespace="nn", functional_name="qsa_indexer", display_name="NN.QSAIndexer")
class QsaIndexer(OpDefinition):
    query = input_parameter(is_tensor() & has_rank(3) & has_dtype(DType.BFLOAT16))
    state = input_parameter(is_ref(), memory_effect=MemoryEffect.CHIP_READ.partitioned_by_argument(2))
    layer_id = input_parameter(is_tensor() & has_rank(0) & has_dtype(DType.INT32),
                               parameter_kind=ParameterKind.ATTRIBUTE)
    key_norm = input_parameter(is_tensor() & has_rank(1) & has_dtype(DType.BFLOAT16))
    compress_ratio = attribute_parameter()
    token_budget = attribute_parameter()
    rotary_dim = attribute_parameter()
    theta = attribute_parameter()
    epsilon = attribute_parameter()
    selection_order = attribute_parameter(default="score")
    # Rows query_block * b .. query_block * (b + 1) - 1 share one selection, ranked for their mean query
    # against the groups that their last row sees; each row still drops what lies past it. 1 selects per row.
    query_block = attribute_parameter(default=1)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        for name in ("compress_ratio", "token_budget", "rotary_dim"):
            if type(attrs[name]) is not int or attrs[name] <= 0:
                raise IRSchemaError(f"QSA {name} must be a positive integer.")
        if attrs["token_budget"] % attrs["compress_ratio"]:
            raise IRSchemaError("QSA token budget must contain whole groups.")
        if type(attrs["query_block"]) is not int or attrs["query_block"] <= 0:
            raise IRSchemaError("QSA query_block must be a positive integer.")
        if attrs["selection_order"] not in ("score", "index"):
            raise IRSchemaError("QSA selection_order must be score or index.")
        RoPE.validate_rotary_dim(attrs["rotary_dim"])
        for name in ("theta", "epsilon"):
            attrs[name] = float(attrs[name])
            if not isfinite(attrs[name]) or attrs[name] <= 0:
                raise IRSchemaError(f"QSA {name} must be positive and finite.")
        return attrs

    @classmethod
    def ir_attrs(cls, attrs):
        return {key: value for key, value in attrs.items()
                if (key, value) not in {("selection_order", "score"), ("query_block", 1)}}

    @classmethod
    def infer_type(cls, inputs, attrs):
        query = tensor_of(cls.query.type_of(inputs))
        norm = tensor_of(cls.key_norm.type_of(inputs))
        state = paged_attention_state_config_from_type(cls.state.type_of(inputs))
        tokens = query.shape[0]
        if tokens.minimum is None or tokens.minimum < 1 or tokens.maximum is None:
            raise IRSchemaError("QSA requires a bounded, positive token axis.")
        if (state.num_kv_heads != 1 or not all(dim.is_fixed for dim in query.shape[1:])
                or query.shape[-1].fixed_value != state.head_dim
                or norm.shape != query.shape[-1:]):
            raise IRSchemaError("QSA requires index keys and norm matching the query feature size.")
        RoPE.rotary_extent(query.shape[-1], attrs)
        types = (cls.query.type_of(inputs), cls.key_norm.type_of(inputs))
        placement = placement_of(*types)
        result = tensor_type("int32", (tokens, attrs["token_budget"] + attrs["compress_ratio"] - 1))
        if placement is None:
            return result
        if not all(all_broadcast(value) for value in types):
            raise IRSchemaError("QSA query heads and key normalization must be replicated within the chip.")
        return broadcast_type(result, placement)

    @classmethod
    def infer_effect(cls, inputs, attrs):
        return effect("read", "paged_attention_kv_cache")

    @staticmethod
    def rank_workspace(state_type, attrs, tokens=1):
        state = paged_attention_state_config_from_type(state_type)
        groups = state.max_sequence_length // attrs["compress_ratio"]
        if groups * attrs["compress_ratio"] <= attrs["token_budget"]:
            return ()
        if state.pooled_ratio is not None and tokens > 1:
            # Strip-wise u8 log-BF16 score keys (min(tokens, 512) rows * groups * 1B, <= 32 MiB at 256K).
            strip = min(tokens, 512)
            packed_i64 = (strip * groups + 7) // 8
            return (WorkspaceRequirement(
                "rank_keys", tensor_type(DType.INT64, (packed_i64,)), memory_space=QSA_RANK_MEMORY_SPACE,
            ),)
        if state.pooled_ratio is not None:
            # Decode 1-row u8 log-BF16 score keys (groups * 1B).
            packed_i64 = (groups + 7) // 8
            return (WorkspaceRequirement(
                "rank_keys", tensor_type(DType.INT64, (packed_i64,)), memory_space=QSA_RANK_MEMORY_SPACE,
            ),)
        # One packed key per complete group and query row. The merge reuses
        # each row's first budget / ratio entries to publish ordered winners.
        shape = (groups,) if tokens == 1 else (tokens, groups)
        return (WorkspaceRequirement(
            "rank_keys", tensor_type(DType.INT64, shape), memory_space=QSA_RANK_MEMORY_SPACE,
        ),)
