# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""QSA selection over complete groups of raw paged indexer keys."""

from math import isfinite

from flagmega.errors import IRSchemaError
from flagmega.ir.bufferization.memory import (
    AllocationPolicy, AllocationStrategy, MemoryAllocationScope, MemorySharingScope, MemorySpace,
)
from flagmega.ir.distributed_inference import all_broadcast, broadcast_type, placement_of, tensor_of
from flagmega.ir.memory_effect import MemoryEffect
from flagmega.ir.model import DType, effect, tensor_type
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition, ParameterKind
from flagmega.ir.ops.nn.attention._paged_attention_state import paged_attention_state_config_from_type
from flagmega.ir.ops.nn.attention.qwen3_paged_attention import _scalar_int
from flagmega.ir.ops.nn.attention.rope import RoPE
from flagmega.ir.tir.workspace_requirement import (
    WorkspaceRequirement,
    register_auxiliary_workspace_memory_space,
)
from flagmega.ir.type_pattern import has_dtype, has_rank, is_ref, is_tensor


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

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        for name in ("compress_ratio", "token_budget", "rotary_dim"):
            if type(attrs[name]) is not int or attrs[name] <= 0:
                raise IRSchemaError(f"QSA {name} must be a positive integer.")
        if attrs["token_budget"] % attrs["compress_ratio"]:
            raise IRSchemaError("QSA token budget must contain whole groups.")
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
                if key != "selection_order" or value != "score"}

    @classmethod
    def infer_type(cls, inputs, attrs):
        query = tensor_of(cls.query.type_of(inputs))
        norm = tensor_of(cls.key_norm.type_of(inputs))
        state = paged_attention_state_config_from_type(cls.state.type_of(inputs))
        if (state.num_kv_heads != 1 or not all(dim.is_fixed for dim in query.shape)
                or query.shape[0].fixed_value != 1 or query.shape[-1].fixed_value != state.head_dim
                or norm.shape != query.shape[-1:]):
            raise IRSchemaError("QSA expects one query token and index keys and norm matching its feature size.")
        RoPE.rotary_extent(query.shape[-1], attrs)
        types = (cls.query.type_of(inputs), cls.key_norm.type_of(inputs))
        placement = placement_of(*types)
        result = tensor_type("int32", (1, attrs["token_budget"] + attrs["compress_ratio"] - 1))
        if placement is None:
            return result
        if not all(all_broadcast(value) for value in types):
            raise IRSchemaError("QSA query heads and key normalization must be replicated within the chip.")
        return broadcast_type(result, placement)

    @classmethod
    def infer_effect(cls, inputs, attrs):
        return effect("read", "paged_attention_kv_cache")

    @staticmethod
    def rank_workspace(state_type, attrs):
        state = paged_attention_state_config_from_type(state_type)
        groups = state.max_sequence_length // attrs["compress_ratio"]
        if groups * attrs["compress_ratio"] <= attrs["token_budget"]:
            return ()
        # One chip-local packed key per complete group. The merge reuses
        # the first budget / ratio entries to publish the ordered winners.
        return (WorkspaceRequirement(
            "rank_keys", tensor_type(DType.INT64, (groups,)), memory_space=QSA_RANK_MEMORY_SPACE,
        ),)

    @classmethod
    def evaluate(cls, node, arguments, context):
        torch = context.torch
        query, state, layer, norm = arguments
        ratio = node.attrs["compress_ratio"]
        budget = node.attrs["token_budget"]
        length = int(state.slot_mapping[0].item()) + 1
        complete, tail = divmod(length, ratio)
        output = torch.full((1, budget + ratio - 1), -1, dtype=torch.int32, device=query.device)
        if complete * ratio <= budget:
            output[0, :length] = torch.arange(length, device=query.device, dtype=torch.int32)
            return output

        keys, _ = state.gather(layer_id=_scalar_int(layer), length=complete * ratio)
        dim = keys.shape[-1]
        pooled = keys.reshape(complete, ratio, dim).float().mean(dim=1).to(keys.dtype).float()
        pooled = (pooled * torch.rsqrt(pooled.square().mean(-1, keepdim=True) + node.attrs["epsilon"])
                  * (1 + norm.float())).to(keys.dtype)
        rotary_dim = node.attrs["rotary_dim"]
        starts = torch.arange(complete, device=query.device) * ratio
        # Round the inverse frequency once, before applying the position in FP32.
        exponent = -torch.arange(0, rotary_dim, 2, dtype=torch.float64, device=query.device) / rotary_dim
        inv = (node.attrs["theta"] ** exponent).float()
        phase = (starts[:, None] * inv).repeat(1, 2)
        pooled = RoPE.apply_rotary(pooled, phase.cos(), phase.sin(), rotary_dim, torch)
        scores = (query[0].float() @ pooled.float().T).relu().sum(dim=0) * dim**-0.5
        selected = scores.argsort(descending=True, stable=True)[:budget // ratio]
        if node.attrs.get("selection_order") == "index":
            selected = selected.sort().values
        tokens = selected[:, None] * ratio + torch.arange(ratio, device=query.device)[None, :]
        output[0, :budget] = tokens.flatten()
        output[0, budget:budget + tail] = torch.arange(length - tail, length, device=query.device)
        return output
