# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Sparse paged attention evaluation boundary for DSA top-k indices."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import product

from flagmega.errors import IRSchemaError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import DistributedType, DType, Effect, IRType, Node, effect, tensor_type
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    ParameterKind,
    attribute_parameter,
    input_parameter,
    op_definition,
)
from flagmega.ir.ops.nn.attention.attention_layout import normalize_attention_layout
from flagmega.ir.types import VectorType
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.distributed_type import SBPBroadCast, SBPSplit
from flagmega.ir.types.type_pattern import has_dtype, has_rank, is_ref, is_tensor


@op_definition(
    "nn.dsa_paged_attention",
    namespace="nn",
    functional_name="dsa_paged_attention",
    display_name="NN.DSAPagedAttention",
)
class DsaPagedAttention(OpDefinition):
    q = input_parameter(is_tensor() & has_rank(3))
    topk = input_parameter(is_tensor() & has_rank(2) & has_dtype(DType.INT32))
    state = input_parameter(is_ref(), parameter_kind=ParameterKind.ATTRIBUTE,
                            memory_effect=MemoryEffect.CHIP_READ.partitioned_by_argument(3))
    layer_id = input_parameter(is_tensor() & has_rank(0) & has_dtype(DType.INT32),
                               parameter_kind=ParameterKind.ATTRIBUTE)
    scale = attribute_parameter()
    layout = attribute_parameter()
    hidden_size = attribute_parameter()
    lanes = attribute_parameter(default=8)
    probability_rounding = attribute_parameter(default="normalized")
    index_traversal = attribute_parameter(default="slots")
    prefix_topk = attribute_parameter(default=False)

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        attrs["scale"] = float(attrs["scale"])
        if attrs["scale"] <= 0:
            raise IRSchemaError("DSA paged-attention scale must be positive.")
        attrs["layout"] = normalize_attention_layout(attrs["layout"])
        if isinstance(attrs["lanes"], bool) or not isinstance(attrs["lanes"], int) or attrs["lanes"] <= 0:
            raise IRSchemaError("DSA paged-attention lanes must be positive.")
        if (
            isinstance(attrs["hidden_size"], bool)
            or not isinstance(attrs["hidden_size"], int)
            or attrs["hidden_size"] <= 0
        ):
            raise IRSchemaError("DSA paged-attention hidden_size must be positive.")
        if attrs["probability_rounding"] not in {"normalized", "online_bf16"}:
            raise IRSchemaError("DSA probability_rounding must be normalized or online_bf16.")
        if not isinstance(attrs["index_traversal"], str) or attrs["index_traversal"] not in {"slots", "compact"}:
            raise IRSchemaError("DSA index_traversal must be slots or compact.")
        if not isinstance(attrs["prefix_topk"], bool):
            raise IRSchemaError("DSA prefix_topk must be a bool.")
        return attrs

    @classmethod
    def ir_attrs(cls, attrs):
        return {key: value for key, value in attrs.items()
                if not (key == "probability_rounding" and value == "normalized")
                and not (key == "index_traversal" and value == "slots")
                and not (key == "prefix_topk" and value is False)}

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        query_type = cls.q.type_of(inputs)
        _validate_head_distribution(query_type, cls.topk.type_of(inputs), attrs)
        query = tensor_of(query_type)
        scalar = query.dtype.elem_type if isinstance(query.dtype, VectorType) else query.dtype
        if attrs.get("probability_rounding", "normalized") == "online_bf16" and scalar != DType.BFLOAT16:
            raise IRSchemaError("DSA online_bf16 probability_rounding requires BF16 queries.")
        layout = tuple(attrs["layout"])
        if not isinstance(query.dtype, VectorType):
            dim_axis = layout.index("dim")
            logical_dim = query.shape[dim_axis]
            lanes = int(attrs["lanes"])
            if logical_dim.is_fixed and logical_dim.fixed_value % lanes == 0:
                shape = list(query.shape)
                shape[dim_axis] = logical_dim.fixed_value // lanes
                packed = tensor_type(VectorType(query.dtype, (lanes,)), shape, layout=query.layout)
                query_type = (DistributedType(packed, query_type.axis_policies, query_type.placement,
                                               query_type.partial, query_type.exclusive)
                              if isinstance(query_type, DistributedType) else packed)
                query = packed
        if query.shape[layout.index("head")].is_fixed and query.shape[layout.index("dim")].is_fixed:
            lanes = query.dtype.lane_count if isinstance(query.dtype, VectorType) else 1
            if (query.shape[layout.index("head")].fixed_value
                    * query.shape[layout.index("dim")].fixed_value * lanes != attrs["hidden_size"]):
                raise IRSchemaError("DSA query heads/dim do not match hidden_size.")
        return query_type

    @classmethod
    def distributed_input_type_tuples(cls, choices, attrs):
        for query in choices[0]:
            for indices in choices[1]:
                try:
                    _validate_head_distribution(query, indices, attrs)
                except IRSchemaError:
                    continue
                for tail in product(*choices[2:]):
                    yield query, indices, *tail

    @classmethod
    def infer_effect(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> Effect:
        return effect("read", "paged_attention_kv_cache")

    @classmethod
    def cost(cls, node):
        return OpCost(notes=("dsa-topk-paged-attention",))


__all__ = ["DsaPagedAttention"]


def _online_attention(torch, query, indices, keys, values, length, scale):
    """64-slot online softmax: cast exponentials before PV, normalize last."""
    maximum = torch.full((query.shape[0], 1), -float("inf"), dtype=torch.float32, device=query.device)
    denominator = torch.zeros_like(maximum)
    accumulator = torch.zeros_like(query, dtype=torch.float32)
    for start in range(0, indices.numel(), 64):
        selected = indices[start:start + 64].to(dtype=torch.int64)
        valid = (selected >= 0) & (selected < length)
        if not bool(valid.any()):
            continue
        selected = selected[valid]
        score = torch.einsum("hd,shd->hs", query.float(), keys[selected].float()) * scale
        updated = torch.maximum(maximum, score.max(-1, keepdim=True).values)
        previous_scale = torch.exp(maximum - updated)
        probability = torch.exp(score - updated)
        denominator = denominator * previous_scale + probability.sum(-1, keepdim=True)
        accumulator = accumulator * previous_scale + torch.einsum(
            "hs,shd->hd", probability.bfloat16().float(), values[selected].float())
        maximum = updated
    return (accumulator / denominator).to(dtype=query.dtype)


def _validate_head_distribution(query, indices, attrs):
    """Heads are independent; query features and the top-k list are complete."""
    if isinstance(query, DistributedType) != isinstance(indices, DistributedType):
        raise IRSchemaError("DSA query and top-k must share a distribution placement.")
    if not isinstance(query, DistributedType):
        return
    if query.placement != indices.placement:
        raise IRSchemaError("DSA query and top-k placements must match.")
    for value in (query, indices):
        if value.partial is not None or value.exclusive is not None:
            raise IRSchemaError("DSA attention requires complete nonpartial tensor operands.")
    head_axis = tuple(attrs['layout']).index('head')
    if any(not isinstance(p, (SBPBroadCast, SBPSplit) if axis == head_axis else SBPBroadCast)
           for axis, p in enumerate(query.axis_policies)):
        raise IRSchemaError("DSA query may split only independent heads; token and feature axes must be complete.")
    if any(not isinstance(p, SBPBroadCast) for p in indices.axis_policies):
        raise IRSchemaError("DSA top-k indices must be complete on every query owner.")
