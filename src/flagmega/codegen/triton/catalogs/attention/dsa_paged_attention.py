# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Topology-derived geometry for GQA sparse decode attention."""

from dataclasses import dataclass

from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.ir import DType, RefType
from flagmega.ir.ops.nn.attention.rms_norm_rope import scalar_tensor


@dataclass(frozen=True)
class DsaGqaSplitKvGeometry:
    q_group_size: int
    q_groups: int
    head_blocks: int
    num_splits: int
    tokens_per_split: int
    combine_d_chunks: int
    partial_grid: int
    combine_grid: int


def dsa_gqa_split_kv_geometry(*, num_query_heads, num_kv_heads, head_dim, topk_width, sm_count,
                              split_tile=32, q_group_max=8, d_chunk=64, shared_memory_bytes=None):
    values = (num_query_heads, num_kv_heads, head_dim, topk_width, sm_count, split_tile, q_group_max, d_chunk)
    if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in values):
        raise ValueError("GQA split-KV geometry requires positive integer dimensions.")
    if num_query_heads % num_kv_heads:
        raise ValueError("Query head count must be divisible by KV head count.")
    heads_per_kv = num_query_heads // num_kv_heads
    q_group_size = min(q_group_max, heads_per_kv)
    q_groups = _cdiv(heads_per_kv, q_group_size)
    head_blocks = num_kv_heads * q_groups
    num_splits = max(1, min(max(1, sm_count // head_blocks), _cdiv(topk_width, split_tile)))
    if shared_memory_bytes is not None:
        padded_dim = 1 << (head_dim - 1).bit_length()
        padded_heads = 1 << (q_group_size - 1).bit_length()
        # K and V each use 16-bit storage. Leave space for layout conversions
        # and the CTA's additional softmax scratch.
        token_limit = max(1, (shared_memory_bytes - 8192) // (4 * (padded_dim + padded_heads + 1)))
        token_limit = 1 << (token_limit.bit_length() - 1)
        num_splits = max(num_splits, _cdiv(topk_width, token_limit))
    chunks = _cdiv(head_dim, d_chunk)
    return DsaGqaSplitKvGeometry(
        q_group_size, q_groups, head_blocks, num_splits, _cdiv(topk_width, num_splits), chunks,
        head_blocks * num_splits, num_query_heads * chunks,
    )


def _cdiv(extent, tile):
    return (extent + tile - 1) // tile


_WHOLE_HEAD = {"required_codegen_backend": "triton", "internal_grid_barriers": 0, "whole_head_cta": True}

SM90_RMS_NORM_ROPE = TritonImplementation(
    "tir.rms_norm_rope.decode", "rms_norm_rope", "decode",
    {"num_warps": 4}, {"mode": "decode"},
    facts={**_WHOLE_HEAD, "tasks_per_owner_from": "num_heads"},
)
SM90_DSA_GQA_SPLIT_KV = TritonImplementation(
    "tir.dsa_paged_attention.gqa_split_kv", "dsa_paged_attention", "gqa_split_kv",
    {"decode_schedule": "gqa_split_kv", "split_tile": 16, "q_group_max": 8,
     "d_chunk": 64, "partial_warps": 8, "partial_maxnreg": 96, "num_warps": 4},
    {"mode": "decode"},
    facts={**_WHOLE_HEAD, "phased_whole_head": True},
)


def dsa_decode_extents(attrs, input_types):
    if (tuple(attrs["layout"]) != ("seq", "head", "dim")
            or attrs.get("probability_rounding", "normalized") != "normalized"
            or attrs.get("index_traversal", "slots") != "slots"):
        return None
    query, topk = (scalar_tensor(ty) for ty in input_types[:2])
    state = input_types[2]
    if (not isinstance(state, RefType) or query.dtype != DType.FLOAT32
            or query.shape[0].value != 1 or not all(dim.is_fixed for dim in (*query.shape, *topk.shape))):
        return None
    cache = dict(state.fields)["kv_caches"]
    if cache.dtype.elem_type not in (DType.FLOAT16, DType.BFLOAT16, DType.UINT8):
        return None
    heads, dim, width = query.shape[1].fixed_value, query.shape[2].fixed_value, topk.shape[1].fixed_value
    kv_heads = cache.shape[-2].fixed_value
    if heads % kv_heads or not width or not dim:
        return None
    return dict(num_query_heads=heads, num_kv_heads=kv_heads, head_dim=dim, topk_width=width)


def dsa_decode_geometry(attrs, input_types, parameters, topology):
    extents = dsa_decode_extents(attrs, input_types)
    if extents is None or topology is None:
        return None
    cores = parameters.get("cube_cores", parameters.get("vector_cores", topology.sm_count))
    return dsa_gqa_split_kv_geometry(
        **extents, sm_count=cores, split_tile=parameters["split_tile"],
        q_group_max=parameters["q_group_max"], d_chunk=parameters["d_chunk"],
        shared_memory_bytes=parameters.get("shared_memory_bytes"),
    )
