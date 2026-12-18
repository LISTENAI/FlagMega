# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.codegen.triton.renderers.attention.mla import mla_projection_call

from .attention import (
    _cache_update_call,
    _dsa_indexer_call,
    _dsa_paged_attention_call,
    _encode_qkv_rope_with_cache,
    _gather_reduce_qkv_statistics_call,
    _gqa_decode_attn_call,
    _ordinary_paged_attention_call,
    _paged_attention_combine_call,
    _paged_attention_gated_combine_call,
    _paged_attention_partial_call,
    _qkv_rope_with_cache_call,
    _qsa_indexer_call,
    _rms_norm_rope_call,
    _rope_call,
    _rotary_embedding_call,
)

__all__ = [
    "_cache_update_call",
    "_dsa_indexer_call",
    "_dsa_paged_attention_call",
    "_encode_qkv_rope_with_cache",
    "_gather_reduce_qkv_statistics_call",
    "_gqa_decode_attn_call",
    "_ordinary_paged_attention_call",
    "_paged_attention_combine_call",
    "_paged_attention_gated_combine_call",
    "_paged_attention_partial_call",
    "_qkv_rope_with_cache_call",
    "_qsa_indexer_call",
    "_rms_norm_rope_call",
    "_rope_call",
    "_rotary_embedding_call",
    "mla_projection_call",
]
