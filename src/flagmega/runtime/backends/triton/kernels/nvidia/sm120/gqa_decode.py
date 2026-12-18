# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Triton JIT parameters and constexpr names follow the generated launch ABI.
"""Batch-one GQA decode with a paged KV cache."""

from dataclasses import dataclass

import triton
import triton.language as tl
from triton.experimental.tle import language as tle
from triton.language.extra.cuda import libdevice

from flagmega.abi.platforms.nvidia.gqa_decode_config import (
    DEFAULT_DECODE_PARAMETERS,
    MultiRowDecodeConfig,
    multirow_config,
)
from flagmega.abi.platforms.nvidia.gqa_decode_config import (
    MULTIROW_CONFIGS as _MULTIROW_CONFIGS,
)

MULTIROW_DEFAULT_CONFIGS = _MULTIROW_CONFIGS


@dataclass(frozen=True)
class DecodeConfig:
    block_n: int
    num_warps: int
    num_stages: int
    issue_v_with_k: bool
    maxnreg: int | None
    clamped_tiles: bool = False
    variant: str = "1launch"


DEFAULT_CONFIG = DecodeConfig(**DEFAULT_DECODE_PARAMETERS)


@triton.jit
def _norm_rope(source, weight, cosine, sine, dim, ROUND_INTERMEDIATES: tl.constexpr,
               HEAD_DIM: tl.constexpr, ROTARY_DIM: tl.constexpr, EPSILON: tl.constexpr):
    value = tl.load(source + dim).to(tl.float32)
    weight_value = tl.load(weight + dim)
    inv_rms = tl.rsqrt(tl.sum(value * value, axis=0) * (1.0 / HEAD_DIM) + EPSILON)
    norm = value * inv_rms * weight_value

    rotated_dim = dim < ROTARY_DIM
    partner_dim = dim ^ (ROTARY_DIM // 2)
    partner = tl.load(source + partner_dim, rotated_dim, 0, cache_modifier=".ca").to(tl.float32)
    partner_weight = tl.load(weight + partner_dim, rotated_dim, 0, cache_modifier=".ca")
    partner_norm = partner * inv_rms * partner_weight
    if ROUND_INTERMEDIATES:
        norm = norm.to(tl.bfloat16).to(tl.float32)
        partner_norm = partner_norm.to(tl.bfloat16).to(tl.float32)
    cos_value = tl.load(cosine + dim, rotated_dim, 0)
    sin_value = tl.load(sine + dim, rotated_dim, 0)
    rotated = tl.where(dim < ROTARY_DIM // 2, -partner_norm, partner_norm)
    rotary = libdevice.mul_rn(norm, cos_value) + libdevice.mul_rn(rotated, sin_value)
    result = tl.where(rotated_dim, rotary, norm)
    if ROUND_INTERMEDIATES:
        result = result.to(tl.bfloat16).to(tl.float32)
    return result


@triton.jit
def _page_base(table, logical_page, layer_id, NUM_PAGES: tl.constexpr, NUM_LAYERS: tl.constexpr,
               BLOCK_SIZE: tl.constexpr, KV_STRIDE: tl.constexpr):
    physical_page = tl.load(table + logical_page)
    physical_page = tl.minimum(tl.maximum(physical_page, 0), NUM_PAGES - 1).to(tl.int64)
    return (physical_page * NUM_LAYERS + layer_id) * (2 * BLOCK_SIZE * KV_STRIDE)


@triton.jit
def _current_key_offset(table, pos, layer_id, kv_head, dim, NUM_PAGES: tl.constexpr, NUM_LAYERS: tl.constexpr,
                        BLOCK_SIZE: tl.constexpr, NUM_KV_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr):
    KV_STRIDE: tl.constexpr = NUM_KV_HEADS * HEAD_DIM
    page = _page_base(table, pos // BLOCK_SIZE, layer_id, NUM_PAGES, NUM_LAYERS, BLOCK_SIZE, KV_STRIDE)
    return page + (pos % BLOCK_SIZE) * KV_STRIDE + kv_head * HEAD_DIM + dim


@triton.jit
def _paged_attn_gated(
    q, k_cur, v_cur, gate, out, cache, table, pos, layer_id, kv_head, dim,
    KV_LAYOUT: tl.constexpr, NUM_PAGES: tl.constexpr, NUM_LAYERS: tl.constexpr,
    BLOCK_N: tl.constexpr, NUM_STAGES: tl.constexpr, ISSUE_V_WITH_K: tl.constexpr,
    CLAMPED_TILES: tl.constexpr, ROUND_INTERMEDIATES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr, NUM_KV_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, SCALE: tl.constexpr,
):
    KV_STRIDE: tl.constexpr = NUM_KV_HEADS * HEAD_DIM
    row_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, KV_LAYOUT)
    row = tle.gpu.set_layout(tl.arange(0, BLOCK_N), row_layout)
    log2e: tl.constexpr = 1.4426950408889634
    value_stride: tl.constexpr = BLOCK_SIZE * NUM_KV_HEADS * HEAD_DIM

    # Seed the current row in registers. Only the split path reads it from
    # global memory, after the preceding launch has finished the KV update.
    score_cur = tl.sum(q * k_cur, axis=0) * SCALE
    row_max = tl.where(row == 0, score_cur, -float("inf"))
    row_sum = (row == 0).to(tl.float32)
    row_acc = tl.where(row[:, None] == 0, v_cur[None, :], 0.0)

    for start in tl.range(0, pos, BLOCK_N, num_stages=NUM_STAGES):
        # BLOCK_N divides the page size, so all rows in a tile share a page.
        page = _page_base(table, start // BLOCK_SIZE, layer_id, NUM_PAGES, NUM_LAYERS, BLOCK_SIZE, KV_STRIDE)
        valid = start + row < pos
        if CLAMPED_TILES:
            token = tl.minimum(start + row, pos - 1) % BLOCK_SIZE
            load_mask = tl.full((BLOCK_N,), True, tl.int1)
            load_mask = tle.gpu.set_layout(load_mask, row_layout)
        else:
            token = start % BLOCK_SIZE + row
            load_mask = valid
        key = cache + page + (token * KV_STRIDE)[:, None] + (kv_head * HEAD_DIM + dim)[None, :]
        k_tile = tl.load(key, load_mask[:, None], 0).to(tl.float32)
        if ISSUE_V_WITH_K:
            v_tile = tl.load(key + value_stride, load_mask[:, None], 0).to(tl.float32)
        score = tl.sum(k_tile * q[None, :], axis=1) * SCALE
        score = tl.where(valid, score, -float("inf"))
        new_max = tl.maximum(row_max, score)
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        alpha = tl.exp2((row_max - safe_max) * log2e)
        prob = tl.exp2((score - safe_max) * log2e)
        if not ISSUE_V_WITH_K:
            v_tile = tl.load(key + value_stride, load_mask[:, None], 0).to(tl.float32)
        # Clamped tiles reload a valid row in the tail, with zero probability.
        row_acc = row_acc * alpha[:, None] + prob[:, None] * v_tile
        row_sum = row_sum * alpha + prob
        row_max = new_max

    # All dot products above are warp-local. Merge the independent row
    # states once, after the last tile.
    final_max = tl.max(row_max, axis=0)
    row_weight = tl.exp2((row_max - final_max) * log2e)
    final_sum = tl.sum(row_sum * row_weight, axis=0)
    final_acc = tl.sum(row_acc * row_weight[:, None], axis=0)
    attn = final_acc / final_sum
    sigmoid = tl.sigmoid(tl.load(gate + dim).to(tl.float32))
    if ROUND_INTERMEDIATES:
        attn = attn.to(tl.bfloat16).to(tl.float32)
        sigmoid = sigmoid.to(tl.bfloat16).to(tl.float32)
    tl.store(out + dim, attn * sigmoid)


@triton.jit(do_not_specialize=["layer_id"])
def flagmega_main_gqa_decode_attn_fused(
    q_raw, gate, k_raw, v_raw, q_weight, k_weight, cosine, sine,
    cache, seq_lens, slot_mapping, table, out, layer_id,
    NUM_PAGES: tl.constexpr, NUM_LAYERS: tl.constexpr, BLOCK_N: tl.constexpr,
    NUM_WARPS: tl.constexpr, NUM_STAGES: tl.constexpr, ISSUE_V_WITH_K: tl.constexpr,
    CLAMPED_TILES: tl.constexpr, ROUND_INTERMEDIATES: tl.constexpr,
    query_start_loc=None,
    NUM_Q_HEADS: tl.constexpr = 24, NUM_KV_HEADS: tl.constexpr = 4,
    HEAD_DIM: tl.constexpr = 256, ROTARY_DIM: tl.constexpr = 64, BLOCK_SIZE: tl.constexpr = 256,
    SCALE: tl.constexpr = 0.0625, EPSILON: tl.constexpr = 1e-6,
):
    kv_layout: tl.constexpr = tle.gpu.BlockEncoding([1, HEAD_DIM // 32], [1, 32], [NUM_WARPS, 1], [1, 0])
    vec_layout: tl.constexpr = tle.gpu.SlicedEncoding(0, kv_layout)
    dim = tle.gpu.set_layout(tl.arange(0, HEAD_DIM), vec_layout)
    head = tl.program_id(0)
    kv_head = head // (NUM_Q_HEADS // NUM_KV_HEADS)
    pos = tl.load(seq_lens)

    q = _norm_rope(
        q_raw + head * HEAD_DIM, q_weight, cosine, sine, dim, ROUND_INTERMEDIATES, HEAD_DIM, ROTARY_DIM, EPSILON
    )
    k = _norm_rope(
        k_raw + kv_head * HEAD_DIM, k_weight, cosine, sine, dim, ROUND_INTERMEDIATES, HEAD_DIM, ROTARY_DIM, EPSILON
    )
    k = k.to(cache.dtype.element_ty)
    v = tl.load(v_raw + kv_head * HEAD_DIM + dim).to(cache.dtype.element_ty)
    if head % (NUM_Q_HEADS // NUM_KV_HEADS) == 0:
        offset = _current_key_offset(
            table, pos, layer_id, kv_head, dim, NUM_PAGES, NUM_LAYERS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM
        )
        tl.store(cache + offset, k)
        tl.store(cache + offset + BLOCK_SIZE * NUM_KV_HEADS * HEAD_DIM, v)
    if head == 0:
        tl.store(slot_mapping, pos.to(tl.int64))
        if query_start_loc is not None:
            tl.store(query_start_loc, 0)
            tl.store(query_start_loc + 1, 1)
    _paged_attn_gated(
        q,
        k.to(tl.float32),
        v.to(tl.float32),
        gate + head * HEAD_DIM,
        out + head * HEAD_DIM,
        cache,
        table,
        pos,
        layer_id,
        kv_head,
        dim,
        kv_layout,
        NUM_PAGES,
        NUM_LAYERS,
        BLOCK_N,
        NUM_STAGES,
        ISSUE_V_WITH_K,
        CLAMPED_TILES,
        ROUND_INTERMEDIATES,
        BLOCK_SIZE,
        NUM_KV_HEADS,
        HEAD_DIM,
        SCALE,
    )


@triton.jit(do_not_specialize=["layer_id"])
def flagmega_main_gqa_qk_norm_rope_kv_cache(
    q_raw, k_raw, v_raw, q_weight, k_weight, cosine, sine,
    cache, seq_lens, slot_mapping, table, q_prepared, layer_id,
    NUM_PAGES: tl.constexpr, NUM_LAYERS: tl.constexpr, ROUND_INTERMEDIATES: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr = 24, NUM_KV_HEADS: tl.constexpr = 4,
    HEAD_DIM: tl.constexpr = 256, ROTARY_DIM: tl.constexpr = 64, BLOCK_SIZE: tl.constexpr = 256,
    SCALE: tl.constexpr = 0.0625, EPSILON: tl.constexpr = 1e-6,
):
    vec_layout: tl.constexpr = tle.gpu.BlockEncoding([HEAD_DIM // 32], [32], [1], [0])
    dim = tle.gpu.set_layout(tl.arange(0, HEAD_DIM), vec_layout)
    head = tl.program_id(0)
    if head < NUM_Q_HEADS:
        q = _norm_rope(
            q_raw + head * HEAD_DIM, q_weight, cosine, sine, dim, ROUND_INTERMEDIATES, HEAD_DIM, ROTARY_DIM, EPSILON
        )
        tl.store(q_prepared + head * HEAD_DIM + dim, q)
    else:
        kv_head = head - NUM_Q_HEADS
        pos = tl.load(seq_lens)
        k = _norm_rope(
            k_raw + kv_head * HEAD_DIM, k_weight, cosine, sine, dim, ROUND_INTERMEDIATES, HEAD_DIM, ROTARY_DIM, EPSILON
        )
        v = tl.load(v_raw + kv_head * HEAD_DIM + dim)
        offset = _current_key_offset(
            table, pos, layer_id, kv_head, dim, NUM_PAGES, NUM_LAYERS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM
        )
        tl.store(cache + offset, k)
        tl.store(cache + offset + BLOCK_SIZE * NUM_KV_HEADS * HEAD_DIM, v)
        if kv_head == 0:
            tl.store(slot_mapping, pos.to(tl.int64))


@triton.jit(do_not_specialize=["layer_id"])
def flagmega_main_gqa_paged_attn_gated(
    q_prepared, gate, cache, seq_lens, table, out, layer_id,
    NUM_PAGES: tl.constexpr, NUM_LAYERS: tl.constexpr, BLOCK_N: tl.constexpr,
    NUM_WARPS: tl.constexpr, NUM_STAGES: tl.constexpr, ISSUE_V_WITH_K: tl.constexpr,
    CLAMPED_TILES: tl.constexpr, ROUND_INTERMEDIATES: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr = 24, NUM_KV_HEADS: tl.constexpr = 4,
    HEAD_DIM: tl.constexpr = 256, ROTARY_DIM: tl.constexpr = 64, BLOCK_SIZE: tl.constexpr = 256,
    SCALE: tl.constexpr = 0.0625, EPSILON: tl.constexpr = 1e-6,
):
    kv_layout: tl.constexpr = tle.gpu.BlockEncoding([1, HEAD_DIM // 32], [1, 32], [NUM_WARPS, 1], [1, 0])
    vec_layout: tl.constexpr = tle.gpu.SlicedEncoding(0, kv_layout)
    dim = tle.gpu.set_layout(tl.arange(0, HEAD_DIM), vec_layout)
    head = tl.program_id(0)
    kv_head = head // (NUM_Q_HEADS // NUM_KV_HEADS)
    pos = tl.load(seq_lens)
    q = tl.load(q_prepared + head * HEAD_DIM + dim).to(tl.float32)
    offset = _current_key_offset(
        table, pos, layer_id, kv_head, dim, NUM_PAGES, NUM_LAYERS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM
    )
    k = tl.load(cache + offset).to(tl.float32)
    v = tl.load(cache + offset + BLOCK_SIZE * NUM_KV_HEADS * HEAD_DIM).to(tl.float32)
    _paged_attn_gated(
        q, k, v, gate + head * HEAD_DIM, out + head * HEAD_DIM, cache, table, pos, layer_id,
        kv_head, dim, kv_layout, NUM_PAGES, NUM_LAYERS, BLOCK_N, NUM_STAGES,
        ISSUE_V_WITH_K, CLAMPED_TILES, ROUND_INTERMEDIATES, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM, SCALE,
    )


@triton.jit
def _norm_rope_hoisted(source, weight, partner_weight, cosine, sine, dim, active,
                       ROUND_INTERMEDIATES: tl.constexpr, HEAD_DIM: tl.constexpr,
                       ROTARY_DIM: tl.constexpr, EPSILON: tl.constexpr):
    x = tl.load(source + dim, active, 0).to(tl.float32)
    partner = tl.load(source + (dim ^ (ROTARY_DIM // 2)), active & (dim < ROTARY_DIM), 0, cache_modifier=".ca").to(
        tl.float32
    )
    inv_rms = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / HEAD_DIM) + EPSILON)
    norm = x * inv_rms * weight
    partner = partner * inv_rms * partner_weight
    if ROUND_INTERMEDIATES:
        norm = norm.to(tl.bfloat16).to(tl.float32)
        partner = partner.to(tl.bfloat16).to(tl.float32)
    rotated = tl.where(dim < ROTARY_DIM // 2, -partner, partner)
    rotary = libdevice.mul_rn(norm, cosine) + libdevice.mul_rn(rotated, sine)
    result = tl.where(dim < ROTARY_DIM, rotary, norm)
    if ROUND_INTERMEDIATES:
        result = result.to(tl.bfloat16).to(tl.float32)
    return result


@triton.jit
def _gqa_score(q, key, valid, SCALE: tl.constexpr):
    score = tl.sum(q.to(tl.float32)[None, :] * key, axis=1) * SCALE
    return tl.where(valid, score, -float("inf"))


@triton.jit
def _online_update_step(state, score, value):
    maximum, denominator, accumulator = state
    log2e: tl.constexpr = 1.4426950408889634
    new_max = tl.maximum(maximum, score)
    safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
    alpha = tl.exp2((maximum - safe_max) * log2e)
    prob = tl.exp2((score - safe_max) * log2e)
    return (new_max, denominator * alpha + prob,
            accumulator * alpha[:, None] + prob[:, None] * value)


@triton.jit
def _epilogue_store(state, gate, out, dim, ROUND_INTERMEDIATES: tl.constexpr):
    maximum, denominator, accumulator = state
    final_max = tl.max(maximum, axis=0)
    weights = tl.exp2((maximum - final_max) * 1.4426950408889634)
    attn = tl.sum(accumulator * weights[:, None], axis=0) / tl.sum(denominator * weights, axis=0)
    sigmoid = tl.sigmoid(tl.load(gate + dim).to(tl.float32))
    if ROUND_INTERMEDIATES:
        attn = attn.to(tl.bfloat16).to(tl.float32)
        sigmoid = sigmoid.to(tl.bfloat16).to(tl.float32)
    tl.store(out + dim, attn * sigmoid)


@triton.jit
def _prepare_query_tile(
    q_raw, q_weight, cosine, sine, dim, row_base, q_head_base,
    ROWS: tl.constexpr, ROWS_PER_CTA: tl.constexpr, HEADS_PER_CTA: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, ROTARY_DIM: tl.constexpr,
    EPSILON: tl.constexpr, ROUND_INTERMEDIATES: tl.constexpr, Q_IN_BF16: tl.constexpr,
):
    q_scale = tl.load(q_weight + dim)
    q_partner_scale = tl.load(q_weight + (dim ^ (ROTARY_DIM // 2)), dim < ROTARY_DIM, 0)
    queries = ()
    for r in tl.static_range(ROWS_PER_CTA):
        t = row_base + r
        active = t < ROWS
        cos = tl.load(cosine + t * ROTARY_DIM + dim, active & (dim < ROTARY_DIM), 0)
        sin = tl.load(sine + t * ROTARY_DIM + dim, active & (dim < ROTARY_DIM), 0)
        for h in tl.static_range(HEADS_PER_CTA):
            offset = (t * NUM_Q_HEADS + q_head_base + h) * HEAD_DIM
            q = _norm_rope_hoisted(q_raw + offset, q_scale, q_partner_scale, cos, sin,
                                   dim, active, ROUND_INTERMEDIATES, HEAD_DIM, ROTARY_DIM, EPSILON)
            if Q_IN_BF16 and ROUND_INTERMEDIATES:
                q = q.to(tl.bfloat16)
            queries += (q,)
    return queries


@triton.jit(do_not_specialize=["layer_id"])
def flagmega_main_gqa_decode_attn_fused_m(
    q_raw, gate, k_raw, v_raw, q_weight, k_weight, cosine, sine,
    cache, seq_lens, slot_mapping, table, out, layer_id,
    NUM_PAGES: tl.constexpr, NUM_LAYERS: tl.constexpr, ROWS: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr, ROWS_PER_CTA: tl.constexpr, NUM_WARPS: tl.constexpr,
    KV_UNROLL: tl.constexpr, NUM_STAGES: tl.constexpr, ISSUE_V_WITH_K: tl.constexpr,
    Q_IN_BF16: tl.constexpr, CLAMPED_TILES: tl.constexpr, ROUND_INTERMEDIATES: tl.constexpr,
    query_start_loc=None,
    NUM_Q_HEADS: tl.constexpr = 24, NUM_KV_HEADS: tl.constexpr = 4,
    HEAD_DIM: tl.constexpr = 256, ROTARY_DIM: tl.constexpr = 64, BLOCK_SIZE: tl.constexpr = 256,
    SCALE: tl.constexpr = 0.0625, EPSILON: tl.constexpr = 1e-6,
):
    Q_TILE: tl.constexpr = HEADS_PER_CTA * ROWS_PER_CTA
    BLOCK_N: tl.constexpr = NUM_WARPS * KV_UNROLL
    KV_STRIDE: tl.constexpr = NUM_KV_HEADS * HEAD_DIM
    VALUE_STRIDE: tl.constexpr = BLOCK_SIZE * KV_STRIDE
    tl.static_assert(ROWS >= 2)
    tl.static_assert((NUM_Q_HEADS // NUM_KV_HEADS) % HEADS_PER_CTA == 0 and Q_TILE >= 1 and Q_TILE <= 6)
    tl.static_assert(BLOCK_SIZE % BLOCK_N == 0)
    kv_layout: tl.constexpr = tle.gpu.BlockEncoding([1, HEAD_DIM // 32], [1, 32], [NUM_WARPS, 1], [1, 0])
    vec_layout: tl.constexpr = tle.gpu.SlicedEncoding(0, kv_layout)
    row_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, kv_layout)
    dim = tle.gpu.set_layout(tl.arange(0, HEAD_DIM), vec_layout)
    warp_row = tle.gpu.set_layout(tl.arange(0, NUM_WARPS), row_layout)
    q_head_base = tl.program_id(0) * HEADS_PER_CTA
    kv_head = q_head_base // (NUM_Q_HEADS // NUM_KV_HEADS)
    row_base = tl.program_id(1) * ROWS_PER_CTA
    pos = tl.load(seq_lens)
    if (q_head_base == 0) & (row_base == 0):
        tl.store(slot_mapping, pos.to(tl.int64))
        if query_start_loc is not None:
            tl.store(query_start_loc, 0)
            tl.store(query_start_loc + 1, ROWS)

    queries = _prepare_query_tile(
        q_raw, q_weight, cosine, sine, dim, row_base, q_head_base,
        ROWS, ROWS_PER_CTA, HEADS_PER_CTA, NUM_Q_HEADS, HEAD_DIM, ROTARY_DIM,
        EPSILON, ROUND_INTERMEDIATES, Q_IN_BF16,
    )

    empty_max = tle.gpu.set_layout(tl.full((NUM_WARPS,), -float("inf"), tl.float32), row_layout)
    empty_sum = tle.gpu.set_layout(tl.full((NUM_WARPS,), 0.0, tl.float32), row_layout)
    empty_acc = tle.gpu.set_layout(tl.full((NUM_WARPS, HEAD_DIM), 0.0, tl.float32), kv_layout)
    states = ()
    for _i in tl.static_range(Q_TILE):
        states += ((empty_max, empty_sum, empty_acc),)

    # Every tile reads the new rows from the input. Only its first head group
    # writes its row tile to the cache, so no CTA depends on another CTA's stores.
    k_scale = tl.load(k_weight + dim)
    k_partner_scale = tl.load(k_weight + (dim ^ (ROTARY_DIM // 2)), dim < ROTARY_DIM, 0)
    for s in tl.static_range(ROWS):
        if s < row_base + ROWS_PER_CTA:
            cos = tl.load(cosine + s * ROTARY_DIM + dim, dim < ROTARY_DIM, 0)
            sin = tl.load(sine + s * ROTARY_DIM + dim, dim < ROTARY_DIM, 0)
            offset = (s * NUM_KV_HEADS + kv_head) * HEAD_DIM
            k = _norm_rope_hoisted(
                k_raw + offset,
                k_scale,
                k_partner_scale,
                cos,
                sin,
                dim,
                True,
                ROUND_INTERMEDIATES,
                HEAD_DIM,
                ROTARY_DIM,
                EPSILON,
            ).to(cache.dtype.element_ty)
            v = tl.load(v_raw + offset + dim).to(cache.dtype.element_ty)
            if (q_head_base % (NUM_Q_HEADS // NUM_KV_HEADS) == 0) & (s >= row_base):
                kv_offset = _current_key_offset(
                    table, pos + s, layer_id, kv_head, dim, NUM_PAGES, NUM_LAYERS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM
                )
                tl.store(cache + kv_offset, k)
                tl.store(cache + kv_offset + VALUE_STRIDE, v)

            updated = ()
            for i in tl.static_range(Q_TILE):
                t = row_base + i // HEADS_PER_CTA
                score = _gqa_score(
                    queries[i], k.to(tl.float32)[None, :], (warp_row == 0) & (s <= t) & (t < ROWS), SCALE
                )
                updated += (_online_update_step(states[i], score, v.to(tl.float32)[None, :]),)
            states = updated

    for start in tl.range(0, pos, BLOCK_N, num_stages=NUM_STAGES):
        page = _page_base(table, start // BLOCK_SIZE, layer_id, NUM_PAGES, NUM_LAYERS, BLOCK_SIZE, KV_STRIDE)
        for u in tl.static_range(KV_UNROLL):
            index = start + u * NUM_WARPS + warp_row
            valid = index < pos
            if CLAMPED_TILES:
                token = tl.minimum(index, pos - 1) % BLOCK_SIZE
                mask = True
            else:
                token = start % BLOCK_SIZE + u * NUM_WARPS + warp_row
                mask = valid[:, None]
            key = cache + page + (token * KV_STRIDE)[:, None] + (kv_head * HEAD_DIM + dim)[None, :]
            k_tile = tl.load(key, mask, 0).to(tl.float32)
            if ISSUE_V_WITH_K:
                v_tile = tl.load(key + VALUE_STRIDE, mask, 0)
            scores = ()
            for i in tl.static_range(Q_TILE):
                scores += (_gqa_score(queries[i], k_tile, valid, SCALE),)
            if not ISSUE_V_WITH_K:
                v_tile = tl.load(key + VALUE_STRIDE, mask, 0)
            updated = ()
            for i in tl.static_range(Q_TILE):
                updated += (_online_update_step(states[i], scores[i], v_tile.to(tl.float32)),)
            states = updated

    for i in tl.static_range(Q_TILE):
        t = row_base + i // HEADS_PER_CTA
        if t < ROWS:
            offset = (t * NUM_Q_HEADS + q_head_base + i % HEADS_PER_CTA) * HEAD_DIM
            _epilogue_store(states[i], gate + offset, out + offset, dim, ROUND_INTERMEDIATES)


@triton.jit
def flagmega_main_gqa_advance_seq(seq_lens, ROWS: tl.constexpr = 1):
    tl.store(seq_lens, tl.load(seq_lens) + ROWS)


def launch_decode_layer(
    q, gate, k, v, q_weight, k_weight, cosine, sine, cache, seq_lens, slot_mapping,
    table, out, layer_id, *, round_intermediates=True, advance_sequence=False,
    config=DEFAULT_CONFIG, q_workspace=None, query_start_loc=None,
):
    """Enqueue one layer on the active stream with the paged cache ABI.

    The cache is contiguous [page, layer, K/V, token, KV head, dimension].
    Q, gate, and output are contiguous [1, 24, 256]; current K/V are
    [1, 4, 256]. All activation storage uses the same dtype. The two-launch
    variant requires a Q-shaped workspace on the same device.
    """
    shape = (cache.shape[0], cache.shape[1])
    _, query_heads, head_dim = q.shape
    kv_heads = k.shape[1]
    geometry = (query_heads, kv_heads, head_dim, cosine.shape[-1], cache.shape[3], head_dim ** -0.5)
    options = {
        "BLOCK_N": config.block_n,
        "NUM_WARPS": config.num_warps,
        "NUM_STAGES": config.num_stages,
        "ISSUE_V_WITH_K": config.issue_v_with_k,
        "CLAMPED_TILES": config.clamped_tiles,
        "ROUND_INTERMEDIATES": round_intermediates,
        "num_warps": config.num_warps,
        "num_stages": config.num_stages,
        "maxnreg": config.maxnreg,
    }
    if config.variant == "1launch":
        dimensions = dict(
            zip(
                ("NUM_Q_HEADS", "NUM_KV_HEADS", "HEAD_DIM", "ROTARY_DIM", "BLOCK_SIZE", "SCALE"), geometry, strict=False
            )
        )
        kernels = (flagmega_main_gqa_decode_attn_fused[(query_heads,)](
            q, gate, k, v, q_weight, k_weight, cosine, sine, cache, seq_lens,
            slot_mapping, table, out, layer_id, *shape, query_start_loc=query_start_loc, **dimensions, **options,
        ),)
    elif config.variant == "2launch" and q_workspace is not None:
        dimensions = dict(
            zip(
                ("NUM_Q_HEADS", "NUM_KV_HEADS", "HEAD_DIM", "ROTARY_DIM", "BLOCK_SIZE", "SCALE"), geometry, strict=False
            )
        )
        prep = flagmega_main_gqa_qk_norm_rope_kv_cache[(query_heads + kv_heads,)](
            q, k, v, q_weight, k_weight, cosine, sine, cache, seq_lens, slot_mapping,
            table, q_workspace, layer_id, *shape, round_intermediates, num_warps=1, **dimensions,
        )
        attn = flagmega_main_gqa_paged_attn_gated[(query_heads,)](
            q_workspace, gate, cache, seq_lens, table, out, layer_id, *shape, **dimensions, **options,
        )
        kernels = (prep, attn)
    else:
        raise ValueError("expected 1launch or 2launch with a Q workspace")
    if advance_sequence:
        kernels += (flagmega_main_gqa_advance_seq[(1,)](seq_lens, num_warps=1),)
    return kernels


def launch_decode_layer_m(
    q, gate, k, v, q_weight, k_weight, cosine, sine, cache, seq_lens, slot_mapping,
    table, out, layer_id, *, round_intermediates=True, advance_sequence=False,
    config: MultiRowDecodeConfig | None = None, query_start_loc=None,
):
    """Enqueue one multi-row layer using the same paged-cache ABI as decode-1."""
    rows, query_heads, head_dim = q.shape
    kv_heads, block_size = k.shape[1], cache.shape[3]
    if rows < 2:
        raise ValueError("multi-row GQA requires at least two rows")
    if config is None:
        config = multirow_config(rows, query_heads, kv_heads, head_dim, block_size)
    grid = (query_heads // config.heads_per_cta, triton.cdiv(rows, config.rows_per_cta))
    kernel = flagmega_main_gqa_decode_attn_fused_m[grid](
        q, gate, k, v, q_weight, k_weight, cosine, sine, cache, seq_lens, slot_mapping, table, out,
        layer_id, *cache.shape[:2], rows, config.heads_per_cta, config.rows_per_cta, config.num_warps,
        config.kv_unroll, config.num_stages, config.issue_v_with_k, config.q_in_bf16,
        config.clamped_tiles, round_intermediates, query_start_loc,
        query_heads, kv_heads, head_dim, cosine.shape[-1], block_size, head_dim ** -0.5,
        num_warps=config.num_warps, num_stages=config.num_stages, maxnreg=config.maxnreg,
    )
    if advance_sequence:
        return kernel, flagmega_main_gqa_advance_seq[(1,)](seq_lens, rows, num_warps=1)
    return (kernel,)
