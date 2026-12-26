# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NeoX RoPE, committed ring writes and split-KV grouped-query attention."""

import triton as tr
import triton.language as tl
from triton.language.extra import libdevice

from .gemm_m8 import _add_dot_fragment


@tr.jit
def commit_bounds(words, bounds, rows: tl.constexpr):
    tl.store(bounds, tl.load(words + 1))
    tl.store(bounds + 1, tl.load(words) + rows)


@tr.jit
def qk_norm_rope_ring_write(
    QKV, QNorm, KNorm, Freq, Position, Q, K, V,
    CAP: tl.constexpr, HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr,
    COMMIT: tl.constexpr, EPS: tl.constexpr = 1e-6, DEVICE_POSITION: tl.constexpr = False,
):
    t = tl.program_id(0)
    head = tl.program_id(1)
    d = tl.arange(0, D // 2)
    pos = tl.load(Position) + t if not COMMIT or DEVICE_POSITION else Position + t
    if COMMIT:
        q_heads: tl.constexpr = 0
    else:
        q_heads: tl.constexpr = HQ
    src = QKV + (t * (q_heads + 2 * HK) + head) * D
    lo = tl.load(src + d).to(tl.float32)
    hi = tl.load(src + d + D // 2).to(tl.float32)
    scale = tl.rsqrt(tl.sum(lo * lo + hi * hi, 0) / D + EPS)
    angle = pos.to(tl.float32) * tl.load(Freq + d)
    cos = libdevice.cos(angle)
    sin = libdevice.sin(angle)
    if not COMMIT and head < HQ:
        a = lo * scale * tl.load(QNorm + d).to(tl.float32)
        b = hi * scale * tl.load(QNorm + d + D // 2).to(tl.float32)
        dst = Q + (t * HQ + head) * D
        tl.store(dst + d, a * cos - b * sin)
        tl.store(dst + d + D // 2, b * cos + a * sin)
    else:
        cell = pos % CAP if COMMIT else t
        dst = K + (cell * HK + head - q_heads) * D
        src_v = src + HK * D
        dst_v = V + (cell * HK + head - q_heads) * D
        a = lo * scale * tl.load(KNorm + d).to(tl.float32)
        b = hi * scale * tl.load(KNorm + d + D // 2).to(tl.float32)
        tl.store(dst + d, a * cos - b * sin)
        tl.store(dst + d + D // 2, b * cos + a * sin)
        tl.store(dst_v + d, tl.load(src_v + d))
        tl.store(dst_v + d + D // 2, tl.load(src_v + d + D // 2))


@tr.jit
def _dot_fp16_pair(a, b):
    ah = a.to(tl.float16)
    bh = b.to(tl.float16)
    al = (a - ah.to(tl.float32)).to(tl.float16)
    bl = (b - bh.to(tl.float32)).to(tl.float16)
    residual = _add_dot_fragment(tl.dot(al, bh), tl.dot(ah, bl))
    return _add_dot_fragment(tl.dot(ah, bh), residual)


@tr.jit
def _dot_fp16_rhs(a, b):
    ah = a.to(tl.float16)
    al = (a - ah.to(tl.float32)).to(tl.float16)
    return _add_dot_fragment(tl.dot(ah, b), tl.dot(al, b))


@tr.jit
def _attend_tile(q, k, v, seq, valid, query_pos, W: tl.constexpr, D: tl.constexpr, DRAFT: tl.constexpr):
    score = _dot_fp16_pair(q, k) if DRAFT else _dot_fp16_rhs(q, k)
    score *= 1.4426950408889634 * D ** -0.5
    allowed = valid[None, :] & (seq[None, :] <= query_pos[:, None])
    allowed &= seq[None, :] >= query_pos[:, None] - W + 1
    score = tl.where(allowed, score, -float("inf"))
    max_score = tl.max(score, 1)
    shift = tl.where(max_score == -float("inf"), 0.0, max_score)
    p = tl.exp2(score - shift[:, None])
    acc = _dot_fp16_pair(p, v) if DRAFT else _dot_fp16_rhs(p, v)
    return acc, max_score, tl.sum(p, 1)


@tr.jit
def _attention_split(
    Q, K, V, DraftK, DraftV, Position, Bounds, Partial, Stats,
    CAP: tl.constexpr, W: tl.constexpr, HQ: tl.constexpr, HK: tl.constexpr,
    D: tl.constexpr, TILE: tl.constexpr, SPLITS: tl.constexpr, BM: tl.constexpr,
):
    split = tl.program_id(0)
    kv = tl.program_id(1)
    qt = tl.program_id(2)
    g: tl.constexpr = HQ // HK
    m = qt * BM + tl.arange(0, BM)
    qrow = m // g
    qhead = kv * g + m % g
    pos = tl.load(Position)
    first = tl.load(Bounds)
    end = tl.load(Bounds + 1)
    base = tl.maximum(tl.minimum(first, pos), pos - W + 1)
    offset = base + split * TILE
    d = tl.arange(0, D)
    max_score = tl.full((BM,), -float("inf"), tl.float32)
    den = tl.full((BM,), 0.0, tl.float32)
    acc = tl.zeros((BM, D), tl.float32)
    if split == SPLITS - 1:
        local = tl.arange(0, 16)
        q = tl.load(Q + (qrow[:, None] * HQ + qhead[:, None]) * D + d[None, :])
        idx = (local * HK + kv) * D
        k = tl.load(DraftK + idx[None, :] + d[:, None], local[None, :] < 8, 0)
        v = tl.load(DraftV + idx[:, None] + d[None, :], local[:, None] < 8, 0)
        acc, max_score, den = _attend_tile(q, k, v, pos + local, local < 8, pos + qrow, W, D, True)
    elif offset < tl.minimum(end, pos):
        seq = offset + tl.arange(0, TILE)
        cell = seq % CAP
        past = (seq >= first) & (seq < tl.minimum(end, pos))
        q = tl.load(Q + (qrow[:, None] * HQ + qhead[:, None]) * D + d[None, :])
        idx = (cell * HK + kv) * D
        k = tl.load(K + idx[None, :] + d[:, None], past[None, :], 0)
        v = tl.load(V + idx[:, None] + d[None, :], past[:, None], 0)
        acc, max_score, den = _attend_tile(q, k, v, seq, past, pos + qrow, W, D, False)
    row = qrow * HQ + qhead
    tl.store(Partial + (row[:, None] * SPLITS + split) * D + d[None, :], acc)
    tl.store(Stats + row * (2 * SPLITS) + split, max_score)
    tl.store(Stats + row * (2 * SPLITS) + SPLITS + split, den)


@tr.jit
def _attention_merge(Partial, Stats, Out, SPLITS: tl.constexpr, BLOCK: tl.constexpr, D: tl.constexpr):
    row = tl.program_id(0)
    s = tl.arange(0, BLOCK)
    d = tl.arange(0, D)
    score = tl.load(Stats + row * (2 * SPLITS) + s, s < SPLITS, -float("inf"))
    den = tl.load(Stats + row * (2 * SPLITS) + SPLITS + s, s < SPLITS, 0)
    shift = tl.exp2(score - tl.max(score, 0))
    normalization = tl.sum(shift * den, 0)
    acc = tl.load(Partial + (row * SPLITS + s[:, None]) * D + d[None, :], s[:, None] < SPLITS, 0)
    tl.store(Out + row * D + d, tl.sum(acc * shift[:, None], 0) / normalization)


def swa_gqa_attn_b8(q, k, v, dk, dv, pos, bounds, partial, stats, out, *, window=2048):
    """Attend over the committed ring and the current block with a per-row causal window."""
    tile = 128
    splits = tr.cdiv(window, tile) + 1
    _attention_split[(splits, 2, 4)](
        q, k, v, dk, dv, pos, bounds, partial, stats,
        k.shape[0], window, 16, 2, 128, tile, splits, 16,
    )
    _attention_merge[(128,)](partial, stats, out, splits, tr.next_power_of_2(splits), 128)
