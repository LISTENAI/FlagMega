# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fused vocabulary projection/top-k and the seven-position greedy selector."""

import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .gemm_m8 import _add_dot_fragment, _weight_tile_offset


@tr.jit(do_not_specialize=["column", "old", "token"])
def publish_context_row(source, all_pred, all_succ, codes, scales, pred, succ, ids, col_of,
                        column, old, token, K: tl.constexpr, RANK: tl.constexpr):
    k = tl.arange(0, K)
    value = tl.load(source + k).to(tl.float32)
    scale = tl.div_rn(tl.max(tl.abs(value), 0), 127.0)
    inverse = tl.where(scale > 0, tl.div_rn(1.0, scale), 0.0)
    q = tl.clamp(libdevice.rint(value * inverse), -127.0, 127.0).to(tl.int8)
    tl.store(codes + _weight_tile_offset(column, k, K), q)
    tl.store(scales + column, scale)
    r = tl.arange(0, RANK)
    tl.store(pred + column * RANK + r, tl.load(all_pred + token * RANK + r))
    tl.store(succ + column * RANK + r, tl.load(all_succ + token * RANK + r))
    tl.store(ids + column, token)
    tl.store(col_of + old, -1, old >= 0)
    tl.store(col_of + token, column)


@tr.jit
def _key(score, col):
    bits = score.to(tl.uint32, bitcast=True)
    ordered = bits ^ tl.where((bits >> 31) != 0, 0xFFFFFFFF, 0x80000000)
    return (ordered.to(tl.uint64) << 32) | (0xFFFFFFFF - col.to(tl.uint32)).to(tl.uint64)


@tr.jit
def _head_tiles(X, W, XS, WS, Tokens, Partial, N: tl.constexpr, K: tl.constexpr,
                BN: tl.constexpr, TILES: tl.constexpr, BK: tl.constexpr):
    tile = tl.program_id(0)
    n = tile * BN + tl.arange(0, BN)
    m = tl.arange(0, 8)
    pair = tl.arange(0, 16)
    r = tl.arange(0, BK)
    acc = tl.zeros((BN, 16), tl.float32)
    for block in range(K // BK):
        k = block * BK + r
        x = tl.load(X + pair[None, :] * K + k[:, None], (pair[None, :] % 8) < 7, 0)
        w = tl.load(W + _weight_tile_offset(n[:, None], k[None, :], K), n[:, None] < N, 0,
                    eviction_policy="evict_first").to(tl.float16)
        acc = _add_dot_fragment(acc, tl.dot(w, x))
    hi, lo = tl.split(tl.permute(tl.reshape(acc, (BN, 2, 8)), (2, 0, 1)))
    a = tl.load(XS + m, m < 7, 0)
    b = tl.load(WS + n, n < N, 0)
    score = (hi + lo) * a[:, None] * b[None, :]
    token = tl.load(Tokens + n, n < N, -1)
    valid = tl.where(token[None, :] >= 0, score, -float("inf"))
    best = tl.topk(_key(valid, n[None, :]), 16)
    rank = tl.arange(0, 16)
    tl.store(Partial + (m[:, None] * TILES + tile) * 16 + rank[None, :], best, m[:, None] < 7)


@tr.jit
def _head_merge(Partial, Tokens, Ids, Logits, ITEMS: tl.constexpr, BLOCK: tl.constexpr):
    m = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    values = tl.load(Partial + m * ITEMS + i, i < ITEMS, 0).to(tl.uint64)
    best = tl.topk(values, 16)
    col = (0xFFFFFFFF - best.to(tl.uint32)).to(tl.int32)
    val = (best >> 32).to(tl.uint32)
    score = (val ^ tl.where((val >> 31) != 0, 0x80000000, 0xFFFFFFFF)).to(tl.float32, bitcast=True)
    token = tl.load(Tokens + col, score != -float("inf"), -1)
    rank = tl.arange(0, 16)
    tl.store(Ids + m * 16 + rank, token)
    tl.store(Logits + m * 16 + rank, score)


def draft_vocab_head_topk16(weight, wscale, tokens, planes, xscale, scratch, ids, logits):
    """Score resident INT8 weights against split FP16 activations and merge the top-16."""
    n, k = weight.shape
    tile = 128
    tiles = tr.cdiv(n, tile)
    items = tiles * 16
    block = tr.next_power_of_2(items)
    _head_tiles[(tiles,)](
        planes, weight, xscale, wscale, tokens, scratch, n, k, tile, tiles, 128, num_warps=4, num_stages=3,
    )
    _head_merge[(7,)](scratch, tokens, ids, logits, items, block, num_warps=4)


@tr.jit
def candidate_selector_walk(Anchor, Ids, Logits, Hidden, ColOf, Pred, Succ, AllPred, AllSucc, Out, OutConf=None,
                            RANK: tl.constexpr = 256):
    prev = tl.load(Anchor)
    r = tl.arange(0, RANK)
    k = tl.arange(0, 16)
    for p in range(7):
        ids = tl.load(Ids + p * 16 + k)
        logits = tl.load(Logits + p * 16 + k)
        pred_col = tl.load(ColOf + prev)
        succ_col = tl.load(ColOf + ids, ids >= 0, -1)
        pred = tl.load(Pred + pred_col * RANK + r, pred_col >= 0, 0)
        pred_all = tl.load(AllPred + prev * RANK + r, pred_col < 0, 0)
        succ = tl.load(Succ + succ_col[:, None] * RANK + r[None, :], succ_col[:, None] >= 0, 0)
        all_succ = tl.load(AllSucc + ids[:, None] * RANK + r[None, :],
                           (ids[:, None] >= 0) & (succ_col[:, None] < 0), 0)
        h = tl.load(Hidden + p * RANK + r).to(tl.float32)
        ph = (pred + pred_all).to(tl.float32) * h
        score = logits + tl.sum(ph[None, :] * (succ + all_succ).to(tl.float32), 1)
        pick = tl.argmax(score, 0, tie_break_left=True)
        prev = tl.sum(tl.where(k == pick, ids, 0), 0)
        tl.store(Out + p, prev)
        if OutConf is not None:
            # The selected score is also the maximum, so its shifted exponential is one.
            confidence = 1.0 / tl.sum(tl.exp(score - tl.max(score, 0)), 0)
            tl.store(OutConf + p, confidence)
