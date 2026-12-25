# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton-free SM120 external verification head launcher backed by precompiled cubins."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from flagmega.runtime.backends.triton.precompiled_cubins import launch_helper_kernel

if TYPE_CHECKING:
    import torch

_HEAD_SCREEN_CTAS = 216
_HEAD_SCREEN_TILE_N = 8
_HEAD_SCREEN_QUAD_TILE_N = 16
_HEAD_SCREEN_WARPS = 4
_HEAD_SCREEN_PREFETCH = False
_HEAD_SEED_CTAS = 16
_HEAD_TIGHTEN_CTAS = 32
_HEAD_REFINE_CTAS = 8


class HeadM8Workspace(NamedTuple):
    codes: torch.Tensor
    stats: torch.Tensor
    threshold: torch.Tensor
    screened_rows: torch.Tensor
    screened_count: torch.Tensor
    upper: torch.Tensor
    final_count: torch.Tensor
    result: torch.Tensor
    screened_upper: torch.Tensor
    block_best_row: torch.Tensor
    seed_best_value: torch.Tensor
    seed_best_row: torch.Tensor
    partial_value: torch.Tensor
    partial_row: torch.Tensor
    partial_count: torch.Tensor


def head_plane_views(packed):
    """View the existing dp4a_3_3_2 byte stream as its five word planes."""
    import torch

    if packed.ndim != 2 or packed.dtype != torch.uint8 or packed.shape[1] % 32 or not packed.is_contiguous():
        raise ValueError("expected contiguous UINT8 storage with complete 32-code blocks")
    blocks = packed.numel() // 32
    return packed.view(-1).view(torch.int32).split((2 * blocks, blocks, blocks, 2 * blocks, 2 * blocks))


def head_m8_workspace(x, n):
    """Allocate graph-capture-safe scratch, with room for every candidate on ties."""
    import torch

    k = x.shape[1]
    return HeadM8Workspace(
        codes=torch.empty((k // 1024, 8, 2, 32, 4), dtype=torch.int32, device=x.device),
        stats=torch.empty((5, k // 1024, 2, 32, 4), dtype=torch.float32, device=x.device),
        threshold=torch.empty(8, dtype=torch.float32, device=x.device),
        screened_rows=torch.empty((8, n), dtype=torch.int32, device=x.device),
        screened_count=torch.empty(8, dtype=torch.int32, device=x.device),
        upper=torch.empty((8, n), dtype=torch.float32, device=x.device),
        final_count=torch.empty(8, dtype=torch.int32, device=x.device),
        result=torch.empty(8, dtype=torch.int32, device=x.device),
        screened_upper=torch.empty((8, n), dtype=torch.float16, device=x.device),
        block_best_row=torch.empty((8, _HEAD_SCREEN_CTAS), dtype=torch.int32, device=x.device),
        seed_best_value=torch.empty(8, dtype=torch.float32, device=x.device),
        seed_best_row=torch.empty(8, dtype=torch.int32, device=x.device),
        partial_value=torch.empty((8, _HEAD_SEED_CTAS), dtype=torch.float32, device=x.device),
        partial_row=torch.empty((8, _HEAD_SEED_CTAS), dtype=torch.int32, device=x.device),
        partial_count=torch.empty((8, _HEAD_REFINE_CTAS), dtype=torch.int32, device=x.device),
    )


def _load_head_kernel(name: str):
    def _loader():
        from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120 import verify_dense_m8

        return getattr(verify_dense_m8, name)

    return _loader


def launch_screened_head_m8(x, planes, weight_scales, seeds, scratch, *, result_out=None):
    """Run the lossless screened head via precompiled direct cubins if bundled, else Triton."""
    n, groups = weight_scales.shape
    k = groups * 32
    seed_count = 0 if seeds is None else seeds.shape[1]
    tokens = x.shape[0]
    if x.shape != (tokens, k) or not 1 <= tokens <= 8 or k % 1024 or not 0 <= seed_count <= 256:
        raise ValueError("expected x[T, K] for 1–8 tokens and K divisible by 1024, with up to 256 seeds per row")
    if seeds is not None and seeds.shape[0] != tokens:
        raise ValueError("expected one seed list per active token")
    device = x.device
    launch_helper_kernel(
        "verify_dense_m8.prep_x_q8_m8",
        _load_head_kernel("prep_x_q8_m8"),
        (k // 128,),
        (x, scratch.codes, scratch.stats, scratch.screened_count, k, tokens),
        {"num_warps": 8, "enable_fp_fusion": False},
        device=device,
    )
    prefetch = _HEAD_SCREEN_PREFETCH and all(t.data_ptr() % 16 == 0 for t in (*planes[:3], weight_scales))
    x_aligned = x.data_ptr() % 16 == 0
    quad_only = tokens <= 4
    screen_tile = _HEAD_SCREEN_QUAD_TILE_N if quad_only else _HEAD_SCREEN_TILE_N
    launch_helper_kernel(
        "verify_dense_m8.screen4_dp4a_m8",
        _load_head_kernel("screen4_dp4a_m8"),
        (_HEAD_SCREEN_CTAS,),
        (
            scratch.codes, scratch.stats, *planes[:3], weight_scales,
            scratch.screened_upper, scratch.block_best_row,
            n, k, _HEAD_SCREEN_CTAS, screen_tile, prefetch,
            _HEAD_SCREEN_WARPS, quad_only,
        ),
        {"num_warps": _HEAD_SCREEN_WARPS},
        device=device,
    )
    stride = seed_ctas = _HEAD_SEED_CTAS
    launch_helper_kernel(
        "verify_dense_m8.preseed_exact_m8",
        _load_head_kernel("preseed_exact_m8"),
        (seed_ctas, tokens),
        (
            x, *planes, weight_scales, scratch.block_best_row, seeds,
            scratch.partial_value, scratch.partial_row,
            n, k, _HEAD_SCREEN_CTAS, seed_count, seed_ctas, stride, x_aligned,
        ),
        {"num_warps": 8},
        device=device,
    )
    launch_helper_kernel(
        "verify_dense_m8.reduce_head_seed_m8",
        _load_head_kernel("reduce_head_seed_m8"),
        (tokens,),
        (
            scratch.partial_value, scratch.partial_row, scratch.threshold,
            scratch.seed_best_value, scratch.seed_best_row, seed_ctas, stride,
        ),
        {"num_warps": 1},
        device=device,
    )
    launch_helper_kernel(
        "verify_dense_m8.compact_screen4_m8",
        _load_head_kernel("compact_screen4_m8"),
        ((n + 1023) // 1024, tokens),
        (scratch.screened_upper, scratch.threshold, scratch.screened_rows, scratch.screened_count, n, 1024),
        {},
        device=device,
    )
    launch_helper_kernel(
        "verify_dense_m8.tighten6_from4_dp4a_m8",
        _load_head_kernel("tighten6_from4_dp4a_m8"),
        (_HEAD_TIGHTEN_CTAS, tokens),
        (
            scratch.codes, scratch.stats, *planes[:4], weight_scales,
            scratch.screened_rows, scratch.screened_count, scratch.upper, scratch.threshold,
            n, k, _HEAD_TIGHTEN_CTAS,
        ),
        {"num_warps": 8},
        device=device,
    )
    launch_helper_kernel(
        "verify_dense_m8.exact_refine_argmax_m8",
        _load_head_kernel("exact_refine_argmax_m8"),
        (_HEAD_REFINE_CTAS, tokens),
        (
            x, *planes, weight_scales, scratch.screened_rows, scratch.screened_count,
            scratch.upper, scratch.threshold,
            scratch.partial_value, scratch.partial_row, scratch.partial_count,
            n, k, _HEAD_REFINE_CTAS, stride, x_aligned,
        ),
        {},
        device=device,
    )
    result = scratch.result if result_out is None else result_out
    launch_helper_kernel(
        "verify_dense_m8.reduce_head_result_m8",
        _load_head_kernel("reduce_head_result_m8"),
        (tokens,),
        (
            scratch.partial_value, scratch.partial_row, scratch.partial_count,
            scratch.seed_best_value, scratch.seed_best_row,
            scratch.final_count, result, _HEAD_REFINE_CTAS, stride,
        ),
        {"num_warps": 1},
        device=device,
    )
    return result


def materialize_verify_logits(x, planes, scales, out):
    """Evaluate one row via precompiled direct cubin if bundled, else Triton."""
    n, groups = scales.shape
    launch_helper_kernel(
        "verify_dense_m8._materialize_head_logits",
        _load_head_kernel("_materialize_head_logits"),
        ((n + 7) // 8,),
        (x, *planes, scales, out, n, groups * 32),
        {"num_warps": 8},
        device=x.device,
    )


__all__ = [
    "HeadM8Workspace",
    "head_m8_workspace",
    "head_plane_views",
    "launch_screened_head_m8",
    "materialize_verify_logits",
]
