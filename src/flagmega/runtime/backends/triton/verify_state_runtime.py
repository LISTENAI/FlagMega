# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton-free runtime helpers for SM120 transactional verify state."""

from __future__ import annotations

from math import prod

import torch

from flagmega.ir.schemas.states.speculative_verify import VERIFY_TRACE_LAYOUT, verify_trace_layout
from flagmega.runtime.backends.triton.precompiled_cubins import launch_helper_kernel


class VerifyTraceArena:
    """One reusable allocation for the raw conv inputs and rank-one updates."""

    layout = {name: (shape, getattr(torch, dtype)) for name, (shape, dtype) in VERIFY_TRACE_LAYOUT.items()}

    def __init__(self, device=None, *, storage=None, ple_output=False, tokens=8, ple_ring=False):
        offset = 0
        slices = {}
        self.tokens = tokens
        self.ple_ring = ple_ring
        layout = verify_trace_layout(VERIFY_TRACE_LAYOUT, tokens)
        for name, (shape, dtype_name) in layout.items():
            dtype = getattr(torch, dtype_name)
            if name == "ple_trace" and ple_output:
                shape = (9 if ple_ring else max(9, tokens), 8192)
            offset = ((offset + 255) // 256) * 256
            size = prod(shape) * dtype.itemsize
            slices[name] = (offset, size, shape, dtype)
            offset += size
            if name == "gdn_trace_decay":
                # The pending counts occupy a private plane after the ABI-visible
                # decays. Match their layer stride so a compiled call receiving
                # a layer slice can access its own marker with the same offset.
                slices["gdn_pending_keep"] = (offset, size, shape, dtype)
                offset += size
        if storage is None:
            storage = torch.empty(offset, dtype=torch.uint8, device=device)
        if (storage.dtype != torch.uint8 or storage.ndim != 1 or not storage.is_contiguous()
                or storage.storage_offset() % 256 or storage.numel() < offset):
            raise ValueError("arena storage must be an aligned contiguous uint8 buffer of sufficient size")
        self.buffer = storage[:offset]
        for name, (start, size, shape, dtype) in slices.items():
            setattr(self, name, storage.narrow(0, start, size).view(dtype).view(shape))
        self.gdn_pending_keep = self.gdn_pending_keep[:, 0]
        self.gdn_pending_keep.zero_()
        if ple_output:
            self.ple_output = self.ple_trace[:9]
            self.ple_trace = self.ple_trace[:tokens]


_INDEX_INV_FREQ_CACHE: dict[tuple[int, float, str], torch.Tensor] = {}


def _history_layout(history):
    if history.shape == (30, 3, 8192) and history.is_contiguous():
        return 1, 8192
    if history.shape == (30, 8192, 3) and history.is_contiguous():
        return 1, 1
    if history.shape == (30, 1024, 3, 8) and history.is_contiguous():
        return 8, 8
    raise ValueError(f"unsupported GDN conv history layout {tuple(history.shape)}")


def _index_inv_freq(rotary_half, theta, device):
    key = (int(rotary_half), float(theta), str(device))
    cached = _INDEX_INV_FREQ_CACHE.get(key)
    if cached is None:
        exponent = torch.arange(0, rotary_half, dtype=torch.float64, device="cpu") * (2.0 / (2 * rotary_half))
        cached = (1.0 / (float(theta) ** exponent)).to(dtype=torch.float32, device=device)
        _INDEX_INV_FREQ_CACHE[key] = cached
    return cached


def _load_commit_kernel():
    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.verify_state import _commit

    return _commit


def _load_flush_pending_gdn_kernel():
    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.verify_state import _flush_pending_gdn

    return _flush_pending_gdn


def verify_commit_fused_960cta(
    state, conv, ple, paged_lengths, index_cache, index_lengths, index_table, index_norm, trace, *,
    n_keep=None, n_keep_ptr=None, rotary_half=32, theta=10_000_000.0, epsilon=1e-6, pooled_ready=False,
    lazy_gdn=False,
):
    """Publish the accepted prefix via direct cubin if bundled, else Triton."""
    if n_keep_ptr is None:
        if type(n_keep) is not int or not 1 <= n_keep <= trace.tokens:
            raise ValueError(f"n_keep must be an integer in 1..{trace.tokens}")
    elif (n_keep is not None or n_keep_ptr.numel() != 1 or n_keep_ptr.dtype != torch.int32
          or n_keep_ptr.device != state.device):
        raise ValueError("n_keep_ptr must be a single int32 value on the state device")
    if lazy_gdn and n_keep_ptr is not None:
        raise ValueError("Lazy GDN commit requires a host accepted-prefix length")
    pack, row_stride = _history_layout(conv)
    inv_freq = None if pooled_ready else _index_inv_freq(rotary_half, theta, state.device)
    args = (
        state, conv, ple, paged_lengths, index_cache, index_lengths, index_table, index_norm,
        trace.gdn_conv_qkv, trace.gdn_trace_k, trace.gdn_trace_delta, trace.gdn_trace_decay,
        trace.ple_trace, trace.index_raw, trace.index_tail, trace.index_base,
        n_keep if n_keep_ptr is None else n_keep_ptr, n_keep_ptr is not None, pack, row_stride,
        rotary_half, theta, epsilon, pooled_ready, trace.tokens, trace.ple_ring, inv_freq, lazy_gdn,
    )
    return launch_helper_kernel(
        "verify_state._commit",
        _load_commit_kernel,
        (42 if lazy_gdn else 960,),
        args,
        {"num_warps": 8},
        device=state.device,
    )


def flush_pending_gdn(state, trace, keep):
    """Publish a deferred recurrent prefix via direct cubin if bundled, else Triton."""
    args = (state, trace.gdn_trace_k, trace.gdn_trace_delta, trace.gdn_trace_decay, keep, trace.tokens)
    return launch_helper_kernel(
        "verify_state._flush_pending_gdn",
        _load_flush_pending_gdn_kernel,
        (state.shape[0] * 32,),
        args,
        {"num_warps": 8},
        device=state.device,
    )


__all__ = [
    "VerifyTraceArena",
    "flush_pending_gdn",
    "verify_commit_fused_960cta",
]
