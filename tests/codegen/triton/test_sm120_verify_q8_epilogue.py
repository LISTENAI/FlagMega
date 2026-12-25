# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bitwise tests for the eight-row Q8_1 epilogue layout."""

import os
import subprocess
import sys

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from triton.runtime.interpreter import TensorHandle

from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120 import verify_dense_m8
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_dense_m8 import (
    _store_column_slices,
    _store_q8_1_m8,
    q6_k_q8_1_prepare_m8,
)


@triton.jit
def epilogue(x, codes, scales, K: tl.constexpr, WORDS: tl.constexpr):
    chunk = tl.program_id(0)
    token = tl.program_id(1)
    col = chunk * WORDS * 4 + tl.arange(0, WORDS) * 4
    ptr = x + token * K + col
    _store_q8_1_m8(tl.load(ptr), tl.load(ptr + 1), tl.load(ptr + 2), tl.load(ptr + 3),
                    codes, scales, token, chunk, WORDS)


@triton.jit
def split_projection(x, left, right):
    col = tl.program_id(0) * 8 + tl.arange(0, 8)
    token = tl.program_id(1)
    values = tl.load(x + token * 40 + col)
    _store_column_slices(values, token, col, (left, right), ((0, 13), (13, 40)))


def test_q8_epilogues_and_direct_split_stores_match_on_cpu():
    # Import the JIT functions in interpreter mode in a fresh process.
    subprocess.run(
        [sys.executable, __file__],
        env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )


def _roundf(value):
    # CUDA libdevice is external to the interpreter. Emulate roundf on its
    # exact FP32 inputs, preserving ties away from zero and signed zero.
    x = value.handle.data.astype(np.float64)
    rounded = np.copysign(np.floor(np.abs(x) + 0.5), x).astype(np.float32)
    return tl.tensor(TensorHandle(rounded, tl.float32), value.type)


def _compare_layouts():
    libdevice.round = _roundf
    g = torch.Generator().manual_seed(3)
    for k, words in ((2048, 8), (4096, 32)):
        x = torch.randn((8, k), generator=g)
        x[0].zero_()
        x[1, :32] = torch.linspace(-127, 127, 32)
        x[1, 1:3] = torch.tensor([0.5, -0.5])
        x[2].mul_(1e-7)
        x[3].mul_(1000)
        c0, c1 = [torch.empty((8, k // 4), dtype=torch.int32) for _ in range(2)]
        s0, s1 = [torch.empty((8, k // 32), dtype=torch.float16) for _ in range(2)]
        q6_k_q8_1_prepare_m8[(k // 128,)](x, c0, s0, k)
        epilogue[(k // (words * 4), 8)](x, c1, s1, k, words)
        assert torch.equal(c0, c1)
        assert torch.equal(s0.view(torch.int16), s1.view(torch.int16))


def _compare_split_stores():
    value = torch.randn((8, 40), generator=torch.Generator().manual_seed(25))
    left = torch.empty((8, 13))
    right = torch.empty((8, 27))
    split_projection[(5, 8)](value, left, right)
    assert torch.equal(left.view(torch.int32), value[:, :13].view(torch.int32))
    assert torch.equal(right.view(torch.int32), value[:, 13:].view(torch.int32))


@triton.jit
def _interpret_dp4a(a, b, acc):
    # The interpreter cannot execute the device instruction.
    for byte in tl.static_range(4):
        a_byte = (a >> (byte * 8)).to(tl.int8).to(tl.int32)
        b_byte = (b >> (byte * 8)).to(tl.int8).to(tl.int32)
        acc += a_byte * b_byte
    return acc


def _rint(value):
    return tl.tensor(TensorHandle(np.rint(value.handle.data), tl.float32), value.type)


def _compare_hc8_row_pairs():
    libdevice.rint = _rint
    # A layout conversion preserves logical indices in the CPU interpreter.
    verify_dense_m8.gpu.set_layout = lambda value, layout: value
    verify_dense_m8._dp4a = _interpret_dp4a

    def allocate(shape, dtype, **kwargs):
        return np.empty(shape, dtype=np.float32)

    def local_ptr(buffer, indices):
        pointer = tl.pointer_type(tl.float32)
        return tl.tensor(TensorHandle(np.array([buffer.ctypes.data], dtype=np.uint64), pointer), pointer)

    verify_dense_m8.gpu.alloc = allocate
    verify_dense_m8.gpu.local_ptr = local_ptr
    rng = torch.Generator().manual_seed(23)
    norm = torch.randn((8, 8192), generator=rng)
    head = torch.empty(8, 256)
    gates = torch.empty(8, 4)
    partials = torch.randn((4, 8, 260), generator=rng)
    weights = torch.randint(-32, 32, (8192, 256), generator=rng, dtype=torch.int8)
    scales = torch.full((8192, 8), 1 / 256, dtype=torch.float16)
    results = []
    for rows in (8, 2):
        mixed = torch.empty((8, 2048))
        codes = torch.empty((8, 512), dtype=torch.int32)
        q8_scales = torch.empty((8, 64), dtype=torch.float16)
        taps = torch.empty_like(mixed, dtype=torch.bfloat16)
        verify_dense_m8.hc8_up_collapse_m8[(64 * (8 // rows),)](
            partials, weights, scales, norm, head, gates, mixed, taps, 0, NUM_TAPS=1,
            q8_codes=codes, q8_scales=q8_scales, ROWS=rows, num_warps=8,
        )
        prepared_codes, prepared_scales = torch.empty_like(codes), torch.empty_like(q8_scales)
        q6_k_q8_1_prepare_m8[(16,)](mixed, prepared_codes, prepared_scales, 2048)
        assert torch.equal(codes, prepared_codes)
        assert torch.equal(q8_scales.view(torch.int16), prepared_scales.view(torch.int16))
        results.append((mixed.view(torch.int32), codes, q8_scales.view(torch.int16),
                        taps.view(torch.int16), head.clone(), gates.clone()))
    for baseline, row_pairs in zip(*results, strict=True):
        assert torch.equal(baseline, row_pairs)


if __name__ == "__main__":
    _compare_layouts()
    _compare_split_stores()
    _compare_hc8_row_pairs()
