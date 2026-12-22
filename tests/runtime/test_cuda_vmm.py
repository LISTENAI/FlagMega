# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for CUDA Driver VMM fixed-VA KV buffers and zero-copy resident tail remapping."""

from __future__ import annotations

import gc

import pytest
import torch

from flagmega.runtime.memory.cuda_vmm import (
    _DLPACK_OWNERS,
    VmmBuffer,
    VmmResidentArena,
    vmm_granularity,
    vmm_supported,
)


@pytest.mark.gpu
def test_vmm_buffer_fixed_va_cuda_graph_growth_and_zero_copy_tail_remap():
    if not torch.cuda.is_available() or not vmm_supported(0):
        pytest.skip("CUDA Driver VMM is unavailable on this device.")

    gran = vmm_granularity(0)
    assert gran >= 2 * 1024 * 1024 and gran % (1024 * 1024) == 0

    arena = VmmResidentArena(0, 6 * gran, core_bytes=2 * gran)
    buf = VmmBuffer(0, 8 * gran)
    try:
        assert arena.num_tail_pages == 4
        orig_ptr = buf.tensor.data_ptr()
        assert orig_ptr == buf.va

        # Map 1 owned page initially and capture a CUDA Graph that writes at a dynamic offset.
        buf.grow_to(gran)
        assert buf.mapped_bytes == gran
        assert buf.tensor.data_ptr() == orig_ptr

        view_f32 = buf.tensor.view(torch.float32)
        idx = torch.tensor([0], dtype=torch.int64, device="cuda:0")
        val = torch.tensor([1.0], dtype=torch.float32, device="cuda:0")
        stream = torch.cuda.Stream(device="cuda:0")
        with torch.cuda.stream(stream):
            view_f32.index_put_((idx,), val)
        stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            view_f32.index_put_((idx,), val)
        stream.synchronize()

        # Grow by borrowing 2 physical pages zero-copy from VmmResidentArena -> same VA, no recapture!
        torch.cuda.synchronize()
        free_before, _ = torch.cuda.mem_get_info(0)
        lent = []

        def borrow(count: int):
            pages = arena.peek_high_pages(count)
            items = arena.lend_pages(pages)
            lent.extend(items)
            return items

        buf.grow_to(3 * gran, borrow_pages=borrow)
        torch.cuda.synchronize()
        free_after, _ = torch.cuda.mem_get_info(0)
        assert buf.tensor.data_ptr() == orig_ptr
        assert buf.mapped_bytes == 3 * gran
        assert buf.borrowed_page_count == 2
        assert arena.lent_page_count == 2
        assert abs(free_after - free_before) < gran  # Zero physical VRAM allocation!

        # Replay the ALREADY-CAPTURED CUDA Graph directly into the newly mapped borrowed page!
        target_elem = (2 * gran) // 4 + 17
        idx.fill_(target_elem)
        val.fill_(42.5)
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        assert view_f32[target_elem].item() == pytest.approx(42.5)

        # Shrink back to 1 page and reclaim physical handles back into VmmResidentArena.
        buf.shrink_to(gran, return_page=arena.reclaim_page)
        assert buf.mapped_bytes == gran
        assert buf.borrowed_page_count == 0
        assert arena.lent_page_count == 0
        assert arena.lowest_lent_byte_offset() == arena.va_bytes
        # Verify reclaimed tail pages are writable again through arena.tensor.
        arena.tensor[arena.lendable_start:].fill_(7)
        torch.cuda.synchronize()
        assert int(arena.tensor[-1].item()) == 7
    finally:
        buf.close()
        arena.close()

    del view_f32, buf, arena, graph
    gc.collect()
    assert len(_DLPACK_OWNERS) == 0
