# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for resident expert repacking and VMM zero-copy KV tail-page borrowing."""

from __future__ import annotations

import struct
from types import SimpleNamespace

import pytest
import torch

from flagmega.runtime.memory.expert_cache import (
    CACHE_HEADER, MAX_SLOTS, REFERENCES, SLOT_COUNT,
    TailBorrowController,
    cache_tables,
    cold_slot_sources,
    repack_resident_for_kv_borrowing,
)
from flagmega.runtime.memory.source_rdata import _maybe_repack_for_kv_borrowing


def _synthetic_tables(num_layers=4, num_experts=16, resident_per_layer=12, slot_bytes=4096):
    layout = SimpleNamespace(
        num_layers=num_layers,
        num_experts=num_experts,
        top_k=2,
        slot_bytes=slot_bytes,
    )
    layer_rec = struct.Struct("<18q")
    exp_rec = struct.Struct("<2q")
    descriptors = bytearray()
    offsets = bytearray()
    res_cursor = 0
    cold_cursor = 0
    for layer in range(num_layers):
        res_size = resident_per_layer * slot_bytes
        cold_size = (num_experts - resident_per_layer) * slot_bytes
        fields = [0] * 18
        fields[1] = slot_bytes
        fields[2] = res_cursor
        fields[3] = res_size
        fields[4] = cold_cursor
        fields[5] = cold_size
        descriptors.extend(layer_rec.pack(*fields))
        for e in range(num_experts):
            if e < resident_per_layer:
                offsets.extend(exp_rec.pack(e * slot_bytes, -1))
            else:
                offsets.extend(exp_rec.pack(-1, (e - resident_per_layer) * slot_bytes))
        res_cursor += res_size
        cold_cursor += cold_size
    return layout, {"layer_desc": bytes(descriptors), "expert_offsets": bytes(offsets)}, res_cursor, cold_cursor


def test_tail_borrow_repack_honors_explicit_extra_residency():
    layout, tables, resident_bytes, cold_bytes = _synthetic_tables()
    slot = layout.slot_bytes
    bank = SimpleNamespace(nvfp4=layout, cold_bytes=cold_bytes)
    requested = ((15,), (), (14,), ())
    plan = _maybe_repack_for_kv_borrowing(
        bank, tables, resident_bytes, resident_bytes + 3 * slot, 0,
        dynamic_cache=True, promotions=[], kv_reserve_bytes=2 * slot, headroom_bytes=slot,
        dynamic_slots=2, victim_layers=None, profile_path=None, extra_resident_experts=requested,
    )
    pairs = list(struct.iter_unpack("<2q", plan["tables"]["expert_offsets"]))
    promoted = {
        (layer, expert) for layer in range(layout.num_layers) for expert in range(12, layout.num_experts)
        if pairs[layer * layout.num_experts + expert][0] >= 0
    }
    assert promoted == {(0, 15), (2, 14)}
    assert plan["resident_bytes"] == resident_bytes + 2 * slot
    assert len(plan["reclaim_plan"]) == 2
    assert len(plan["promotions"]) == 2


def test_repack_resident_for_kv_borrowing_and_cache_tables(tmp_path):
    layout, tables, orig_res_bytes, cold_bytes = _synthetic_tables()
    slot_bytes = layout.slot_bytes
    # Create a profile ranking: expert 0 hottest .. expert 15 coldest in every layer.
    ranked = [(layer, exp) for exp in range(layout.num_experts) for layer in range(layout.num_layers)]
    profile = tmp_path / "experts.prof"
    profile.write_bytes(
        struct.pack("<5I", 1, layout.num_layers, layout.num_experts, layout.num_layers * layout.num_experts, len(ranked))
        + b"".join(struct.pack("<HH", lyr, exp) for lyr, exp in ranked)
    )
    victim_layers = tuple(tuple(range(10, 12)) for _ in range(layout.num_layers))
    plan = repack_resident_for_kv_borrowing(
        layout, tables, trim_slots=4, reclaim_slots=8, cold_bytes=cold_bytes,
        dynamic_slots=2, victim_layers=victim_layers, profile_path=str(profile),
    )

    assert plan["resident_bytes"] == orig_res_bytes - 4 * slot_bytes
    assert plan["resident_bytes"] - plan["core_bytes"] == 8 * slot_bytes
    assert len(plan["trimmed_copies"]) == 4
    assert len(plan["reclaim_shadows"]) == 8
    assert len(plan["reclaim_plan"]) == 8

    # Victims (10, 11) must stay in the hot core; trimmed must be expert 9 across all 4 layers.
    reclaim_pairs = {(layer, exp) for _, layer, exp, _, _ in plan["reclaim_plan"]}
    for layer in range(layout.num_layers):
        assert (layer, 10) not in reclaim_pairs and (layer, 11) not in reclaim_pairs
    # Reclaimable tail interleaves coldest (expert 8) at both ends so workspace
    # borrows (low end) and KV borrows (high end) both evict the coldest first,
    # keeping warmer tail experts (expert 7) resident in the middle.
    tail_experts = [exp for _, _, exp, _, _ in plan["reclaim_plan"]]
    assert tail_experts == [8, 8, 7, 7, 7, 7, 8, 8]

    # cache_tables on repacked tables must succeed and produce disjoint shadows.
    cache_data, cache_shadows = cache_tables(
        layout, plan["tables"]["expert_offsets"], 0x100000, cold_bytes,
        extended_descriptors=plan["tables"]["layer_desc"],
        dynamic_slots=2, victim_layers=victim_layers,
        shadow_base=plan["next_shadow_offset"],
    )
    all_shadow_dsts = (
        [dst for _, dst in plan["trimmed_copies"]]
        + [dst for _, dst in plan["reclaim_shadows"]]
        + [dst for _, dst in cache_shadows]
    )
    assert len(all_shadow_dsts) == len(set(all_shadow_dsts))
    assert min(all_shadow_dsts) == cold_bytes

    # Every trimmed, reclaimable, and victim expert must appear in cold_slot_sources.
    sources = cold_slot_sources(layout, cache_data, plan["tables"]["layer_desc"])
    for layer in range(layout.num_layers):
        for exp in (7, 8, 9, 10, 11, 12, 13, 14, 15):
            assert exp in sources[layer]


@pytest.mark.parametrize("clock_cache,active_workspace", [(False, False), (True, False), (True, True)])
def test_tail_borrow_controller_vmm_kv_pages_restore_tail_ownership(clock_cache, active_workspace):
    slot_bytes = 4096
    resident = torch.arange(4 * slot_bytes, dtype=torch.uint8)
    top_k = 2
    stride = CACHE_HEADER + MAX_SLOTS + top_k
    table = torch.full((16 + 1 + 2 * stride,), -1, dtype=torch.int64)
    offsets = table[:16].view(2, 4, 2)
    cache = table[17:].view(2, stride)
    cache[0, SLOT_COUNT] = 0
    cache[1, SLOT_COUNT] = 1
    cache[1, CACHE_HEADER] = 3
    # Two reclaimable tail slots at offsets 2*slot_bytes and 3*slot_bytes.
    plan = [
        (2 * slot_bytes, 0, 2, 2 * slot_bytes, 100),
        (3 * slot_bytes, 1, 3, 3 * slot_bytes, 100 + slot_bytes),
    ]
    offsets[0, 2, 0] = 2 * slot_bytes
    offsets[1, 3, 0] = 3 * slot_bytes

    class _FakeMapping:
        def __init__(self):
            self.buf = bytearray(200 + 2 * slot_bytes)
            for k in range(2):
                self.buf[100 + k * slot_bytes:100 + (k + 1) * slot_bytes] = bytes([(k + 7) & 255] * slot_bytes)

        def view(self, offset, count):
            return memoryview(self.buf)[offset:offset + count]

    class _FakeVmmArena:
        def __init__(self, core_bytes, num_pages, page_bytes):
            self.lendable_start = core_bytes
            self.granularity = page_bytes
            self.va_bytes = core_bytes + num_pages * page_bytes
            self._mapped = [True] * num_pages
            self._handles = [1000 + i for i in range(num_pages)]

        @property
        def lent_page_count(self):
            return sum(1 for m in self._mapped if not m)

        def page_byte_range(self, idx):
            start = self.lendable_start + idx * self.granularity
            return start, start + self.granularity

        def peek_high_pages(self, count):
            avail = [i for i in range(len(self._mapped) - 1, -1, -1) if self._mapped[i]]
            assert len(avail) >= count
            return avail[:count]

        def lend_pages(self, indices):
            out = []
            for idx in indices:
                assert self._mapped[idx]
                self._mapped[idx] = False
                out.append((idx, self._handles[idx]))
            return out

        def reclaim_page(self, idx, handle):
            assert self._handles[idx] == handle
            self._mapped[idx] = True

        def lowest_lent_byte_offset(self):
            for idx, mapped in enumerate(self._mapped):
                if not mapped:
                    return self.lendable_start + idx * self.granularity
            return self.va_bytes

        def close(self):
            pass

    arena = _FakeVmmArena(2 * slot_bytes, 2, slot_bytes)
    ctrl = TailBorrowController(resident, offsets, _FakeMapping(), slot_bytes, plan, vmm_arena=arena)
    if clock_cache:
        ctrl.bind_clock_cache(
            SimpleNamespace(num_layers=2, num_experts=4, top_k=top_k),
            bytes(2 * struct.calcsize("<18q")), ({}, {1: 0}), None,
        )
    lent_1 = ctrl.borrow_kv_pages(1)
    assert lent_1 == [(1, 1001)]
    assert ctrl.active_borrowed_slots == 1
    assert ctrl.kv_pages_lent == 1
    assert offsets[1, 3, 0].item() == -1
    assert offsets[0, 2, 0].item() == 2 * slot_bytes

    # Simulate dynamic cache promoting (1, 3) into core slot 0 while tail is borrowed.
    offsets[1, 3, 0] = 0
    if active_workspace:
        workspace = ctrl.borrow_workspace(slot_bytes)
        workspace.fill_(31)
        ctrl.return_kv_page(*lent_1[0])
        ctrl.finish_kv_return()
        assert ctrl.active_borrowed_slots == 1
        assert offsets[0, 2, 0].item() == -1
        assert torch.all(workspace == 31)
        assert offsets[1, 3, 0].item() == 3 * slot_bytes
        assert cache[1, CACHE_HEADER].item() == 1
        return
    # Borrowing 2nd page evicts (0, 2) without clobbering promoted (1, 3).
    lent_2 = ctrl.borrow_kv_pages(1)
    assert lent_2 == [(0, 1000)]
    assert ctrl.active_borrowed_slots == 2
    assert offsets[0, 2, 0].item() == -1
    assert offsets[1, 3, 0].item() == 0

    # The CLOCK owner moves back to the tail when the runtime can refill its core slot.
    for idx, handle in (*lent_2, *lent_1):
        ctrl.return_kv_page(idx, handle)
    ctrl.finish_kv_return()
    assert ctrl.active_borrowed_slots == 0
    assert ctrl.kv_pages_lent == 0
    assert offsets[0, 2, 0].item() == 2 * slot_bytes
    assert offsets[1, 3, 0].item() == (3 * slot_bytes if clock_cache else 0)
    assert bool((resident[2 * slot_bytes:3 * slot_bytes] == 7).all())
    assert bool((resident[3 * slot_bytes:4 * slot_bytes] == 8).all())
    if clock_cache:
        assert offsets[1, 1, 0].item() == 0
        assert cache[1, CACHE_HEADER].item() == 1
        assert cache[1, REFERENCES].item() & 1 == 0


def test_tail_borrow_controller_chunked_warmest_first_workspace_restore():
    slot_bytes = 256
    num_slots = 40
    resident = torch.zeros(num_slots * slot_bytes, dtype=torch.uint8)
    offsets = torch.full((1, num_slots, 2), -1, dtype=torch.int64)
    plan = []
    shadow = bytearray(num_slots * slot_bytes)
    for k in range(num_slots):
        off = k * slot_bytes
        shadow[off:off + slot_bytes] = bytes([(k + 1) & 255] * slot_bytes)
        offsets[0, k, 0] = off
        plan.append((off, 0, k, off, off))

    class _FakeMapping:
        def view(self, offset, count):
            return memoryview(shadow)[offset:offset + count]

    ctrl = TailBorrowController(resident, offsets, _FakeMapping(), slot_bytes, plan)
    ctrl.borrow_workspace(num_slots * slot_bytes)
    assert ctrl._ws_slots == num_slots
    assert bool((offsets[0, :, 0] == -1).all())

    # Simulate a released workspace before its first copy has finished.
    ctrl._ws_slots = 0
    ctrl._restore_end = ctrl._restore_cursor = num_slots
    ctrl._restore_pending_slots = set(range(num_slots))

    # Re-borrowing 20 slots skips copying [0, 20) and only restores [20, 40).
    ctrl.borrow_workspace(20 * slot_bytes)
    assert not ctrl.workspace_restore_pending
    assert bool((offsets[0, :20, 0] == -1).all())
    for k in range(20, num_slots):
        assert offsets[0, k, 0].item() == k * slot_bytes
        assert bool((resident[k * slot_bytes:(k + 1) * slot_bytes] == ((k + 1) & 255)).all())
    # [0, 20) was never needlessly copied back from shadow.
    assert bool((resident[:20 * slot_bytes] == 0).all())


@pytest.mark.gpu
def test_workspace_restore_worker_accepts_inference_arenas():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")

    with torch.inference_mode():
        slot_bytes = 256
        shadow = torch.full((slot_bytes,), 37, dtype=torch.uint8, pin_memory=True)
        host = memoryview(shadow.numpy())
        mapping = SimpleNamespace(view=lambda offset, length: host[offset:offset + length])
        resident = torch.zeros(slot_bytes, device="cuda", dtype=torch.uint8)
        offsets = torch.zeros((1, 1, 2), device="cuda", dtype=torch.int64)
        controller = TailBorrowController(resident, offsets, mapping, slot_bytes, [(0, 0, 0, 0, 0)])
        try:
            controller.borrow_workspace(slot_bytes)
            probe = torch.zeros(1, device="cuda")
            capture = torch.cuda.Stream()
            capture.wait_stream(torch.cuda.current_stream())
            with controller.workspace_capture_guard():
                controller.release_workspace_async(wait_stream=torch.cuda.current_stream())
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=capture):
                    probe.add_(1)
            graph.replay()
            controller._restore_thread.join(timeout=10)
            assert not controller._restore_thread.is_alive()
            assert controller.poll_workspace_restore()
            assert not controller.workspace_restore_pending
            assert offsets[0, 0, 0].item() == 0
            assert torch.equal(resident.cpu(), shadow)
            assert probe.item() == 1
        finally:
            controller.close()


def test_workspace_restore_poll_keeps_clock_experts_until_reset(monkeypatch):
    offsets = torch.tensor([[[128, 0], [-1, 0]]])
    plan = [(256, 0, 0, 256, 0), (512, 0, 1, 512, 0)]
    controller = TailBorrowController(torch.empty(768, dtype=torch.uint8), offsets, None, 256, plan)
    controller._clock_table = offsets
    controller._restore_end = controller._restore_cursor = 2
    controller._restore_pending_slots = {0, 1}
    controller._restore_completed.append([0, 1])
    restored = []
    monkeypatch.setattr(controller, "_restore_clock_slots", lambda start, end: restored.append((start, end)))

    assert controller.poll_workspace_restore()
    assert not controller.workspace_restore_pending
    assert not restored
    assert offsets[0, :, 0].tolist() == [128, 512]

    controller.finish_workspace_restore(restore_clock=True)
    assert restored == [(0, 2)]


def test_workspace_copy_batches_prioritize_profile_rank(tmp_path, monkeypatch):
    import struct

    from contextlib import nullcontext

    plan = [(i * 256, 0, i, i * 256, i * 256) for i in range(6)]
    profile = tmp_path / "experts.prof"
    order = [4, 1, 5, 0, 3, 2]
    profile.write_bytes(struct.pack("<5I", 1, 1, 6, 6, 6)
                        + b"".join(struct.pack("<HH", 0, expert) for expert in order))
    layout = SimpleNamespace(num_layers=1, num_experts=6, top_k=1)
    storage = torch.zeros(12 + 1 + CACHE_HEADER + MAX_SLOTS + 1, dtype=torch.int64)
    offsets = storage[:12].view(1, 6, 2)
    controller = TailBorrowController(torch.empty(1536, dtype=torch.uint8), offsets, None, 256, plan)
    controller.bind_clock_cache(layout, bytes(18 * 8), [{}], profile)
    controller._restore_chunk_slots = 1
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    controller._restore_stream = object()
    controller._restore_event = SimpleNamespace(record=lambda _: None, synchronize=lambda: None)
    copied = []
    monkeypatch.setattr(controller, "_copy_range_async", lambda start, end: copied.extend(range(start, end)))
    controller._copy_workspace_batches(5)
    assert copied == [4, 1, 0, 3, 2]

    copied.clear()
    controller._copy_workspace_batches(5, torch.tensor([[0, 15, 0, 15, 0, 50]]))
    assert copied == [1, 3, 4, 0, 2]
