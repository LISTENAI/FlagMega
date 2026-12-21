# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for resident expert repacking and elastic KV tail-slot borrowing."""

from __future__ import annotations

import struct
from types import SimpleNamespace

import torch

from flagmega.runtime.memory.expert_cache import (
    TailBorrowController,
    cache_tables,
    cold_slot_sources,
    repack_resident_for_kv_borrowing,
)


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
    # Reclaimable tail should be ordered least-cold (expert 7) first, coldest (expert 8) last.
    tail_experts = [exp for _, _, exp, _, _ in plan["reclaim_plan"]]
    assert tail_experts[:4] == [7, 7, 7, 7]
    assert tail_experts[4:] == [8, 8, 8, 8]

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


def test_tail_borrow_controller_preserves_promoted_experts():
    slot_bytes = 4096
    resident = torch.arange(4 * slot_bytes, dtype=torch.uint8)
    offsets = torch.full((2, 4, 2), -1, dtype=torch.int64)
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

    ctrl = TailBorrowController(resident, offsets, _FakeMapping(), slot_bytes, plan)
    paged, idx = ctrl.borrow(1024, 512)
    assert ctrl.active_borrowed_slots == 1
    assert offsets[1, 3, 0].item() == -1
    assert offsets[0, 2, 0].item() == 2 * slot_bytes
    assert paged.numel() == 1024 and idx.numel() == 512

    # Simulate dynamic cache promoting (1, 3) into core slot 0 while tail is borrowed.
    offsets[1, 3, 0] = 0
    # Borrowing 2nd slot evicts (0, 2) without clobbering promoted (1, 3).
    ctrl.borrow(slot_bytes, 512)
    assert ctrl.active_borrowed_slots == 2
    assert offsets[0, 2, 0].item() == -1
    assert offsets[1, 3, 0].item() == 0
