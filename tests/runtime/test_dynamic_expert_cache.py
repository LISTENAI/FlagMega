# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate NVFP4 cache shadows, eviction and graph replay on the original bank ABI."""

import struct
from types import SimpleNamespace

import pytest

from flagmega.artifacts.source_layout import nvfp4_bank_tables
from flagmega.ir.bufferization.memory_pool import NVFP4ExpertLayout
from flagmega.errors import ArtifactError
from flagmega.runtime.memory.expert_cache import CACHE_HEADER, HAND, MAX_SLOTS, cache_tables, extend_resident_experts


def test_compact_first_bucket_loads_clock_table(monkeypatch):
    from flagmega.runtime.memory import source_rdata
    from flagmega.runtime.programs.call_graph_runtime import BaseCallGraphRuntime

    offset_root = object()
    bank = object()
    runtime = object.__new__(BaseCallGraphRuntime)
    runtime.artifact = None
    runtime.manifest = {"expert_bank": {}}
    runtime._expert_bank = bank
    runtime._trust_verified = True
    runtime.ir_module = SimpleNamespace(metadata={"nvfp4_dynamic_slots": 64})
    runtime.codegen = {"kernels": [{"fork_gather": True}]}
    runtime.runtime_binding = {"pools": [
        {"name": "offsets", "storage": "expert_offsets", "expert_bank": {}},
    ]}

    def load(artifact, descriptor, layout, *, dynamic_cache, dynamic_slots, **options):
        assert layout is bank
        assert dynamic_cache and dynamic_slots == 64
        return {"expert_offsets": offset_root}, None

    monkeypatch.setattr(source_rdata, "load_expert_bank", load)
    shared = {}
    assert runtime._load_bank_pools("cuda:0", shared) == {"offsets": offset_root}
    assert shared["expert_offsets"] is offset_root


def test_cache_shadows_preserve_verified_bank_and_skip_small_layers():
    layout = NVFP4ExpertLayout(3, 20, 4, 32, 32, None, (tuple(range(10)), (0, 2), tuple(range(20))))
    descriptors, original = nvfp4_bank_tables(layout)
    slot = layout.slot_bytes
    packed, copies = cache_tables(layout, original, 128, 28 * slot)
    offsets = list(struct.iter_unpack("<2q", packed[:len(original)]))
    assert copies == [(i * slot, (i + 24) * slot) for i in range(4, 10)]
    assert offsets[:4] == [(i * slot, -1) for i in range(4)]
    assert offsets[4:10] == [(i * slot, (i + 24) * slot) for i in range(4, 10)]
    assert packed[20 * 16:len(original)] == original[20 * 16:]
    header = len(original) + 8
    stride = 8 * (CACHE_HEADER + MAX_SLOTS + layout.top_k)
    assert [struct.unpack_from("<q", packed, header + i * stride)[0] for i in range(3)] == [6, 0, 0]
    assert len(descriptors) == 3 * 18 * 8


def test_extra_residency_preserves_cold_offsets_and_relocates_later_layers():
    layout = NVFP4ExpertLayout(2, 6, 2, 32, 32, 2)
    descriptors, offsets = nvfp4_bank_tables(layout)
    original = dict(layer_desc=descriptors, expert_offsets=offsets)
    slot = layout.slot_bytes
    extended, nbytes, ranges, promotions = extend_resident_experts(layout, original, ((4,), (3, 5)))
    assert nbytes == 7 * slot
    assert ranges == [(0, 0, 2 * slot), (2 * slot, 3 * slot, 2 * slot)]
    assert promotions == [(2 * slot, 2 * slot), (5 * slot, 5 * slot), (7 * slot, 6 * slot)]
    packed, shadows = cache_tables(
        layout, extended["expert_offsets"], 128, 8 * slot, extended_descriptors=extended["layer_desc"],
    )
    pairs = list(struct.iter_unpack("<2q", packed[:len(offsets)]))
    assert pairs[4] == (2 * slot, 2 * slot)
    assert pairs[9] == (2 * slot, slot)
    assert pairs[11] == (3 * slot, 3 * slot)
    assert shadows == [(i * slot, (8 + j) * slot) for j, i in enumerate((0, 1, 3, 4))]
    with pytest.raises(ArtifactError, match="complete cold slot"):
        extend_resident_experts(layout, original, ((0,), ()))


@pytest.mark.parametrize("dynamic_slots", [0, 8, 16, 24])
def test_ranked_bank_only_shadows_the_dynamic_tail(dynamic_slots):
    layout = NVFP4ExpertLayout(1, 48, 8, 32, 32, 40)
    descriptors, offsets = nvfp4_bank_tables(layout)
    stride = layout.slot_bytes
    table, copies = cache_tables(
        layout, offsets, 128, 8 * stride, extended_descriptors=descriptors, dynamic_slots=dynamic_slots,
    )
    first = 40 - dynamic_slots
    assert table[:first * 16] == offsets[:first * 16]
    assert copies == [(i * stride, (8 + j) * stride) for j, i in enumerate(range(first, 40))]
    assert struct.unpack_from("<2q", table, len(offsets) + 8) == (
        dynamic_slots, first * stride if dynamic_slots else 0,
    )


def test_ranked_victims_keep_their_original_physical_slots():
    layout = NVFP4ExpertLayout(1, 12, 4, 32, 32, 8)
    desc, offsets = nvfp4_bank_tables(layout)
    size = layout.slot_bytes
    table, shadows = cache_tables(layout, offsets, 128, 4 * size, extended_descriptors=desc,
                                  dynamic_slots=4, victim_layers=((5, 1, 7, 3),))
    pairs = list(struct.iter_unpack("<2q", table[:len(offsets)]))
    assert [pairs[i] for i in (0, 2, 4, 6)] == [(i * size, -1) for i in (0, 2, 4, 6)]
    assert shadows == [(i * size, j * size) for i, j in ((1, 5), (3, 7), (5, 4), (7, 6))]
    assert struct.unpack_from("<4q", table, len(offsets) + 8 * (1 + CACHE_HEADER)) == (5, 1, 7, 3)


@pytest.mark.gpu
@pytest.mark.parametrize(("copy_ctas", "tile_bytes", "warps", "hidden", "intermediate"), [
    (0, 4096, 4, 32, 32), (8, 4096, 4, 512, 128), (8, 8192, 8, 512, 128), (16, 16384, 8, 512, 128),
])
def test_cache_graph_copies_duplicates_and_evicts_only_unselected_slots(
    copy_ctas, tile_bytes, warps, hidden, intermediate,
):
    import torch
    import triton
    from flagmega.runtime.backends.triton.kernels.portable.routed_experts import gather_mapped_experts, plan_expert_cache

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    layout = NVFP4ExpertLayout(1, 20, 4, hidden, intermediate, 8)
    desc, offsets = nvfp4_bank_tables(layout)
    size = layout.slot_bytes
    resident = torch.arange(8, dtype=torch.uint8, device="cuda").repeat_interleave(size)
    stage = torch.full((4 * size,), 255, dtype=torch.uint8, device="cuda")
    cold = torch.tensor([*range(8, 20), *range(3, 8)], dtype=torch.uint8, device="cuda").repeat_interleave(size)
    initial, _ = cache_tables(layout, offsets, resident.data_ptr(), 12 * size)
    table = torch.frombuffer(bytearray(initial), dtype=torch.int64).cuda()
    descriptors = torch.frombuffer(bytearray(desc), dtype=torch.int64).cuda()
    ids = torch.zeros((4,), dtype=torch.int32, device="cuda")
    const = dict(LAYER=0, NUM_LAYERS=1, NUM_EXPERTS=20, TOP_K=4, STAGE_SLOT_BYTES=size)

    def launch():
        plan = plan_expert_cache[(1,)](cold, descriptors, table, ids, stage, **const, SLOT_TILE=32, num_warps=1)
        assert plan.n_spills == 0 and plan.n_regs <= 64
        copy = gather_mapped_experts[(copy_ctas or triton.cdiv(size, 4096),)](
            cold, descriptors, table, ids, stage, **const, COPY_CTAS=copy_ctas,
            COPY_TILE_BYTES=tile_bytes, num_warps=warps)
        assert copy.n_spills == 0

    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()

    ids.copy_(torch.tensor([3, 0, 1, 2], device="cuda", dtype=torch.int32))
    graph.replay()
    ids.copy_(torch.tensor([8, 0, 1, 2], device="cuda", dtype=torch.int32))
    graph.replay()
    assert table[2 * 3].item() == 3 * size
    assert table[2 * 4].item() == -1
    assert table[2 * 8].item() == 4 * size

    for routes in ([4, 8, 8, -1], [4, 9, 10, 11], [5, 6, 7, 20], [1, 8, 10, 11]):
        ids.copy_(torch.tensor(routes, device="cuda", dtype=torch.int32))
        graph.replay()
        slots = table[:40].reshape(20, 2).cpu()
        assert len({int(offset) for offset in slots[:, 0] if offset >= 0}) == 8
        for expert in set(routes) & set(range(20)):
            start = slots[expert, 0].item()
            assert start >= 0
            assert torch.all(resident[start:start + layout.expert_bytes] == expert)
    assert torch.all(stage == 255)


@pytest.mark.gpu
def test_expanded_clock_preserves_referenced_slots_above_127():
    import torch
    from flagmega.runtime.backends.triton.kernels.portable.routed_experts import plan_expert_cache

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    layout = NVFP4ExpertLayout(1, 160, 4, 32, 32, 140)
    descriptors, offsets = nvfp4_bank_tables(layout)
    size = layout.slot_bytes
    initial, _ = cache_tables(layout, offsets, 128, 20 * size, extended_descriptors=descriptors, dynamic_slots=140)
    table = torch.frombuffer(bytearray(initial), dtype=torch.int64).cuda()
    table[len(offsets) // 8 + 1 + HAND] = 130
    ranks = torch.tensor([130, 1, 2, 3], dtype=torch.int32, device="cuda")
    geometry = dict(LAYER=0, NUM_LAYERS=1, NUM_EXPERTS=160, TOP_K=4, STAGE_SLOT_BYTES=size)
    plan_expert_cache[(1,)](None, None, table, ranks, None, **geometry, num_warps=1)
    ranks[0] = 140
    plan_expert_cache[(1,)](None, None, table, ranks, None, **geometry, num_warps=1)
    assert table[2 * 130].item() == 130 * size
    assert table[2 * 131].item() == -1
    assert table[2 * 140].item() == 131 * size


@pytest.mark.gpu
def test_pinned_cache_planner_matches_clock_with_empty_ring():
    import torch
    from flagmega.runtime.backends.triton.kernels.portable.routed_experts import plan_expert_cache

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    layout = NVFP4ExpertLayout(1, 12, 8, 32, 32, 8)
    _, offsets = nvfp4_bank_tables(layout)
    initial, shadows = cache_tables(layout, offsets, 128, 4 * layout.slot_bytes, dynamic_slots=0)
    assert not shadows
    table = torch.frombuffer(bytearray(initial), dtype=torch.int64).cuda()
    reference = table.clone()
    ids = torch.tensor([8, 3, 4, 8, 6, -1, 5, 12], dtype=torch.int32, device="cuda")
    geometry = dict(LAYER=0, NUM_LAYERS=1, NUM_EXPERTS=12, TOP_K=8, STAGE_SLOT_BYTES=layout.slot_bytes)
    for routes in (ids, torch.arange(8, dtype=torch.int32, device="cuda")):
        plan_expert_cache[(1,)](None, None, reference, routes, None, **geometry, num_warps=1)
        pinned = plan_expert_cache[(1,)](None, None, table, routes, None, **geometry, SLOT_TILE=0, num_warps=1)
        torch.testing.assert_close(table, reference, atol=0, rtol=0)
        assert pinned.n_spills == 0 and pinned.n_regs <= 64


@pytest.mark.gpu
def test_ranked_clock_preserves_referenced_and_pinned_experts():
    import torch
    from flagmega.runtime.backends.triton.kernels.portable.routed_experts import plan_expert_cache

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    layout = NVFP4ExpertLayout(1, 12, 4, 32, 32, 8)
    desc, offsets = nvfp4_bank_tables(layout)
    size = layout.slot_bytes
    table, _ = cache_tables(layout, offsets, 128, 4 * size, extended_descriptors=desc,
                            dynamic_slots=4, victim_layers=((1, 3, 5, 7),))
    device_table = torch.frombuffer(bytearray(table), dtype=torch.int64).cuda()
    geometry = dict(LAYER=0, NUM_LAYERS=1, NUM_EXPERTS=12, TOP_K=4, STAGE_SLOT_BYTES=size,
                    SLOT_TILE=32, RANKED_VICTIMS=True)
    for routes in ([1, 0, 2, 4], [8, 1, 0, 2]):
        ids = torch.tensor(routes, dtype=torch.int32, device="cuda")
        kernel = plan_expert_cache[(1,)](None, None, device_table, ids, None, **geometry, num_warps=1)
        assert kernel.n_spills == 0 and kernel.n_regs <= 64
    assert device_table[2 * 8].item() == 3 * size
    assert device_table[2 * 3].item() == -1
    assert device_table[2 * 1].item() == size
    for expert in (0, 2, 4, 6):
        assert device_table[2 * expert].item() == expert * size
