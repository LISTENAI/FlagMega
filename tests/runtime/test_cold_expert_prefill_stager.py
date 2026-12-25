# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega.runtime.backends.triton.cold_expert_prefill import (
    LOOKAHEAD_TOKEN_THRESHOLD,
    STAGE_SLOTS,
    cold_chunks,
    cold_stage_enabled,
    dense_cold_chunks,
)


@pytest.mark.parametrize(
    "count, sizes",
    [(0, []), (17, [STAGE_SLOTS, STAGE_SLOTS, 1]), (65, [STAGE_SLOTS] * 8 + [1])],
)
def test_cold_chunks_and_slot_maps(count, sizes):
    experts = 256
    active = list(range(1, 2 * count, 2))
    offsets = [0]
    for expert in range(experts):
        offsets.append(offsets[-1] + (expert in active or expert == 0))
    # The snapshot complements the starting offset for each currently cold expert.
    snapshot = [~start if expert % 2 else start for expert, start in enumerate(offsets)]
    sources = {expert: expert * 4096 for expert in range(1, experts, 2)}
    chunks = list(cold_chunks(snapshot, sources, experts))
    assert [len(copies) for copies, _ in chunks] == sizes
    assert [source for copies, _ in chunks for source in copies] == [sources[e] for e in active]
    for index, (copies, slots) in enumerate(chunks):
        selected = active[index * STAGE_SLOTS:index * STAGE_SLOTS + len(copies)]
        assert slots[:experts] == [selected.index(e) if e in selected else -1 for e in range(experts)]
        assert slots[experts:] == selected


def test_cold_stage_disable_flag(monkeypatch):
    monkeypatch.delenv("FLAGMEGA_DISABLE_ASYNC_COLD_STAGE", raising=False)
    assert cold_stage_enabled()
    monkeypatch.setenv("FLAGMEGA_DISABLE_ASYNC_COLD_STAGE", "1")
    assert not cold_stage_enabled()


@pytest.mark.parametrize(("tokens", "waves"), [(32, 1), (4096, 1), (4097, 2), (16384, 4)])
def test_stager_skips_empty_activation_waves(tokens, waves):
    from flagmega.runtime.backends.triton.cold_expert_prefill import ColdExpertPrefillStager

    stager = ColdExpertPrefillStager.__new__(ColdExpertPrefillStager)
    stager._active_tokens = tokens
    stager.top_k = 8
    kernels = ("gate0", "quant0", "gate1", "quant1", "gate2", "quant2", "gate3", "quant3", "down")
    assert stager._active_projections(kernels) == (*kernels[:2 * waves], "down")


def test_cold_slot_sources_include_original_and_shadow_slots():
    import struct
    from types import SimpleNamespace

    from flagmega.runtime.memory.expert_cache import cold_slot_sources

    layout = SimpleNamespace(num_layers=2, num_experts=3)
    descriptors = struct.pack("<36q", *([0] * 18 + [0] * 4 + [8192] + [0] * 13))
    # Includes a resident with a shadow copy, an immutable resident, and a cold expert.
    offsets = struct.pack("<12q", 0, 16384, 4096, -1, -1, 0, 0, -1, -1, 0, -1, 4096)
    assert cold_slot_sources(layout, offsets + b"cache metadata", descriptors) == (
        {0: 16384, 2: 0}, {1: 8192, 2: 12288},
    )


@pytest.mark.parametrize("count", [0, 65])
def test_stage_submission_overlaps_copy_and_reuses_safely(count):
    import ctypes
    from types import SimpleNamespace

    from flagmega.runtime.backends.triton.cold_expert_prefill import ColdExpertPrefillStager

    operations = []

    class Event:
        def __init__(self, name):
            self.name = name

        def record(self, stream):
            operations.append(("record", self.name, stream.cuda_stream))

        def synchronize(self):
            operations.append(("sync", self.name))

    def stream(index):
        return SimpleNamespace(cuda_stream=index, wait_event=lambda event: operations.append(
            ("wait", index, event.name),
        ))

    def pointer(address):
        return SimpleNamespace(data_ptr=lambda: address, numel=lambda: 257, element_size=lambda: 4)

    stager = object.__new__(ColdExpertPrefillStager)
    phases = ("gate", "quant", "down")
    stager.groups = {10: (0, "prefix", tuple(f"resident_{phase}" for phase in phases),
                          tuple(tuple(f"cold_{bank}_{phase}" for phase in phases) for bank in range(2)))}
    stager.experts = 256
    stager.sources = ({expert: (expert + (expert >= 4)) * 4096 for expert in range(65)},)
    stager._offsets = [~min(expert, count) for expert in range(256)] + [count]
    stager.slot_bytes = 4096
    stager.host_base = 100_000
    stager.copy_stream = stream(2)
    stager._bank_in_use = set()
    stager.routes_ready = Event("routes_ready")
    stager.offsets_ready = Event("offsets_ready")
    stager.cold_copied = Event("cold_copied")
    stager.cold_consumed = (Event("cold_consumed_0"), Event("cold_consumed_1"))
    stager.allocation_ready = Event("allocation_ready")
    stager.host_offsets = pointer(10)
    stager.snapshot = pointer(20)
    stager.stage_map = (pointer(30), pointer(40))
    stager.staging = (pointer(200_000), pointer(300_000))
    map_width = 256 + STAGE_SLOTS
    host_maps = (ctypes.c_int32 * (9 * map_width))()
    stager._chunks_per_layer = 9
    stager.host_maps = pointer(ctypes.addressof(host_maps))
    stager._map_stride = map_width * 4
    stager._copy_to_host = lambda *args: operations.append(("d2h", *args))
    stager._copy_to_device = lambda *args: operations.append(("h2d", *args))

    def launch(kernel, *, cold_count=None):
        operations.append(("launch", kernel, cold_count))

    stager.launch(10, stream(1), launch)
    assert operations[:12] == [
        ("wait", 1, "allocation_ready"), ("launch", "prefix", None),
        ("record", "routes_ready", 1), ("wait", 2, "routes_ready"), ("d2h", 10, 20, 1028, 2),
        ("record", "offsets_ready", 2), ("launch", 11, None), ("launch", 12, None),
        ("launch", "resident_gate", None), ("launch", "resident_quant", None),
        ("launch", "resident_down", None), ("sync", "offsets_ready"),
    ]
    if not count:
        assert len(operations) == 12
        return
    remaining = iter(operations[12:])
    for chunk, size in enumerate(([STAGE_SLOTS] * 8 + [1])):
        bank = chunk % 2
        consumed = f"cold_consumed_{bank}"
        if chunk >= 2:
            assert next(remaining) == ("wait", 2, consumed)
        if chunk == 0:
            assert next(remaining) == ("h2d", 200_000, 100_000, 4 * 4096, 2)
            assert next(remaining) == ("h2d", 200_000 + 4 * 4096, 100_000 + 5 * 4096, 4 * 4096, 2)
        else:
            assert next(remaining) == (
                "h2d", 200_000 + bank * 100_000, 100_000 + (chunk * STAGE_SLOTS + 1) * 4096, size * 4096, 2,
            )
        assert next(remaining) == ("h2d", 30 + bank * 10,
                                   ctypes.addressof(host_maps) + chunk * stager._map_stride, (256 + size) * 4, 2)
        assert next(remaining) == ("record", "cold_copied", 2)
        assert next(remaining) == ("wait", 1, "cold_copied")
        assert [next(remaining) for _ in range(3)] == [
            ("launch", f"cold_{bank}_{phase}", size) for phase in phases
        ]
        assert next(remaining) == ("record", consumed, 1)
    assert list(remaining) == []


def test_dense_cold_chunks_skips_shadow_copied_residents():
    experts = 16
    sources = {e: e * 4096 for e in range(10)}
    # Experts 0, 2, 5 are currently resident (resident_offset >= 0) with shadow copies;
    # the remaining 7 in `sources` are cold (resident_offset == -1).
    resident_offsets = [-1] * (2 * experts)
    for resident in (0, 2, 5):
        resident_offsets[2 * resident] = resident * 4096
    chunks = list(dense_cold_chunks(sources, experts, resident_offsets))
    expected_experts = [1, 3, 4, 6, 7, 8, 9]
    assert len(chunks) == 1
    copies, slots = chunks[0]
    assert copies == [e * 4096 for e in expected_experts]
    assert slots[:experts] == [expected_experts.index(e) if e in expected_experts else -1 for e in range(experts)]
    assert slots[experts:] == expected_experts
    # Without residency offsets, every source entry is included.
    all_chunks = list(dense_cold_chunks(sources, experts))
    assert [len(copies) for copies, _ in all_chunks] == [STAGE_SLOTS, 2]


def test_lookahead_prefill_prefetches_across_layers_without_mid_sync(monkeypatch):
    import ctypes
    from types import SimpleNamespace

    from flagmega.runtime.backends.triton.cold_expert_prefill import ColdExpertPrefillStager

    operations = []

    class Event:
        def __init__(self, name):
            self.name = name

        def record(self, stream):
            operations.append(("record", self.name, stream.cuda_stream))

        def synchronize(self):
            operations.append(("sync", self.name))

    def stream(index):
        return SimpleNamespace(cuda_stream=index, wait_event=lambda event: operations.append(
            ("wait", index, event.name),
        ))

    def pointer(address, numel=1, elem_size=4):
        return SimpleNamespace(data_ptr=lambda: address, numel=lambda: numel, element_size=lambda: elem_size)

    experts = 16
    layers = 3
    chunks_per_layer = (experts + STAGE_SLOTS - 1) // STAGE_SLOTS
    map_width = experts + STAGE_SLOTS
    host_maps = (ctypes.c_int32 * (layers * chunks_per_layer * map_width))()
    # Layer 0: 9 cold experts (2 chunks: 8 + 1) + 1 resident shadow expert (expert 15).
    # Layer 1: 0 cold experts (all resident shadow copies).
    # Layer 2: 3 cold experts (1 chunk: 3).
    host_residency = (ctypes.c_int64 * (layers * experts * 2))(*([-1] * (layers * experts * 2)))
    host_residency[2 * (0 * experts + 15)] = 0          # layer 0 expert 15 is resident
    for e in range(experts):
        host_residency[2 * (1 * experts + e)] = e * 4096  # layer 1 all resident

    stager = object.__new__(ColdExpertPrefillStager)
    phases = ("gate", "quant", "down")
    stager.groups = {
        10: (0, "L0_prefix", tuple(f"L0_res_{p}" for p in phases),
             tuple(tuple(f"L0_cold_{b}_{p}" for p in phases) for b in range(2))),
        30: (1, "L1_prefix", tuple(f"L1_res_{p}" for p in phases),
             tuple(tuple(f"L1_cold_{b}_{p}" for p in phases) for b in range(2))),
        50: (2, "L2_prefix", tuple(f"L2_res_{p}" for p in phases),
             tuple(tuple(f"L2_cold_{b}_{p}" for p in phases) for b in range(2))),
    }
    stager.ordered_groups = (10, 30, 50)
    stager.experts = experts
    stager.layers = layers
    stager.slot_bytes = 4096
    stager.host_base = 100_000
    stager.sources = (
        {**{e: e * 4096 for e in range(9)}, 15: 15 * 4096},
        {0: 100 * 4096, 1: 101 * 4096},
        {2: 200 * 4096, 3: 201 * 4096, 4: 202 * 4096},
    )
    stager.copy_stream = stream(2)
    stager._bank_in_use = set()
    stager.routes_ready = Event("routes_ready")
    stager.offsets_ready = Event("offsets_ready")
    stager.cold_copied = (Event("cold_copied_0"), Event("cold_copied_1"))
    stager.cold_consumed = (Event("cold_consumed_0"), Event("cold_consumed_1"))
    stager.allocation_ready = Event("allocation_ready")
    stager.expert_offsets = pointer(999, layers * experts * 2, 8)
    stager.host_expert_offsets = pointer(ctypes.addressof(host_residency), layers * experts * 2, 8)
    stager._expert_offsets = host_residency
    stager.host_offsets = pointer(10, experts + 1, 4)
    stager._offsets = [0] * (experts + 1)
    stager.snapshot = pointer(20, experts + 1, 4)
    stager.stage_map = (pointer(30), pointer(40))
    stager.staging = (pointer(200_000), pointer(300_000))
    stager._chunks_per_layer = chunks_per_layer
    stager.host_maps = pointer(ctypes.addressof(host_maps))
    stager._map_stride = map_width * 4
    stager._lookahead = None
    stager._copy_to_host = lambda *args: operations.append(("d2h", *args))
    stager._copy_to_device = lambda *args: operations.append(("h2d", *args))

    compute = stream(1)
    monkeypatch.delenv("FLAGMEGA_PREFILL_LOOKAHEAD_THRESHOLD", raising=False)
    # Below threshold stays on the sparse path.
    assert not stager.begin_prefill(compute, LOOKAHEAD_TOKEN_THRESHOLD - 1)
    assert operations == []

    # At or above threshold enables lookahead and prefetches both banks before Layer 0 starts.
    assert stager.begin_prefill(compute, LOOKAHEAD_TOKEN_THRESHOLD)
    # Exactly one upfront sync for expert_offsets, followed by 2 prefetched chunks (L0 chunk 0 + L0 chunk 1).
    assert [op for op in operations if op[0] == "sync"] == [("sync", "offsets_ready")]
    assert [op for op in operations if op[0] == "d2h"] == [
        ("d2h", ctypes.addressof(host_residency), 999, layers * experts * 2 * 8, 2),
    ]
    assert [op for op in operations if op == ("record", "cold_copied_0", 2)] == [("record", "cold_copied_0", 2)]
    assert [op for op in operations if op == ("record", "cold_copied_1", 2)] == [("record", "cold_copied_1", 2)]
    # Resident shadow expert 15 (offset 15*4096) was NOT copied.
    assert all(op[2] != 100_000 + 15 * 4096 for op in operations if op[0] == "h2d")

    prefetched_count = len(operations)

    def launch(kernel, *, cold_count=None):
        operations.append(("launch", kernel, cold_count))

    stager.launch(10, compute, launch)
    # After Layer 0 consumes bank 0, copy_stream immediately waits on cold_consumed_0 and prefetches Layer 2!
    after_l0 = operations[prefetched_count:]
    assert ("wait", 2, "cold_consumed_0") in after_l0
    assert ("h2d", 200_000, 100_000 + 200 * 4096, 3 * 4096, 2) in after_l0
    assert ("record", "cold_copied_0", 2) in after_l0
    # Zero syncs during Layer 0 launch!
    assert not any(op[0] == "sync" for op in after_l0)

    before_l1 = len(operations)
    stager.launch(30, compute, launch)
    # Layer 1 had 0 cold experts: only prefix, scatter, quantize, and resident ran; no cold waits/launches.
    after_l1 = operations[before_l1:]
    assert [op for op in after_l1 if op[0] == "launch"] == [
        ("launch", "L1_prefix", None), ("launch", 31, None), ("launch", 32, None),
        ("launch", "L1_res_gate", None), ("launch", "L1_res_quant", None), ("launch", "L1_res_down", None),
    ]
    assert not any(op[0] in ("sync", "h2d", "wait") for op in after_l1)

    before_l2 = len(operations)
    stager.launch(50, compute, launch)
    after_l2 = operations[before_l2:]
    # Layer 2 immediately consumes its already-prefetched bank 0 without issuing any new H2D or sync!
    assert not any(op[0] in ("sync", "h2d") for op in after_l2)
    assert ("wait", 1, "cold_copied_0") in after_l2
    assert ("launch", "L2_cold_0_gate", 3) in after_l2
    assert ("launch", "L2_cold_0_quant", 3) in after_l2
    assert ("launch", "L2_cold_0_down", 3) in after_l2
    assert ("record", "cold_consumed_0", 1) in after_l2

    stager.end_prefill()
    assert stager._lookahead is None
    # Subsequent call without lookahead falls back cleanly to sparse mode.
    operations.clear()
    stager.launch(30, compute, launch)
    assert ("sync", "offsets_ready") in operations

    stager._admit_enabled = True
    stager._snapshot_sparse = lambda *args, **kwargs: pytest.fail("Lookahead must not snapshot for admission")
    stager._admit_chunk_experts = lambda *args: pytest.fail("Lookahead must not admit experts")
    assert stager.begin_prefill(compute, LOOKAHEAD_TOKEN_THRESHOLD)
    stager.launch(10, compute, launch)
    stager.end_prefill()


@pytest.mark.parametrize("projections", [(4, 5, 6), (4, 6)])
def test_reused_cold_stage_resolves_layer_from_the_invocation(projections):
    from types import SimpleNamespace

    from flagmega.runtime.backends.triton.cold_expert_prefill import cold_stage_groups

    empty = SimpleNamespace()
    marker = {
        phase: SimpleNamespace(arg_names=["workspace", "layer"],
                               flagmega_cold_stage=(phase, "layer", 2, f"resident_{phase}", f"cold_{phase}"))
        for phase in (1, 4, 5, 6)
    }
    launches = [marker[1], empty, empty, *(marker[phase] for phase in projections), empty]
    kernels = launches * 2
    specs = [
        dict(calls=["grouped"], call_path=[f"layer_{layer}"],
             argument_bindings=[dict(kind="argument", source=0), dict(kind="immediate", value=layer, dtype="int32")])
        for layer in (0, 1) for _ in launches
    ]
    groups = cold_stage_groups(kernels, specs, ({1: 0}, {1: 4096}), 2)
    assert [(index, group[0]) for index, group in groups.items()] == [(0, 0), (len(launches), 1)]
    assert all(tuple(phase[0] for phase in group[2]) == projections for group in groups.values())


def test_sparse_copy_ahead_waits_and_reuses_matching_slots(monkeypatch):
    from types import SimpleNamespace

    from flagmega.runtime.backends.triton.cold_expert_prefill import ColdExpertPrefillStager

    operations = []
    stager = object.__new__(ColdExpertPrefillStager)
    stager._active_tokens = 255
    stager._hot_cold = {}
    stager._prefetched = None
    stager._bank_in_use = {0}
    stager._next_group = {10: 20}
    stager.groups = {10: (0,), 20: (1,)}
    stager.stage_slots = 4
    stager.sources = ({2: 0}, {1: 100, 2: 200, 3: 300})
    stager._original_cold_bytes = 250
    stager._profile_ranks = None
    stager._offsets = [0, 0, ~0, 1]
    stager.cold_consumed = ("consumed",)
    stager.allocation_ready = "allocated"
    stager.cold_copied = (SimpleNamespace(record=lambda stream: operations.append(("record", stream)),),)
    copy = SimpleNamespace(wait_event=lambda event: operations.append(("wait_copy", event)))
    compute = SimpleNamespace(wait_event=lambda event: operations.append(("wait_compute", event)))
    stager.copy_stream = copy
    stager._submit_slot_copies = lambda bank, sources, stream: operations.append(("copy", bank, sources, stream))

    monkeypatch.delenv("FLAGMEGA_PREFILL_COPY_AHEAD", raising=False)
    assert not stager._copy_ahead_enabled()
    stager._active_tokens = 256
    assert stager._copy_ahead_enabled()
    monkeypatch.setenv("FLAGMEGA_PREFILL_COPY_AHEAD", "0")
    assert not stager._copy_ahead_enabled()
    stager._enqueue_copy_ahead(10, 0)
    assert operations == [
        ("wait_copy", "allocated"), ("wait_copy", "consumed"), ("copy", 0, [100, 200], copy), ("record", copy),
    ]
    assert stager._bank_in_use == set()
    active = [(3, 300), (2, 200), (1, 100)]
    assert stager._reuse_copy_ahead(20, active, compute) == (100, 200)
    assert active == [(1, 100), (2, 200), (3, 300)]
    assert stager._reuse_copy_ahead(20, active, compute) == ()

    stager._enqueue_copy_ahead(10, 0)
    assert stager._reuse_copy_ahead(20, [], compute) == (100, 200)
    assert operations[-1] == ("wait_compute", stager.cold_copied[0])


@pytest.mark.gpu
def test_prefill_clock_warmup_preserves_staging_and_publishes_only_copied_experts():
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 CUDA is required")

    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.prefill_clock import (
        copy_staged_clock_rows,
        plan_clock_warmup,
        publish_clock_warmup,
    )
    from flagmega.runtime.memory.expert_cache import CACHE_HEADER, HAND, MAX_SLOTS, REFERENCES, SLOT_COUNT

    device = "cuda"
    slot_bytes = 256
    hits = torch.zeros(256, dtype=torch.int32)
    hits[[0, 1, 2, 3, 4, 5]] = torch.tensor([2, 4, 20, 20, 30, 6], dtype=torch.int32)
    prefix = torch.cat((torch.zeros(1, dtype=torch.int32), hits.cumsum(0).to(torch.int32)))
    prefix[2:6] = ~prefix[2:6]
    offsets = torch.full((256, 2), -1, device=device, dtype=torch.int64)
    offsets[:2, 0] = torch.tensor([0, slot_bytes], device=device)
    offsets[2:6, 1] = 0
    clock = torch.full((CACHE_HEADER + MAX_SLOTS + 8,), -1, device=device, dtype=torch.int64)
    clock[SLOT_COUNT], clock[HAND], clock[REFERENCES] = 2, 0, 0
    clock[CACHE_HEADER:CACHE_HEADER + 2] = torch.tensor([0, 1], device=device)
    destinations = torch.empty(256, device=device, dtype=torch.int64)
    replacements = torch.empty(256, device=device, dtype=torch.int32)
    copied = torch.empty(256, device=device, dtype=torch.int32)
    route_counts = torch.empty_like(copied)
    resident = torch.zeros(2 * slot_bytes, device=device, dtype=torch.uint8)
    staged = torch.cat(tuple(torch.full((slot_bytes,), value, device=device, dtype=torch.uint8)
                             for value in (32, 33, 34)))
    stage_map = torch.full((259,), -1, device=device, dtype=torch.int32)
    stage_map[256:] = torch.tensor([2, 3, 4], device=device, dtype=torch.int32)

    plan = plan_clock_warmup[(1,)](prefix.to(device), offsets, clock, destinations, replacements, copied, route_counts)
    assert torch.equal(route_counts.cpu(), hits)
    copy = copy_staged_clock_rows[(2, 1)](
        resident, staged, stage_map, destinations, copied, 0, slot_bytes // 4, 64, 1,
    )
    assert offsets[:6, 0].tolist() == [0, slot_bytes, -1, -1, -1, -1]
    commit = publish_clock_warmup[(1,)](offsets, clock, replacements, copied)
    # Expert 4 ranked first, but its stage slot was never copied. Expert 2 wins the tie for second.
    assert offsets[:6, 0].tolist() == [0, -1, slot_bytes, -1, -1, -1]
    assert clock[CACHE_HEADER:CACHE_HEADER + 2].tolist() == [0, 2]
    assert clock[REFERENCES].item() == 2
    assert resident[:slot_bytes].count_nonzero().item() == 0
    assert torch.equal(resident[slot_bytes:], staged[:slot_bytes])
    assert all(kernel.n_spills == 0 for kernel in (plan, copy, commit))


@pytest.mark.parametrize(("bank_routes", "expert_count", "packed"), [
    (32768, 64, True),
    (32769, 64, False),
    (32768, 65, False),
])
def test_packed_cold_projections_respect_activation_capacity(bank_routes, expert_count, packed):
    from flagmega.runtime.backends.triton.cold_expert_prefill import ColdExpertPrefillStager

    stager = ColdExpertPrefillStager.__new__(ColdExpertPrefillStager)
    stager._active_tokens = 16384
    stager._packed_activation = True
    stager.top_k = 8
    stager._offsets = [~(bank_routes * index // expert_count) for index in range(expert_count)]
    stager._offsets.append(bank_routes)
    phases = tuple(range(9))
    expected = (0, 1, 8) if packed else phases
    assert stager._cold_projections(phases, tuple(range(expert_count))) == expected
