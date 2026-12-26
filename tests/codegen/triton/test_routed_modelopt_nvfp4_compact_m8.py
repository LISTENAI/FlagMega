# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Routing, CLOCK, and CUDA Graph gates for compact SM120 NVFP4."""

import itertools
import random
from types import SimpleNamespace

import pytest
import torch

from flagmega.abi.programs.routed_experts import COMPACT_STAGE_SLOTS
from flagmega.runtime.memory import expert_cache as abi

PAIR_COUNT = 64
EXPERT_COUNT = 256
SLOT_BYTES = 1_773_568
CACHE_START = 2 * EXPERT_COUNT + 1
SLOTS_START = CACHE_START + abi.CACHE_HEADER


def test_grouped_prefill_bounds_route_buffer_indices():
    from flagmega.errors import IRSchemaError
    from flagmega.ir.ops.nn.moe.routed_experts import RoutedExpertsNVFP4Grouped

    route_shape = (65536, 8)
    def infer(width):
        return RoutedExpertsNVFP4Grouped.result_shape(
            (), (), (1, 18), (1, 256, 2), route_shape, route_shape,
            (route_shape[0], width), layer_id=0, intermediate_dim=512,
        )

    assert infer(2048) == (65536, 2048)
    assert infer(4096) == (65536, 4096)
    with pytest.raises(IRSchemaError, match="signed int32"):
        infer(8192)


def test_compact_paired_gate_preserves_cold_launch():
    from flagmega.abi.programs.routed_experts import compact_register_limit
    from flagmega.codegen.triton.renderers.moe.routed_grouped import compact_grouped_phases

    def phases(gate, down=1):
        parameters = {"compact_gate_schedule": gate, "compact_down_schedule": down, "compact_gather_ctas": 24}
        return compact_grouped_phases(0, 40, SLOT_BYTES, parameters)

    fused, paired = phases(3), phases(4)
    assert paired[3][3]["PAIRED_GATE"] is True
    assert paired[3][3]["BN"] == 32
    assert paired[:3] == fused[:3]
    assert paired[4:] == fused[4:]
    tuned = phases(4, 3)
    assert tuned[5][0] == (216, 1, 1)
    assert tuned[5][3]["WARPS_N"] == 2
    assert tuned[6:] == fused[6:]
    pipelined = phases(4, 4)
    assert pipelined[5][0] == (216, 1, 1)
    down = pipelined[5][3]
    assert (down["BN"], down["BK"], down["WARPS_N"], down["STAGES"], down["OUTER_STAGES"]) == (32, 256, 2, 3, 1)
    assert pipelined[:5] == tuned[:5]
    assert pipelined[6:] == tuned[6:]
    assert compact_register_limit({"compact_gate_schedule": 4}, 3) is None
    assert compact_register_limit({"compact_gate_schedule": 4, "compact_paired_gate_maxnreg": 168}, 3) == 168


def test_compact_gather_geometry_preserves_saved_artifacts():
    from flagmega.abi.programs.routed_experts import COMPACT_GATHER_CTAS, COMPACT_GROUPED_FORK
    from flagmega.codegen.triton.renderers.moe.routed_grouped import compact_grouped_phases

    for ctas, expected in ((COMPACT_GATHER_CTAS, (4, 4)), (24, (24, 8))):
        phases = compact_grouped_phases(0, 40, SLOT_BYTES, {"compact_gather_ctas": ctas})
        grid, _, _, constants, _ = phases[COMPACT_GROUPED_FORK]
        assert (grid[0], constants["COPY_WARPS"]) == expected


def test_compact_resident_grid_preserves_projection_contracts():
    from flagmega.codegen.triton.renderers.moe.routed_grouped import compact_grouped_phases

    parameters = {"compact_gate_schedule": 4, "compact_down_schedule": 4}
    original = compact_grouped_phases(0, 40, SLOT_BYTES, parameters)
    tuned = compact_grouped_phases(0, 40, SLOT_BYTES, {**parameters, "compact_resident_ctas": (216, 144)})
    assert tuned[3] == ((216, 1, 1), *original[3][1:])
    assert tuned[5] == ((144, 1, 1), *original[5][1:])
    assert all(tuned[index] == original[index] for index in range(len(original)) if index not in (3, 5))


def test_sm120_tuning_selects_wider_resident_cta_grids():
    from flagmega.codegen.triton.candidates.moe.sparse_experts import SparseExpertsCandidateProvider
    from flagmega.ir import tensor_type
    from flagmega.ir.schemas.shape_bucket import BINDING_KEY, SPECULATIVE_VERIFY_ROLE

    node = SimpleNamespace(op="nn.routed_experts_nvfp4_grouped", attrs={}, type=tensor_type("float32", (8, 2048)))
    metadata = {
        BINDING_KEY: {"role": SPECULATIVE_VERIFY_ROLE},
        "speculative_state_abi": 1,
        "sm120_decode_tuning": True,
    }
    context = SimpleNamespace(
        module=SimpleNamespace(metadata=metadata),
        implementations=lambda *args, **kwargs: ("compact",),
        configure_implementation=lambda name, semantic_parameters: SimpleNamespace(
            id=name, parameters=semantic_parameters,
        ),
    )
    proposal = SparseExpertsCandidateProvider().propose(node, context)
    assert proposal.candidates[0].parameters["compact_resident_ctas"] == (432, 144)


def test_compact_narrow_gate_schedule_preserves_saved_artifacts():
    from flagmega.abi.programs.routed_experts import COMPACT_NARROW_PAIRED_GATE_SCHEDULE, compact_register_limit
    from flagmega.codegen.triton.renderers.moe.routed_grouped import compact_grouped_phases

    parameters = {"compact_gate_schedule": COMPACT_NARROW_PAIRED_GATE_SCHEDULE,
                  "compact_down_schedule": 4, "compact_resident_ctas": (648, 1080)}
    phases = compact_grouped_phases(0, 40, SLOT_BYTES, parameters)
    assert phases[3][0] == (648, 1, 1)
    assert phases[5][0] == (1080, 1, 1)
    assert compact_register_limit(parameters, 3) is None
    gate = phases[3][3]
    assert (gate["BN"], gate["BK"], gate["WARPS_N"], gate["STAGES"], gate["PAIRED_GATE"]) == (16, 512, 2, 3, True)
    legacy = compact_grouped_phases(0, 40, SLOT_BYTES, {"compact_gate_schedule": 4, "compact_down_schedule": 4})
    assert phases[6:] == legacy[6:]


def test_compact_histogram_changes_only_cache_plan():
    from flagmega.codegen.triton.renderers.moe.routed_grouped import compact_grouped_phases

    parameters = {"compact_tokens": 16, "compact_gate_schedule": 4, "compact_down_schedule": 4}
    original = compact_grouped_phases(0, 40, SLOT_BYTES, parameters)
    tuned = compact_grouped_phases(0, 40, SLOT_BYTES, {**parameters, "compact_histogram_victims": True})
    grid, kernel, args, constants, guard = original[0]
    assert "HISTOGRAM_VICTIMS" not in constants
    assert tuned[0] == (grid, kernel, args, {**constants, "HISTOGRAM_VICTIMS": True}, guard)
    assert tuned[1:] == original[1:]


def _signed_references(refs):
    return refs if refs < (1 << 63) else refs - (1 << 64)


def cache_case(count=24):
    table = torch.full((CACHE_START + abi.CACHE_HEADER + abi.MAX_SLOTS + 8,), -1, dtype=torch.int64)
    table[2 * EXPERT_COUNT] = 0x10000000
    offsets = table[:2 * EXPERT_COUNT].view(-1, 2)
    offsets[:, 1] = torch.arange(EXPERT_COUNT) * SLOT_BYTES
    metadata = table[CACHE_START:SLOTS_START]
    metadata.zero_()
    metadata[abi.SLOT_COUNT] = count
    metadata[abi.FIRST_SLOT] = 4 * SLOT_BYTES
    metadata[abi.HAND] = max(0, count - 2)
    initial_references = ((1 << count) - 1) & ~0b10100
    for word in range(abi.REFERENCE_WORDS):
        metadata[abi.REFERENCES + word] = _signed_references((initial_references >> (64 * word)) & ((1 << 64) - 1))
    offsets[:4, 0] = torch.arange(4) * SLOT_BYTES
    # The real ABI supports ranked slots whose physical offsets are nonmonotonic.
    victims = torch.arange(4, 4 + count).flip(0)
    offsets[victims, 0] = torch.arange(4, 4 + count) * SLOT_BYTES
    table[SLOTS_START:SLOTS_START + count] = victims
    return table


def reference_plan(ids, old_table, stage_address, mapped_address):
    table = old_table.clone()
    offsets = table[:2 * EXPERT_COUNT].view(-1, 2)
    cache = table[CACHE_START:SLOTS_START]
    slots = table[SLOTS_START:SLOTS_START + abi.MAX_SLOTS]
    pairs = sorted(range(PAIR_COUNT), key=ids.__getitem__)
    groups = [(expert, list(routes)) for expert, routes in itertools.groupby(pairs, key=ids.__getitem__)]
    boundaries = [0, *itertools.accumulate(len(routes) for _, routes in groups)]
    resident = [i for i, (expert, _) in enumerate(groups) if offsets[expert, 0] >= 0]
    cold = [i for i, (expert, _) in enumerate(groups) if offsets[expert, 0] < 0]
    cold_pairs = {pair for i in cold for pair in groups[i][1]}
    cache[abi.HITS] += PAIR_COUNT - len(cold_pairs)
    cache[abi.MISSES] += len(cold_pairs)
    count = int(cache[abi.SLOT_COUNT])
    hand = int(cache[abi.HAND])
    refs = sum((int(cache[abi.REFERENCES + word]) & ((1 << 64) - 1)) << (64 * word)
               for word in range(abi.REFERENCE_WORDS))
    active = set(ids)
    available = {slot for slot in range(count) if int(slots[slot]) not in active}
    for slot in set(range(count)) - available:
        refs |= 1 << slot

    destinations = []
    copy_mask = 0
    promotions = 0
    for rank, index in enumerate(cold):
        expert, routes = groups[index]
        first = routes[0]
        destination = -2
        if available:
            while hand not in available or refs & (1 << hand):
                if hand in available:
                    refs &= ~(1 << hand)
                hand = (hand + 1) % count
            victim = int(slots[hand])
            destination = int(offsets[victim, 0])
            offsets[victim, 0] = -1
            offsets[expert, 0] = destination
            slots[hand] = expert
            refs |= 1 << hand
            available.remove(hand)
            promotions += 1
            hand = (hand + 1) % count
        if destination >= 0:
            address = int(table[2 * EXPERT_COUNT]) + 3 * SLOT_BYTES + destination
        elif rank - promotions < COMPACT_STAGE_SLOTS:
            address = stage_address + (rank - promotions) * SLOT_BYTES
        else:
            address = mapped_address + 5 * SLOT_BYTES + int(offsets[expert, 1])
        destinations.append(address)
        for pair in routes:
            if pair < 8:
                table[SLOTS_START + abi.MAX_SLOTS + pair] = destination if pair == first else -2
        if first < 8:
            copy_mask |= 1 << first
    cache[abi.HAND] = hand
    for word in range(abi.REFERENCE_WORDS):
        cache[abi.REFERENCES + word] = _signed_references((refs >> (64 * word)) & ((1 << 64) - 1))
    cache[abi.COPY_MASK] = copy_mask | sum(1 << (32 + pair) for pair in cold_pairs if pair < 8)
    return table, pairs, groups, boundaries, resident, cold, cold_pairs, destinations, promotions


def route_buffers(device):
    return tuple(torch.full((size,), -1, device=device, dtype=dtype) for size, dtype in (
        (65, torch.int32), (64, torch.int32), (64, torch.int32), (128, torch.int32),
        (258, torch.int32), (3, torch.int32), (64, torch.int32), (64, torch.int64),
    ))


def check_plan(before, actual, ids, stage, mapped, buffers):
    table, pairs, groups, boundaries, resident, cold, cold_pairs, destinations, promotions = reference_plan(
        ids, before, stage.data_ptr(), mapped.data_ptr(),
    )
    offsets, tokens, routes, experts, group_ids, counts, cold_rows, cold_dest = [v.cpu().tolist() for v in buffers]
    got = actual.cpu()
    mismatch = (got != table).nonzero().flatten().tolist()
    assert not mismatch, [(i, int(got[i]), int(table[i])) for i in mismatch]
    assert offsets[:len(boundaries)] == boundaries
    assert tokens == [pair // 8 for pair in pairs]
    assert routes == [pair % 8 for pair in pairs]
    assert cold_rows == [int(pair in cold_pairs) for pair in pairs]
    assert counts == [len(resident), len(cold), min(len(cold), promotions + COMPACT_STAGE_SLOTS)]
    for begin, indices in ((0, resident), (64, cold)):
        stop = begin + len(indices)
        assert experts[begin:stop] == [groups[i][0] for i in indices]
        assert group_ids[begin:stop] == indices
        tier = begin // 64
        packed_tiles = [
            (rank << 6) | tile
            for rank, index in enumerate(indices)
            for tile in range(boundaries[index], boundaries[index + 1], 16)
        ]
        tile_start = 128 + begin
        assert group_ids[256 + tier] == len(packed_tiles)
        assert group_ids[tile_start:tile_start + len(packed_tiles)] == packed_tiles
    assert cold_dest[:len(cold)] == destinations


def varied_routes():
    rng = random.Random(471)
    yield [255] * 64
    yield list(range(64))
    yield list(range(64, 128))
    yield list(range(4, 28)) + [200] * 40
    for step in range(100):
        population = rng.sample(range(256), step % 63 + 2)
        yield rng.choices(population, k=64)


def run_cache_checks(device, launch, route_lists, *, count=24, histogram=False):
    table = cache_case(count).to(device)
    desc = torch.zeros(18, dtype=torch.int64, device=device)
    desc[2] = 3 * SLOT_BYTES
    desc[4] = 5 * SLOT_BYTES
    buffers = route_buffers(device)
    stage = torch.empty(1, dtype=torch.uint8, device=device)
    mapped = torch.empty(1, dtype=torch.uint8, device=device)
    for ids in route_lists:
        before = table.cpu().clone()
        launch[(1, 1, 1)](torch.tensor(ids, dtype=torch.int32, device=device), desc, table, stage, *buffers,
                          0, mapped, NUM_LAYERS=1, SLOT_BYTES=SLOT_BYTES, STAGE_SLOTS=COMPACT_STAGE_SLOTS,
                          PROJECT_TILES=True, HISTOGRAM_VICTIMS=histogram, num_warps=4)
        check_plan(before, table, ids, stage, mapped, buffers)


@pytest.mark.nvidia
@pytest.mark.parametrize("histogram", (False, True))
@pytest.mark.parametrize("count,route_lists", [
    *(pytest.param(count, tuple(itertools.islice(varied_routes(), 16)), id=f"clock-{count}")
      for count in (0, 8, 16, 24, 32, 48, 64, 96, 128)),
    pytest.param(24, (list(range(28)) + list(range(160, 196)),), id="all-active-slots-protected"),
    pytest.param(0, (list(range(64, 128)),), id="all-64-overflow"),
])
def test_compact_routes_and_clock_cpu(monkeypatch, count, route_lists, histogram):
    import triton.language as tl
    from triton.runtime.jit import JITFunction
    from triton.runtime import interpreter
    from triton.runtime.interpreter import InterpretedFunction

    from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_nvfp4_moe_m8 import (
        route_compact_plan_m8,
    )

    orig_patch_lang = interpreter._patch_lang

    def patch_lang_numpy2(fn):
        scope = orig_patch_lang(fn)
        scope.set_attr(tl.tensor, "__index__", lambda self: int(self.handle.data.item()))
        return scope

    monkeypatch.setattr(interpreter, "_patch_lang", patch_lang_numpy2)

    def call_interpreted(kernel, *args, **kwargs):
        scope = interpreter._patch_lang(kernel.fn)
        try:
            return kernel.rewrite()(*args, **kwargs)
        finally:
            scope.restore()

    # Restore nested device-function patches before compiling GPU tests in this process.
    monkeypatch.setattr(InterpretedFunction, "__call__", call_interpreted)
    for namespace in (tl, tl.standard):
        for name, kernel in tuple(vars(namespace).items()):
            if isinstance(kernel, JITFunction):
                monkeypatch.setattr(namespace, name, InterpretedFunction(kernel.fn))
    run_cache_checks("cpu", InterpretedFunction(route_compact_plan_m8.fn), route_lists, count=count, histogram=histogram)


@pytest.fixture
def sm120():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    return torch.device("cuda", torch.cuda.current_device())


@pytest.mark.gpu
@pytest.mark.nvidia
@pytest.mark.parametrize("count", (24, 96, 128))
def test_compact_clock_100_steps(sm120, count):
    from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_nvfp4_moe_m8 import (
        route_compact_plan_m8,
    )

    run_cache_checks(sm120, route_compact_plan_m8, itertools.islice(varied_routes(), 100), count=count)


@pytest.fixture
def mapped_case(sm120, tmp_path):
    import hashlib

    import numpy as np

    from flagmega.artifacts.source_layout import nvfp4_bank_tables
    from flagmega.ir.bufferization.memory_pool import NVFP4ExpertLayout
    from flagmega.runtime.memory.source_rdata import _MappedBankPointer, _PinnedBankArena

    layout = NVFP4ExpertLayout(1, 256, 8, 2048, 512, 28)
    assert layout.slot_bytes == SLOT_BYTES
    descriptors, offsets = nvfp4_bank_tables(layout)
    rng = np.random.default_rng(471)
    packed = np.zeros((32, SLOT_BYTES), dtype=np.uint8)
    for (rows, width), (start, _, _, _) in zip(layout.projection_shapes, layout.components, strict=True):
        code_end = start + rows * width // 2
        scale_end = code_end + rows * width // 16
        packed[:, start:code_end] = rng.integers(0, 256, (32, code_end - start), dtype=np.uint8)
        packed[:, code_end:scale_end] = rng.choice([0x2C, 0x30, 0x34, 0x38], (32, scale_end - code_end))
        packed[:, scale_end:scale_end + 4] = np.full(32, 0.02, dtype="<f4").view(np.uint8).reshape(-1, 4)

    resident = torch.from_numpy(packed[:28].copy()).to(sm120)
    cache, shadows = abi.cache_tables(
        layout, offsets, resident.data_ptr(), 4 * SLOT_BYTES,
        dynamic_slots=24, victim_layers=(tuple(range(27, 3, -1)),),
    )
    payload = np.empty((28, SLOT_BYTES), dtype=np.uint8)
    payload[:4] = packed[28:]
    for source, dest in shadows:
        payload[dest // SLOT_BYTES] = packed[source // SLOT_BYTES]
    path = tmp_path / "weights.bin"
    path.write_bytes(payload.tobytes())
    arena = _PinnedBankArena(path, payload.nbytes, hashlib.sha256(payload).hexdigest())
    roots = {
        "resident_base": resident,
        "cold_mapped_base": _MappedBankPointer(arena, torch.uint8),
        "layer_desc": torch.from_numpy(np.frombuffer(descriptors, dtype="<i8").copy()).to(sm120),
        "expert_offsets": torch.from_numpy(np.frombuffer(cache, dtype="<i8").copy()).to(sm120),
    }
    try:
        yield roots
    finally:
        torch.cuda.synchronize(sm120)
        arena.close()


def prefill_output(hidden, ids, scores, roots):
    from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120 import prefill_nvfp4_moe as prefill

    def empty(shape, dtype=torch.float32):
        return torch.empty(shape, dtype=dtype, device=hidden.device)

    counts = empty(256, torch.int32)
    offsets = empty(257, torch.int32)
    block_offsets = empty(256, torch.int32)
    tokens, routes = (empty(64, torch.int32) for _ in range(2))
    hidden_q = (empty((8, 1024), torch.uint8), empty((8, 128), torch.uint8), empty(8))
    inner_q = (empty((64, 256), torch.uint8), empty((64, 32), torch.uint8), empty(64))
    activation = empty((64, 512))
    parts = empty((64, 2048))
    output = empty((8, 2048))

    common = dict(num_warps=4, enable_fp_fusion=False)
    sort = dict(TOP_K=8, BLOCK=64, BLOCKS=1)
    prefix = dict(sort, EXPERTS=256, EXPERT_TILE=256)
    prefill.count_routes[(1,)](ids, counts, 8, **prefix, **common)
    prefill.prefix_routes[(1,)](counts, offsets, block_offsets, 8, **prefix, SCAN_BLOCKS=1, **common)
    prefill.scatter_routes[(1,)](ids, block_offsets, tokens, routes, 8, **sort, **common)
    bank = tuple(roots[name] for name in ("resident_base", "cold_mapped_base", "layer_desc", "expert_offsets"))
    project = dict(EXPERTS=256, TOP_K=8, BM=16, PLANES=1, STAGES=2, WARPS_M=1, WARPS_N=4)
    prefill.quantize_rows[(8,)](hidden, *hidden_q, WIDTH=2048, PLANES=1, **common)
    prefill.grouped_project[(8, 256, 1)](
        *bank, offsets, tokens, routes, *hidden_q, activation, 0,
        GATE_UP=True, N=512, K=2048, BN=64, BK=128, **project, **common,
    )
    prefill.quantize_rows[(64,)](activation, *inner_q, WIDTH=512, PLANES=1, **common)
    prefill.grouped_project[(16, 256, 1)](
        *bank, offsets, tokens, routes, *inner_q, parts, 0,
        GATE_UP=False, N=2048, K=512, BN=128, BK=256, **project, **common,
    )
    prefill.combine_routes[(8, 8)](parts, scores, output, TOP_K=8, WIDTH=2048, BLOCK=256, **common)
    return output


def parity_inputs(device, choices):
    rng = torch.Generator().manual_seed(475)
    ids = torch.tensor(choices, dtype=torch.int32).repeat(64 // len(choices) + 1)[:64]
    ids = ids[torch.randperm(64, generator=rng)].reshape(8, 8).to(device)
    hidden = torch.randn((8, 2048), generator=rng).to(device)
    scores = torch.randn((8, 8), generator=rng).softmax(-1).to(device)
    return hidden, ids, scores


def assert_parity(output, reference):
    assert torch.isfinite(output).all() and torch.isfinite(reference).all()
    cosine = torch.nn.functional.cosine_similarity(output.flatten(), reference.flatten(), dim=0).item()
    error = (output - reference).abs().max().item()
    assert cosine >= 0.9999, cosine
    assert error <= 2e-2, error


@pytest.mark.gpu
@pytest.mark.nvidia
@pytest.mark.parametrize("choices,expected_cold", [([9], 0), (list(range(5, 30)), 2), ([31], 1)])
def test_compact_prefill_parity(sm120, mapped_case, choices, expected_cold):
    from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120 import verify_nvfp4_moe_m8 as compact

    hidden, ids, scores = parity_inputs(sm120, choices)
    reference = prefill_output(hidden, ids, scores, mapped_case)
    workspace = compact.make_workspace(sm120, SLOT_BYTES)
    gather = torch.cuda.Stream(device=sm120)
    output = compact.launch_compact_m8(hidden, ids, scores, mapped_case, 0, 1, SLOT_BYTES, workspace, gather)
    assert int(workspace[0][5][1]) == expected_cold
    assert_parity(output, reference)


@pytest.mark.gpu
@pytest.mark.nvidia
def test_compact_residency_invariance(sm120, mapped_case):
    from flagmega.abi.programs.routed_experts import compact_register_limit
    from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120 import verify_nvfp4_moe_m8 as compact
    from flagmega.codegen.triton.renderers.moe.routed_grouped import compact_grouped_phases

    params = {
        "compact_tokens": 16,
        "compact_gate_schedule": 4,
        "compact_down_schedule": 4,
        "compact_paired_gate_maxnreg": 168,
        "compact_match_residency": True,
    }
    phases = compact_grouped_phases(0, 1, SLOT_BYTES, params)
    hidden, ids, scores = parity_inputs(sm120, list(range(28, 32)))
    route, stage, hidden_q, inner_q, activated, parts, output = compact.make_workspace(sm120, SLOT_BYTES, tokens=16)
    offsets, tokens, routes, experts, groups, counts, cold_rows, cold_dest = route
    resident, mapped, layers, expert_offsets = (
        mapped_case[key] for key in ("resident_base", "cold_mapped_base", "layer_desc", "expert_offsets")
    )
    values = {
        "ids": ids, "hidden": hidden, "scores": scores, "result": output,
        "resident_base": resident, "cold_mapped_base": mapped, "layer_desc": layers, "expert_offsets": expert_offsets,
        "compact_stage": stage, "offsets": offsets, "sorted_tokens": tokens, "sorted_routes": routes,
        "experts": experts, "groups": groups, "counts": counts, "cold_rows": cold_rows, "cold_dest": cold_dest,
        "hidden_codes": hidden_q[0], "hidden_scales": hidden_q[1], "hidden_globals": hidden_q[2],
        "route_codes": inner_q[0], "route_scales": inner_q[1], "route_globals": inner_q[2],
        "activated": activated, "parts": parts, "active": len(hidden),
    }

    def run():
        for phase, (grid, name, args, constants, guard) in enumerate(phases):
            if guard is not None:
                grid = (guard * len(hidden), 1, 1)
            options = dict(num_warps=constants.get("WARPS_N", constants.get("COPY_WARPS", 4)),
                           enable_fp_fusion=False)
            if name == "grouped_project_compact_m8":
                options.update(num_stages=constants["STAGES"], maxnreg=compact_register_limit(params, phase))
            kernel = getattr(compact, name)[grid](
                *(values[arg] if isinstance(arg, str) else arg for arg in args), **constants, **options,
            )
            assert kernel.n_spills == 0, (name, phase)
        return output[:len(hidden)].clone()

    cold = run()
    assert counts[1].item() == 4
    hot = run()
    assert counts[1].item() == 0
    assert (hot - cold).abs().max().item() == 0.0
    for hot_phase, cold_phase in ((3, 6), (5, 8)):
        assert phases[hot_phase][3] | {"COLD": True} == phases[cold_phase][3]


@pytest.mark.gpu
@pytest.mark.nvidia
@pytest.mark.parametrize("tokens", [1, 8, 16])
def test_compact_small_t_matches_legacy_tiles(sm120, mapped_case, tokens):
    from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120 import verify_nvfp4_moe_m8 as compact

    hidden, ids, scores = parity_inputs(sm120, list(range(5, 18)))
    gather = torch.cuda.Stream(device=sm120)
    legacy = compact.make_workspace(sm120, SLOT_BYTES)
    expected = [
        compact.launch_compact_m8(x, routes, scale, mapped_case, 0, 1, SLOT_BYTES, legacy, gather).clone()
        for x, routes, scale in ((hidden, ids, scores), (hidden.flip(0), ids.flip(0), scores.flip(0)))
    ]
    workspace = compact.make_workspace(sm120, SLOT_BYTES, tokens=16)
    inputs = [torch.cat((value, value.flip(0)))[:tokens] for value in (hidden, ids, scores)]
    output = compact.launch_compact_m8(*inputs, mapped_case, 0, 1, SLOT_BYTES, workspace, gather)
    assert torch.equal(output, torch.cat(expected)[:tokens])


@pytest.mark.gpu
@pytest.mark.nvidia
def test_compact_cuda_graph_fork_join(sm120, mapped_case):
    from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120 import verify_nvfp4_moe_m8 as compact

    hidden, ids, scores = parity_inputs(sm120, list(range(5, 30)))
    reference = prefill_output(hidden, ids, scores, mapped_case)
    initial_resident = mapped_case["resident_base"].clone()
    initial_offsets = mapped_case["expert_offsets"].clone()
    workspace = compact.make_workspace(sm120, SLOT_BYTES)
    compute = torch.cuda.Stream(device=sm120)
    gather = torch.cuda.Stream(device=sm120)
    shared = torch.zeros(1, device=sm120)

    def launch():
        return compact.launch_compact_m8(
            hidden, ids, scores, mapped_case, 0, 1, SLOT_BYTES, workspace, gather,
            shared_expert=lambda: shared.add_(1),
        )

    compute.wait_stream(torch.cuda.current_stream(sm120))
    with torch.cuda.stream(compute):
        launch()
        mapped_case["resident_base"].copy_(initial_resident)
        mapped_case["expert_offsets"].copy_(initial_offsets)
        shared.zero_()
    torch.cuda.current_stream(sm120).wait_stream(compute)
    torch.cuda.synchronize(sm120)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=compute):
        output = launch()
    for replay, expected_cold in enumerate((2, 1), start=1):
        graph.replay()
        assert int(shared) == replay
        assert int(workspace[0][5][1]) == expected_cold
        assert_parity(output, reference)
    ids.fill_(9)
    reference = prefill_output(hidden, ids, scores, mapped_case)
    graph.replay()
    assert int(workspace[0][5][1]) == 0
    assert_parity(output, reference)


def test_compact_combine_folds_routes_in_order():
    from triton.runtime.interpreter import InterpretedFunction

    from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_nvfp4_moe_m8 import (
        combine_compact_m8,
    )

    parts = torch.arange(8 * 8 * 2048, dtype=torch.float32).view(8, 8, 2048) / 2048
    parts[:, 0, ::2] = 1e9
    parts[:, 2, ::2] = -1e9
    expected = parts[:, 0].clone()
    for route in range(1, 8):
        expected.add_(parts[:, route])
    output = torch.empty_like(expected)
    InterpretedFunction(combine_compact_m8.fn)[(64, 1, 1)](parts, output)
    torch.testing.assert_close(output, expected, atol=0, rtol=0)


def test_shared_gate_up_and_row_quantization_are_bit_exact():
    import os
    import subprocess
    import sys

    subprocess.run(
        [sys.executable, __file__],
        env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )


if __name__ == "__main__":
    import numpy as np
    import triton.language as tl
    from triton.runtime import interpreter as _triton_interp
    from triton.runtime.interpreter import TensorHandle

    _orig_patch_lang = _triton_interp._patch_lang

    def _patch_lang_numpy2(fn):
        scope = _orig_patch_lang(fn)
        scope.set_attr(tl.tensor, "__index__", lambda self: int(self.handle.data.item()))
        return scope

    _triton_interp._patch_lang = _patch_lang_numpy2

    from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120 import verify_nvfp4_moe_m8 as compact

    magnitudes = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.], dtype=np.float32)
    fp4 = np.concatenate((magnitudes, -magnitudes))
    fp8 = torch.arange(256).to(torch.uint8).view(torch.float8_e4m3fn).float().numpy()

    def unpack(packed, scales):
        codes = packed.handle.data
        pairs = np.stack((fp4[codes & 15], fp4[codes >> 4]), -1)
        scale = np.repeat(fp8[scales.handle.data], 16, axis=-1)
        return pairs.reshape(scale.shape) * scale

    def dot_scaled(a, sa, a_format, w, sw, w_format, acc):
        assert a_format == w_format == "e2m1"
        transposed = tl.tensor(TensorHandle(w.handle.data.T, tl.uint8), w.type)
        result = acc.handle.data + unpack(a, sa) @ unpack(transposed, sw).T
        return tl.tensor(TensorHandle(result, tl.float32), acc.type)

    def pack_e2m1(asm, constraints, operands, **kwargs):
        assert "cvt.rn.satfinite.e2m1x2" in asm

        def encode(value):
            x = value.handle.data
            distance = np.abs(np.abs(x)[..., None] - magnitudes)
            # Favor even encodings when the distance ties.
            best = np.argmin(distance[..., [0, 2, 4, 6, 1, 3, 5, 7]], axis=-1)
            code = np.array([0, 2, 4, 6, 1, 3, 5, 7], dtype=np.uint32)[best]
            return code | (np.signbit(x).astype(np.uint32) << 3)

        lo, hi = operands
        packed = encode(lo) | (encode(hi) << 4)
        result_type = tl.block_type(tl.uint32, list(packed.shape))
        return tl.tensor(TensorHandle(packed, tl.uint32), result_type)

    # The CPU interpreter supplies scheduling and memory semantics. These
    # adapters evaluate the two NVIDIA instructions it cannot execute.
    tl.dot_scaled = dot_scaled
    tl.inline_asm_elementwise = pack_e2m1
    compact.tle.gpu.set_layout = lambda value, layout: value
    rng = torch.Generator().manual_seed(329)
    n, k = 512, 2048
    projection_size = n * (k // 2 + k // 16)
    up_offset = projection_size + 128
    bank = torch.empty(up_offset * 2, dtype=torch.uint8)
    for offset in (0, up_offset):
        bank[offset:offset + n * k // 2].random_(0, 256, generator=rng)
        bank[offset + n * k // 2:offset + projection_size].random_(40, 54, generator=rng)
        bank[offset + projection_size:offset + projection_size + 4].view(torch.float32).fill_(0.05)
    layers = torch.zeros(18, dtype=torch.int64)
    layers[10] = up_offset
    expert_offsets = torch.zeros(512, dtype=torch.int64)
    route = route_buffers("cpu")
    offsets, tokens, routes, experts, groups, counts, cold_rows, cold_dest = route
    offsets[:2] = torch.tensor([0, 4])
    tokens[:4] = torch.tensor([0, 2, 2, 7])
    experts[0] = groups[0] = groups[128] = 0
    groups[256] = counts[0] = 1
    cold_rows[:4] = 0
    codes = torch.randint(256, (8, k // 2), dtype=torch.uint8, generator=rng)
    scales = torch.randint(40, 54, (8, k // 16), dtype=torch.uint8, generator=rng)
    globals_ = torch.full((8,), .02, dtype=torch.float32)
    baseline = torch.zeros(64, n)
    fused = torch.zeros_like(baseline)
    for output, inline in ((baseline, False), (fused, True)):
        compact.grouped_project_compact_m8[(8,)](
            bank, layers, expert_offsets, offsets, tokens, routes, experts, groups, counts, cold_dest,
            codes, scales, globals_, output, torch.empty(64), 0, COLD=False, GATE_UP=True,
            BN=64, BK=256, WARPS_N=4, STAGES=2, FUSED_GATE=inline, enable_fp_fusion=False,
        )
    assert torch.equal(baseline.view(torch.int32), fused.view(torch.int32))

    def quantize(value):
        codes = torch.zeros(64, n // 2, dtype=torch.uint8)
        scales = torch.zeros(64, n // 16, dtype=torch.uint8)
        globals_ = torch.zeros(64)
        compact.quantize_activated_m8[(1,)](value, codes, scales, globals_, cold_rows, counts, COLD=False)
        return codes, scales, globals_.view(torch.int32)

    for expected, actual in zip(quantize(baseline), quantize(fused), strict=True):
        assert torch.equal(expected, actual)
