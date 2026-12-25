# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Standalone NVFP4 bank parity on one SM120 device."""

import re

import numpy as np
import pytest
import torch
import triton as tr

from flagmega.artifacts.source_layout import nvfp4_bank_tables
from flagmega.evaluator.math_ref.quantized.routed_experts import gather, ordered_combine, project_nvfp4
from flagmega.ir.bufferization.memory_pool import NVFP4ExpertLayout


def make_case():
    layout = NVFP4ExpertLayout(1, 9, 8, 2048, 512, 4)
    descriptors, offsets = nvfp4_bank_tables(layout)
    descriptors = np.frombuffer(descriptors, dtype="<i8").reshape(1, 18).copy()
    offsets = np.frombuffer(offsets, dtype="<i8").reshape(1, 9, 2).copy()
    rng = np.random.default_rng(471)
    codes, block_scales, global_scales = [], [], []
    packed = np.zeros((layout.num_experts, layout.slot_bytes), dtype=np.uint8)
    for proj, ((rows, width), (offset, _, _, _)) in enumerate(zip(layout.projection_shapes, layout.components)):
        code = rng.integers(0, 256, (layout.num_experts, rows, width // 2), dtype=np.uint8)
        scale_values = rng.choice(np.array([0.001953125, 0.125, 0.25, 0.5, 1., 3.], dtype=np.float32),
                                  (layout.num_experts, rows, width // 16))
        scale = torch.from_numpy(scale_values).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
        global_scale = np.linspace(0.01, 0.03, layout.num_experts, dtype="<f4") * (proj + 1)
        code_end = offset + rows * (width // 2)
        scale_end = code_end + rows * (width // 16)
        packed[:, offset:code_end] = code.reshape(layout.num_experts, -1)
        packed[:, code_end:scale_end] = scale.reshape(layout.num_experts, -1)
        packed[:, scale_end:scale_end + 4] = global_scale.view(np.uint8).reshape(-1, 4)
        codes.append(code)
        block_scales.append(scale_values)
        global_scales.append(global_scale)
    ids = np.array([[8, 3, 4, 1, 6, 0, 5, 2]], dtype=np.int32)
    scores = np.array([[.01, .01, .03, .1, .2, .4, .04, .21]], dtype=np.float32)
    x = rng.normal(0., 0.1, (1, 2048)).astype(np.float32)
    return layout, descriptors, offsets, packed, ids, scores, x, (codes, block_scales, global_scales)


def reference(ids, x, parts):
    table = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6],
                     dtype=np.float32)
    weights = []
    for codes, scales, multiplier in zip(*parts):
        codes = codes[ids[0]]
        rows = np.stack((codes % 16, codes // 16), axis=-1).reshape(*codes.shape[:-1], -1)
        weights.append(table[rows] * np.repeat(scales[ids[0]], 16, axis=-1)
                       * multiplier[ids[0], None, None])
    gate, up = (np.einsum("erk,k->er", weights[i], x[0]) for i in (0, 1))
    activation = (gate / (1 + np.exp(-gate))) * up
    down = np.einsum("erk,ek->er", weights[2], activation)
    return np.stack((gate, up)), down


def test_nvfp4_bank_cpu_reference():
    layout, desc, offsets, packed, ids, scores, x, parts = make_case()
    resident = packed[:layout.resident_count].ravel()
    cold = packed[layout.resident_count:].ravel()
    stage = gather(cold, desc, offsets, ids, 0, stage_slot_bytes=layout.slot_bytes)
    gate_up = project_nvfp4(resident, stage, desc, offsets, ids, x, 0, gate_up=True, rows=512)
    down = project_nvfp4(resident, stage, desc, offsets, ids, gate_up, 0, gate_up=False, rows=2048)
    expected_gate, expected_down = reference(ids, x, parts)
    np.testing.assert_allclose(gate_up, expected_gate, atol=1e-3, rtol=0)
    np.testing.assert_allclose(down, expected_down, atol=1e-3, rtol=0)
    np.testing.assert_allclose(ordered_combine(down, scores), scores @ expected_down, atol=1e-3, rtol=0)


@pytest.mark.gpu
def test_nvfp4_bank_mapped_gather_and_gemv(tmp_path):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    from flagmega.runtime.backends.triton.kernels.portable.routed_experts import (
        gather_mapped_experts, routed_combine, routed_project_nvfp4,
    )
    from flagmega.runtime.memory.source_rdata import (
        _MappedBankPointer, _PinnedBankArena, _ReadonlyRegistrationUnsupported, _RegisteredFile,
    )
    import hashlib

    layout, descriptors, offsets, packed, ids, scores, x, parts = make_case()
    count = layout.resident_count
    cold_path = tmp_path / "cold.bin"
    cold_path.write_bytes(packed[count:].tobytes())
    expected_gate, expected_down = reference(ids, x, parts)
    resident, desc, offsets_gpu, ids_gpu, scores_gpu, hidden = (
        torch.from_numpy(value).cuda() for value in (packed[:count].ravel(), descriptors, offsets, ids, scores, x))
    stage = torch.full((layout.top_k * layout.slot_bytes,), 0xab, dtype=torch.uint8, device="cuda")
    gates = torch.empty((2, 8, 512), dtype=torch.float32, device="cuda")
    down = torch.empty((8, 2048), dtype=torch.float32, device="cuda")
    combined = torch.empty((1, 2048), dtype=torch.float32, device="cuda")
    try:
        mapping = _RegisteredFile(cold_path)
    except _ReadonlyRegistrationUnsupported:
        checksum = hashlib.sha256(packed[count:]).hexdigest()
        mapping = _PinnedBankArena(cold_path, cold_path.stat().st_size, checksum)
    try:
        copy_tile = 16384
        gather_kernel = gather_mapped_experts[(tr.cdiv(layout.expert_bytes, copy_tile), 8, 1)](
            _MappedBankPointer(mapping, torch.uint8), desc, offsets_gpu, ids_gpu, stage,
            LAYER=0, NUM_EXPERTS=9, STAGE_SLOT_BYTES=layout.slot_bytes, COPY_TILE_BYTES=copy_tile, num_warps=4,
        )
        assert "ld.global.v4.b32" in gather_kernel.asm["ptx"]
        assert "st.global.v4.b32" in gather_kernel.asm["ptx"]
        common = dict(LAYER=0, NUM_EXPERTS=9, TOP_K=8, STAGE_SLOT_BYTES=layout.slot_bytes,
                      num_warps=4, enable_fp_fusion=False)
        legacy_gates = torch.empty_like(gates)
        legacy_down = torch.empty_like(down)
        for vectorized, gate_output, down_output in ((False, legacy_gates, legacy_down), (True, gates, down)):
            routed_project_nvfp4[(128, 8, 2)](resident, stage, desc, offsets_gpu, ids_gpu, hidden, gate_output,
                                             GATE_UP=True, ROWS=512, WIDTH=2048, TILE_WIDTH=2048,
                                             TILE_ROWS=4, VECTORIZED=vectorized, **common)
            down_rows = 8 if vectorized else 4
            routed_project_nvfp4[(2048 // down_rows, 8, 1)](
                resident, stage, desc, offsets_gpu, ids_gpu, gate_output, down_output,
                GATE_UP=False, ROWS=2048, WIDTH=512, TILE_WIDTH=512, TILE_ROWS=down_rows,
                VECTORIZED=vectorized, **common,
            )
        torch.testing.assert_close(gates, legacy_gates, atol=0, rtol=0)
        torch.testing.assert_close(down, legacy_down, atol=0, rtol=0)
        tiled_gates, tiled_down = torch.empty_like(gates), torch.empty_like(down)
        gate_kernel = routed_project_nvfp4[(128, 8, 2)](
            resident, stage, desc, offsets_gpu, ids_gpu, hidden, tiled_gates,
            GATE_UP=True, ROWS=512, WIDTH=2048, TILE_WIDTH=2048, TILE_ROWS=4, BLOCK_K=256, NATIVE_UNPACK=True, **common,
        )
        down_kernel = routed_project_nvfp4[(256, 8, 1)](
            resident, stage, desc, offsets_gpu, ids_gpu, gates, tiled_down,
            GATE_UP=False, ROWS=2048, WIDTH=512, TILE_WIDTH=512, TILE_ROWS=8, BLOCK_K=128, NATIVE_UNPACK=True, **common,
        )
        assert gate_kernel.n_spills == down_kernel.n_spills == 0
        torch.testing.assert_close(tiled_gates, gates, atol=1e-4, rtol=0)
        torch.testing.assert_close(tiled_down, down, atol=1e-4, rtol=0)
        activated = torch.empty_like(gates[:1])
        paired_down = torch.empty_like(down)
        paired_gate_kernel = routed_project_nvfp4[(128, 8, 1)](
            resident, stage, desc, offsets_gpu, ids_gpu, hidden, activated,
            GATE_UP=True, ROWS=512, WIDTH=2048, TILE_WIDTH=2048, TILE_ROWS=4, BLOCK_K=512,
            NATIVE_UNPACK=True, PREACTIVATED=True, **common,
        )
        paired_down_kernel = routed_project_nvfp4[(256, 8, 1)](
            resident, stage, desc, offsets_gpu, ids_gpu, activated, paired_down,
            GATE_UP=False, ROWS=2048, WIDTH=512, TILE_WIDTH=512, TILE_ROWS=8, BLOCK_K=512,
            NATIVE_UNPACK=True, PREACTIVATED=True, **common,
        )
        assert paired_gate_kernel.n_spills == paired_down_kernel.n_spills == 0
        assert re.search(r"ld\.global[^\n]*\.v4\.b32", paired_down_kernel.asm["ptx"])
        torch.testing.assert_close(activated[0], torch.nn.functional.silu(gates[0]) * gates[1],
                                   atol=1e-4, rtol=0)
        torch.testing.assert_close(paired_down, down, atol=1e-4, rtol=0)
        routed_combine[(16, 1, 1)](down, scores_gpu, combined, num_warps=4)
        torch.cuda.synchronize()
        staged = stage.cpu().numpy().reshape(8, -1)
        for rank, expert in enumerate(ids[0]):
            expected = packed[expert, :layout.expert_bytes] if expert >= count else 0xab
            np.testing.assert_array_equal(staged[rank, :layout.expert_bytes], expected)
        np.testing.assert_allclose(gates.cpu().numpy(), expected_gate, atol=3e-6, rtol=1e-5)
        np.testing.assert_allclose(down.cpu().numpy(), expected_down, atol=3e-6, rtol=1e-5)
        np.testing.assert_allclose(combined.cpu().numpy(), scores @ expected_down, atol=3e-6, rtol=1e-5)
    finally:
        torch.cuda.synchronize()
        mapping.close()


@pytest.mark.parametrize(
    "family,inputs,output,expected,block_k",
    [
        ("routed_experts_nvfp4_gate_up", {"hidden": (1, 2048)}, (1, 8, 512), (128, 8, 1), 512),
        ("routed_experts_nvfp4_down", {"gate_up": (1, 8, 512)}, (8, 2048), (128, 8, 1), 512),
    ],
)
def test_preactivated_nvfp4_uses_multirow_tiles(family, inputs, output, expected, block_k):
    from flagmega.abi.programs.routed_experts import routed_launch as _launch

    inputs = {**inputs, "ids": (1, 8), "expert_offsets": (40, 256, 2), "stage_base": (8 * 1736704,)}
    grid, constants = _launch(family, {"layer_id": 0, "preactivated": True}, inputs, output, {"vectorized": True})
    assert grid == expected
    assert constants["BLOCK_K"] == block_k


@pytest.mark.gpu
def test_nvfp4_hit_and_miss_routes_match_serial_projection():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    from flagmega.runtime.backends.triton.kernels.portable.routed_experts import (
        gather_mapped_experts, plan_expert_cache, routed_project_nvfp4,
    )
    from flagmega.runtime.memory.expert_cache import cache_tables

    _, _, _, weights, ids, _, x, _ = make_case()
    layout = NVFP4ExpertLayout(1, 9, 8, 2048, 512, 8)
    desc, offsets = nvfp4_bank_tables(layout)
    size = layout.slot_bytes
    ids[0, 6] = ids[0, 0]  # Two missing routes share one promotion.
    resident = torch.from_numpy(weights[:8].ravel()).cuda()
    initial, _ = cache_tables(layout, offsets, resident.data_ptr(), size, extended_descriptors=desc)
    cold, desc, offsets = (
        torch.frombuffer(bytearray(data), dtype=torch.uint8 if index == 0 else torch.int64).cuda()
        for index, data in enumerate((weights[8].tobytes() + weights[:8].tobytes(), desc, initial))
    )
    ids = torch.from_numpy(ids).cuda()
    x = torch.from_numpy(x).cuda()
    stage = torch.empty(8 * size, dtype=torch.uint8, device="cuda")
    activation = torch.empty((1, 8, 512), device="cuda")
    output = torch.empty((8, 2048), device="cuda")
    expected = torch.empty_like(output)
    caller = torch.cuda.current_stream()
    transfer = torch.cuda.Stream()
    cache = dict(LAYER=0, NUM_LAYERS=1, NUM_EXPERTS=9, TOP_K=8, STAGE_SLOT_BYTES=size)
    compute = dict(LAYER=0, NUM_EXPERTS=9, TOP_K=8, STAGE_SLOT_BYTES=size, num_warps=4,
                   enable_fp_fusion=False, NATIVE_UNPACK=True, PREACTIVATED=True, VECTORIZED=True)

    def project(phase, target):
        routes = 1 if phase == 2 else 8
        gate = routed_project_nvfp4[(128, routes, 1)](
            resident, stage, desc, offsets, ids, x, activation, GATE_UP=True, ROWS=512, WIDTH=2048,
            TILE_WIDTH=2048, TILE_ROWS=4, BLOCK_K=512, CACHE_PHASE=phase, CACHE_LAYERS=1, **compute,
        )
        down = routed_project_nvfp4[(128, routes, 1)](
            resident, stage, desc, offsets, ids, activation, target, GATE_UP=False, ROWS=2048, WIDTH=512,
            TILE_WIDTH=512, TILE_ROWS=16, BLOCK_K=512, CACHE_PHASE=phase, CACHE_LAYERS=1, **compute,
        )
        assert gate.n_spills == down.n_spills == 0
        assert gate.n_regs <= 96

    plan_expert_cache[(1,)](cold, desc, offsets, ids, stage, num_warps=1, **cache)
    transfer.wait_stream(caller)
    with torch.cuda.stream(transfer):
        copy = gather_mapped_experts[(8,)](
            cold, desc, offsets, ids, stage, COPY_CTAS=8, COPY_TILE_BYTES=8192, num_warps=8, **cache,
        )
    assert copy.n_spills == 0
    project(1, output)
    caller.wait_stream(transfer)
    project(2, output)
    project(0, expected)
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
@pytest.mark.gpu
def test_consecutive_fp32_route_reduction_in_gated_inject():
    import torch
    from flagmega.runtime.backends.triton.kernels.portable.routed_experts import routed_combine
    from flagmega.runtime.backends.triton.kernels.portable.residual_inject import gated_residual_inject

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120")
    device = "cuda"
    generator = torch.Generator(device=device).manual_seed(45)
    parts = torch.randn((8, 256), generator=generator, device=device)
    scores = torch.randn(8, generator=generator, device=device)
    reduced = torch.empty_like(parts[0])
    streams = torch.randn(1024, generator=generator, device=device)
    activation, weights, shared = (torch.randn(256, generator=generator, device=device) for _ in range(3))
    injection = torch.randn(4, generator=generator, device=device)
    expected, actual = torch.empty_like(streams), torch.empty_like(streams)
    routed_combine[(2,)](parts, scores, reduced, HIDDEN_DIM=256)
    geometry = (256, 256, 1024, 256, 4, 256, 256, 0, False, 0.25, 2.0)
    gated_residual_inject[(4,)](streams, activation, weights, shared, reduced, injection, expected, *geometry)
    gated_residual_inject[(4,)](
        streams, activation, weights, shared, parts, injection, actual, *geometry, route_scores=scores, ROUTES=8,
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.nvidia
@pytest.mark.parametrize("tokens", (2, 65))
def test_grouped_route_count_excludes_padding(tokens):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
        pytest.skip("Requires an SM120 CUDA device")
    from flagmega.abi.programs.routed_experts import GROUPED_ROUTE_BLOCK
    from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.prefill_nvfp4_moe import count_routes

    top_k, experts = 8, 256
    ids = torch.arange(tokens * top_k, device="cuda", dtype=torch.int32) % experts
    blocks = tr.cdiv(ids.numel(), GROUPED_ROUTE_BLOCK)
    counts = torch.empty((experts, blocks), device="cuda", dtype=torch.int32)
    count_routes[(blocks,)](ids, counts, tokens, top_k, experts, experts, GROUPED_ROUTE_BLOCK, blocks)
    assert torch.equal(counts.sum(1), torch.bincount(ids, minlength=experts))


def test_grouped_prefill_uses_shared_activation_gate_tiles():
    from flagmega.codegen.triton.renderers.moe.routed_grouped import grouped_phases

    phases = grouped_phases(tokens=2048, top_k=8, experts=256, hidden=2048, intermediate=512, layer=1)
    project = {constants["GATE_UP"]: constants for _, entry, _, constants, _ in phases
               if entry == "grouped_project"}
    assert (project[True]["BM"], project[True]["BN"], project[True]["BK"]) == (64, 32, 256)
    assert (project[True]["WARPS_M"], project[True]["WARPS_N"], project[True]["STAGES"]) == (2, 2, 2)
    assert project[True]["PAIRED_GATE"] is True
    assert (project[False]["BM"], project[False]["BN"], project[False]["BK"]) == (64, 128, 256)
    assert (project[False]["WARPS_M"], project[False]["WARPS_N"], project[False]["STAGES"]) == (2, 2, 1)


@pytest.mark.gpu
def test_grouped_scatter_preserves_route_order_in_partial_blocks():
    import torch
    import triton

    from flagmega.abi.programs.routed_experts import GROUPED_ROUTE_BLOCK
    from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.prefill_nvfp4_moe import (
        count_routes,
        prefix_routes,
        scatter_routes,
    )

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    tokens, top_k, experts = 137, 8, 256
    block = GROUPED_ROUTE_BLOCK
    blocks = triton.cdiv(tokens * top_k, block)
    device = "cuda"
    directed = torch.arange(tokens * top_k, device=device, dtype=torch.int32)
    ids = (directed * 59 % 509) % experts
    ids[:block] = 0
    counts = torch.empty((experts, blocks), device=device, dtype=torch.int32)
    offsets = torch.empty(experts + 1, device=device, dtype=torch.int32)
    block_offsets = torch.empty_like(counts)
    sorted_tokens = torch.full_like(ids, -1)
    sorted_routes = torch.full_like(ids, -1)
    count_routes[(blocks,)](ids, counts, tokens, top_k, experts, experts, block, blocks)
    prefix_routes[(1,)](counts, offsets, block_offsets, tokens, top_k, experts, experts, block, blocks,
                        triton.next_power_of_2(blocks))
    scatter_routes[(blocks,)](ids, block_offsets, sorted_tokens, sorted_routes, tokens, top_k, block, blocks)
    assert torch.equal(sorted_tokens * top_k + sorted_routes, ids.argsort(stable=True))
    assert torch.equal(offsets[1:], torch.bincount(ids, minlength=experts).cumsum(0))


@pytest.mark.gpu
@pytest.mark.nvidia
@pytest.mark.parametrize("mode", (1, 2))
def test_grouped_quantize_expert_row_tiles_preserve_codes(mode):
    from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.prefill_nvfp4_moe import (
        quantize_expert_rows,
        quantize_rows,
    )

    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
        pytest.skip("Requires an SM120 CUDA device")
    width, planes = 512, 2
    x = torch.randn((37, width), generator=torch.Generator(device="cuda").manual_seed(67), device="cuda")
    x[0].zero_()
    offsets = torch.tensor([0, 17, 17, 25, 37], device="cuda", dtype=torch.int32)
    table = torch.tensor([[0, -1], [0, -1], [-1, 0], [-1, 0]], device="cuda", dtype=torch.int64)
    stages = torch.tensor([-1, -1, 1, 0, 3, 2], device="cuda", dtype=torch.int32)
    reference = (
        torch.empty((37, planes, width // 2), dtype=torch.uint8, device="cuda"),
        torch.empty((37, planes, width // 16), dtype=torch.uint8, device="cuda"),
        torch.empty((37,), device="cuda"),
    )
    result = tuple(torch.full_like(tensor, 173) for tensor in reference)
    quantize_rows[(37,)](x, *reference, width, planes, enable_fp_fusion=False)
    quantize_expert_rows[(2, 4 if mode == 1 else 2)](
        x, *result, offsets, table, 0, stages, width, planes, 4, mode, ROWS=4, enable_fp_fusion=False,
    )
    active = slice(0, 17) if mode == 1 else slice(17, 37)
    inactive = slice(17, 37) if mode == 1 else slice(0, 17)
    for actual, expected in zip(result, reference, strict=True):
        torch.testing.assert_close(actual[active], expected[active], rtol=0, atol=0)
        assert torch.all(actual[inactive] == 173)
