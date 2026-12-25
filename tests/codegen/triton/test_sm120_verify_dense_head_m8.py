# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Numerical gates for the standalone SM120 eight-token verify kernels."""

from types import SimpleNamespace

import pytest
import torch

from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120 import verify_dense_m8 as m8
from flagmega.evaluator.providers.nn.quantized import evaluate_pack_int8_weight


def pack_head(weight):
    node = SimpleNamespace(attrs={"block_k": 32, "scale_dtype": "float16", "bit_planes": "dp4a_3_3_2"})
    params = SimpleNamespace(weight=SimpleNamespace(read=lambda args: args[0]))
    return evaluate_pack_int8_weight(params, node, [weight], SimpleNamespace(torch=torch))


@pytest.mark.parametrize(("bits", "radius"), [(4, 7.5), (6, 1.5)])
def test_head_bound(bits, radius):
    codes = torch.arange(-128, 128, dtype=torch.float64)
    step = 2 ** (8 - bits)
    midpoint = (codes / step).floor() * step + (step - 1) / 2
    assert (codes - midpoint).abs().max() == radius
    x = torch.randn(8, 256, generator=torch.Generator().manual_seed(4), dtype=torch.float64)
    xq = (x * 16).round() / 16
    error = radius * x.abs().sum(-1) + midpoint.abs().max() * (x - xq).abs().sum(-1)
    assert torch.all(((x * codes).sum(-1) - (xq * midpoint).sum(-1)).abs() <= error)
    # The coefficient is attained at each interval endpoint, including negative codes.
    endpoint = (codes - midpoint).abs() == radius
    direction = (codes[endpoint] - midpoint[endpoint]).sign()
    assert (direction * (codes[endpoint] - midpoint[endpoint])).sum() == radius * endpoint.sum()


def test_head_five_plane_layout():
    source = torch.arange(-127, 129, dtype=torch.float32).reshape(8, 32)
    source[::2, 0] = -127
    source[1::2, 0] = 127
    packed, scales = pack_head(source)
    hi2, b5, b4, mid2, lo2 = m8.head_plane_views(packed)
    assert [p.numel() for p in (hi2, b5, b4, mid2, lo2)] == [16, 8, 8, 16, 16]
    groups = []
    for group in range(8):
        shift = 2 * (group % 4)
        word = (hi2.reshape(-1, 2)[:, group // 4] >> shift & 0x03030303) << 6
        word |= (b5 >> group & 0x01010101) << 5
        word |= (b4 >> group & 0x01010101) << 4
        word |= (mid2.reshape(-1, 2)[:, group // 4] >> shift & 0x03030303) << 2
        word |= lo2.reshape(-1, 2)[:, group // 4] >> shift & 0x03030303
        groups.append(word.contiguous().view(torch.int8).reshape(-1, 4))
    codes = torch.stack(groups, dim=1).reshape_as(source)
    want = (source / (source.abs().amax(1, keepdim=True) / 127)).round().to(torch.int8)
    torch.testing.assert_close(codes, want, rtol=0, atol=0)
    col = torch.arange(32)
    shift = (col % 4) * 8 + (col % 16 // 4) * 2
    high = hi2.reshape(8, 2)[:, col // 16]
    b5_word = (b5[:, None] >> ((col % 4) * 8 + col // 4)) & 1
    b4_word = (b4[:, None] >> ((col % 4) * 8 + col // 4)) & 1
    coarse = ((((high >> shift) & 3) << 6) | (b5_word << 5) | (b4_word << 4)).to(torch.int8)
    torch.testing.assert_close(coarse, ((want >> 4) << 4), rtol=0, atol=0)
    assert scales.shape == (8, 1)


def q6_fixture(n, k, generator):
    x = torch.randn(8, k, generator=generator)
    x[0, :32] = 0
    w = torch.randint(0, 256, (n, k // 256, 210), dtype=torch.uint8, generator=generator)
    # Positive and negative, exactly representable deltas on odd/even blocks.
    w[:, ::2, 208:] = torch.tensor([0, 16], dtype=torch.uint8)
    w[:, 1::2, 208:] = torch.tensor([0, 144], dtype=torch.uint8)
    w[..., 192:208] = torch.randint(-8, 9, (n, k // 256, 16), dtype=torch.int8, generator=generator).view(torch.uint8)
    return x, w.flatten(1)


def q6_reference(x, packed, paired):
    from flagmega.ir.formats.quantized import decode_native_rows

    width = x.shape[1]
    blocks = x.reshape(8, -1, 32)
    scale = blocks.abs().amax(-1, keepdim=True) * (1 / 127)
    normalized = blocks / torch.where(scale > 0, scale, 1.0)
    magnitude = normalized.abs()
    integer = magnitude.floor()
    q8 = torch.copysign(integer + (magnitude - integer >= .5), normalized) * scale.half().float()
    native = decode_native_rows(packed, "Q6_K", logical_k=width)
    out = q8.reshape_as(x).double() @ native.double().T
    if paired:
        gate, up = out.chunk(2, dim=1)
        out = torch.nn.functional.silu(gate) * up
    return out.float()


@pytest.mark.parametrize("paired", [False, True])
def test_q6_reference(paired):
    x, packed = q6_fixture(8, 512, torch.Generator().manual_seed(39))
    values = q6_reference(x, packed, paired)
    assert values.shape == (8, 4 if paired else 8)
    assert torch.isfinite(values).all()
    zero_values = q6_reference(torch.zeros_like(x), packed, paired)
    torch.testing.assert_close(zero_values, torch.zeros_like(values), rtol=0, atol=0)


def test_q6_signed_bytes_match_scalar_subtraction():
    codes = torch.arange(64, dtype=torch.int64)
    word = codes | (codes.flip(0) << 8) | (codes.roll(9) << 16) | (codes.roll(17) << 24)
    signed = ((word | 0x80808080) - 0x20202020) ^ 0x80808080
    for shift in (0, 8, 16, 24):
        actual = (signed >> shift).to(torch.int8).to(torch.int64)
        expected = ((word >> shift) & 255) - 32
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def hc8_dot(x, weights, scales):
    x = x.reshape(x.shape[0], -1, 32)
    d = (x.abs().amax(2, keepdim=True) / 127).clamp_min(1e-12)
    codes = (x / d).round()
    w = weights.view(torch.int8).reshape(*scales.shape, 32)
    products = (codes.double() * d).flatten(1) @ (w.double() * scales[..., None]).flatten(1).T
    return products.float()


def hc8_reference(streams, residual, gates, affine, weights):
    updated = streams + gates[..., None] * residual[:, None, :]
    norm = updated * (updated.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * affine
    down, down_scale, up, up_scale = weights
    logits = hc8_dot(norm.flatten(1), down, down_scale) * 0.25
    head = torch.nn.functional.silu(logits[:, :256])
    injection = 2 * logits[:, 256:].sigmoid()
    up_logits = hc8_dot(head, up, up_scale).reshape_as(norm)
    mixed = (norm * up_logits.sigmoid()).sum(1) * 0.5
    return updated, norm, head, injection, mixed


def hc8_fixture(generator):
    streams = torch.randn(8, 4, 2048, generator=generator)
    residual = torch.randn(8, 2048, generator=generator) * 0.125
    gates = torch.rand(8, 4, generator=generator)
    affine = (torch.randn(4, 2048, generator=generator) * 0.125 + 1).bfloat16()
    weights = []
    for n, k in ((260, 8192), (8192, 256)):
        codes = torch.randint(-32, 32, (n, k), generator=generator, dtype=torch.int8).view(torch.uint8)
        scales = (torch.rand(n, k // 32, generator=generator) / (16 * k**0.5)).half()
        weights.extend((codes, scales))
    return streams, residual, gates, affine, weights


def test_hc8_reference_zero_projection():
    streams, residual, gates, affine, weights = hc8_fixture(torch.Generator().manual_seed(3))
    weights[0].zero_()
    updated, norm, head, injection, mixed = hc8_reference(streams, residual, gates, affine, weights)
    assert (updated.shape, norm.shape) == ((8, 4, 2048), (8, 4, 2048))
    assert (head.shape, injection.shape, mixed.shape) == ((8, 256), (8, 4), (8, 2048))
    torch.testing.assert_close(head, torch.zeros_like(head), rtol=0, atol=0)
    torch.testing.assert_close(injection, torch.ones_like(injection), rtol=0, atol=0)
    torch.testing.assert_close(mixed, norm.sum(1) * 0.25, rtol=0, atol=0)


@pytest.fixture
def sm120():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires CUDA SM120")
    return torch.device("cuda", torch.cuda.current_device())


def flagmega_cli(*args):
    import json
    import shlex
    import subprocess
    import sys

    command = [sys.executable, "-m", "flagmega", *map(str, args), "--json"]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, f"{shlex.join(command)}\n{result.stdout}{result.stderr}"
    return json.loads(result.stdout)


def q6_m1_baseline(tmp_path, x, packed, out, paired):
    from flagmega import ir
    from flagmega.runtime import GeneratedTirCallGraphModule, load
    from tests.codegen.triton.kernels.block_fp8.test_q6_k_dp4a_q8 import projection

    n = packed.shape[0]
    k = x.shape[1]
    source = ir.emit_module(projection(k, n, paired=paired), tmp_path / "source.py")
    artifact = tmp_path / "m1"
    flagmega_cli("verify", source, "--expect-stage", "imported", "--expect-dialect", "high_level")
    flagmega_cli("compile", "--input", source, "--target", "nvidia-sm120",
                 "--codegen-backend", "triton", "--emit-executable", "--output", artifact)
    flagmega_cli("verify", artifact / "ir/final.py", "--expect-stage", "bufferized_tir",
                 "--expect-dialect", "bufferized_tir")
    manifest = flagmega_cli("artifact", "verify", artifact)["artifact"]
    assert any(selection["candidate_id"].startswith("tir.block_fp8.q6_k_dp4a_q8")
               for selection in manifest["selections"])
    with load(artifact, device=str(x.device)) as runtime:
        scale = torch.ones((n, k // 256), device=x.device)
        operands = {"weight": packed, "scale": scale}
        for t in range(8):
            operands["value"] = x[t:t + 1]
            arguments = tuple(out[t:t + 1] if spec["role"] == "result" else operands[spec["value"]]
                              for spec in runtime.external_arguments)
            if t == 0:
                GeneratedTirCallGraphModule.prepare(runtime, *arguments)
            GeneratedTirCallGraphModule.run_into(runtime, *arguments)
        torch.cuda.synchronize(x.device)


@pytest.mark.gpu
@pytest.mark.parametrize(("k", "paired"), [(512, False), (2048, True), (4096, False)])
def test_q6_m8_vs_eight_m1(sm120, tmp_path, k, paired):
    n = 1024 if paired else 2048
    x, packed = q6_fixture(n, k, torch.Generator().manual_seed(25))
    reference = q6_reference(x, packed, paired)
    x, packed = x.to(sm120), packed.to(sm120)
    codes = torch.empty((k // 128, 2, 32, 4), dtype=torch.int32, device=sm120)
    scales = torch.empty((k // 32, 8), dtype=torch.float16, device=sm120)
    expected = torch.empty_like(reference, device=sm120)
    out = torch.empty_like(expected)
    m8.launch_q6_k_m8(x, packed, codes, scales, out, paired, check_spills=True)
    q6_m1_baseline(tmp_path, x, packed, expected, paired)
    torch.testing.assert_close(out, expected, rtol=0, atol=1e-5)
    torch.testing.assert_close(out.cpu(), reference, rtol=0, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("tokens", [1, 3, 4, 8, 11, 16])
def test_q6_small_t_matches_legacy_tiles(sm120, tokens):
    n, k = 1024, 512
    x, packed = q6_fixture(n, k, torch.Generator().manual_seed(57))
    x, packed = x.to(sm120), packed.to(sm120)
    x = torch.cat((x, x.flip(0)))
    codes = torch.empty((16, k // 4), dtype=torch.int32, device=sm120)
    scales = torch.empty((16, k // 32), dtype=torch.float16, device=sm120)
    reference = torch.empty((16, n), device=sm120)
    for start in (0, 8):
        m8.q6_k_q8_1_prepare_m8[(k // 128,)](x[start:start + 8], codes, scales, k)
        m8.q6_k_dp4a_m8[(n // 8,)](codes, scales, packed, reference[start:start + 8], k, n, False, 8)
    result = torch.empty((tokens, n), device=sm120)
    m8.launch_q6_k_m8(x[:tokens], packed, codes, scales, result)
    assert torch.equal(result, reference[:tokens])


@pytest.mark.gpu
@pytest.mark.parametrize("tap_idx", [-1, 3])
def test_hc8_m8_parity_and_inline_tap(sm120, tap_idx):
    fixture = hc8_fixture(torch.Generator().manual_seed(13))
    expected = hc8_reference(*fixture)
    streams, residual, gates, affine = (tensor.to(sm120) for tensor in fixture[:4])
    down, down_scale, up, up_scale = (tensor.to(sm120) for tensor in fixture[4])
    updated, norm, head, injection, mixed = (torch.empty_like(t, device=sm120) for t in expected)
    codes = torch.empty((64, 2, 32, 4), dtype=torch.int32, device=sm120)
    scales = torch.empty((256, 8), device=sm120)
    partials = torch.empty((4, 8, 260), device=sm120)
    taps = torch.full((8, 5, 2048), -100, dtype=torch.bfloat16, device=sm120)
    prep = m8.hc8_inject_norm_q8_m8[(4, 8)](
        streams, residual, gates, affine, updated, norm, codes, scales, num_warps=8, enable_fp_fusion=False,
    )
    down_kernel = m8.hc8_down_inject_m8[(65, 4)](codes, scales, down, down_scale, partials)
    up_kernel = m8.hc8_up_collapse_m8[(64,)](partials, up, up_scale, norm, head, injection, mixed, taps, tap_idx, num_warps=8)
    m8.require_spill_free(prep, down_kernel, up_kernel)
    for actual, want in zip((updated, norm, head, injection, mixed), expected, strict=True):
        torch.testing.assert_close(actual.cpu(), want, rtol=0, atol=1e-4)
    for idx in range(5):
        want = mixed.bfloat16() if idx == tap_idx else torch.full_like(taps[:, idx], -100)
        torch.testing.assert_close(taps[:, idx], want, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("scenario", ["skewed", "near_tie", "near_tie_fp32", "empty_seeds", "all_tied"])
def test_head_m8_exact_argmax(sm120, scenario):
    from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.int8_head import exact_rows_dp4a_planes

    n, k = (1031 if scenario == "all_tied" else 137), 2048
    generator = torch.Generator().manual_seed(879)
    weights = torch.randint(-24, 25, (n, k), generator=generator).float()
    x = torch.randn((8, k), generator=generator) * .125
    seeds = torch.full((8, 7), -1, dtype=torch.int32)
    if scenario == "skewed":
        x.zero_()
        # Only one row has the matching positive code in each token's active column.
        for t in range(8):
            row = 7 + 5 * t
            x[t, 4 * t] = 1.0
            weights[row, 4 * t] = 127
            seeds[t, :2] = torch.tensor([row, (row + 1) % n])
    elif scenario.startswith("near_tie"):
        x.zero_()
        x[:, 0] = .125
        x[:, 1] = torch.tensor([-1, 1] * 4) * 2**-16
        weights[6, :2] = torch.tensor([127, 1])
        weights[32, :2] = torch.tensor([127, 2])
        seeds[:, 0] = 6
    elif scenario == "all_tied":
        x.zero_()
        seeds[:, 0] = 7
    packed, scales = pack_head(weights)
    x, packed, scales = x.to(sm120), packed.to(sm120), scales.to(sm120)
    seeds = seeds.to(sm120) if scenario != "empty_seeds" else seeds[:, :0].contiguous().to(sm120)
    planes = m8.head_plane_views(packed)
    scratch = m8.head_m8_workspace(x, n)
    if scenario == "near_tie_fp32":
        scratch = scratch._replace(screened_upper=torch.empty_like(scratch.screened_upper, dtype=torch.float32))
        x = torch.empty(x.numel() + 1, device=sm120)[1:].view_as(x).copy_(x)
    result = m8.launch_screened_head_m8(x, planes, scales, seeds, scratch, check_spills=True)
    full = torch.empty((8, n), device=sm120)
    indices = torch.arange(n, device=sm120, dtype=torch.int32)
    total = torch.tensor(n, device=sm120, dtype=torch.int32)
    ctas = (n + 3) // 4
    for t in range(8):
        exact_rows_dp4a_planes[(ctas,)](
            x[t], *planes, scales, full[t], full[t], indices, total, n, 4, 4, "exact", ctas,
        )
    if scenario.startswith("near_tie"):
        top = full.topk(2, dim=1).values
        margins = top[:, 0] - top[:, 1]
        assert torch.all((margins > 0) & (margins < 1e-4))
    if scenario == "all_tied":
        assert torch.all(scratch.final_count == n)
    assert torch.equal(result.to(torch.int64), full.argmax(1))


@pytest.mark.gpu
@pytest.mark.parametrize("tokens", [3, 4])
def test_head_m8_short_screen_leaves_second_quad_untouched(sm120, tokens):
    generator = torch.Generator(device=sm120).manual_seed(38)
    x = torch.randn((8, 1024), generator=generator, device=sm120)
    weight = torch.randn((1031, 1024), generator=generator, device=sm120)
    packed, scales = pack_head(weight)
    planes = m8.head_plane_views(packed)
    wide = m8.head_m8_workspace(x, weight.shape[0])
    want = m8.launch_screened_head_m8(x, planes, scales, None, wide, check_spills=True)
    short = m8.head_m8_workspace(x[:tokens], weight.shape[0])
    short.screened_upper.fill_(float("nan"))
    short.block_best_row.fill_(-1)
    got = m8.launch_screened_head_m8(x[:tokens], planes, scales, None, short, check_spills=True)
    assert torch.equal(got[:tokens], want[:tokens])
    assert torch.equal(short.screened_upper[:tokens], wide.screened_upper[:tokens])
    assert short.screened_upper[4:].isnan().all()
    assert (short.block_best_row[4:] == -1).all()


@pytest.mark.gpu
@pytest.mark.parametrize("seed_mode", ["invalid", "mixed", "wrong"])
def test_head_m8_self_seeds_on_graph_replay(sm120, seed_mode):
    n, k = 2049, 1024
    generator = torch.Generator(device=sm120).manual_seed(54)
    weights = torch.zeros((n, k), device=sm120)
    tokens = torch.arange(8, device=sm120)
    winners = 1023 + tokens
    weights[winners, tokens] = 127
    weights[n - 8 + tokens, tokens] = -127
    x = torch.zeros((8, k), device=sm120)
    x[tokens, tokens] = 1.0
    packed, scales = pack_head(weights)
    dequantized = (weights.reshape(n, -1, 32) * scales.float()[..., None]).reshape(n, k)
    seeds = torch.full((8, 1), -1, dtype=torch.int32, device=sm120)
    if seed_mode == "mixed":
        seeds[::2, 0] = winners[::2].int()
        seeds[1::4, 0] = n
    elif seed_mode == "wrong":
        seeds.random_(0, 1023, generator=generator)
    planes = m8.head_plane_views(packed)
    scratch = m8.head_m8_workspace(x, n)
    result = m8.launch_screened_head_m8(x, planes, scales, seeds, scratch, check_spills=True)
    torch.testing.assert_close(result.long(), (x @ dequantized.T).argmax(1))
    assert torch.all(scratch.screened_count < n)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        m8.launch_screened_head_m8(x, planes, scales, seeds, scratch)
    initial = result.clone()
    x.neg_()
    graph.replay()
    torch.testing.assert_close(result.long(), (x @ dequantized.T).argmax(1))
    assert torch.all(result != initial)
    assert torch.all(scratch.screened_count < n)


@pytest.mark.gpu
def test_head_m8_four_bit_screen_prunes_rows_in_same_two_bit_bucket(sm120):
    n, k = 2371, 1024
    winner = n - 1
    weights = torch.zeros((n, k), device=sm120)
    weights[:, 0] = 65
    weights[:, 1] = 127  # Fix the scale in the first block for all rows.
    weights[winner, 0] = 95
    x = torch.zeros((8, k), device=sm120)
    x[:, 0] = 1
    packed, scales = pack_head(weights)
    scratch = m8.head_m8_workspace(x, n)

    result = m8.launch_screened_head_m8(x, m8.head_plane_views(packed), scales, None, scratch, check_spills=True)

    assert result.tolist() == [winner] * 8
    assert scratch.screened_count.tolist() == [1] * 8
    assert scratch.final_count.tolist() == [1] * 8
    assert scratch.screened_upper.dtype == torch.float16


@pytest.mark.gpu
def test_hc8_q8_epilogue_matches_float_prepare_bitwise(sm120):
    generator = torch.Generator(device=sm120).manual_seed(23)
    norm = torch.randn((8, 8192), generator=generator, device=sm120)
    head = torch.randn((8, 256), generator=generator, device=sm120)
    weight = torch.randint(-32, 32, (8192, 256), generator=generator, dtype=torch.int8, device=sm120)
    weight_scales = torch.full((8192, 8), 1 / 256, dtype=torch.float16, device=sm120)
    reference, mixed = (torch.empty((8, 2048), device=sm120) for _ in range(2))
    ref_words, words = (torch.empty(8 * 2048 // 4, dtype=torch.int32, device=sm120) for _ in range(2))
    ref_scales, scales = (torch.empty(8 * 2048 // 32, dtype=torch.float16, device=sm120) for _ in range(2))

    args = (None, weight, weight_scales, norm, head, None)
    m8.hc8_up_collapse_m8[(64,)](*args, reference, None, 0, num_warps=8)
    m8.q6_k_q8_1_prepare_m8[(16,)](reference, ref_words, ref_scales, 2048)
    for rows, warps in ((8, 8), (4, 4)):
        kernel = m8.hc8_up_collapse_m8[(64 * (8 // rows),)](
            *args, mixed, None, 0, q8_codes=words, q8_scales=scales,
            ROWS=rows, HALF_WARP=rows == 4, num_warps=warps,
        )
        m8.require_spill_free(kernel)
        assert torch.equal(mixed.view(torch.int32), reference.view(torch.int32))
        assert torch.equal(words, ref_words)
        assert torch.equal(scales.view(torch.int16), ref_scales.view(torch.int16))
    m8.hc8_up_collapse_m8[(256,)](*args, mixed, None, 0, TILE_N=8, num_warps=8)
    assert torch.equal(mixed.view(torch.int32), reference.view(torch.int32))


@pytest.mark.gpu
def test_q6_direct_split_matches_projection_then_copy_bitwise(sm120):
    x, weight = q6_fixture(1024, 512, torch.Generator().manual_seed(42))
    x, weight = x.to(sm120), weight.to(sm120)
    words = torch.empty(1024, dtype=torch.int32, device=sm120)
    scales = torch.empty(128, dtype=torch.float16, device=sm120)
    out = torch.empty((8, 1024), device=sm120)
    # Exercise a split inside a tile.
    left = torch.empty((8, 513), device=sm120)
    right = torch.empty((8, 511), device=sm120)
    m8.launch_q6_k_m8(x, weight, words, scales, out)
    m8.q6_k_dp4a_m8[(128,)](words, scales, weight, None, 512, 1024, False, 8,
                           (left, right), ((0, 513), (513, 1024)), num_warps=4)
    assert torch.equal(left.view(torch.int32), out[:, :513].view(torch.int32))
    assert torch.equal(right.view(torch.int32), out[:, 513:].view(torch.int32))


@pytest.mark.gpu
def test_q6_paired_swiglu_q8_epilogue_exact_and_spill_free():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 CUDA is required")
    generator = torch.Generator(device="cuda").manual_seed(201)
    k, n = 2048, 512
    x = torch.randn((8, k), device="cuda", generator=generator)
    weight = torch.randint(0, 256, (2 * n, k // 256, 210), device="cuda", dtype=torch.uint8,
                           generator=generator)
    weight[..., 208] = 0
    weight[..., 209] = 24
    xwords = torch.empty((8, k // 4), device="cuda", dtype=torch.int32)
    xscales = torch.empty((k // 32, 8), device="cuda", dtype=torch.float16)
    ywords = torch.empty((8, n // 4), device="cuda", dtype=torch.int32)
    yscales = torch.empty((n // 32, 8), device="cuda", dtype=torch.float16)
    expected_words, expected_scales = torch.empty_like(ywords), torch.empty_like(yscales)
    baseline = torch.empty((8, n), device="cuda")
    result = torch.empty_like(baseline)
    m8.q6_k_q8_1_prepare_m8[(k // 128,)](x, xwords, xscales, k)
    m8.q6_k_dp4a_m8[(n // 4,)](xwords, xscales, weight, baseline, k, n, True, 4)
    m8.q6_k_q8_1_prepare_m8[(n // 128,)](baseline, expected_words, expected_scales, n)
    fused = m8.q6_k_dp4a_m8[(2 * (n // 32),)](
        xwords, xscales, weight, result, k, n, True, 32, Q8_WORDS=ywords, Q8_SCALES=yscales, WARPS=8, TOKEN_QUADS=True, num_warps=8,
    )
    assert torch.equal(ywords, expected_words)
    assert torch.equal(yscales, expected_scales)
    m8.require_spill_free(fused)


@pytest.mark.gpu
def test_hc8_deferred_injection_preserves_fp32_product_rounding():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 CUDA is required")
    streams = torch.ones((8, 8192), device="cuda")
    delta = torch.full((8, 2048), -(1.0 - 2.0**-23), device="cuda")
    gates = torch.full((8, 4), 1.0 + 2.0**-23, device="cuda")
    affine = torch.ones(8192, device="cuda", dtype=torch.bfloat16)
    updated, norm = torch.empty_like(streams), torch.empty_like(streams)
    codes = torch.empty((8, 8192 // 4), device="cuda", dtype=torch.int32)
    scales = torch.empty((8192 // 32, 8), device="cuda")
    kernel = m8.hc8_inject_norm_q8_m8[(4, 8)](
        streams, delta, gates, affine, updated, norm, codes, scales, ROUND_RESIDUAL_PRODUCT=True,
    )
    assert torch.count_nonzero(updated) == 0
    assert torch.count_nonzero(norm) == 0
    m8.require_spill_free(kernel)
