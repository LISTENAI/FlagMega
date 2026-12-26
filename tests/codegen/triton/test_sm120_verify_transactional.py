# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from flagmega.abi.programs.contracts import pdl_ordered_entries
from flagmega.codegen.triton.programs.structured_programs import enable_bounded_pdl
from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
from flagmega.runtime.backends.triton.kernels.nvidia.sm120 import verify_state as verify


def test_shared_expert_stream_is_excluded_from_pdl():
    ordinary = {"program_kind": "ordinary", "invocation_kind": "program"}
    launches = [
        {**ordinary, "entry_symbol": "router", "fork_shared": True},
        {**ordinary, "entry_symbol": "shared_gate", "stream_index": 2},
        {**ordinary, "entry_symbol": "shared_gate_up", "stream_index": 2},
        {**ordinary, "entry_symbol": "shared_down", "stream_index": 2},
        {**ordinary, "entry_symbol": "gather", "stream_index": 1},
        {**ordinary, "entry_symbol": "join", "join_shared": True},
    ]
    assert pdl_ordered_entries(launches) == {"router"}
    shared_calls = (
        {"family": "fp32_router_logits", "variant": "mma"},
        {"q6_verify_m8": True},
        {"q6_verify_m8": True},
    )
    shared_programs = [
        {"symbol": launch["entry_symbol"], "render_calls": [call]}
        for launch, call in zip(launches[1:4], shared_calls, strict=True)
    ]
    enable_bounded_pdl({"kernels": launches, "programs": shared_programs})
    assert all("launch_pdl" not in program and "handles_pdl" not in program for program in shared_programs)
    assert all("launch_pdl" not in launch for launch in launches[1:])


def test_trace_layout():
    arena = verify.VerifyTraceArena(device="cpu")
    assert arena.gdn_conv_qkv.shape == (30, 8, 8192)
    assert arena.gdn_trace_k.shape == arena.gdn_trace_delta.shape == (30, 8, 32, 128)
    assert arena.gdn_trace_decay.shape == (30, 8, 32)
    assert arena.index_tail.shape == (10, 3, 128)
    assert arena.index_tail.dtype == torch.bfloat16
    assert arena.index_raw.shape == (10, 8, 128)
    assert arena.index_raw.dtype == torch.float32
    assert arena.ple_trace.shape == (8, 8192)
    assert arena.gdn_pending_keep.shape == (30, 32)
    assert torch.count_nonzero(arena.gdn_pending_keep) == 0
    assert arena.gdn_pending_keep.data_ptr() == arena.gdn_trace_decay.data_ptr() + arena.gdn_trace_decay.nbytes
    assert arena.buffer.nbytes == 16_100_904
    base = arena.buffer.data_ptr()
    spans = sorted(
        (view.data_ptr() - base, view.nbytes)
        for name in arena.layout
        for view in (getattr(arena, name),)
    )
    end = 0
    for offset, size in spans:
        assert end <= offset
        assert offset % 256 == 0
        end = offset + size
    assert end == arena.buffer.nbytes
    assert arena.gdn_pending_keep.stride(0) == arena.gdn_trace_decay.stride(0)
    next_start = min(offset for offset, _ in spans if offset > arena.gdn_pending_keep.data_ptr() - base)
    assert next_start >= arena.gdn_pending_keep.data_ptr() - base + arena.gdn_trace_decay.nbytes
    with pytest.raises(ValueError, match="arena storage"):
        verify.VerifyTraceArena(storage=arena.buffer[:-1])


@pytest.mark.gpu
@pytest.mark.parametrize("tokens,keep", [(1, 1), (8, 3), (16, 16)])
def test_ple_transaction_ring(tokens, keep):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    import triton
    import triton.language as tl

    @triton.jit
    def commit(history, trace, count):
        channel = tl.program_id(0) * 256 + tl.arange(0, 256)
        verify._commit_history(history, trace, channel, count, 9, 1, 8192, True)

    device = "cuda"
    history = torch.randn((9, 8192), device=device)
    normalized = torch.randn((tokens, 8192), device=device)
    weight = torch.randn((8192, 4), device=device)
    output = torch.empty_like(normalized)
    trace = verify.VerifyTraceArena(device=device, tokens=16, ple_output=True, ple_ring=True)
    expected = torch.cat((history, normalized[:keep]))[-9:]
    verify._verify_ple[(tokens * 32,)](
        history, normalized, weight, output, trace.ple_output, None, None,
        False, False, False, tokens, RING_ROWS=9, num_warps=4,
    )
    commit[(32,)](history, trace.ple_trace, keep, num_warps=4)
    assert torch.equal(history, expected)


@pytest.mark.parametrize(("family", "variant", "helper"), [
    ("gdn_convolution", "verify_conv", "_verify_conv"),
    ("gdn_recurrent", "verify_scan", "_verify_scan"),
    ("update_paged_attention_kv_cache", "verify_kv", "_verify_kv"),
    ("ple_short_conv", "verify", "_verify_ple"),
])
def test_transactional_template_renders(family, variant, helper):
    target = KernelTemplateSpec(family, variant, "nvidia", "sm120")
    names = getattr(verify, helper).arg_names
    signature = ", ".join(name if name.islower() else f"{name}: tl.constexpr" for name in names)
    call = dict(family=family, variant=variant, symbol="transaction", signature=signature, arguments=names)
    rendered = TritonTemplateRegistry().render_kernel(target, {"render_calls": [call]})
    compile(rendered.source, rendered.template, "exec")
    assert f"{helper}({', '.join(names)})" in rendered.source


def _gdn_step(state, key, value, decay, beta):
    decayed = state * decay
    # Match the token scan's four sequential per-lane products.
    a, b, c, d = (decayed * key).unflatten(-1, (4, 4)).unbind(-1)
    delta = (value - (((a + b) + c) + d).sum(-1)) * beta
    return decayed + delta[:, None] * key, delta


@pytest.mark.parametrize("keep", range(1, 9))
def test_cpu_gdn_replay_and_both_history_shifts(keep):
    rng = torch.Generator().manual_seed(784)
    state = torch.randn((16, 16), generator=rng)
    keys = torch.randn((8, 16), generator=rng) * 0.25
    values = torch.randn((8, 16), generator=rng)
    decays = torch.rand((8,), generator=rng)
    betas = torch.rand((8,), generator=rng)

    running = state.clone()
    trace = []
    for key, value, decay, beta in zip(keys, values, decays, betas, strict=True):
        running, delta = _gdn_step(running, key, value, decay, beta)
        trace.append((key, delta, decay))
    replay = state.clone()
    for key, delta, decay in trace[:keep]:
        replay = replay * decay + delta[:, None] * key
    prefix = state.clone()
    for token in range(keep):
        prefix, _ = _gdn_step(prefix, keys[token], values[token], decays[token], betas[token])
    assert torch.equal(replay, prefix)

    for rows in (3, 9):
        old = torch.randn((rows, 256), generator=rng)
        raw = torch.randn((8, 256), generator=rng)
        shifted = old.clone()
        for row in range(rows):
            source = row + keep
            shifted[row] = shifted[source] if source < rows else raw[source - rows]
        chronological = old.clone()
        for sample in raw[:keep]:
            chronological = torch.cat((chronological[1:], sample[None, :]))
        assert torch.equal(shifted, chronological)


def _quantize_kv(x):
    x = x.reshape(-1, 64)
    scale = (x.abs().amax(dim=-1).clamp(min=1e-12) / 127.0).half()
    codes = (x / scale.float()[:, None]).round().clamp(-128, 127).to(torch.int8)
    return codes.reshape(-1).view(torch.uint8), scale.view(torch.uint8)


def _pool_key(rows):
    pooled = torch.zeros_like(rows[0], dtype=torch.float32)
    for row in rows:
        pooled += row.float()
    pooled = (pooled * 0.25).bfloat16()
    # BF16 normalization boundary and FP32 per-key quantization.
    key = pooled.float()
    key = (key * torch.rsqrt(key.square().mean() + 1e-6)).bfloat16().float()
    scale = (key.abs().max() / 127).clamp(min=1e-12)
    return (key / scale).round().to(torch.int8), scale


@pytest.mark.parametrize("base", (253, 254, 255, 256))
@pytest.mark.parametrize("keep", range(1, 9))
def test_cpu_qsa_prefix_pool_and_paging(base, keep):
    rng = torch.Generator().manual_seed(163)
    raw = torch.randn((8, 128), generator=rng)
    keys = torch.randn((8, 128), generator=rng)
    saved = torch.randn((3, 128), generator=rng).bfloat16()
    table = (1, 0)
    slots = torch.zeros((2, 256, 132), dtype=torch.uint8)
    pooled = {}

    def write_pools(n, dst):
        for group in range(base // 4, (base + n) // 4):
            group_inputs = []
            for pos in range(group * 4, group * 4 + 4):
                group_inputs.append(saved[pos % 4] if pos < base else raw[pos - base])
            dst[table[group // 64], group % 64] = _pool_key(group_inputs)

    def write_kv(n, dst):
        for offset, token in enumerate(keys[:n], base):
            page, row = divmod(offset, 256)
            q, scale = _quantize_kv(token)
            dst[table[page], row] = torch.cat((q, scale))

    write_kv(8, slots)
    write_pools(8, pooled)
    write_pools(keep, pooled)
    tail = saved.clone()
    end = base + keep
    for sub in range(end % 4):
        pos = end // 4 * 4 + sub
        if pos >= base:
            tail[sub] = raw[pos - base].bfloat16()

    expected_slots = torch.zeros_like(slots)
    write_kv(keep, expected_slots)
    for pos in range(base, end):
        page, row = divmod(pos, 256)
        assert torch.equal(slots[table[page], row], expected_slots[table[page], row])

    all_keys = list(saved[:base % 4]) + list(raw[:keep])
    full_groups, remainder = divmod(len(all_keys), 4)
    for g in range(full_groups):
        expected_q, expected_scale = _pool_key(all_keys[g * 4:g * 4 + 4])
        logical, row = divmod(base // 4 + g, 64)
        actual_q, actual_scale = pooled[table[logical], row]
        assert torch.equal(actual_q, expected_q)
        assert torch.equal(actual_scale, expected_scale)
    expected_tail = saved.clone()
    for sub in range(remainder):
        expected_tail[sub] = all_keys[full_groups * 4 + sub].bfloat16()
    assert torch.equal(tail, expected_tail)


@pytest.mark.parametrize("rotary_half,theta", [(16, 10000.0), (32, 10000000.0), (64, 123456.0)])
def test_index_inv_freq_cache_matches_double_precision(rotary_half, theta):
    device = torch.device("cpu")
    table = verify._index_inv_freq(rotary_half, theta, device)
    expected = torch.pow(theta, -torch.arange(rotary_half, dtype=torch.float64) / rotary_half).float()
    assert table is verify._index_inv_freq(rotary_half, theta, device)
    assert torch.equal(table.view(torch.int32), expected.view(torch.int32))


def test_index_inv_freq_uses_legacy_abi_on_capture_cache_miss(monkeypatch):
    device = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert verify._index_inv_freq(8, 345678.0, device) is None
    assert (8, 345678.0, device) not in verify._INDEX_FREQS


@pytest.mark.gpu
def test_index_inv_freq_matches_libdevice_bitwise():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    @triton.jit
    def compare(Table, Device, Cached, Legacy, HALF: tl.constexpr, THETA: tl.constexpr):
        d = tl.arange(0, HALF)
        exponent = -d.to(tl.float64) / HALF
        tl.store(Device + d, libdevice.pow(tl.full((), THETA, tl.float64), exponent).to(tl.float32))
        tl.store(Cached + d, verify._index_frequency(d, HALF, THETA, Table))
        tl.store(Legacy + d, verify._index_frequency(d, HALF, THETA, None))

    for half, theta in ((16, 10000.0), (32, 10000000.0), (64, 123456.0)):
        table = verify._index_inv_freq(half, theta, torch.device("cuda:0"))
        expected, cached, legacy = (torch.empty_like(table) for _ in range(3))
        compare[(1,)](table, expected, cached, legacy, half, theta)
        assert torch.equal(expected.view(torch.int32), cached.view(torch.int32))
        assert torch.equal(expected.view(torch.int32), legacy.view(torch.int32))


def test_commit_grid_and_keep_abi(monkeypatch):
    launches = []

    class Launch:
        def __getitem__(self, grid):
            def record(*args, **options):
                launches.append((grid, args[16:18], options))
            return record

    monkeypatch.setattr(verify, "_commit", Launch())
    state = torch.empty((30, 32, 128, 128), device="meta")
    conv = torch.empty((30, 8192, 3), device="meta")
    ple = torch.empty((9, 8192), device="meta")
    lengths = torch.zeros(1, dtype=torch.int32, device="meta")
    operands = (state, conv, ple, lengths, None, lengths, None, None, verify.VerifyTraceArena(device="meta"))
    verify.verify_commit_fused_960cta(*operands, n_keep=4)
    keep_ptr = torch.empty((), device="meta", dtype=torch.int32)
    verify.verify_commit_fused_960cta(*operands, n_keep_ptr=keep_ptr)
    assert launches[0] == ((960,), (4, False), {"num_warps": 8})
    assert launches[1][0] == (960,)
    assert launches[1][1][0] is keep_ptr
    assert launches[1][1][1] is True
    for keep in (0, 9, 4.0):
        with pytest.raises(ValueError, match="n_keep"):
            verify.verify_commit_fused_960cta(*operands, n_keep=keep)
    with pytest.raises(ValueError, match="n_keep_ptr"):
        verify.verify_commit_fused_960cta(*operands, n_keep_ptr=torch.empty(2, device="meta"))


@pytest.fixture
def benchmark(monkeypatch):
    script = (
        Path(__file__).resolve().parents[3] /
        "examples/04-qwen4-35b-a3b/nvidia-rtx5060ti-nvfp4/benchmark/kernels"
    )
    monkeypatch.syspath_prepend(str(script))
    import bench_verify_transactional

    return bench_verify_transactional


def test_gpu_reference_templates_render_on_cpu(benchmark, tmp_path):
    layouts = SimpleNamespace(
        paged=torch.empty((3, 10, 2, 264, 2, 256), device="meta"),
        index=torch.empty((3, 10, 1, 68, 1, 128), device="meta"),
    )
    module = benchmark._baseline_module(tmp_path, layouts)
    assert all(getattr(module, name).arg_names for name in
               ("conv", "scan", "key", "value", "pool", "tail", "quantize_pool", "ple"))


@pytest.mark.gpu
@pytest.mark.nvidia
@pytest.mark.parametrize(("base", "keeps"), [(253, (1, 1, 1, 4, 8)), (256, (2, 3, 5, 6, 7))])
def test_gpu_transactional_prefix(base, keeps, benchmark):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
        pytest.skip("Requires an SM120 CUDA device")
    benchmark.bit_exact_gate("cuda:0", initial=base, keeps=keeps)


@pytest.mark.gpu
@pytest.mark.nvidia
@pytest.mark.parametrize("capacity", (8, 16))
def test_gpu_lazy_gdn_matches_eager_commit_and_flush(benchmark, capacity):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
        pytest.skip("Requires an SM120 CUDA device")
    eager, lazy = (benchmark.Workload("cuda:0", 253) for _ in range(2))
    for workload in (eager, lazy):
        workload.trace = verify.VerifyTraceArena(device="cuda:0", tokens=capacity)

    def forward(workload, *, lazy_gdn):
        w = workload
        verify.gdn_verify_conv_m8(w.conv, w.raw, w.conv_weight, w.conv_out, w.trace)
        if lazy_gdn:
            # The emitted call graph provides a slice beginning at each layer.
            strides = tuple((0, value.stride(1)) for value in (w.conv_out, w.z, w.beta, w.decay, w.scan_out))
            for layer in range(w.state.shape[0]):
                scan = verify._verify_scan[(w.state.shape[1], 1)](
                    w.state[layer], w.conv_out[layer], w.z[layer], w.beta[layer], w.decay[layer],
                    w.a_log[layer], w.dt_bias[layer], w.norm[layer], w.scan_out[layer],
                    w.trace.gdn_trace_k[layer], w.trace.gdn_trace_delta[layer], w.trace.gdn_trace_decay[layer],
                    0, strides, 8, False, 1e-6, 1e-6, TRACE_TOKENS=capacity, LAZY_GDN=True,
                    num_warps=8, num_stages=1,
                )
                assert scan.n_spills == 0
        else:
            scan = verify.gdn_verify_scan_m8(
                w.state, w.conv_out, w.z, w.beta, w.decay, w.a_log, w.dt_bias, w.norm, w.scan_out, w.trace,
            )
            assert scan.n_spills == 0
        verify.qsa_verify_kv_update_m8(
            w.paged, w.paged_lengths, w.table, w.index, w.index_lengths, w.table,
            w.key, w.value, w.raw_index, w.index_norm, w.trace,
            rotary_half=benchmark.ROTARY_HALF, theta=benchmark.THETA, epsilon=benchmark.EPS,
        )
        verify.ple_verify_conv_m8(
            w.ple, w.normalized, w.ple_weight, w.ple_out, w.trace, residual0=w.residual0, residual1=w.residual1,
        )

    for keep in (1, 8, 3):
        forward(eager, lazy_gdn=False)
        forward(lazy, lazy_gdn=True)
        for name in ("state", "conv_out", "scan_out", "ple_out"):
            actual, expected = getattr(lazy, name), getattr(eager, name)
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)), name
        for w, defer in ((eager, False), (lazy, True)):
            compiled = verify.verify_commit_fused_960cta(
                w.state, w.conv, w.ple, w.paged_lengths, w.index, w.index_lengths,
                w.table, w.index_norm, w.trace, n_keep=keep, lazy_gdn=defer,
                pooled_ready=True,
                rotary_half=benchmark.ROTARY_HALF, theta=benchmark.THETA, epsilon=benchmark.EPS,
            )
            assert compiled.n_spills == 0, (defer, compiled.n_regs)
            w.next_inputs()
        for name in ("conv", "ple", "paged_lengths", "index_lengths"):
            assert torch.equal(getattr(lazy, name), getattr(eager, name)), name
        assert torch.equal(lazy.index.view(torch.uint8), eager.index.view(torch.uint8))
    flush = verify.flush_pending_gdn(lazy.state, lazy.trace, keep)
    assert flush.n_spills == 0
    assert torch.equal(lazy.state.view(torch.uint8), eager.state.view(torch.uint8))
    assert torch.count_nonzero(lazy.trace.gdn_pending_keep) == 0


@pytest.mark.gpu
@pytest.mark.nvidia
def test_gpu_index_pool_is_bit_exact_across_partitions(benchmark):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
        pytest.skip("Requires an SM120 CUDA device")
    base = 252
    batch, singles = (benchmark.Workload("cuda:0", base) for _ in range(2))

    def verify_keys(workload, start, stop):
        w = workload
        verify.qsa_verify_kv_update_m8(
            w.paged, w.paged_lengths, w.table, w.index, w.index_lengths, w.table,
            w.key[:, start:stop], w.value[:, start:stop], w.raw_index[:, start:stop],
            w.index_norm, w.trace,
        )

    verify_keys(batch, 0, 8)
    batch.commit(n_keep=8)
    for start in range(8):
        verify_keys(singles, start, start + 1)
        singles.commit(n_keep=1)

    # Only committed codes and scales belong to the index. Inactive tail rows
    # may still hold scratch values from earlier transactions.
    for page, group in ((benchmark.PAGE_TABLE[0], 63), (benchmark.PAGE_TABLE[1], 0)):
        actual, expected = (w.index[page].view(torch.uint8).view(10, -1) for w in (batch, singles))
        assert torch.equal(actual[:, group * 128:(group + 1) * 128],
                           expected[:, group * 128:(group + 1) * 128])
        scale = 67 * 128 * 2 + group * 4
        assert torch.equal(actual[:, scale:scale + 4], expected[:, scale:scale + 4])


@pytest.mark.gpu
@pytest.mark.nvidia
def test_gdn_q8_epilogue_matches_float_prepare_bitwise():
    from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120 import verify_dense_m8

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires CUDA SM120")
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(91)
    state = torch.randn((1, 32, 128, 128), generator=generator, device=device) * .01
    qkv = torch.randn((8, 8192), generator=generator, device=device)
    z = torch.randn((8, 4096), generator=generator, device=device)
    beta, gate = (torch.randn((8, 32), generator=generator, device=device) for _ in range(2))
    a_log, bias = (torch.randn((32,), generator=generator, device=device) for _ in range(2))
    norm = torch.ones(128, device=device)
    out = torch.empty_like(z)
    baseline_trace = verify.VerifyTraceArena(device=device)
    fused_trace = verify.VerifyTraceArena(device=device)

    def scan(result, trace, epilogue=()):
        verify._verify_scan[(32, 1)](
            state, qkv, z, beta, gate, a_log, bias, norm, result,
            trace.gdn_trace_k, trace.gdn_trace_delta, trace.gdn_trace_decay,
            0, ((0, 8192), (0, 4096), (0, 32), (0, 32), (0, 4096)),
            8, True, 1e-12, 1e-6, *epilogue, num_warps=8, num_stages=1,
        )

    ref_words, words = (torch.empty(8 * 4096 // 4, dtype=torch.int32, device=device) for _ in range(2))
    ref_scales, scales = (torch.empty(8 * 4096 // 32, dtype=torch.float16, device=device) for _ in range(2))
    scan(out, baseline_trace)
    verify_dense_m8.q6_k_q8_1_prepare_m8[(32,)](out, ref_words, ref_scales, 4096)
    scan(None, fused_trace, (words, scales, verify_dense_m8._store_q8_1_m8))
    assert torch.equal(words, ref_words)
    assert torch.equal(scales.view(torch.int16), ref_scales.view(torch.int16))
    for field in ("gdn_trace_k", "gdn_trace_delta", "gdn_trace_decay"):
        actual = getattr(fused_trace, field)[0]
        expected = getattr(baseline_trace, field)[0]
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
