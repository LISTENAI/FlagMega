# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""DFlash2 SM120 runtime and kernel parity."""

import runpy
from contextlib import nullcontext
from pathlib import Path
from threading import RLock
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from flagmega.runtime.programs import dflash2_drafter
from flagmega.runtime.programs.dflash2_drafter import CAPACITY, HIDDEN, DFlash2DrafterRuntime, DFlash2VocabMap



def test_context_ring_keeps_unique_recent_tokens():
    vocab = DFlash2VocabMap([0, 1], vocab_size=20, context_slots=3, prompt_tail=2)
    vocab.note_prompt([7, 2, 3])
    assert vocab.ids == [0, 1, 2, 3, -1]
    vocab.note_token(1)
    vocab.note_token(2)
    vocab.note_token(4)
    vocab.note_token(5)
    assert vocab.ids == [0, 1, 5, 3, 4]


def test_context_ring_reset_and_invalid_prompt_is_atomic():
    vocab = DFlash2VocabMap([0, 1], vocab_size=20, context_slots=3)
    vocab.note_token(2)
    with pytest.raises(ValueError, match="out of range"):
        vocab.note_prompt([3, 20])
    assert vocab.ids == [0, 1, 2, -1, -1]
    vocab.reset()
    assert vocab.ids == [0, 1, -1, -1, -1]
    vocab.note_prompt([3, 4, 4, 5, 0, 1, 0])
    assert vocab.ids == [0, 1, 3, 4, 5]


@pytest.mark.parametrize("tail", [0, 2, 4, 16])
def test_tensor_prompt_admission_preserves_fifo_and_validation(tail):
    options = dict(vocab_size=2048, context_slots=4, prompt_tail=tail)
    reference = DFlash2VocabMap([0, 1], **options)
    tensor_path = DFlash2VocabMap([0, 1], **options)
    for vocab in (reference, tensor_path):
        vocab.note_prompt([2, 3, 4, 5])
        vocab.note_token(6)

    # Repeated IDs determine the suffix by last occurrence and FIFO order by first occurrence.
    for ids in ([0, 1] * 700, [2, 9, 7, 8, 9, 10, 7, 6, 10, 8] * 500,
                [19, 6, 7, 22, 33, 34] + [0, 1] * 600):
        assert tensor_path.note_prompt(torch.tensor(ids, dtype=torch.int32)) == reference.note_prompt(ids)
        assert tensor_path.ids == reference.ids
    with pytest.raises(ValueError, match="out of range: 2048"):
        tensor_path.note_prompt(torch.tensor([2048, -1] + [0] * 1500))
    assert tensor_path.ids == reference.ids


def test_resident_anchor_admission_avoids_cuda_stream_access():
    vocab = DFlash2VocabMap([0, 1], vocab_size=20, context_slots=3)
    vocab.note_token(5)
    drafter = DFlash2DrafterRuntime.__new__(DFlash2DrafterRuntime)
    drafter.vocab = vocab
    drafter._lock = RLock()
    drafter.note_token(1)
    drafter.note_token(5)
    assert vocab.ids == [0, 1, 5, -1, -1]


def test_restore_prefix_restores_selector_buffers_without_requantizing(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device", lambda _device: nullcontext())
    monkeypatch.setattr(dflash2_drafter, "BASE_ROWS", 16)
    monkeypatch.setattr(dflash2_drafter, "CONTEXT_ROWS", 16)
    monkeypatch.setattr(dflash2_drafter, "HEAD_ROWS", 32)
    monkeypatch.setattr(dflash2_drafter, "HIDDEN", 256)

    drafter = DFlash2DrafterRuntime.__new__(DFlash2DrafterRuntime)
    drafter._lock = RLock()
    drafter.device = torch.device("cpu")
    drafter._done = SimpleNamespace(synchronize=lambda: None, wait=lambda: None, record=lambda: None)
    drafter.vocab = DFlash2VocabMap(range(16), vocab_size=40, context_slots=16)
    drafter.vocab.note_prompt([21, 20])
    drafter.min_pos, drafter._end = 3, 9
    drafter.head_codes = torch.full((32, 256), 7, dtype=torch.int8)
    drafter.head_scale = torch.full((32,), 2.5)
    drafter.pred = torch.ones((32, 4))
    drafter.succ = torch.full((32, 4), 2.0)
    drafter.tokens = torch.tensor(drafter.vocab.ids, dtype=torch.int32)
    drafter.col_of = torch.full((40,), -1, dtype=torch.int32)
    drafter.col_of[[21, 20]] = torch.tensor([16, 17], dtype=torch.int32)
    drafter.keys = torch.full((8, 2), 3.0)
    drafter.values = torch.full((8, 2), 4.0)
    drafter._bounds = torch.tensor([3, 9])

    def fail_if_requantized(_changes):
        pytest.fail("restoring a checkpoint must reuse the saved selector rows")

    monkeypatch.setattr(drafter, "_publish_context", fail_if_requantized)
    buffers = (
        drafter.head_codes[16:], drafter.head_scale[16:], drafter.pred[16:], drafter.succ[16:],
        drafter.tokens[16:], drafter.col_of, drafter.keys, drafter.values, drafter._bounds,
    )
    expected = [buffer.clone() for buffer in buffers]
    saved = drafter.snapshot_prefix()
    for buffer in buffers:
        buffer.zero_()
    drafter.vocab.note_prompt([22, 23])
    drafter.restore_prefix(saved)

    assert (drafter.min_pos, drafter._end) == (3, 9)
    assert drafter.vocab.note_token(22) == (18, -1, 22)
    for actual, reference in zip(buffers, expected, strict=True):
        assert torch.equal(actual, reference)


@pytest.mark.parametrize("n, k, dtype, tile, warps, stages, registers", [
    (2560, HIDDEN, torch.float32, 16, 2, 2, 128),
    (HIDDEN, HIDDEN, torch.float32, 32, 4, 2, 128),
    (HIDDEN, HIDDEN * 5, torch.bfloat16, 32, 4, 3, 128),
    (512, HIDDEN, torch.float32, 8, 2, 3, 128),
    (512, HIDDEN, torch.bfloat16, 8, 2, 3, 128),
])
@pytest.mark.parametrize("rows,pdl", [(1, False), (5, True), (8, False)])
def test_drafter_q8_uses_tuned_m8_projection(n, k, dtype, tile, warps, stages, registers, rows, pdl):
    calls = []

    class Gemm:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                calls.append((grid, args[7:], kwargs))
            return launch

    drafter = SimpleNamespace(_gemm=SimpleNamespace(gemm_m8=Gemm()), _projection_pdl=pdl)
    x = torch.empty((rows, k), dtype=dtype)
    weight = SimpleNamespace(shape=(n, k))
    DFlash2DrafterRuntime._q8(drafter, x, (weight, None), None)
    options = {"num_warps": warps, "num_stages": stages, "maxnreg": registers}
    if pdl:
        options.update(PDL=True, launch_pdl=True)
    if n == HIDDEN + 512:
        options["WEIGHT_EVICTION"] = ""
    assert calls == [(((n + tile - 1) // tile,), (tile, 8, False), options)]


@pytest.mark.parametrize(("n", "k", "swiglu"), [(12288, HIDDEN, True), (HIDDEN, HIDDEN * 3, False)])
def test_drafter_wide_mlp_uses_single_pipeline_stage(n, k, swiglu):
    from unittest.mock import MagicMock

    gemm = MagicMock()
    drafter = SimpleNamespace(_gemm=SimpleNamespace(gemm_m8=gemm))
    x = torch.empty((8, k), dtype=torch.float32)
    DFlash2DrafterRuntime._q8(drafter, x, (SimpleNamespace(shape=(n, k)), None), None, swiglu=swiglu)
    launch = gemm.__getitem__.return_value
    assert launch.call_args.args[-3:] == (16, 16, swiglu)
    assert launch.call_args.kwargs["num_stages"] == 1


@pytest.mark.gpu
@pytest.mark.parametrize("rows", [1, 5, 8])
def test_packed_bf16_dot_matches_separate_fragments_bitwise(rows):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    import triton
    import triton.language as tl

    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.dflash2.gemm_m8 import (
        _add_dot_fragment,
        _dot_bf16_wide,
    )

    @triton.jit
    def compare(W, X, Ref, Out, M: tl.constexpr, BN: tl.constexpr, SPLIT: tl.constexpr):
        n, k, s = tl.arange(0, BN), tl.arange(0, 32), tl.arange(0, SPLIT)
        m, lane = tl.arange(0, 8), tl.arange(0, 16)
        col = k[None, :] + s[:, None] * 32
        w = tl.load(W + (s[:, None, None] * BN + n[None, :, None]) * 32 + k[None, None, :])
        x = tl.load(X + m[None, None, :] * (32 * SPLIT) + col[:, :, None], m[None, None, :] < M, 0)
        reference = _dot_bf16_wide(w, x)
        row = lane % 8
        pair = tl.load(X + row[None, None, :] * (32 * SPLIT) + col[:, :, None], row[None, None, :] < M, 0)
        hi = pair.to(tl.bfloat16)
        lo = (pair - hi.to(tl.float32)).to(tl.bfloat16)
        dot = tl.dot(w, tl.where(lane[None, None, :] < 8, hi, lo))
        upper, lower = tl.split(dot.reshape(SPLIT, BN, 2, 8).permute(0, 1, 3, 2))
        packed = _add_dot_fragment(upper, lower)
        offset = (s[:, None, None] * BN + n[None, :, None]) * 8 + m[None, None, :]
        tl.store(Ref + offset, reference)
        tl.store(Out + offset, packed)

    generator = torch.Generator(device="cuda").manual_seed(7)
    for tile, split in ((8, 8), (16, 16), (32, 8)):
        w = torch.randint(-127, 128, (split, tile, 32), generator=generator, device="cuda").bfloat16()
        x = torch.randn((rows, split * 32), generator=generator, device="cuda")
        expected = torch.empty((split, tile, 8), device="cuda")
        actual = torch.empty_like(expected)
        compare[(1,)](w, x, expected, actual, rows, tile, split, num_warps=4)
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.fixture(scope="module")
def bench():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("DFlash2 Triton kernels require nvidia-sm120")
    pytest.importorskip("safetensors")
    return runpy.run_path(str(
        Path(__file__).resolve().parents[2] / "examples/04-qwen4-35b-a3b/nvidia-rtx5060ti-nvfp4"
        / "benchmark/kernels/bench_dflash2_drafter.py",
    ))


@pytest.fixture(scope="module")
def real_case(bench):
    if any(not p.exists() for p in (bench["DRAFTER"], bench["TARGET"], bench["DEFAULT_VOCAB"])):
        pytest.skip("DFlash2, target checkpoint and shortlist files are required")
    with torch.inference_mode():
        yield bench["load_case"]()


@pytest.mark.gpu
def test_dynamic_convolution_and_rmsnorm_real_weights(real_case, bench):
    runtime, ref, _, _, embed, _ = real_case
    x = embed[[55, 68, 75, 95, 102, 127, 196, 248077]].to("cuda").float()
    layer = runtime.layers[0]
    w = ref.layer(0, "input_layernorm.weight")
    norm = bench["rms"](x, w)
    norm_bf16 = torch.empty_like(x, dtype=torch.bfloat16)
    runtime._conv.rmsnorm_bf16[(8,)](x, w, norm_bf16, HIDDEN)
    torch.testing.assert_close(norm_bf16, norm.bfloat16(), atol=1e-7, rtol=0.008)
    runtime._residual.copy_(x)
    runtime._convolution_input(layer, "attn")
    dyn = F.linear(norm, ref.layer(0, "attention_conv.kernel_projection.weight").float()).view(8, 2, 2, 128)
    want = bench["conv"](norm, dyn, layer["attn_base"], 0)
    torch.testing.assert_close(runtime._act, want, rtol=1e-4, atol=2e-5)
    runtime._proj.copy_(norm)
    runtime._convolution_output(layer["attn_base"])
    want_res = x + bench["conv"](norm, dyn, layer["attn_base"], 1)
    torch.testing.assert_close(runtime._residual, want_res, rtol=1e-4, atol=1e-5)


@pytest.mark.gpu
def test_q8_gemm_and_swiglu_against_dequantized_checkpoint(real_case, bench):
    runtime, ref, _, _, embed, _ = real_case
    x = embed[[55, 68, 75, 95, 102, 127, 196, 248077]].to("cuda")
    layer = runtime.layers[0]
    y = torch.empty((8, 2560), device=runtime.device, dtype=torch.float32)
    runtime._q8(x, layer["qkv"], y)

    q8 = bench["Q8Reference"](ref)
    qkv = torch.cat([q8.layer(0, f"self_attn.{name}_proj.weight") for name in ("q", "k", "v")])
    expect = F.linear(x.float(), qkv)
    torch.testing.assert_close(y, expect, rtol=1e-4, atol=2e-5)
    runtime._q8(x, layer["gate_up"], runtime._glu, swiglu=True)
    gate = F.linear(x.float(), q8.layer(0, "mlp.gate_proj.weight"))
    up = F.linear(x.float(), q8.layer(0, "mlp.up_proj.weight"))
    want = F.silu(gate) * up
    torch.testing.assert_close(runtime._glu, want, rtol=1e-4, atol=1e-6)
    runtime._q8(runtime._glu, layer["down"], runtime._proj)
    want_down = F.linear(runtime._glu, q8.layer(0, "mlp.down_proj.weight"))
    torch.testing.assert_close(runtime._proj, want_down, rtol=1e-4, atol=2e-5)


@pytest.mark.gpu
def test_rope_and_split_gqa_at_sliding_ring_boundary(real_case, bench):
    runtime, ref, taps, _, embed, _ = real_case
    pos = CAPACITY + 17
    start = pos - 2048
    data = taps.repeat(2, 1)
    keys, values = ref.commit(data, start)
    cells = torch.arange(start, pos, device=runtime.device) % CAPACITY
    runtime.keys[0, cells] = keys[0].half()
    runtime.values[0, cells] = values[0].half()
    runtime._bounds.copy_(torch.tensor([start, pos], dtype=torch.int32, device=runtime.device))
    runtime._position.fill_(pos)
    x = embed[[55] + [248077] * 7].to("cuda")
    parts = [ref.linear(x, ref.layer(0, f"self_attn.{name}_proj.weight")) for name in ("q", "k", "v")]
    runtime._qkv.copy_(torch.cat(parts, dim=1))
    layer = runtime.layers[0]
    runtime._attn.qk_norm_rope_ring_write[(8, 18)](
        runtime._qkv, layer["qnorm"], layer["knorm"], runtime.freq, runtime._position, runtime._query,
        runtime._draft_keys, runtime._draft_values, 8, 16, 2, 128, False,
        num_warps=2, enable_fp_fusion=False,
    )
    positions = torch.arange(pos, pos + 8, device=runtime.device)
    expect_q = bench["rope"](parts[0], layer["qnorm"], positions, torch.float32)
    expect_k = bench["rope"](parts[1], layer["knorm"], positions, torch.float32)
    torch.testing.assert_close(runtime._query.view(8, 16, 128), expect_q, rtol=0.008, atol=1e-5)
    torch.testing.assert_close(runtime._draft_keys, expect_k, rtol=0.008, atol=1e-5)
    torch.testing.assert_close(runtime._draft_values, parts[2].view(8, 2, 128), rtol=0, atol=0)
    runtime._attn.swa_gqa_attn_b8(
        runtime._query, runtime.keys[0], runtime.values[0], runtime._draft_keys, runtime._draft_values,
        runtime._position, runtime._bounds, runtime._partial, runtime._stats, runtime._att,
    )
    expect = bench["attention"](
        runtime._query.view(8, 16, 128), torch.cat((keys[0], runtime._draft_keys)),
        torch.cat((values[0], runtime._draft_values)), positions,
        torch.arange(start, pos + 8, device=runtime.device), torch.float32,
    )
    torch.testing.assert_close(runtime._att, expect, rtol=0.008, atol=2e-5)


@pytest.mark.gpu
def test_commit_after_and_wraparound(real_case):
    runtime, ref, taps, _, _, _ = real_case
    start = CAPACITY - 3
    runtime.reset()
    runtime.commit_taps(taps, start)
    before = runtime.keys[:, start % CAPACITY].clone()
    # A producer event orders an FP32, noncontiguous tap tensor on the side stream.
    producer = torch.cuda.Stream()
    with torch.cuda.stream(producer):
        data = taps[:8].float().T.contiguous().T
        ready = producer.record_event()
    runtime.commit_after(ready, data, start + len(taps))
    runtime._done.wait()
    assert runtime._end == start + len(taps) + len(data)
    assert runtime.min_pos == start
    want_k, want_v = ref.commit(torch.cat((taps, data.bfloat16())), start)
    cells = torch.arange(start, runtime._end, device=runtime.device) % CAPACITY
    for got, want in ((runtime.keys[:, cells], want_k), (runtime.values[:, cells], want_v)):
        assert F.cosine_similarity(got.flatten(1).float(), want.flatten(1).float()).min().item() >= 0.999
    torch.testing.assert_close(runtime.keys[:, start % CAPACITY], before, rtol=0, atol=0)
    # A full-window overwrite crosses the physical ring and truncates the previous suffix.
    full = taps.repeat(2, 1)
    runtime.commit_taps(full, start + 2)
    assert runtime._end == start + 2 + len(full)
    expected_k, expected_v = ref.commit(full, start + 2)
    cells = torch.arange(start + 2, runtime._end, device=runtime.device) % CAPACITY
    for got, want in ((runtime.keys[:, cells], expected_k), (runtime.values[:, cells], expected_v)):
        assert F.cosine_similarity(got.flatten(1).float(), want.flatten(1).float()).min().item() >= 0.999
    runtime.commit_taps(taps[:1], runtime._end)
    assert runtime._end == start + 3 + len(full)
    with pytest.raises(ValueError, match="append"):
        runtime.commit_taps(taps[:1], runtime._end + 1)


@pytest.mark.gpu
def test_head_topk_and_selector_against_dequantized_head_rows(real_case, bench):
    runtime, ref, taps, prompt, _, head = real_case
    runtime.reset()
    runtime.note_prompt(prompt)
    runtime.commit_taps(taps, 0)
    rare = next(token for token in range(30000, 50000) if token not in runtime.vocab.ids)
    anchor = torch.tensor([rare], device=runtime.device, dtype=torch.int32)
    pos = torch.tensor([len(taps)], device=runtime.device, dtype=torch.int32)
    out = torch.empty(7, dtype=torch.int32, device=runtime.device)
    runtime.draft_device(anchor, pos, out)
    torch.cuda.synchronize()
    ids = torch.tensor([token for token in runtime.vocab.ids if token >= 0])
    logits = F.linear(runtime.hidden, bench["row_int8_head"](head[ids].to(runtime.device)))
    top = logits.argsort(dim=1, descending=True, stable=True)[:, :16]
    want = ids.to(runtime.device)[top]
    assert torch.equal(runtime.candidates, want)
    torch.testing.assert_close(runtime.logits, logits.gather(1, top), rtol=2e-5, atol=2e-5)
    tokens = torch.cat((want.flatten(), anchor)).unique().cpu().long()
    local = torch.searchsorted(tokens.to(runtime.device), want.long())
    expected = tokens.to(runtime.device)[bench["selector_walk"](
        int(torch.searchsorted(tokens, rare)), local, runtime.logits, runtime.sel_hidden,
        ref.pred[tokens].to(runtime.device), ref.succ[tokens].to(runtime.device),
    )]
    assert torch.equal(out, expected)
    assert runtime.all_pred.is_pinned() and runtime.all_succ.is_pinned()
    assert runtime.col_of[rare].item() == -1
    stream = torch.cuda.Stream()
    runtime.note_token(rare, stream=stream)
    runtime.draft_device(anchor, pos, out)
    column = runtime.col_of[rare].item()
    assert column >= 0
    assert runtime.tokens[column].item() == rare
    codes = runtime.head_codes.view(-1, HIDDEN // 256, 16, 256)[column // 16, :, column % 16, :].flatten()
    reference = bench["row_int8_head"](head[rare:rare + 1].to(runtime.device)).flatten()
    torch.testing.assert_close(codes.float() * runtime.head_scale[column], reference, atol=0, rtol=0)


@pytest.mark.gpu
def test_full_draft_q8_correctness_and_bf16_fidelity(real_case, bench):
    runtime, ref, taps, prompt, embed, head = real_case
    gate = bench["check_case"](runtime, ref, taps, prompt, embed, head)
    assert bench["passed"](gate), gate


@pytest.mark.gpu
def test_device_graph_replays_with_new_anchor_and_position(real_case, bench):
    runtime, _, taps, _, _, _ = real_case
    runtime.reset()
    runtime.commit_taps(taps[:8], CAPACITY - 4)
    pos = CAPACITY + 4
    anchor_dev = torch.tensor([55], device=runtime.device, dtype=torch.int32)
    pos_dev = torch.tensor([pos], device=runtime.device, dtype=torch.int32)
    out_dev = torch.empty(7, device=runtime.device, dtype=torch.int32)
    runtime.draft_device(anchor_dev, pos_dev, out_dev)
    graph = bench["capture"](lambda: runtime.draft_device(anchor_dev, pos_dev, out_dev))
    graph.replay()
    assert out_dev.tolist() == runtime.draft(55, pos)
    anchor_dev.fill_(68)
    pos_dev.fill_(pos - 1)
    graph.replay()
    assert out_dev.tolist() == runtime.draft(68, pos - 1)
    assert runtime._end == pos


def test_commit_pass_reuses_256_row_buffers():
    from flagmega.runtime.programs.dflash2_drafter import DFlash2DrafterRuntime

    runtime = object.__new__(DFlash2DrafterRuntime)
    runtime._bounds = torch.empty(2, dtype=torch.int32)
    calls = []
    runtime._commit_rows = lambda taps, pos, tile: calls.append((len(taps), pos, tile, taps[0, 0].item()))
    taps = torch.arange(529, dtype=torch.float32)[:, None]
    runtime._commit_pass(taps, 120, 17)
    assert calls == [(256, 120, (32, 64, 32), 0), (256, 376, (32, 64, 32), 256),
                     (17, 632, (32, 64, 32), 512)]
    assert runtime._bounds.tolist() == [17, 649]

def test_eight_row_commit_graph_replays_with_current_positions(monkeypatch):
    from contextlib import contextmanager, nullcontext

    from flagmega.runtime.programs.dflash2_drafter import DFlash2DrafterRuntime

    runtime = object.__new__(DFlash2DrafterRuntime)
    runtime._bounds = torch.empty(2, dtype=torch.int32)
    runtime._commit_taps = torch.empty((8, 1), dtype=torch.bfloat16)
    runtime._commit_position = torch.empty(1, dtype=torch.int32)
    runtime._commit_minimum = torch.empty(1, dtype=torch.int32)
    runtime._commit_graph = None
    runtime._verify_commit = {}
    seen, waits = [], []
    capture = None

    class Stream:
        def wait_stream(self, other):
            waits.append((self, other))

    class Graph:
        def replay(self):
            # CPU stand-ins execute the captured operations against persistent storage.
            self.rows()
            runtime._bounds[:1].copy_(runtime._commit_minimum)
            torch.add(runtime._commit_position, 8, out=runtime._bounds[1:])

    @contextmanager
    def graph(graph, **kwargs):
        nonlocal capture
        capture = graph
        yield
        capture = None

    def rows(taps, start, tile, *, device_position=False):
        def record():
            seen.append((taps[0, 0].item(), int(start), device_position))

        if capture is None:
            record()
        else:
            capture.rows = record

    runtime._capture_stream = Stream()
    runtime._commit_rows = rows
    active = Stream()
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "graph", graph)

    runtime._commit_pass(torch.ones((8, 1), dtype=torch.bfloat16), 42, 3, graph_stream=active)
    first_graph = runtime._commit_graph
    assert runtime._bounds.tolist() == [3, 50]
    runtime._commit_pass(torch.full((8, 1), 2, dtype=torch.bfloat16), 46, 4, graph_stream=active)
    assert runtime._commit_graph is first_graph
    assert runtime._bounds.tolist() == [4, 54]
    runtime._commit_pass(torch.full((3, 1), 3, dtype=torch.bfloat16), 51, 4, graph_stream=active)
    assert runtime._bounds.tolist() == [4, 54]
    assert seen == [(1, 42, True), (1, 42, True), (2, 46, True), (3, 51, False)]
    assert waits == [(runtime._capture_stream, active), (active, runtime._capture_stream)]


@pytest.mark.parametrize("rows", (1, 8, 9))
def test_commit_rows_packed_projection_parity(rows, monkeypatch):
    from types import SimpleNamespace

    from flagmega.runtime.programs import dflash2_drafter as drafter

    # Preserve tile boundaries while keeping the CPU reference small.
    monkeypatch.setattr(drafter, "HIDDEN", 256)
    hidden, tap_width, kv_width = 256, 1280, 512
    rng = torch.Generator().manual_seed(501)

    def weights(n, k):
        codes = torch.randint(-127, 128, (n, k), dtype=torch.int8, generator=rng)
        scales = torch.rand((n, k // 32), generator=rng).to(torch.float16) / 127
        packed = codes.view(n // 16, 16, k // 256, 256).transpose(1, 2).contiguous().view(n, k)
        dense = codes.to(torch.float32) * scales.float().repeat_interleave(32, dim=1)
        return (packed, scales), dense

    runtime = object.__new__(drafter.DFlash2DrafterRuntime)
    runtime.fc, dense_fc = weights(hidden, tap_width)
    qkv, dense_qkv = weights(hidden + kv_width, hidden)
    runtime.layers = [{"qkv": qkv, "qnorm": None, "knorm": None}]
    runtime.hidden_norm = runtime.freq = runtime._query = None
    runtime.keys = runtime.values = [None]
    runtime._commit_hidden = torch.empty((rows, hidden))
    runtime._commit_norm = torch.empty_like(runtime._commit_hidden)
    runtime._commit_kv = torch.empty((rows, kv_width))

    class Launch:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            return self.fn

    def dense_projection(x, code, scale, out, *args):
        n, k = code.shape
        unpacked = code.view(n // 16, k // 256, 16, 256).transpose(1, 2).reshape(n, k)
        w = unpacked.float() * scale.float().repeat_interleave(32, dim=1)
        out.copy_(x.float() @ w.T)

    launches = []
    def small(x, code, scale, out, *args, **kwargs):
        launches.append("m8")
        dense_projection(x, code, scale, out)

    def bulk(x, code, scale, out, m, n, k, bm, bn, bk, group, wide, packed):
        launches.append("mma")
        assert packed and group == 32
        dense_projection(x, code, scale, out)

    runtime._gemm = SimpleNamespace(gemm_m8=Launch(small), gemm_mma=Launch(bulk))
    runtime._conv = SimpleNamespace(rmsnorm_bf16=Launch(lambda x, w, y, k: y.copy_(x)))
    runtime._attn = SimpleNamespace(qk_norm_rope_ring_write=Launch(lambda *args, **kwargs: None))
    taps = torch.randn((rows, tap_width), generator=rng).to(torch.bfloat16)
    runtime._commit_rows(taps, 0, (16, 32, 32))

    expected_hidden = taps.float() @ dense_fc.T
    expected_kv = expected_hidden @ dense_qkv[hidden:].T
    torch.testing.assert_close(runtime._commit_hidden, expected_hidden)
    torch.testing.assert_close(runtime._commit_kv, expected_kv)
    assert launches == ["m8" if rows <= 8 else "mma"] * 2
