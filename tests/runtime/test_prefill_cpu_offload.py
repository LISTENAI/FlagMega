# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ctypes
import os

import numpy as np
import pytest
import torch

from flagmega.ir.bufferization.memory_pool import NVFP4ExpertLayout
from flagmega.ir.formats.host_fp8 import q8_0_float_rows, staging_row_bytes


@pytest.mark.parametrize(("native", "dtype", "geometry"), [
    (True, torch.float32, (128, 64)),
    (False, torch.float32, (128, 64)),
    (True, torch.bfloat16, (2048, 512)),
    (False, torch.bfloat16, (128, 64)),
])
def test_cpu_nvfp4_experts_match_fp32_reference(native, dtype, geometry, monkeypatch):
    from flagmega.runtime.backends.triton import cpu_nvfp4_experts as cpu

    if not native:
        monkeypatch.setattr(cpu, "_load_native", lambda: None)
    rng = np.random.default_rng(523)
    layout = NVFP4ExpertLayout(1, 3, 2, *geometry, 0)
    bank = bytearray(layout.slot_bytes * layout.num_experts)
    weights = {}
    codebook = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
    for expert in (0, 2):
        decoded = []
        for (rows, width), (offset, _, _, _) in zip(layout.projection_shapes, layout.components):
            codes = rng.integers(0, 16, (rows, width), dtype=np.uint8)
            scales = rng.integers(0, 127, (rows, width // 16), dtype=np.uint8)
            packed = codes[:, ::2] | (codes[:, 1::2] << 4)
            tensor_scale = np.float32(.0003 * (expert + 1))
            payload = packed.tobytes() + scales.tobytes() + tensor_scale.tobytes()
            start = expert * layout.slot_bytes + offset
            bank[start:start + len(payload)] = payload
            codes = torch.from_numpy(codes).long()
            block_scales = torch.from_numpy(scales).view(torch.float8_e4m3fn).float()
            values = codebook[codes & 7] * torch.where(codes < 8, 1., -1.)
            decoded.append(values * block_scales.repeat_interleave(16, dim=1) * float(tensor_scale))
        weights[expert] = decoded
    hidden = torch.from_numpy(rng.normal(0, .16, (9, layout.hidden_dim)).astype(np.float32)).to(dtype)
    routes = [(0, 0, [0, 2, 3, 4, 5], [.25, .5, -.125, .375, .75]),
              (2, 2 * layout.slot_bytes, [1, 2, 3, 6], [.25, .75, .5, .875])]
    expected = torch.zeros_like(hidden, dtype=torch.float32)
    for expert, _, tokens, scores in routes:
        gate, up, down = weights[expert]
        x = hidden[tokens].float()
        projected = (torch.nn.functional.silu(x @ gate.T) * (x @ up.T)) @ down.T
        expected.index_add_(0, torch.tensor(tokens), projected * torch.tensor(scores)[:, None])
    base = (ctypes.c_uint8 * len(bank)).from_buffer(bank)
    with cpu.CpuNvfp4ExpertPool(ctypes.addressof(base), layout, threads=2) as pool:
        if native:
            assert pool.native_available
        actual = pool.submit(hidden, routes).result()
    assert (actual - expected).abs().max() <= 1e-4
    assert torch.nn.functional.cosine_similarity(actual.flatten(), expected.flatten(), dim=0) >= .99999


def test_sparse_partition_and_config(monkeypatch):
    from flagmega.runtime.backends.triton.cold_expert_prefill import (
        LOOKAHEAD_TOKEN_THRESHOLD,
        lookahead_threshold,
        partition_cold_experts,
        prefill_expert_admit,
        prefill_cpu_share,
    )

    monkeypatch.delenv("FLAGMEGA_PREFILL_LOOKAHEAD_THRESHOLD", raising=False)
    assert LOOKAHEAD_TOKEN_THRESHOLD == lookahead_threshold() == 8192
    assert 2048 < lookahead_threshold()
    monkeypatch.delenv("FLAGMEGA_DISABLE_PREFILL_EXPERT_ADMIT", raising=False)
    monkeypatch.delenv("FLAGMEGA_PREFILL_ADMIT_MAX_TOKENS", raising=False)
    assert prefill_expert_admit(511)
    assert not prefill_expert_admit(512)
    assert not prefill_expert_admit(2048)
    assert not prefill_expert_admit(8192)
    monkeypatch.setenv("FLAGMEGA_PREFILL_ADMIT_MAX_TOKENS", "1536")
    assert prefill_expert_admit(1024)
    assert not prefill_expert_admit(1536)
    monkeypatch.setenv("FLAGMEGA_DISABLE_PREFILL_EXPERT_ADMIT", "1")
    assert not prefill_expert_admit(8)
    assert not prefill_expert_admit(8192)
    monkeypatch.setenv("FLAGMEGA_PREFILL_LOOKAHEAD_THRESHOLD", "4096")
    assert lookahead_threshold() == 4096
    monkeypatch.setenv("FLAGMEGA_PREFILL_LOOKAHEAD_THRESHOLD", "0")
    assert lookahead_threshold() == 8192
    monkeypatch.delenv("FLAGMEGA_PREFILL_CPU_COLD_SHARE", raising=False)
    assert prefill_cpu_share(255) == 0
    assert prefill_cpu_share(256) == .55
    monkeypatch.setenv("FLAGMEGA_PREFILL_CPU_COLD_SHARE", ".75")
    assert prefill_cpu_share(256) == .75
    # Counts 2, 1, 3, 33, 0, 1. Expert 2 is resident.
    snapshot = [~0, ~2, 3, ~6, ~39, ~39, 40]
    sources = dict(enumerate(range(0, 600, 100)))
    cpu, gpu = partition_cold_experts(snapshot, sources, .75)
    assert cpu == [(1, 100, 2, 3), (5, 500, 39, 40), (0, 0, 0, 2)]
    assert gpu == [(3, 300)]
    assert partition_cold_experts(snapshot, sources, 0)[1] == [(0, 0), (1, 100), (3, 300), (5, 500)]


@pytest.mark.filterwarnings("ignore:invalid value encountered in multiply:RuntimeWarning")
def test_packed_q8_gather_and_dequant_bits(tmp_path, monkeypatch):
    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.q8_dequant import q8_0_rows_to_bf16
    from flagmega.runtime.memory.host_staging import ArtifactHostLookupTable, ArtifactHostTokenEmbedding

    monkeypatch.setenv("FLAGMEGA_PLE_RAM", "1")
    rng = np.random.default_rng(308)
    packed = rng.integers(0, 256, (65, 136), dtype=np.uint8)
    files = [tmp_path / "left", tmp_path / "right"]
    files[0].write_bytes(b"header" + packed[:30].tobytes())
    files[1].write_bytes(packed[30:].tobytes())
    shards = [
        {"source": 0, "offset": 6, "nbytes": 30 * 136, "row_end": 30},
        {"source": 1, "offset": 0, "nbytes": 35 * 136, "row_end": 65},
    ]
    desc = {"shards": shards, "row_bytes": 136, "encoding": "q8_0", "host_dtype": "bfloat16",
            "multipliers": [1, 0], "sizes": [30, 35], "offsets": [0, 30], "host_shape": [1, 256]}
    tokens = torch.arange(2048, dtype=torch.int64)
    table = ArtifactHostLookupTable(files, desc, eos=0, heads_per_ngram=2)
    path = tmp_path / "embedding"
    path.write_bytes(packed.tobytes())
    embedding = ArtifactHostTokenEmbedding(
        path, {**desc, "host_shape": [1, 128], "padding_idx": 2, "offset": 0}, len(packed), pin_memory=False,
    )
    try:
        raw = torch.empty((len(tokens), 272), dtype=torch.uint8)
        decoded = torch.empty((len(tokens), 256), dtype=torch.bfloat16)
        table.gather_packed_batch_into(tokens, [0], raw)
        rows = np.stack([tokens.numpy() % 30, 30 + tokens.numpy() % 35], axis=-1)
        assert np.array_equal(raw.numpy().reshape(-1, 136), packed[rows.flatten()])
        for width in range(1, 9):
            table.gather_packed_batch_into(tokens[:width], [0], raw[:width])
            assert np.array_equal(raw[:width].numpy().reshape(-1, 136), packed[rows[:width].flatten()])
        q8_0_rows_to_bf16(raw, decoded)
        reference = q8_0_float_rows(packed[rows.flatten()], rows.size)
        assert decoded.view(torch.uint8).numpy().tobytes() == staging_row_bytes(reference, "bfloat16")
        legacy = torch.empty_like(decoded)
        table.gather_batch_into(tokens, [0], legacy)
        assert torch.equal(decoded.view(torch.int16), legacy.view(torch.int16))

        ids = tokens % len(packed)
        raw = raw[:, :136].contiguous()
        decoded = decoded[:, :128].contiguous()
        embedding.gather_packed_batch_into(ids, (), raw)
        q8_0_rows_to_bf16(raw, decoded)
        legacy = torch.empty_like(decoded)
        embedding.gather_batch_into(ids, (), legacy)
        assert torch.equal(decoded.view(torch.int16), legacy.view(torch.int16))
    finally:
        table.close()
        embedding.close()


def test_grouped_prefill_uses_typed_workspace_views_and_captures_after_producer():
    from flagmega.runtime.backends.triton.cpu_nvfp4_experts import _view, prefill_cpu_bindings

    def operand(formal, dtype, offset, linear=None):
        return {"formal": formal, "buffers": [{
            "actual": formal,
            "runtime_argument": "workspace",
            "abi": {"scalar_dtype": dtype, "pool_byte_offset": offset, "pool_byte_offset_linear": linear},
        }]}

    call = {
        "call": "grouped",
        "family": "routed_experts_nvfp4_grouped",
        "inputs": [
            operand("hidden", "float32", 32, {"symbol": "tokens", "stride_bytes": 64}),
            operand("scores", "float32", 0),
        ],
        "outputs": [operand("result", "float32", 0)],
        "workspaces": [operand("sorted_tokens", "int32", 0), operand("sorted_routes", "int32", 0),
                       operand("parts", "bfloat16", 0)],
    }
    abi = {"call_abi": {"kernel_calls": [call], "events": [
        {"call": "producer", "kind": "function_call", "results": [{"actual": "hidden"}]},
    ]}}
    specs = [
        {"call_path": ["producer"], "calls": ["write_hidden"]},
        {"call_path": ["producer"], "calls": ["return"]},
        {"calls": ["route"]},
        {"calls": ["grouped"]},
        {"calls": ["grouped"]},
    ]
    bindings = prefill_cpu_bindings({4: ()}, specs, abi)
    capture, views = bindings[4]
    assert capture == 1
    workspace = torch.arange(160, dtype=torch.float32).view(torch.uint8)
    roots = {"workspace": workspace, "dim_tokens": 2}
    hidden = _view(torch, roots, views["hidden"], (2, 4))
    assert torch.equal(hidden, torch.arange(40, 48, dtype=torch.float32).view(2, 4))
    specs[1]["stream_index"] = 1
    assert prefill_cpu_bindings({4: ()}, specs, abi)[4][0] is None


def test_sparse_copy_ahead_reuses_matching_bank_slots():
    from flagmega.runtime.backends.triton.cold_expert_prefill import ColdExpertPrefillStager

    stager = object.__new__(ColdExpertPrefillStager)
    stager._prefetched = (7, [(3, 300), (0, 0), (2, 200)])
    stager.slot_bytes = 100
    stager.host_base = 1000
    stager.staging = [type("Bank", (), {"data_ptr": lambda self: 2000})()]
    copies = []
    stager._copy_to_device = lambda *args: copies.append(args)
    stream = type("Stream", (), {"cuda_stream": 5})()
    experts = [(0, 0), (1, 100), (3, 300), (4, 400)]
    cached = stager._reuse_copy_ahead(7, experts, stream)
    stager._submit_slot_copies(0, [source for _, source in experts], stream, cached)
    assert experts[:2] == [(3, 300), (0, 0)]
    assert copies == [(2200, 1100, 100, 5), (2300, 1400, 100, 5)]


@pytest.mark.filterwarnings("ignore:invalid value encountered in multiply:RuntimeWarning")
def test_q8_triton_kernel_in_cpu_interpreter():
    from triton.runtime.interpreter import InterpretedFunction

    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.q8_dequant import _unpack_q8_rows

    rng = np.random.default_rng(901)
    packed = rng.integers(0, 256, (3, 136), dtype=np.uint8)
    packed.reshape(-1, 34)[:5, :2] = np.array([0, 0x8000, 1, 0x7e00, 0x7c00], dtype="<u2").view(np.uint8).reshape(-1, 2)
    output = torch.empty((3, 128), dtype=torch.uint16)
    InterpretedFunction(_unpack_q8_rows.fn)[(2,)](torch.from_numpy(packed), output, output.numel(), 256)
    expected = staging_row_bytes(q8_0_float_rows(packed, len(packed)), "bfloat16")
    assert output.numpy().tobytes() == expected


def test_cold_dense_graph_replays_or_falls_back(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from flagmega.runtime.backends.triton import runtime

    captured = []
    replayed = []
    fail = False

    class Graph:
        def capture_begin(self, *, capture_error_mode):
            assert capture_error_mode == "thread_local"
            if fail:
                raise RuntimeError("capture unavailable")

        def capture_end(self):
            captured.append("end")

        def replay(self):
            replayed.append(True)

    cuda = SimpleNamespace(CUDAGraph=Graph, stream=lambda stream: nullcontext())
    monkeypatch.setattr(runtime, "_torch", lambda: SimpleNamespace(cuda=cuda))

    cache = {}
    for _ in range(2):
        assert runtime._replay_dense_segment(cache, object(), 2, 5, captured.append)
    assert captured == [2, 3, 4, "end"]
    assert replayed == [True, True]
    fail = True
    for _ in range(2):
        assert not runtime._replay_dense_segment(cache, object(), 5, 8, captured.append)
    assert captured == [2, 3, 4, "end"]
    assert cache[(5, 8)] is None


def test_cold_dense_segments_respect_staging_and_hidden_copy(monkeypatch):
    from types import SimpleNamespace

    from flagmega.runtime.backends.triton import runtime

    events = []

    def replay(graphs, stream, begin, end, launch):
        events.append(("dense", begin, end))
        return True

    compute = SimpleNamespace(cuda_stream=1)
    prepared = SimpleNamespace(
        _bank_stream=compute, _bank_gather_schedule=(), _pool_values={},
        _prepared=[None] * 14, codegen={"dynamic_argument_indices": ()}, runtime_binding={"signature": ()},
        _cold_prefill_graphs=lambda *args: {},
    )

    def stage(index, stream, launch):
        events.append(("stage", index))
        return False

    stager = SimpleNamespace(
        begin_prefill=lambda *args: None, begin_cpu=lambda *args: None, end_prefill=lambda: None,
        groups={5: (0, None, (None, None, None), ())}, launch=stage, captures_cpu_hidden=lambda index: index == 2,
        capture_cpu_hidden=lambda index, stream: events.append(("copy", index)) if index == 2 else None,
    )
    monkeypatch.setattr(runtime, "_replay_dense_segment", replay)
    runtime.TritonCallGraphRuntime._launch_cold_staged(prepared, stager, (), 1, None, active_tokens=2048)
    assert events == [("dense", 0, 3), ("copy", 2), ("dense", 3, 5), ("stage", 5), ("dense", 11, 14)]



def test_cold_prefill_graph_cache_retains_sixteen_shapes(monkeypatch):
    from collections import OrderedDict
    from types import SimpleNamespace

    from flagmega.runtime.backends.triton.runtime import TritonCallGraphRuntime

    monkeypatch.delenv("FLAGMEGA_DISABLE_BATCH_LAUNCH", raising=False)
    runtime = SimpleNamespace(_cold_dense_graphs=OrderedDict(), _step_graph_enabled=lambda: True,
                              _step_graph_key=lambda torch, compute, arguments: ())
    compute = SimpleNamespace(cuda_stream=123)
    lookup = TritonCallGraphRuntime._cold_prefill_graphs

    tokens = (19, 32, 38, 98, 128, 1024, 2048, 256, 512, 64, 192, 4096, 8192, 16384, 129, 37)
    for size in tokens:
        assert lookup(runtime, compute, (), (), 123, size, ()) is None
    for size in tokens:
        assert lookup(runtime, compute, (), (), 123, size, ()) == {}
    assert lookup(runtime, compute, (), (), 123, 38, ()) == {}
    assert lookup(runtime, compute, (), (), 123, 513, ()) is None
    assert [key[0] for key in runtime._cold_dense_graphs] == [32, 98, *tokens[4:], 38, 513]


def test_packed_prefill_reuses_borrowed_staging():
    from types import SimpleNamespace

    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.q8_dequant import q8_0_rows_to_bf16
    from flagmega.runtime.memory.host_staging import HostStagedDecodeEntry

    count, width, stride = 6, 128, 136
    raw = torch.arange(count * stride, dtype=torch.int32).to(torch.uint8).view(count, stride)
    offsets = raw.view(count, -1, 34)
    offsets[..., :2] = torch.tensor([0x00, 0x3c], dtype=torch.uint8)
    raw_source = torch.zeros(256 + count * width * 2, dtype=torch.uint8)
    raw_source[256:256 + raw.numel()].copy_(raw.flatten())
    destination = torch.empty_like(raw_source)
    output = destination[256:].view(torch.bfloat16).view(count, width)
    borrowed = torch.empty(2 * stride + 19, dtype=torch.uint8)
    staging = borrowed[19:]
    runtime = SimpleNamespace(_staged_rows=((SimpleNamespace(packed_token_bytes=stride), {}),))
    ids = torch.zeros(count, dtype=torch.int32)
    layout = ((0, count * 4, torch.int32, (count,)),
              (256, raw_source.numel(), torch.bfloat16, (count, width)))
    expected = torch.empty_like(output)
    q8_0_rows_to_bf16(raw, expected)
    for _ in range(2):
        HostStagedDecodeEntry._commit_packed_prefill_rows(runtime, raw_source, destination, layout, ids,
                                                    (output,), (True,), staging)
        assert torch.equal(staging, raw[-2:].flatten())
        assert torch.equal(output, expected)


def test_direct_prefill_taps_need_no_auxiliary_allocation(monkeypatch):
    from flagmega.runtime.programs import multi_bucket_runtime

    entry = object.__new__(multi_bucket_runtime.HostStagedMultiBucketRuntime)
    entry._small_t_bucket_id = "decode"
    entry._descriptors = {
        "decode": {"metadata": {"dflash_tap_layers": (1,)}},
        "prefill": {"metadata": {"prefill_taps_only": True}},
    }
    taps = torch.empty((8, 10240), dtype=torch.bfloat16)
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: pytest.fail("Allocated a duplicate output."))
    assert entry._prefill_auxiliary_nbytes(8, bucket="prefill", external_taps=True) == 0
    actual, = entry._prefill_auxiliaries(8, bucket="prefill", direct_taps=taps)
    assert actual is taps


def test_nested_grouped_cpu_views_use_actual_frame_and_affine_offset():
    from flagmega.runtime.backends.triton.cpu_nvfp4_experts import _nested_grouped_views

    affine = {"symbol": "tokens", "stride_bytes": 64}
    tensor_abi = {"storage": "workspace", "scalar_dtype": "float32", "pool_byte_offset": 256,
                  "pool_byte_offset_linear": affine}
    hidden_abi = {**tensor_abi, "pool_byte_offset": 1024}
    call = {
        "arguments": [{"formal": "input", "actual_runtime_argument": "root_workspace", "actual_abi": hidden_abi}],
        "results": [],
        "memory_pools": [{"memory_space": "workspace", "runtime_argument": "root_workspace",
                          "scope_count": 1, "offset": 4096,
                          "offset_linear": {"symbol": "tokens", "stride_bytes": 256}}],
    }
    operands = {"hidden": {"actual": "input", "abi": tensor_abi},
                "parts": {"actual": "local_parts", "abi": tensor_abi}}
    assert _nested_grouped_views(operands, call, ("hidden", "parts")) == {
        "hidden": ("root_workspace", "float32", 1024, affine),
        "parts": ("root_workspace", "float32", 4352, {"symbol": "tokens", "stride_bytes": 320}),
    }


def test_grouped_prefill_parts_only_has_no_cpu_binding():
    from flagmega.runtime.backends.triton.cpu_nvfp4_experts import prefill_cpu_bindings

    call = {
        "call": "grouped",
        "family": "routed_experts_nvfp4_grouped",
        "inputs": [{"formal": "hidden", "buffers": [{"actual": "hidden"}]}],
        "outputs": [{"formal": "result", "buffers": [{"actual": "parts"}]}],
        "workspaces": [],
    }
    assert prefill_cpu_bindings(
        {0: ()}, [{"calls": ["grouped"]}], {"call_abi": {"kernel_calls": [call]}},
    ) == {}


@pytest.mark.parametrize("slots", [64, 96, 128])
def test_compact_cpu_prepare_accepts_runtime_token_bounds(monkeypatch, slots):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from flagmega.runtime.backends.triton import small_t_cpu_experts
    from flagmega.runtime.backends.triton.runtime import TritonCallGraphRuntime

    lookup = Mock(return_value={})
    monkeypatch.setenv("FLAGMEGA_SMALL_T_CPU_COLD", "1")
    monkeypatch.setattr(small_t_cpu_experts, "compact_cpu_bindings", lookup)
    runtime = SimpleNamespace(
        _expert_bank=SimpleNamespace(nvfp4=object(), cold_bytes=1),
        manifest={"target": "nvidia-sm120"},
        ir_module=SimpleNamespace(metadata={"nvfp4_dynamic_slots": slots}),
        _diagnostic_resources=None,
        _runtime_dim_names={"tokens": "dim_tokens"},
        runtime_binding={"dim_bounds": {"tokens": [1, 16]}},
        _native_expert_source=lambda: None,
        _native_expert_fallback=Mock(),
    )
    TritonCallGraphRuntime._prepare_small_t_cpu_experts(runtime, (), (), enabled=True)
    lookup.assert_called_once_with((), runtime.runtime_binding, runtime.ir_module)
    lookup.reset_mock()
    runtime.runtime_binding["dim_bounds"]["tokens"] = [1, 17]
    TritonCallGraphRuntime._prepare_small_t_cpu_experts(runtime, (), (), enabled=True)
    lookup.assert_not_called()


def test_compact_cpu_prepares_all_promotion_launcher_arguments(monkeypatch):
    from types import SimpleNamespace

    from flagmega.runtime.backends.triton import small_t_cpu_experts as compact

    def prepare(kernel, arguments, dynamic, **options):
        assert len(arguments) == len(kernel.arg_names), kernel.__name__
        return SimpleNamespace(compiled_kernel=SimpleNamespace(n_spills=0))

    monkeypatch.setattr(compact, "prepare_jit_kernel", prepare)
    monkeypatch.setenv("FLAGMEGA_SMALL_T_CPU_PROMOTE_PER_LAYER", "2")
    storage = torch.zeros(64, dtype=torch.int32)
    executor = SimpleNamespace(
        layout=SimpleNamespace(num_experts=256, top_k=8, hidden_dim=2048, slot_bytes=8192),
        torch=torch, max_tokens=8, layers=1, routes=64,
        **dict.fromkeys(("bank", "cold_pairs", "hidden", "plan", "doorbell", "abort_word",
                         "epoch", "arrived", "output", "done"), storage),
    )
    views = {name: (name, "int32", 0, None) for name in compact._OPERANDS}
    names = tuple(views)
    specs = [{"entry_symbol": "route", "num_warps": 4, "grid": (1,)}] * 9
    codegen = {"runtime_binding": {"signature": names}, "dynamic_argument_indices": ()}
    compact.SmallTCpuExperts.prepare(
        executor, {0: (0, views)}, specs, (storage,) * len(names), codegen, "cpu", lambda _: None,
    )


@pytest.mark.parametrize("phase_count", [9, 10])
@pytest.mark.parametrize("overlap", [False, True])
def test_compact_cpu_groups_keep_dynamic_fork_join(phase_count, overlap):
    from flagmega.abi.programs.routed_experts import compact_grouped_streams
    from flagmega.runtime.backends.triton.small_t_cpu_experts import compact_cpu_groups

    phases = [
        dict(entry_symbol=f"moe_grouped_{index}" if index else "moe", calls=("moe",),
             dynamic_grid_expressions=["tokens"] if index in (2, 4, 7) else [],
             **compact_grouped_streams({"compact_overlap_cold": overlap}, index))
        for index in range(phase_count)
    ]
    assert list(compact_cpu_groups([{"entry_symbol": "before"}, *phases, {"entry_symbol": "after"}])) == [1]
    phases[8 if overlap else 6]["join_gather"] = False
    assert list(compact_cpu_groups(phases)) == []


@pytest.mark.parametrize(("slot_count", "hand"), [(4, 3), (96, 67), (128, 67)])
@pytest.mark.parametrize(("promote_cap", "references", "expected_victims"), [
    (0, 0b0001, []),
    (1, 0b0001, [2]),
    (2, 0b0001, [2, 0]),
    (2, 0b1111, [0, 2]),
    (4, 0b1111, [0, 2]),
])
def test_compact_cpu_clock_caps_admission_and_protects_current_routes(
    promote_cap, references, expected_victims, slot_count, hand, monkeypatch,
):
    import triton.language as tl
    from triton.runtime import interpreter
    from triton.runtime.interpreter import InterpretedFunction
    from triton.runtime.jit import JITFunction

    from flagmega.runtime.backends.triton.kernels.nvidia.sm120 import small_t_cpu_experts as compact
    from flagmega.runtime.memory.expert_cache import CACHE_HEADER, HAND, MAX_SLOTS, REFERENCES, SLOT_COUNT

    experts, top_k, capacity = 256, 8, 128
    table = torch.zeros(2 * experts + 1 + CACHE_HEADER + MAX_SLOTS + top_k, dtype=torch.int64)
    resident = table[:2 * experts:2]
    resident.fill_(-1)
    resident[:4] = torch.tensor([0, 128, 256, 384])
    table[2 * experts] = 4096
    entry = table[2 * experts + 1:]
    entry[SLOT_COUNT], entry[HAND] = slot_count, hand
    offset = 0 if slot_count == 4 else 64
    if offset:
        # Protect every other slot across both CLOCK words. The same four
        # logical victims now occupy physical slots 64 through 67.
        entry[REFERENCES], entry[REFERENCES + 1] = -1, references | ~0b1111
        entry[CACHE_HEADER:CACHE_HEADER + slot_count] = 1
        entry[CACHE_HEADER + offset:CACHE_HEADER + offset + 4] = torch.arange(4)
        resident[:4] += 128 * offset
    else:
        entry[REFERENCES] = references
        entry[CACHE_HEADER:CACHE_HEADER + 4] = torch.arange(4)
    ids = torch.full((capacity,), 2, dtype=torch.int32)
    ids[:16] = torch.tensor([4, 1, 3, 5, 6, 7, 8, 9, 5, 7, 3, 1, 6, 5, 10, 11])
    layers = torch.zeros(18, dtype=torch.int64)
    layers[2] = 1024
    counts = torch.zeros(3, dtype=torch.int32)
    promote_counts = torch.full((2,), -1, dtype=torch.int32)
    sources = torch.full((2, promote_cap), -1, dtype=torch.int64)
    destinations = sources.clone()
    layers[4] = 1024
    table[1:2 * experts:2] = torch.arange(experts) * 128
    cold_pairs = torch.full_like(ids, -1)
    work = [torch.zeros(size, dtype=torch.int32)
            for size in (capacity + 1, capacity, capacity, capacity * 2, capacity * 4 + 2)]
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

    # The interpreter also initializes Gluon's imports from unpatched Triton.
    __import__("triton.experimental.gluon.language")
    monkeypatch.setattr(InterpretedFunction, "__call__", call_interpreted)
    for namespace in (tl, tl.standard):
        for name, kernel in tuple(vars(namespace).items()):
            if isinstance(kernel, JITFunction):
                monkeypatch.setattr(namespace, name, InterpretedFunction(kernel.fn))
    monkeypatch.setattr(compact, "_route_max", InterpretedFunction(compact._route_max.fn))
    InterpretedFunction(compact.plan_cpu_routes_m8.fn)[(1,)](
        ids, layers, table, *work, counts, torch.zeros_like(ids), cold_pairs,
        promote_counts[1], sources[1], destinations[1], 0, 2, 1, experts, top_k, capacity, capacity, promote_cap,
    )
    assert counts.tolist() == [2, 8, len(expected_victims)]
    assert promote_counts.tolist() == [-1, len(expected_victims) if promote_cap else -1]
    assert (sources[0] == -1).all() and (destinations[0] == -1).all()
    expected_mask = (ids[:16] >= 4).int()
    torch.testing.assert_close(cold_pairs[:16], expected_mask)
    assert (cold_pairs[16:] == -1).all()
    assert resident[1].item() == 128 * (offset + 1) and resident[3].item() == 128 * (offset + 3)
    for rank, victim in enumerate(expected_victims):
        # The highest-frequency entrant is expert 5. Expert 6 wins the second-place tie.
        entrant = (5, 6)[rank]
        assert sources[1, rank].item() == 1024 + 128 * entrant
        assert resident[entrant].item() == 128 * (offset + victim)
        assert resident[victim].item() == -1
        assert destinations[1, rank].item() == 5120 + 128 * (offset + victim)
    assert entry[REFERENCES + offset // 64].item() & 0b1010 == 0b1010


@pytest.mark.parametrize("threads", [1, 2])
def test_compact_cpu_ring_applies_nvfp4_activation_rounding(threads):
    from time import monotonic, sleep

    from flagmega.runtime.backends.triton.cpu_nvfp4_experts import CpuNvfp4Ring

    layout = NVFP4ExpertLayout(1, 1, 1, 16, 16, 0)
    bank = np.zeros(layout.slot_bytes, dtype=np.uint8)
    for offset, _, _, _ in layout.components:
        bank[offset:offset + 128] = 0x66  # Both E2M1 lanes decode to 4.
        bank[offset + 128:offset + 144] = 0x38  # E4M3 scale 1.
        bank[offset + 144:offset + 148] = np.frombuffer(np.float32(.25).tobytes(), dtype=np.uint8)
    hidden = np.ones((2, 16), dtype=np.float32)
    hidden[0, -1] = .7
    output = np.empty_like(hidden)
    plan = np.zeros(3 + 6 * 2, dtype=np.int32)
    doorbell = np.zeros((1, 16), dtype=np.uint32)
    done = np.zeros_like(doorbell)
    abort = np.zeros(16, dtype=np.uint32)

    with CpuNvfp4Ring(bank.ctypes.data, bank.nbytes, layout, hidden, plan, output, doorbell, done, abort,
                     threads=threads) as ring:
        assert ring.enable_quantization()
        ring.write_plan([(0, 0, [0], [1.0])])
        doorbell[0, 0] = 1
        deadline = monotonic() + 2
        while not done[0, 0] and not abort[0] and monotonic() < deadline:
            sleep(.0001)
        assert done[0, 0] == 1 and not abort[0]
        # Row maximum 1 gives a scale of 1/6. The final input rounds from .7 to 4/6.
        gate = np.float32(15 + 4 / 6)
        expected = 16 * (gate / (1 + np.exp(-gate))) * gate
        np.testing.assert_allclose(output[0], expected, rtol=2e-6, atol=0)
        np.testing.assert_array_equal(output[1], 0)


def test_nvfp4_ring_reuses_slots_and_aborts():
    import time

    from flagmega.runtime.backends.triton.cpu_nvfp4_experts import CpuNvfp4ExpertPool, CpuNvfp4Ring

    layout = NVFP4ExpertLayout(2, 3, 2, 128, 64, 0)
    rng = np.random.default_rng(618)
    bank = np.zeros(layout.slot_bytes * 3, dtype=np.uint8)
    for expert in range(3):
        for (rows, width), (offset, _, _, _) in zip(layout.projection_shapes, layout.components, strict=True):
            start = expert * layout.slot_bytes + offset
            count = rows * (width // 2)
            bank[start:start + count] = rng.integers(0, 256, count, dtype=np.uint8)
            scale_end = start + count + rows * (width // 16)
            bank[start + count:scale_end] = rng.integers(0, 127, scale_end - start - count, dtype=np.uint8)
            bank[scale_end:scale_end + 4] = np.frombuffer(
                np.float32(.0003).tobytes(), dtype=np.uint8,
            )
    hidden = rng.normal(0, .16, (8, 128)).astype(np.float32)
    routes = [(0, 0, np.arange(8), np.linspace(.1, .8, 8, dtype=np.float32)),
              (2, 2 * layout.slot_bytes, [2, 4], [.2, -.3])]
    with CpuNvfp4ExpertPool(bank.ctypes.data, layout, threads=2) as pool:
        expected = pool.submit(torch.from_numpy(hidden), routes).result().numpy()

    doorbell = np.zeros((2, 16), np.uint32)
    done = np.zeros_like(doorbell)
    abort = np.zeros(16, np.uint32)
    plan = np.zeros(2 + 6 * 16 + 1, np.int32)
    output = np.empty_like(hidden)
    threads = min(4, len(os.sched_getaffinity(0)))
    with CpuNvfp4Ring(bank.ctypes.data, bank.nbytes, layout, hidden, plan, output, doorbell, done, abort,
                     threads=threads) as ring:
        assert ring.enable_misses()
        assert ring.take_misses().shape == (0, 3)
        for epoch in range(1, 101):
            if epoch % 4 == 0:
                continue  # Entirely resident steps publish nothing.
            layer = epoch % 2
            ring.write_plan(routes)
            output.fill(np.nan)
            token = epoch * 2 + layer + 1
            doorbell[layer, 0] = token
            deadline = time.monotonic() + 2
            while done[layer, 0] != token and time.monotonic() < deadline:
                time.sleep(.0001)
            assert done[layer, 0] == token
            np.testing.assert_allclose(output, expected, atol=1e-4, rtol=0)
            np.testing.assert_array_equal(ring.take_misses(), [[layer, 0, 8], [layer, 2, 2]])
            assert ring.take_misses().shape == (0, 3)
        # A malformed producer cannot leave a consumer waiting forever.
        plan[0] = 17
        doorbell[0, 0] = 205
        deadline = time.monotonic() + 2
        while not abort[0] and time.monotonic() < deadline:
            time.sleep(.0001)
        assert abort[0] == 1
    assert abort[0] == 1


def test_parts_only_group_can_offload_into_fused_delta():
    from flagmega.runtime.backends.triton.cpu_nvfp4_experts import prefill_cpu_bindings

    def operand(formal, actual=None, offset=0):
        return {"formal": formal, "buffers": [{
            "actual": formal if actual is None else actual, "runtime_argument": "workspace",
            "abi": {"scalar_dtype": "float32", "pool_byte_offset": offset},
        }]}

    grouped = {
        "call": "grouped", "family": "routed_experts_nvfp4_grouped", "semantic_attrs": {"return_parts": True},
        "inputs": [operand("hidden"), operand("scores")],
        "outputs": [operand("result", "group_parts", 64)],
        "workspaces": [operand("sorted_tokens"), operand("sorted_routes")],
    }
    delta = {
        "call": "delta", "family": "gated_residual_inject",
        "inputs": [operand("activation", offset=32), operand("shared_down", offset=256),
                   operand("routed_out", "group_parts", 64)],
        "outputs": [operand("result", "delta", 512)],
        "workspaces": [],
    }
    specs = [{"calls": ["grouped"]}] * 6 + [{"calls": ["delta"]}]
    abi = {"call_abi": {"kernel_calls": [grouped, delta]}}
    _, views = prefill_cpu_bindings({0: ()}, specs, abi)[0]
    assert views["parts"] == ("workspace", "float32", 64, None)
    assert views["result"] == ("workspace", "float32", 512, None)
    assert views["shared_logit"] == ("workspace", "float32", 32, None)
    assert views["shared_down"] == ("workspace", "float32", 256, None)
    delta["inputs"].append(operand("streams"))
    assert prefill_cpu_bindings({0: ()}, specs, abi) == {}


@pytest.mark.gpu
def test_fused_prefill_delta_preserves_cold_contribution_order():
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 CUDA is required")
    from flagmega.runtime.backends.triton.kernels.portable.residual_inject import combine_cpu_gated_delta

    tokens, top_k, width, tile = 3, 4, 192, 128
    generator = torch.Generator(device="cuda").manual_seed(209)
    parts = torch.randn((tokens, top_k, width), device="cuda", generator=generator).bfloat16()
    scores = torch.randn((tokens, top_k), device="cuda", generator=generator)
    shared = torch.randn((tokens, width), device="cuda", generator=generator)
    cold = torch.randn_like(shared)
    logit = torch.zeros((tokens, 1), device="cuda")
    routed = torch.zeros_like(shared)
    for expert in range(top_k):
        routed += parts[:, expert].float() * scores[:, expert, None]
    expected = shared * 0.5 + (routed + cold)
    actual = torch.empty_like(expected)
    fused = combine_cpu_gated_delta[(tokens * -(-width // tile),)](
        parts, scores, logit, shared, cold, actual, width, top_k, tile, enable_fp_fusion=False,
    )
    assert torch.equal(actual, expected)
    assert fused.n_spills == 0
