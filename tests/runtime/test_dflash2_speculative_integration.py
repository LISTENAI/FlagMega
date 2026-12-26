# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
import json
import runpy
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from flagmega.ir.schemas.shape_bucket import bucket_index_for, shape_bucket_specs
from flagmega.runtime.programs.dflash2_speculative import DFlash2SpeculativeSession
from tests.runtime.test_dynamic_shape_triton_e2e import cli


def test_speculative_bucket_is_explicit_only():
    declaration = {
        "schema": "flagmega.shape-bucket/v2",
        "enable": True,
        "buckets": [
            {"id": "decode", "ranges": {"tokens": [1, 1]}},
            {"id": "verify", "ranges": {"tokens": [8, 8]}, "role": "speculative_verify"},
            {"id": "prefill_short", "ranges": {"tokens": [2, 256]}},
            {"id": "prefill", "ranges": {"tokens": [257, 8192]}},
        ],
    }
    specs = shape_bucket_specs(declaration)
    assert specs[1].role == "speculative_verify"
    assert bucket_index_for(specs, 1) == 0
    assert bucket_index_for(specs, values={"tokens": 8}) == 2
    assert bucket_index_for(specs, 8192) == 3


def test_verify_head_weights_use_dp4a3_readonly_roots():
    from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_dense_m8 import head_plane_views
    from flagmega.ir import DType
    from flagmega.ir.bufferization.descriptor import BufferDescriptor
    from flagmega.ir.bufferization.mem_span import MemSpan
    from flagmega.ir.bufferization.physical_buffer import PhysicalBuffer
    from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime

    vocab, hidden = 248320, 2048
    key = "lm_head.weight"
    buffers = []
    for field, dtype, width, offset in (
        ("codes", DType.UINT8, hidden, 47513600),
        ("scales", DType.FLOAT16, hidden // 32, 556072960),
    ):
        name = f"{key}.{field}"
        span = MemSpan(PhysicalBuffer(name, "rdata", vocab * width * dtype.itemsize, 256, start=offset))
        root = BufferDescriptor(name, dtype, (vocab, width), (width, 1), "rdata", 256, span,
                                weight_key=name, role="readonly_data")
        alias = root.subview(f"{name}.reshard.logits", dtype=dtype, shape=root.shape, strides=root.strides,
                             byte_offset=0, byte_size=root.nbytes, role="sharded_view")
        buffers.extend((alias, root))

    runtime = object.__new__(HostStagedMultiBucketRuntime)
    runtime._unified_small_t = False
    runtime._small_t_bucket_id = "decode"
    runtime._small_t_max = 1
    runtime._verify_max = 8
    runtime._decode = SimpleNamespace(
        _config={"vocab_size": vocab}, buffer_plan=SimpleNamespace(buffers=buffers),
        ir_module=SimpleNamespace(metadata={
            "dflash_head_key": key, "hidden_size": hidden, "int8_head_weight_layout": "int8_dp4a_3_3_2",
        }),
    )
    slab = torch.empty(buffers[-1].offset + buffers[-1].nbytes, dtype=torch.uint8)
    runtime._readonly = SimpleNamespace(tensor=slab)
    blocks = vocab * hidden // 32
    plane_word_offsets = (0, 2 * blocks, 3 * blocks, 4 * blocks, 6 * blocks)
    for i, start in enumerate(plane_word_offsets, 1):
        slab[buffers[1].offset + 4 * start:buffers[1].offset + 4 * start + 4].view(torch.int32).fill_(i)
    slab[buffers[-1].offset:buffers[-1].offset + 2].view(torch.float16).fill_(0.5)

    packed, scales = runtime.verify_head_weights()
    assert packed.shape == (vocab, hidden)
    assert scales.shape == (vocab, hidden // 32)
    assert packed.data_ptr() == slab.data_ptr() + buffers[1].offset
    assert scales.data_ptr() == slab.data_ptr() + buffers[-1].offset
    assert scales[0, 0].item() == 0.5
    planes = head_plane_views(packed)
    assert [plane.numel() for plane in planes] == [2 * blocks, blocks, blocks, 2 * blocks, 2 * blocks]
    assert [plane[0].item() for plane in planes] == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("prompt_size,with_taps", [(1024, True), (2048, True), (2048, False), (3072, True)])
def test_prefill_auxiliaries_reuse_borrowed_workspace(prompt_size, with_taps, monkeypatch):
    from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime

    runtime = object.__new__(HostStagedMultiBucketRuntime)
    runtime._unified_small_t = False
    runtime._small_t_bucket_id = "decode"
    runtime._small_t_max = 1
    runtime._verify_max = 8
    runtime._device = "cpu"
    runtime._verify_bucket_id = "verify"
    runtime._verify_head = None
    runtime._cuda_stream = object()
    runtime._host_submission = nullcontext
    runtime._borrowed_prefill_workspace = True
    runtime.last_bucket_id = None
    runtime.max_prefill_tokens = 2048
    runtime.ir_module = SimpleNamespace(metadata={"dflash_tap_layers": (20, 24, 28, 32, 36)})
    runtime.manifest = {}
    runtime._prefill_bucket_ids = ("prefill_short", "prefill")
    runtime._descriptors = {
        bucket: {"ranges": {"tokens": [minimum, maximum]}, "workspace_nbytes": nbytes,
                 "workspace_pools": {"workspace": {"offset": 0, "nbytes": nbytes, "alignment": 1}}}
        for bucket, minimum, maximum, nbytes in (
            ("prefill_short", 2, 1024, 32768), ("prefill", 1025, 2048, 4096),
        )
    }
    slab = torch.empty(64 * 1024 * 1024, dtype=torch.uint8)
    events, arguments, staging, borrowed = [], [], [], []
    bank = SimpleNamespace(nvfp4=SimpleNamespace(slot_bytes=256), cold_bytes=256)
    def borrow(nbytes):
        borrowed.append(slab.narrow(0, 0, nbytes))
        return borrowed[-1]

    decode = SimpleNamespace(
        ir_module=runtime.ir_module, _config={"vocab_size": 16}, _capacity=4096, _expert_bank=bank,
        _tail_borrow=SimpleNamespace(
            available_workspace_bytes=slab.numel(),
            borrow_workspace=borrow,
            release_workspace_async=lambda **kwargs: events.append(kwargs["wait_stream"]),
        ),
        ensure_kv_capacity=lambda *args: None,
        _ensure_prefill_staging=lambda *args, device_slab, **kwargs: staging.append(device_slab),
        _prefill_rows_host=lambda chunk, context, state, peak, slot: (None, chunk.numel(), slot),
        _prefill_rows_commit=lambda *args, **kwargs: (None, None),
        _prefill_arguments=lambda *args, dflash_outputs: dflash_outputs,
    )
    runtime._decode = decode
    runtime._runtimes = {bucket: SimpleNamespace(_pool_values={}) for bucket in runtime._prefill_bucket_ids}
    runtime._runtimes["decode"] = decode
    runtime._prefill_borrow_plans = runtime._build_prefill_borrow_plans()
    runtime.select_bucket = lambda dims: "prefill_short" if dims["tokens"] <= 1024 else "prefill"

    def submit(bucket, outputs, **kwargs):
        runtime.last_bucket_id = bucket
        taps, head = outputs
        taps.fill_(len(arguments) + 1)
        arguments.append((bucket, taps, head))

    runtime._submit = submit
    state = SimpleNamespace(length=0, context=[], history=[], next_history=[])
    taps = torch.empty((min(prompt_size, 2048), 10240), dtype=torch.bfloat16) if with_taps else None
    prompt = torch.zeros(prompt_size, dtype=torch.int64)

    def unexpected_allocation(*args, **kwargs):
        pytest.fail(f"unexpected torch.empty{args}")

    monkeypatch.setattr(torch, "empty", unexpected_allocation)
    runtime.prefill_into(None, None, prompt, state, dflash_taps_out=taps)
    assert state.length == prompt_size
    assert events == [runtime._cuda_stream]
    staging_end = staging[0].data_ptr() + staging[0].nbytes
    borrowed_end = borrowed[0].data_ptr() + borrowed[0].nbytes
    for bucket, chunk_taps, head in arguments:
        prefill = runtime.bucket_runtime(bucket)
        cold, *_ = prefill._active_cold_staging
        workspace = prefill._pool_values["workspace"]
        assert head.dtype == torch.float32 and head.shape == (chunk_taps.shape[0], 2048)
        assert head.data_ptr() >= staging_end >= cold.data_ptr() + cold.nbytes
        assert cold.data_ptr() >= workspace.data_ptr() + workspace.nbytes
        assert head.data_ptr() + head.nbytes <= borrowed_end
        if chunk_taps.shape[0] == min(prompt_size, 2048):
            assert head.data_ptr() + head.nbytes == borrowed_end
        if with_taps and prompt_size <= 2048:
            assert chunk_taps is taps
        else:
            assert staging_end <= chunk_taps.data_ptr() < head.data_ptr()
    if with_taps:
        if prompt_size > 2048:
            assert torch.all(taps[:1024] == 1) and torch.all(taps[1024:] == 2)
        else:
            assert torch.all(taps == 1)


def test_windowed_prefill_uses_external_tail_for_one_chunk():
    from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime

    runtime = object.__new__(HostStagedMultiBucketRuntime)
    runtime._small_t_bucket_id = "decode"
    runtime._small_t_max = 16
    runtime._device = "cpu"
    runtime.max_prefill_tokens = 4096
    runtime._descriptors = {
        "decode": {"metadata": {"dflash_tap_layers": (20, 24, 28, 32, 36)}},
        "prefill": {"metadata": {"prefill_tap_window": 2048}},
    }
    runtime.select_bucket = lambda dims: "prefill"
    target = torch.empty((2048, 10240), dtype=torch.bfloat16)
    assert runtime._direct_prefill_taps(4096, target, chunk=4096) is target
    assert runtime._direct_prefill_taps(4096, target, chunk=1024) is None
    assert runtime._prefill_auxiliary_specs(4096, bucket="prefill") == (
        ((2048, 10240), torch.bfloat16), ((4096, 2048), torch.float32),
    )
    assert runtime._prefill_auxiliary_specs(4096, bucket="prefill", external_taps=True) == (
        ((4096, 2048), torch.float32),
    )


def test_prefill_chunks_fit_remaining_tail_space():
    from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime

    runtime = object.__new__(HostStagedMultiBucketRuntime)
    runtime.max_prefill_tokens = 16384
    runtime._small_t_max = 16
    runtime._prefill_borrow_plans = {"prefill": {}}
    runtime.select_bucket = lambda dims: "prefill"
    runtime._dynamic_prefill_borrow_plan = lambda bucket, tokens, *, external_taps: {
        "total_bytes": tokens * (8 if external_taps else 16),
    }
    tail = SimpleNamespace(available_workspace_bytes=180000)
    assert runtime._prefill_chunk_size(16384, tail, direct_taps=True) == 16384
    assert runtime._prefill_chunk_size(16384, tail, direct_taps=False) == 8192
    assert runtime._prefill_chunk_size(262144, tail, direct_taps=False) == 8192
    assert runtime._prefill_chunk_size(16384, None, direct_taps=False) == 16384


@pytest.mark.parametrize("size,limit,capacity,require_logits,with_taps,replay", [
    (2, None, 256, False, True, True),
    (19, None, 256, False, True, True),
    (32, None, 256, False, True, True),
    (38, None, 256, False, True, True),
    (64, None, 256, False, True, True),
    (65, None, 256, False, True, False),
    (19, "0", 256, False, True, False),
    (19, None, 23, False, True, False),
    (19, None, 256, True, True, False),
    (19, None, 256, True, False, False),
])
def test_short_prefill_verify(size, limit, capacity, require_logits, with_taps, replay, monkeypatch):
    from flagmega.ir.schemas.shape_bucket import BINDING_KEY
    from flagmega.runtime.backends.triton import verify_state_runtime as verify_state
    from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime

    monkeypatch.delenv("FLAGMEGA_VERIFY_PREFILL_MAX_TOKENS", raising=False)
    if limit is not None:
        monkeypatch.setenv("FLAGMEGA_VERIFY_PREFILL_MAX_TOKENS", limit)
    monkeypatch.setattr(torch.cuda, "Event", lambda: object())
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: object())
    runtime = object.__new__(HostStagedMultiBucketRuntime)
    runtime._unified_small_t = False
    runtime._small_t_bucket_id = "decode"
    runtime._small_t_max = 1
    runtime._verify_max = 8
    runtime._device = "cpu"
    runtime._cuda_stream = object()
    runtime._host_submission = nullcontext
    runtime._verify_bucket_id = "verify"
    runtime._borrowed_prefill_workspace = False
    runtime.max_prefill_tokens = 256
    runtime.select_bucket = lambda dims: "prefill_short"
    runtime.bucket_runtime = lambda bucket: SimpleNamespace(ir_module=SimpleNamespace(metadata={
        BINDING_KEY: {"role": "speculative_verify"}, "speculative_state_abi": 1, "verify_external_head": True,
    }))
    calls, batches = [], []
    logits, token = torch.full((1, 128), float("nan")), torch.empty(1, dtype=torch.int32)
    taps = torch.empty((size, 10240), dtype=torch.bfloat16) if with_taps else None

    def stage(ids, context, transaction, width, *, host_slot):
        assert ids.dtype == torch.int64 and ids.shape == (width,)
        batches.append((ids.tolist(), context.copy(), host_slot))
        return ids.to(torch.int32), ()

    runtime._decode = SimpleNamespace(
        ir_module=SimpleNamespace(metadata={"dflash_tap_layers": (20, 24, 28, 32, 36)}),
        _config={"vocab_size": 128}, _staged_rows=[], _capacity=capacity,
        _tail_borrow=SimpleNamespace(
            workspace_restore_pending=True,
            poll_workspace_restore=lambda **kwargs: calls.append(("restore", kwargs)),
        ),
        ensure_kv_capacity=lambda state, needed: calls.append(("capacity", needed)),
        _prefill_rows=stage, _ensure_prefill_staging=lambda *args, **kwargs: None,
        _prefill_rows_host=lambda ids, *args, **kwargs: (ids, ids.numel(), 0),
        _prefill_rows_commit=lambda ids, *args, **kwargs: (ids, ()),
        _prefill_arguments=lambda rt, ids, rows, logits, last, state, *, dflash_outputs: (
            ids, logits, last, *dflash_outputs,
        ),
    )
    state = SimpleNamespace(
        length=4, context=[89, 90], verify_buffers=None, verify_trace=object(),
        history=(torch.zeros(1),), next_history=(torch.ones(1),), history_swapped=False,
        gdn=SimpleNamespace(recurrent=object(), convolution=object()), paged=SimpleNamespace(seq_lens=object()),
        index=SimpleNamespace(kv_caches=object(), seq_lens=object(), block_table=object()),
        staged_token=object(), staged_token_value=90,
    )

    def submit(bucket, args, *, cuda_graph=True):
        ids, output_logits, last_token, target_taps, hidden = args
        calls.append((bucket, cuda_graph, state.length))
        target_taps.copy_(ids[:, None])
        hidden.copy_(ids[:, None])
        if bucket == "verify":
            assert output_logits is last_token is None
            assert target_taps is state.verify_buffers.outputs[0]
        else:
            output_logits.copy_(torch.arange(128))
            last_token.fill_(127)

    def head(hidden, seeds, output):
        calls.append(("head", seeds[:, 0].tolist()))
        assert hidden is state.verify_buffers.outputs[1]
        assert seeds is state.verify_buffers.seeds and output is state.verify_buffers.next_tokens_8
        output.copy_(hidden[:, 0] + torch.arange(8))

    def commit(*args, n_keep, pooled_ready):
        assert args == (state.gdn.recurrent, state.gdn.convolution, state.history[0], state.paged.seq_lens,
                        state.index.kv_caches, state.index.seq_lens, state.index.block_table, None, state.verify_trace)
        assert pooled_ready
        calls.append(("commit", n_keep))

    runtime._submit = submit
    submit_verify = runtime._submit_verify

    def submit_prebound(rt, state, transaction, ids, rows, target_taps):
        calls.append(("submit_verify", state.length))
        assert target_taps is transaction.outputs[0]
        submit_verify(rt, state, transaction, ids, rows, target_taps)

    runtime._submit_verify = submit_prebound
    runtime.bind_verify_head(head)
    monkeypatch.setattr(verify_state, "verify_commit_fused_960cta", commit)
    prompt = torch.arange(size, dtype=torch.int32)
    runtime.prefill_into(logits, token, prompt, state, dflash_taps_out=taps, require_logits=require_logits)

    assert state.length == 4 + size and state.context == [size - 2, size - 1]
    assert state.staged_token is state.staged_token_value is None
    if taps is not None:
        assert torch.equal(taps, prompt[:, None].expand_as(taps))
    if replay:
        padded = (size + 7) // 8 * 8
        expected = [("capacity", 4 + padded), ("restore", {"stream": runtime._cuda_stream})]
        history = [89, 90, *prompt.tolist()]
        for offset in range(0, size, 8):
            kept = min(8, size - offset)
            batch = prompt[offset:offset + kept].tolist() + [size - 1] * (8 - kept)
            assert batches[offset // 8] == (batch, history[offset:offset + 2], (offset // 8) % 2)
            expected.append(("submit_verify", 4 + offset))
            expected.append(("verify", True, 4 + offset))
            if offset + kept == size:
                expected.append(("head", [*batch[1:], batch[-1]]))
            expected.append(("commit", kept))
        assert calls == expected
        assert token.item() == size - 1 + (size - 1) % 8
        assert torch.isnan(logits).all()
        assert state.verify_buffers.pending is None and not state.verify_buffers.commit_in_flight
    else:
        assert calls == [("capacity", 4 + size), ("prefill_short", False, 4)]
        assert token.item() == 127 and torch.equal(logits[0], torch.arange(128))


@pytest.mark.parametrize("size", [19, 38])
def test_short_prefill_and_decode_replay_one_graph(size, monkeypatch):
    from collections import OrderedDict
    from contextlib import contextmanager
    from threading import RLock

    from flagmega.ir.schemas.shape_bucket import BINDING_KEY
    from flagmega.runtime.memory.host_staging import HostStagedDecodeEntry
    from flagmega.runtime.programs.call_graph_runtime import BaseCallGraphRuntime
    from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime

    monkeypatch.delenv("FLAGMEGA_DISABLE_CUDA_GRAPH", raising=False)
    monkeypatch.delenv("FLAGMEGA_VERIFY_PREFILL_MAX_TOKENS", raising=False)
    events = []
    active = None

    class Graph:
        def replay(self):
            events.append("replay")
            self.launch()

    @contextmanager
    def capture(graph, *, stream):
        nonlocal active
        assert active is None
        events.append("capture")
        active = graph
        try:
            yield
        finally:
            active = None

    stream = SimpleNamespace(cuda_stream=1, device="cpu", wait_event=lambda event: None)
    monkeypatch.setattr(torch.cuda, "Event", lambda: SimpleNamespace(record=lambda: None))
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "graph", capture)
    graph_runtime = object.__new__(BaseCallGraphRuntime)
    graph_runtime._bank_stream = stream
    graph_runtime._can_capture_backend = lambda: True
    graph_runtime._step_graphs = OrderedDict()
    graph_runtime.graph_replay_count = 0
    graph_runtime._seen_step_graph_keys = OrderedDict()
    graph_runtime._materialize_dynamic_tensor_descriptors = lambda args: ()
    decode = object.__new__(HostStagedDecodeEntry)
    decode._staged_rows = []
    decode._device = "cpu"
    decode._staging_cuda = decode._staging_device = False
    decode._config = {"vocab_size": 128}
    decode._capacity = 256
    decode.ir_module = SimpleNamespace(metadata={"dflash_tap_layers": (20, 24, 28, 32, 36)})
    decode.ensure_kv_capacity = lambda state, needed: None
    decode._prefill_arguments = lambda rt, ids, rows, logits, last, state, *, dflash_outputs: (ids, *dflash_outputs)

    runtime = object.__new__(HostStagedMultiBucketRuntime)
    runtime._unified_small_t = False
    runtime._small_t_bucket_id = "decode"
    runtime._small_t_max = 1
    runtime._verify_max = 8
    runtime._device = "cpu"
    runtime._cuda_stream = stream
    runtime._host_submission = nullcontext
    runtime._lock = RLock()
    runtime._verify_bucket_id = "verify"
    runtime._decode = decode
    runtime.bucket_runtime = lambda bucket: SimpleNamespace(ir_module=SimpleNamespace(metadata={
        BINDING_KEY: {"role": "speculative_verify"}, "speculative_state_abi": 1, "verify_external_head": True,
    }))
    state = SimpleNamespace(length=0, context=[100, 101], verify_buffers=None)
    submitted_states = []
    head_outputs = []

    def run(args):
        ids, taps, hidden = args
        # Observe the committed prefix as part of every replay.
        submitted_states.append((state.length, state.context.copy(), ids.tolist()))
        taps.copy_(ids[:, None])
        hidden.copy_(ids[:, None])

    def enqueue(args, **kwargs):
        assert active is not None
        active.launch = lambda: run(args)

    def eager(args):
        events.append("eager")
        run(args)

    def head(hidden, seeds, out):
        head_outputs.append(out)
        out.copy_(hidden[:, 0] + 1)

    graph_runtime._enqueue_external = enqueue
    graph_runtime._enqueue_bank_eager = eager
    runtime._submit = lambda bucket, args: graph_runtime._replay_bank_step_graph(args)
    runtime.bind_verify_head(head)
    commits = []

    def commit_prefix(state, keep):
        commits.append((state.length, keep, submitted_states[-1][2][:keep]))

    runtime._commit_verify_prefix = commit_prefix
    prompt = list(range(size))
    logits = torch.empty((1, 128))
    next_token = torch.empty(1, dtype=torch.int32)
    expected_prefill = [(pos, prompt[max(0, pos - 2):pos] if pos else [100, 101],
                         prompt[pos:pos + 8] + [size - 1] * max(0, pos + 8 - size))
                        for pos in range(0, size, 8)]

    tokens = torch.empty(8, dtype=torch.int32)
    taps = torch.empty((8, 10240), dtype=torch.bfloat16)
    for attempt in range(2):
        events.clear()
        submitted_states.clear()
        commits.clear()
        state.length = 0
        state.context[:] = [100, 101]
        prompt_taps = torch.empty((size, 10240), dtype=torch.bfloat16)
        runtime.prefill_into(logits, next_token, prompt, state, dflash_taps_out=prompt_taps, require_logits=False)
        assert submitted_states == expected_prefill
        assert commits == [(pos, len(prompt[pos:pos + 8]), prompt[pos:pos + 8]) for pos in range(0, size, 8)]
        assert next_token.item() == size
        assert prompt_taps[:, 0].tolist() == prompt
        assert state.length == size and state.context == [size - 2, size - 1]
        assert events.count("eager") == events.count("capture") == (1 if attempt == 0 else 0)
        events.clear()
        prior_replays = graph_runtime.graph_replay_count
        for i in range(3):
            ids = list(range(size + i, size + i + 8))
            runtime.verify_into(logits, tokens, taps, ids, state)
            assert tokens.tolist() == [x + 1 for x in ids]
            assert taps[:, 0].tolist() == ids
            runtime.commit_verify(1, [tokens[0].item()], state)
            assert state.length == size + i + 1
            assert state.context == [size + i - 1, size + i]
        assert events == (["eager", "capture", "replay", "replay"] if attempt == 0 else ["replay"] * 3)
        assert graph_runtime.graph_replay_count - prior_replays == (2 if attempt == 0 else 3)
        assert graph_runtime.captured_graph_count == 2

    assert head_outputs == [state.verify_buffers.next_tokens_8, tokens, tokens, tokens] * 2


def test_verify_prefill_upload_reuses_device_storage_without_waiting_for_host_slot():
    from flagmega.runtime.memory.host_staging import HostStagedDecodeEntry

    decode = object.__new__(HostStagedDecodeEntry)
    decode._device = "cpu"
    decode._staging_cuda = False
    decode._staged_rows = []
    original = torch.full((32,), 255, dtype=torch.uint8)
    device = torch.empty_like(original)
    # The stand-in event has no wait or record methods. Each upload owns its host source.
    transaction = SimpleNamespace(prefill_staging=((original, device, object()),))
    for offset in (0, 8):
        ids, rows = decode._prefill_rows(torch.arange(offset, offset + 8), [], transaction, 8, fresh_host=True)
        assert not rows and ids.data_ptr() == device.data_ptr()
        assert torch.equal(ids, torch.arange(offset, offset + 8))
        assert torch.all(original == 255)


def test_verify_staging_alternates_host_slots_with_one_device_address(monkeypatch):
    from flagmega.runtime.memory import host_staging
    from flagmega.runtime.programs.verify_transaction import VerifyTransaction

    events = []

    def event(*args):
        index = len(events)
        events.append(("new", index))
        return SimpleNamespace(
            query=lambda: ("record", index) not in events,
            synchronize=lambda: events.append(("wait", index)),
            record=lambda: events.append(("record", index)),
        )

    monkeypatch.setattr(torch.cuda, "Event", lambda: object())
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: object())
    monkeypatch.setattr(host_staging, "make_event", event)
    decode = object.__new__(host_staging.HostStagedDecodeEntry)
    decode._device = "cpu"
    decode._staging_cuda = False
    decode._staging_device = True
    decode._staged_rows = []
    transaction = VerifyTransaction((), torch.empty(1), 0, external_head=True)
    staged_ids = []
    for offset in (0, 8, 16, 24):
        ids, rows = decode._prefill_rows(torch.arange(offset, offset + 8), [], transaction, 8,
                                        host_slot=transaction.next_staging_slot())
        assert not rows and torch.equal(ids, torch.arange(offset, offset + 8))
        staged_ids.append(ids)
    assert all(ids is staged_ids[0] for ids in staged_ids)
    assert transaction.prefill_staging[0][0].data_ptr() != transaction.prefill_staging[1][0].data_ptr()
    assert [kind for kind, _ in events] == ["new", "new", "record", "record"]
    assert [slot for kind, slot in events if kind == "record"] == [0, 1]


@pytest.mark.gpu
def test_verify_staging_uploads_packed_tables_together(monkeypatch):
    from flagmega.runtime.backends.triton.kernels.nvidia.sm120 import q8_dequant
    from flagmega.runtime.memory.host_staging import HostStagedDecodeEntry
    from flagmega.runtime.programs.verify_transaction import VerifyTransaction

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    monkeypatch.setenv("FLAGMEGA_DISABLE_CUDA_GRAPH", "1")
    launches = []
    unpack = q8_dequant.q8_0_rows_to_bf16

    def record(packed, output):
        launches.append((packed.numel(), output.numel()))
        unpack(packed, output)

    def gather(width, bias):
        def packed(tokens, context, output):
            blocks = output.view(8, width // 32, 34)
            blocks[..., 0] = 0
            blocks[..., 1] = 60
            blocks[..., 2:] = (tokens + bias)[:, None, None]
        return SimpleNamespace(packed_token_bytes=width // 32 * 34, gather_packed_batch_into=packed)

    def gather_raw(tokens, context, output):
        output.copy_(tokens[:, None] + 6)

    monkeypatch.setattr(q8_dequant, "q8_0_rows_to_bf16", record)
    decode = object.__new__(HostStagedDecodeEntry)
    decode._device = "cuda:0"
    decode._staging_cuda = decode._staging_device = True
    decode.manifest = {"target": "nvidia-sm120"}
    decode._native_verify_gather = None
    decode._staged_rows = [
        (gather(32, 3), {"encoding": "q8_0", "host_dtype": "bfloat16", "host_shape": [1, 32]}),
        (SimpleNamespace(gather_batch_into=gather_raw), {"host_dtype": "bfloat16", "host_shape": [1, 64]}),
        (gather(64, 9), {"encoding": "q8_0", "host_dtype": "bfloat16", "host_shape": [1, 64]}),
    ]
    transaction = VerifyTransaction((), torch.empty(1, device="cuda"), 8 * 102, external_head=True)
    addresses = []
    for start in (0, 8, 16):
        tokens = torch.arange(start, start + 8)
        ids, rows = decode._prefill_rows(tokens, [], transaction, 8, host_slot=transaction.next_staging_slot())
        assert torch.equal(ids.cpu(), tokens)
        for row, bias in zip(rows, (3, 6, 9), strict=True):
            assert torch.equal(row.cpu(), (tokens + bias)[:, None].expand_as(row))
        addresses.append((ids.data_ptr(), *(row.data_ptr() for row in rows)))
    assert len(set(addresses)) == 1
    assert launches == [(8 * 102, 8 * 96)] * 3


class FakeTarget:
    has_dflash2_verify = True
    context_capacity = 8192

    def __init__(self, accepted, calls):
        self.accepted = accepted
        self.calls = calls
        self.ev_taps_ready = object()
        self.require_logits = None

    def create_outputs(self):
        return torch.empty(1, 32), torch.empty(1, dtype=torch.int32)

    def reset_state(self, state, *, preserve_graphs):
        assert preserve_graphs
        state.length = 0

    def prefill_into(self, logits, next_token, prompt, state, *, dflash_taps_out, require_logits):
        state.length += len(prompt)
        next_token.fill_(11)
        assert dflash_taps_out.shape == (min(len(prompt), 2048), 10240)
        dflash_taps_out.fill_(4)
        self.require_logits = require_logits
        if require_logits:
            logits.copy_(torch.arange(32))
        self.calls.append(("prefill", state.length))

    def read_next_token(self, token, state):
        return token.item()

    def verify_into(self, logits, tokens, taps, draft, state, *, on_taps):
        self.calls.append(("verify", draft, state.length))
        predictions = [*draft[1:self.accepted + 1], 42]
        tokens[:len(predictions)] = torch.tensor(predictions)
        taps.fill_(5)
        on_taps(self.ev_taps_ready, taps)
        return tokens, taps

    def commit_verify(self, n_keep, accepted, state, *, stream):
        self.commit_stream = stream
        self.calls.append(("commit", n_keep, list(accepted), state.length))
        state.length += n_keep


class FakeDrafter:
    def __init__(self, calls, event):
        self.calls = calls
        self.event = event

    def reset(self):
        self.calls.append(("reset",))

    def note_prompt(self, tokens):
        self.calls.append(("note", list(tokens)))

    def commit_taps(self, taps, position):
        assert taps[0, 0].item() == 4
        self.calls.append(("prompt_taps", len(taps), position))

    def draft(self, anchor, position, *, on_queued=None):
        self.calls.append(("draft", anchor, position))
        if on_queued is not None:
            on_queued()
        return list(range(12, 19))

    def commit_after(self, event, taps, position, *, stream=None):
        assert event is self.event and taps[0, 0].item() == 5
        self.commit_stream = stream
        self.calls.append(("verify_taps", position))


@pytest.mark.parametrize("accepted", range(8))
def test_acceptance_commits_inputs_in_order(accepted):
    calls = []
    target = FakeTarget(accepted, calls)
    drafter = FakeDrafter(calls, target.ev_taps_ready)
    session = DFlash2SpeculativeSession(target, drafter)
    session.target_commit_stream = object()
    state = SimpleNamespace(length=1)
    session.reset(state)
    result = session.generate([3, 4], state, gen_len=accepted + 2)
    assert target.require_logits is False
    assert target.commit_stream is session.target_commit_stream
    assert drafter.commit_stream is None
    emitted = [*range(12, 12 + accepted), 42]
    assert result["token_ids"] == [11, *emitted]
    assert result["accepted_tokens"] == accepted
    assert result["drafted_tokens"] == 7
    assert result["acceptance_rate"] == accepted / 7
    assert result["rounds"] == 1
    assert result["tokens_per_round"] == accepted + 1
    assert state.length == 3 + accepted
    assert calls == [
        ("reset",), ("prefill", 2), ("note", [3, 4]), ("prompt_taps", 2, 0), ("draft", 11, 2),
        ("verify", list(range(11, 19)), 2), ("verify_taps", 2), ("commit", accepted + 1, emitted, 2),
        ("note", emitted),
    ]


@pytest.mark.parametrize("max_context", (32, 4096))
def test_session_keeps_prompt_tap_addresses_stable_for_prefill_replay(max_context):
    calls = []
    target = FakeTarget(0, calls)
    session = DFlash2SpeculativeSession(target, FakeDrafter(calls, target.ev_taps_ready), max_context=max_context)
    state = SimpleNamespace(length=0)
    prefill = target.prefill_into
    outputs = []

    def record(*args, dflash_taps_out, **kwargs):
        outputs.append(dflash_taps_out)
        prefill(*args, dflash_taps_out=dflash_taps_out, **kwargs)

    target.prefill_into = record
    for prompt in ([1, 2, 3], [4] * max_context, [7, 8], [9, 10, 11, 12]):
        session.reset(state)
        session.prefill(prompt, state)

    assert [tap.shape[0] for tap in outputs] == [3, min(max_context, 2048), 2, 4]
    assert len({tap.data_ptr() for tap in outputs}) == 1


def test_target_commit_is_submitted_before_the_next_draft_launch():
    calls = []
    target = FakeTarget(0, calls)
    drafter = FakeDrafter(calls, target.ev_taps_ready)
    session = DFlash2SpeculativeSession(target, drafter)
    state = SimpleNamespace(length=0)
    result = session.generate([3, 4], state, gen_len=3)
    assert result["token_ids"] == [11, 42, 42]
    assert calls.index(("commit", 1, [42], 2)) < calls.index(("draft", 42, 3))
    assert calls.index(("draft", 42, 3)) < calls.index(("verify", [42, *range(12, 19)], 3))
    assert state.length == 4


def test_cuda_target_commit_is_submitted_after_draft_and_before_verify(monkeypatch):
    calls = []
    target = FakeTarget(0, calls)
    drafter = FakeDrafter(calls, target.ev_taps_ready)
    session = DFlash2SpeculativeSession(target, drafter)
    session.target_commit_stream = object()
    monkeypatch.setenv("FLAGMEGA_DFLASH2_DEFER_COMMIT", "1")
    state = SimpleNamespace(length=0)
    result = session.generate([3, 4], state, gen_len=3)
    assert result["token_ids"] == [11, 42, 42]
    draft = calls.index(("draft", 42, 3))
    commit = calls.index(("commit", 1, [42], 2))
    verify = calls.index(("verify", [42, *range(12, 19)], 3))
    assert draft < commit < verify
    assert state.length == 4


def test_deferred_policy_observes_the_previous_round_before_choosing(monkeypatch):
    monkeypatch.setenv("FLAGMEGA_DFLASH2_ADAPTIVE_WINDOW", "1")
    monkeypatch.setenv("FLAGMEGA_DFLASH2_DEFER_COMMIT", "1")
    calls = []
    target = FakeTarget(0, calls)
    target.supports_adaptive_verify = True
    target._lazy_gdn_commit = True
    drafter = FakeDrafter(calls, target.ev_taps_ready)

    def draft(anchor, position, *, on_queued=None):
        return drafter.draft(anchor, position, on_queued=on_queued), [0.9] * 7

    drafter.draft_with_confidence = draft
    session = DFlash2SpeculativeSession(target, drafter)
    session.target_commit_stream = object()
    session.policy.observe = lambda *_: calls.append(("observe",))

    def choose(confidences, limit):
        calls.append(("choose", limit))
        return min(2, limit)

    session.policy.choose = choose
    assert session.generate([3, 4], SimpleNamespace(length=0), gen_len=3)["token_ids"] == [11, 42, 42]
    assert (calls.index(("draft", 42, 3)) < calls.index(("commit", 1, [42], 2))
            < calls.index(("observe",)) < calls.index(("choose", 1)))


def test_adaptive_session_caps_the_final_verification_and_accepts_full_prefix(monkeypatch):
    calls = []
    target = FakeTarget(7, calls)
    target.supports_adaptive_verify = True
    target.context_capacity = 7
    drafter = FakeDrafter(calls, target.ev_taps_ready)
    drafter.draft_with_confidence = lambda anchor, pos: (drafter.draft(anchor, pos), [0.999] * 7)
    monkeypatch.setenv("FLAGMEGA_DFLASH2_ADAPTIVE_WINDOW", "1")
    session = DFlash2SpeculativeSession(target, drafter)
    result = session.generate([3, 4], SimpleNamespace(length=0), gen_len=6)
    assert result["token_ids"] == [11, 12, 13, 14, 15, 42]
    assert result["accepted_tokens"] == result["drafted_tokens"] == 4
    assert result["avg_T"] == 5
    assert calls[-4:] == [
        ("verify", [11, 12, 13, 14, 15], 2), ("verify_taps", 2),
        ("commit", 5, [12, 13, 14, 15, 42], 2), ("note", [12, 13, 14, 15, 42]),
    ]



def test_draft_policy_survives_generate_and_observes_live_residency(monkeypatch):
    calls = []
    target = FakeTarget(7, calls)
    target.supports_adaptive_verify = True
    target.off_card_expert_fraction = 0.0
    drafter = FakeDrafter(calls, target.ev_taps_ready)
    drafter.draft_with_confidence = lambda anchor, pos: (drafter.draft(anchor, pos), [0.99] * 7)
    monkeypatch.setenv("FLAGMEGA_DFLASH2_ADAPTIVE_WINDOW", "1")
    session = DFlash2SpeculativeSession(target, drafter, max_context=8192)
    state = SimpleNamespace(length=0)
    policy = session.policy
    session.generate([3, 4], state, gen_len=3)
    assert policy.probability(0.99) > 0.99
    base = policy.base
    session.reset(state)
    assert policy.probability(0.99) == 0.99
    assert policy.base == base
    target.off_card_expert_fraction = 0.6
    session.prefill([3] * 4096, state)
    assert session.policy is policy
    assert policy.scale is None
    assert policy.base[-1] > base[-1]
    assert session.generate([3], state, gen_len=3)["token_ids"] == [11, 12, 42]
    assert session.policy is policy and policy.scale is not None


@pytest.mark.parametrize(("cpu_cold", "promotions", "finish"), [
    ("0", "0", False), ("1", "2", False), ("1", "0", True),
])
def test_verify_workspace_restores_before_fixed_cpu_residency(monkeypatch, cpu_cold, promotions, finish):
    from unittest.mock import Mock

    from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime

    monkeypatch.setenv("FLAGMEGA_SMALL_T_CPU_COLD", cpu_cold)
    monkeypatch.setenv("FLAGMEGA_SMALL_T_CPU_PROMOTE_PER_LAYER", promotions)
    tail_borrow = Mock(workspace_restore_pending=True)
    runtime = HostStagedMultiBucketRuntime.__new__(HostStagedMultiBucketRuntime)
    runtime._unified_small_t = True
    runtime._decode = SimpleNamespace(_tail_borrow=tail_borrow)
    stream = runtime._cuda_stream = object()

    runtime._restore_verify_workspace()

    if finish:
        tail_borrow.finish_workspace_restore.assert_called_once_with(stream=stream, restore_clock=True)
        tail_borrow.poll_workspace_restore.assert_not_called()
    else:
        tail_borrow.poll_workspace_restore.assert_called_once_with(stream=stream)
        tail_borrow.finish_workspace_restore.assert_not_called()


def test_off_card_fraction_counts_live_borrowed_expert_slots():
    from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime

    layout = SimpleNamespace(num_layers=4, num_experts=16)
    borrow = SimpleNamespace(active_borrowed_slots=0)
    small = SimpleNamespace(_expert_bank=SimpleNamespace(nvfp4=layout), _resident_expert_count=48, _tail_borrow=borrow)
    runtime = HostStagedMultiBucketRuntime.__new__(HostStagedMultiBucketRuntime)
    runtime._small_t_bucket_id = "small_t"
    runtime._runtimes = {"small_t": small}

    assert runtime.off_card_expert_fraction == 0.25
    borrow.active_borrowed_slots = 16
    assert runtime.off_card_expert_fraction == 0.5
    borrow.active_borrowed_slots = 0
    assert runtime.off_card_expert_fraction == 0.25


@pytest.mark.parametrize("gen_len", [1, 3, 11])
def test_generation_truncates_last_round_and_committed_prefix(gen_len):
    calls = []
    target = FakeTarget(7, calls)
    session = DFlash2SpeculativeSession(target, FakeDrafter(calls, target.ev_taps_ready))
    state = SimpleNamespace(length=0)
    result = session.generate([5], state, gen_len=gen_len)
    expected = [11, *range(12, 19), 42, 12, 13]
    assert result["token_ids"] == expected[:gen_len]
    assert state.length == gen_len
    assert result["rounds"] == (gen_len + 6) // 8
    if gen_len == 11:
        assert ("verify", [42, *range(12, 19)], 9) in calls


@pytest.mark.parametrize("stop", [11, 13, 42])
def test_speculative_stream_stops_at_token_and_commits_only_delivered_prefix(stop):
    calls = []
    target = FakeTarget(2, calls)
    session = DFlash2SpeculativeSession(target, FakeDrafter(calls, target.ev_taps_ready))
    state = SimpleNamespace(length=0)
    emitted = []

    def emit(token):
        emitted.append(token)
        return token == stop

    result = session.generate([5], state, gen_len=12, on_token=emit)
    expected = [11, 12, 13, 42]
    expected = expected[:expected.index(stop) + 1]
    assert result["token_ids"] == emitted == expected
    assert state.length == len(expected)
    commits = [call for call in calls if call[0] == "commit"]
    assert commits == ([("commit", len(expected) - 1, expected[1:], 1)] if stop != 11 else [])


def test_prefill_commits_only_window_tail():
    calls = []
    target = FakeTarget(7, calls)
    session = DFlash2SpeculativeSession(target, FakeDrafter(calls, target.ev_taps_ready))
    state = SimpleNamespace(length=0)
    assert session.prefill([5] * 2050, state) == 11
    assert calls[-1] == ("prompt_taps", 2048, 2)


def test_speculative_warmup_requests_prefill_logits():
    calls, checked = [], []
    target = FakeTarget(7, calls)
    session = DFlash2SpeculativeSession(target, FakeDrafter(calls, target.ev_taps_ready))
    session.logits.fill_(float("nan"))
    session.generate([3, 4], SimpleNamespace(length=0), gen_len=1, check_logits=checked.append)
    assert target.require_logits is True
    assert len(checked) == 1 and torch.equal(checked[0][0], torch.arange(32))


def test_adaptive_warmup_samples_every_width(monkeypatch):
    from itertools import count

    from flagmega.runtime.programs import dflash2_speculative

    calls = []
    target = FakeTarget(7, calls)
    target.supports_adaptive_verify = True
    drafter = FakeDrafter(calls, target.ev_taps_ready)
    drafter.draft_with_confidence = lambda anchor, pos: (drafter.draft(anchor, pos), [0.99] * 7)
    ticks = count(1_000_000, 1_000_000)
    monkeypatch.setattr(dflash2_speculative, "perf_counter_ns", lambda: next(ticks))
    monkeypatch.setenv("FLAGMEGA_DFLASH2_ADAPTIVE_WINDOW", "1")
    session = DFlash2SpeculativeSession(target, drafter)
    session.generate([3, 4], SimpleNamespace(length=0), gen_len=128, warmup_windows=True)
    widths = [len(call[1]) for call in calls if call[0] == "verify"]
    assert widths[:24] == [width for width in range(1, 9) for _ in range(3)]
    assert all(samples >= 1 for samples in session.policy._samples)


@pytest.mark.parametrize(("slots", "short_max"), [(None, None), (24, None), (32, 384), (48, None), (64, None)])
def test_example_dflash_flag_configures_compile(monkeypatch, tmp_path, slots, short_max):
    example = Path(__file__).resolve().parents[2] / "examples/04-qwen4-35b-a3b/nvidia-rtx5060ti-nvfp4"
    script = runpy.run_path(str(example / "compile.py"))
    submitted = []

    def run(command, root, env):
        submitted.append((command, env))
        return 17

    monkeypatch.setattr(sys, "argv", [
        "compile.py", "--checkpoint", str(tmp_path / "checkpoint"), "--output", str(tmp_path / "artifact"),
        "--enable-dflash2-verify", "--bufferize-opt-level", "fast",
        *(("--dynamic-expert-slots", str(slots)) if slots is not None else ()),
        *(("--prefill-short-max", str(short_max)) if short_max is not None else ()),
    ])
    monkeypatch.setenv("FLAGMEGA_QWEN4_PREFILL_SHORT_MAX", "256")
    monkeypatch.delenv("FLAGMEGA_QWEN4_PREFILL_MAX_TOKENS", raising=False)
    script["main"].__globals__["run"] = run
    assert script["main"]() == 17
    (command, env), = submitted
    assert "--emit-executable" in command
    assert env["FLAGMEGA_QWEN4_DFLASH_VERIFY"] == "1"
    assert env["FLAGMEGA_QWEN4_DFLASH_TAPS"] == "20,24,28,32,36"
    assert command[command.index("--bufferize-opt-level") + 1] == "fast"
    assert env.get("FLAGMEGA_QWEN4_PREFILL_SHORT_MAX") == (str(short_max) if short_max is not None else None)
    assert env["FLAGMEGA_QWEN4_DYNAMIC_EXPERT_SLOTS"] == str(slots or 64)
    assert env["FLAGMEGA_QWEN4_PREFILL_MAX_TOKENS"] == "8192"
    assert env["FLAGMEGA_QWEN4_WEIGHT_BUDGET_MIB"] == "14650"


def test_four_bucket_q6_artifact_keeps_ordinary_dispatch(tmp_path):
    from flagmega import ir

    class Projection(ir.Module):
        def forward(self):
            tokens = ir.DimVar("tokens", 1, 8192)
            value = self.input("value", ir.tensor_type("float32", (tokens, 512)))
            weight = self.input("weight", ir.tensor_type("uint8", (128, 420)))
            scale = self.input("scale", ir.tensor_type("float32", (128, 2)))
            result = ir.F.math.block_scaled_matmul(
                value, weight, scale, weight_encoding="Q6_K", weight_block_n=1, weight_block_k=256,
                activation_quantization="ggml_q8_1", output_data_type="float32",
            )
            hc8_value = self.input("hc8_value", ir.tensor_type("float32", (tokens, 8192)))
            hc8_codes = self.input("hc8_codes", ir.tensor_type("uint8", (260, 8192)))
            hc8_scales = self.input("hc8_scales", ir.tensor_type("float16", (260, 256)))
            hc8_down = ir.F.math.block_scaled_matmul(
                hc8_value, hc8_codes, hc8_scales, weight_block_n=1, weight_block_k=32,
                activation_quantization="none", output_data_type="float32", name="hc8_down",
            )
            shared = self.input("shared", ir.tensor_type("float32", (tokens, 2048)))
            routed = self.input("routed", shared.type)
            combined = ir.F.math.add(shared, routed, name="expert_add")
            wide = self.input("wide", ir.tensor_type("float32", (tokens, 16384)))
            first = ir.F.tensors.slice(wide, starts=(2048,), ends=(10240,), axes=(1,), name="slice8192")
            second = ir.F.tensors.slice(wide, starts=(10240,), ends=(14336,), axes=(1,), name="slice4096")
            converted = ir.F.tensors.cast(shared, "bfloat16", name="verify_cast")
            concat_left = self.input("concat_left", ir.tensor_type("float32", (tokens, 8192)))
            joined = ir.F.tensors.concat(concat_left, shared, axis=1, name="verify_concat")
            pad_source = self.input("pad_source", ir.tensor_type("float32", (tokens, 1536)))
            padded = ir.F.tensors.pad(pad_source, (0, 512), pad_value=1.0, name="verify_pad")
            self.function("main", (value, weight, scale, hc8_value, hc8_codes, hc8_scales, shared, routed, wide,
                                   concat_left, pad_source),
                          (result, hc8_down, combined, first, second, converted, joined, padded))

    buckets = [
        {"id": "decode", "ranges": {"tokens": [1, 1]}},
        {"id": "prefill_short", "ranges": {"tokens": [2, 256]}},
        {"id": "prefill", "ranges": {"tokens": [257, 8192]}},
        {"id": "verify", "ranges": {"tokens": [8, 8]}, "role": "speculative_verify"},
    ]
    metadata = {"shape_bucket": {"schema": "flagmega.shape-bucket/v2", "enable": True, "buckets": buckets}}
    module = Projection(dialect="high_level", stage="imported", entry="main", metadata=metadata).build()
    checkpoint = ir.emit_module(module, tmp_path / "input.py")
    artifact = tmp_path / "artifact"

    cli("verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
    cli("compile", "--input", checkpoint, "--output", artifact, "--target", "nvidia-sm120",
        "--topology", "nvidia-rtx5060ti", "--placement", "x=1/b", "--emit-executable")
    cli("artifact", "verify", artifact)
    manifest = json.loads((artifact / "artifact.json").read_text())
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

    prefill = manifest["buckets"][2]
    for name, width in (("slice8192", 8192), ("slice4096", 4096)):
        spec = next(spec for spec in prefill["codegen"]["kernels"] if name in spec["calls"])
        recipe = TaskLaunchRecipe.from_data(spec["launch_recipe"])
        assert recipe.tile_size == 1024
        assert recipe.resolve(sm_count=36, runtime_dims={"tokens": 2048}) == (2 * width, 1, 1)
    verify = manifest["buckets"][-1]
    assert verify["role"] == "speculative_verify"
    assert verify["execution_mode"] == "cuda_graph"
    hc8_launches = [spec["grid"] for spec in verify["codegen"]["kernels"] if "hc8_down" in spec["calls"]]
    assert hc8_launches == [[17, 16, 1], [17, 1, 1]]
    kernels = verify["codegen"]["kernels"]
    for name, width in (("slice8192", 128), ("slice4096", 64), ("expert_add", 64),
                        ("verify_cast", 64), ("verify_concat", 160), ("verify_pad", 32)):
        assert any(spec["grid"] == [width, 1, 1] and any(call.startswith(name) for call in spec["calls"])
                   for spec in kernels), (name, [(spec["calls"], spec["grid"]) for spec in kernels])
    sources = [artifact / record["source"] for record in verify["codegen"]["program_sources"]]
    from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120 import verify_dense_m8

    entries = {
        node.func.id: node
        for path in sources
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id in ("q6_k_q8_1_prepare_m8", "q6_k_dp4a_m8")
    }
    assert entries.keys() == {"q6_k_q8_1_prepare_m8", "q6_k_dp4a_m8"}
    from inspect import signature

    for name, call in entries.items():
        kernel = getattr(verify_dense_m8, name)
        signature(kernel.fn).bind(*call.args, **{kw.arg: kw.value for kw in call.keywords})


def test_compact_moe_verify_launches_match_tuned_schedule(tmp_path, monkeypatch):
    from flagmega import ir
    from flagmega.ir.bufferization.memory_pool import NVFP4ExpertLayout, nvfp4_bank
    from flagmega.runtime.backends.triton.small_t_cpu_experts import compact_cpu_bindings
    from flagmega.runtime.hal.nvidia.hal import NvidiaDeviceHal

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    bank = nvfp4_bank(NVFP4ExpertLayout(1, 256, 8, 2048, 512, 24))

    class MoE(ir.Module):
        def forward(self):
            tokens = ir.DimVar("tokens", 1, 8192)
            roots = tuple(self.input(name, ir.tensor_type(root.dtype, root.shape))
                          for name, root in bank.roots.items() if name != "stage_base")
            ids = self.input("ids", ir.tensor_type("int32", (tokens, 8)))
            scores = self.input("scores", ir.tensor_type("float32", (tokens, 8)))
            hidden = self.input("hidden", ir.tensor_type("float32", (tokens, 2048)))
            result = ir.F.nn.routed_experts_nvfp4_grouped(
                *roots, ids, scores, hidden, layer_id=0, intermediate_dim=512, name="routed",
            )
            last = self.input("last", ir.tensor_type("float32", (1, 2048)))
            logits = ir.F.math.silu(last, name="lm_head")
            token = ir.F.nn.greedy_sample(logits)
            self.function("main", (*roots, ids, scores, hidden, last), (logits, token, result))

    declaration = {
        "schema": "flagmega.shape-bucket/v2", "enable": True, "buckets": [
            {"id": "decode", "ranges": {"tokens": [1, 1]}},
            {"id": "prefill_short", "ranges": {"tokens": [2, 256]}},
            {"id": "prefill", "ranges": {"tokens": [257, 8192]}},
            {"id": "verify", "ranges": {"tokens": [8, 8]}, "role": "speculative_verify"},
        ],
    }
    module = MoE(dialect="high_level", stage="imported", entry="main",
                 metadata={"shape_bucket": declaration, "speculative_state_abi": 1,
                           "dflash_tap_layers": (20, 24, 28, 32, 36)}).build()
    checkpoint = ir.emit_module(module, tmp_path / "input.py")
    artifact = tmp_path / "artifact"

    cli("verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
    cli("compile", "--input", checkpoint, "--output", artifact, "--target", "nvidia-sm120", "--emit-executable")
    cli("artifact", "verify", artifact)
    manifest = json.loads((artifact / "artifact.json").read_text())
    assert [bucket["id"] for bucket in manifest["buckets"]] == ["decode", "prefill_short", "prefill", "verify"]
    verify = manifest["buckets"][-1]
    assert verify["execution_mode"] == "cuda_graph"
    codegen = verify["codegen"]
    all_kernels = codegen["kernels"]
    kernels = [spec for spec in all_kernels if "routed" in spec["calls"]]
    assert [spec["grid"] for spec in kernels] == [[x, 1, 1] for x in (1, 4, 8, 288, 16, 216, 36, 16, 36, 64)]
    assert [spec.get("stream_index", 0) for spec in kernels] == [0, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    assert [i for i, spec in enumerate(kernels) if spec.get("fork_gather")] == [1]
    assert [i for i, spec in enumerate(kernels) if spec.get("join_gather")] == [6]
    assert [spec.get("launch_pdl", False) for spec in kernels] == [i not in (1, 6) for i in range(10)]

    call, = (spec for spec in codegen["runtime_binding"]["call_abi"]["kernel_calls"] if spec["call"] == "routed")
    groups, = (workspace["buffers"][0]["abi"] for workspace in call["workspaces"] if workspace["formal"] == "groups")
    assert groups["scalar_dtype"] == "int32"
    assert groups["local_capacity_shape"][0] >= 258
    scratch = {w["formal"]: w["buffers"][0]["abi"] for w in call["workspaces"]}
    assert scratch["parts"]["local_capacity_shape"] == [64, 2048]
    assert scratch["parts"]["scalar_dtype"] == "float32"
    assert scratch["compact_stage"]["local_capacity_shape"] == [24 * bank.nvfp4.slot_bytes]

    entries = (
        "route_compact_plan_m8", "gather_cold_compact_m8", "quantize_rows",
        "grouped_project_compact_m8", "quantize_activated_m8", "grouped_project_compact_m8",
        "grouped_project_compact_m8", "quantize_activated_m8", "grouped_project_compact_m8",
        "combine_compact_m8",
    )
    sources = {record["symbol"]: artifact / record["source"] for record in codegen["program_sources"]}
    lowered = ir.load_module(artifact / verify["ir_path"], expected_stage="bufferized_tir",
                             expected_dialect="bufferized_tir")
    assert lowered.metadata["verify_external_head"]
    assert len(lowered.function_map[lowered.entry].outputs) == 1
    assert all("lm_head" not in call for spec in all_kernels for call in spec["calls"])
    assert all("argmax" not in spec["entry_symbol"] for spec in all_kernels)
    hal = NvidiaDeviceHal()
    context = hal.triton_program_context(lowered)
    cpu_groups = compact_cpu_bindings(all_kernels, codegen["runtime_binding"], lowered)
    routed_index = all_kernels.index(kernels[0])
    assert tuple(cpu_groups) == (routed_index,)
    layer, operands = cpu_groups[routed_index]
    hidden, = (operand["buffers"][0] for operand in call["inputs"] if operand["formal"] == "hidden")
    assert layer == 0 and operands["hidden"] == (hidden["runtime_argument"], "float32", 0, None)
    for i, (spec, entry) in enumerate(zip(kernels, entries, strict=True)):
        tree = ast.parse(sources[spec["entry_symbol"]].read_text())
        launch, = (node for node in ast.walk(tree) if isinstance(node, ast.Call)
                   and isinstance(node.func, ast.Name) and node.func.id == entry)
        constants = {arg.arg: ast.literal_eval(arg.value) for arg in launch.keywords}
        if i == 0:
            assert constants["PROJECT_TILES"] is True
            counts = ast.dump(launch.args[9])
        elif entry == "gather_cold_compact_m8":
            assert constants["COPY_WARPS"] == 4
        elif entry == "grouped_project_compact_m8":
            gate_up = i in (3, 6)
            expected = dict(COLD=i >= 6, GATE_UP=gate_up, BN=64, BK=512, WARPS_N=4, STAGES=1)
            if i == 3:
                expected.update(BN=32, STAGES=3, PAIRED_GATE=True)
            if i == 5:
                expected.update(BN=32, BK=256, WARPS_N=2, STAGES=3, OUTER_STAGES=1)
            if i == 6:
                expected.update(BK=256, STAGES=2, FUSED_GATE=True)
            else:
                expected["PDL"] = True
            assert constants == expected
        elif entry == "quantize_activated_m8":
            assert len(launch.args) == 6
            assert ast.dump(launch.args[-1]) == counts
            assert constants == {"COLD": i >= 6}

        assert spec["num_warps"] == (2 if i == 5 else 4)
        contract = hal.build_resource_contract(spec, "nvidia-sm120")
        _, options = hal.triton_program_options(lowered, "nvidia-sm120", "cuda:0", spec, spec["grid"], contract, context)
        assert options["num_warps"] == spec["num_warps"]
        assert options.get("launch_pdl", False) == (i not in (1, 6))
        if i >= 2:
            assert options["enable_fp_fusion"] is False
        if entry == "grouped_project_compact_m8":
            assert options["num_stages"] == {3: 3, 5: 3, 6: 2}.get(i, 1)
            assert options.get("maxnreg") == {3: 168, 6: 128}.get(i)


def test_verify_commit_publishes_prefix_on_dedicated_stream(monkeypatch):
    from contextlib import nullcontext
    from threading import RLock

    from flagmega.errors import RuntimeContractError
    from flagmega.runtime.backends.triton import verify_state_runtime as verify_state
    from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime

    updates = []
    stream = SimpleNamespace(device="cuda:0", wait_event=lambda event: updates.append(("wait", event)))
    transaction = SimpleNamespace(
        pending=(0, (0, 1, 2)), commit_stream=stream, taps_ready=object(),
        committed=SimpleNamespace(record=lambda: updates.append("record")), commit_in_flight=False,
    )
    state = SimpleNamespace(
        length=0, context=[1, 2], history_swapped=False,
        gdn=SimpleNamespace(convolution=torch.zeros(1), recurrent=torch.zeros(1)),
        paged=SimpleNamespace(seq_lens=torch.zeros(1), kv_caches=torch.zeros(1), slot_mapping=torch.zeros(1)),
        index=SimpleNamespace(kv_caches=torch.zeros(1), seq_lens=torch.zeros(1),
                              block_table=object(), slot_mapping=torch.zeros(1)),
        vmm_paged=None, vmm_index=None,
        history=(torch.zeros((9, 4)),), next_history=(torch.ones((9, 4)),),
        verify_buffers=transaction, verify_trace=SimpleNamespace(),
    )
    runtime = object.__new__(HostStagedMultiBucketRuntime)
    runtime._unified_small_t = False
    runtime._small_t_bucket_id = "decode"
    runtime._small_t_max = 1
    runtime._verify_max = 8
    runtime._device = "cuda:0"
    runtime._lock = RLock()
    monkeypatch.setattr(torch.cuda, "stream", lambda actual: nullcontext())
    monkeypatch.setattr(verify_state, "verify_commit_fused_960cta",
                        lambda *args, **kwargs: updates.append(("commit", args, kwargs)))
    history = state.history[0]
    with pytest.raises(RuntimeContractError, match="pending verification prefix"):
        runtime.commit_verify(4, [1, 2, 3, 42], state)
    assert not updates and state.length == 0
    runtime.commit_verify(3, [1, 2, 42], state)
    assert updates[0] == ("wait", transaction.taps_ready)
    assert updates[1][1][0] is state.gdn.recurrent
    assert updates[1][1][8] is state.verify_trace
    assert updates[1][2] == {"n_keep": 3, "pooled_ready": True}
    assert updates[2] == "record"
    assert state.length == 3 and state.context == [1, 2]
    assert transaction.pending is None and transaction.commit_in_flight
    with pytest.raises(RuntimeContractError, match="no pending verification"):
        runtime.commit_verify(3, [1, 2, 42], state)

    from flagmega.runtime.memory.host_staging import HostStagedDecodeEntry

    decode = SimpleNamespace(_require_loaded=lambda: None, _synchronize_device=lambda torch: None,
                             _config={"eos_token_id": 0, "ngram_size": 3})
    HostStagedDecodeEntry.reset_state(decode, state, preserve_graphs=True)
    assert state.history[0] is history
    assert state.length == 0


@pytest.mark.parametrize("bucket", ("verify", "prefill_short", "small_t"))
def test_transactional_verify_emits_state_and_inline_tap_kernels(tmp_path, bucket):
    from flagmega import ir
    from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
    from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
    from flagmega.ir.schemas.states.speculative_verify import (
        GDN_TRACE_LAYOUT, INDEX_TRACE_LAYOUT, verify_trace_layout, with_verify_trace,
    )

    capacity = 16 if bucket == "small_t" else 8
    transactional = bucket != "prefill_short"
    tokens = ir.DimVar("tokens", 1, capacity)
    gdn_type = with_verify_trace(
        GatedDeltaNetStateConfig(30, 16, 32, 128, 128, 4, 2048, activation_dtype=ir.DType.FLOAT32).ref_type,
        verify_trace_layout(GDN_TRACE_LAYOUT, capacity),
    )
    index_type = with_verify_trace(PagedAttentionStateConfig(10, 1, 128, 256, 9, pooled_ratio=4).ref_type,
                                   verify_trace_layout(INDEX_TRACE_LAYOUT, capacity))
    cache_type = PagedAttentionStateConfig(10, 2, 256, 256, 9, cache_dtype=ir.DType.UINT8, kv_quant="int8_g64").ref_type

    class TransactionGraph(ir.Module):
        def forward(self):
            f = ir.F
            gdn = self.input("gdn", gdn_type)
            index = self.input("index", index_type)
            cache = self.input("cache", cache_type)
            qkv = self.input("qkv", ir.tensor_type("float32", (tokens, 8192)))
            z = self.input("z", ir.tensor_type("float32", (tokens, 4096)))
            ba_weight = self.input("ba_weight", ir.tensor_type("bfloat16", (64, 2048)))
            q6_weight = self.input("q6_weight", ir.tensor_type("uint8", (1024, 1680)))
            q6_scale = self.input("q6_scale", ir.tensor_type("float32", (1024, 8)))
            scan_weight = self.input("scan_weight", ir.tensor_type("uint8", (32, 3360)))
            scan_scale = self.input("scan_scale", ir.tensor_type("float32", (32, 16)))
            a_log = self.input("a_log", ir.tensor_type("float32", (32,)))
            bias = self.input("bias", ir.tensor_type("float32", (32,)))
            norm = self.input("norm", ir.tensor_type("float32", (128,)))
            weight = self.input("conv", ir.tensor_type("float32", (8192, 1, 4)))
            history = self.input("history", ir.tensor_type("float32", (9, 8192)))
            index_key = self.input("index_key", ir.tensor_type("float32", (tokens, 1, 128)))
            index_query = self.input("index_query", ir.tensor_type("bfloat16", (tokens, 4, 128)))
            index_norm = self.input("index_norm", ir.tensor_type("bfloat16", (128,)))
            cache_rows = self.input("cache_rows", ir.tensor_type("bfloat16", (tokens, 2, 256)))
            head = self.input("head", ir.tensor_type("float32", (tokens, 256)))
            codes = self.input("codes", ir.tensor_type("uint8", (8192, 256)))
            scales = self.input("scales", ir.tensor_type("float16", (8192, 8)))
            mixed, tap = f.tensors.get_items(
                f.nn.hc8_up_collapse(qkv, head, codes, scales, hc_count=4, stream_scale=0.5,
                                     capture_tap=True, name="collapse"), 0, 1,
            )
            ba = f.nn.fp32_router_logits(mixed, ba_weight, name="gate_projection")
            b = f.tensors.slice(ba, starts=(0,), ends=(32,), axes=(1,), name="gate_b")
            a = f.tensors.slice(ba, starts=(32,), ends=(64,), axes=(1,), name="gate_a")

            def project(value, weight, scale, name):
                return f.math.block_scaled_matmul(
                    value, weight, scale, weight_encoding="Q6_K", weight_block_n=1, weight_block_k=256,
                    activation_quantization="ggml_q8_1", output_data_type="float32", name=name,
                )

            projected = project(mixed, q6_weight, q6_scale, "input_projection")
            left = f.tensors.slice(projected, starts=(0,), ends=(512,), axes=(1,), name="projection_left")
            right = f.tensors.slice(projected, starts=(512,), ends=(1024,), axes=(1,), name="projection_right")
            layer = f.builtin.scalar_const(ir.tensor_type("int32", ()), 3)
            advance = f.builtin.scalar_const(ir.tensor_type("bool", ()), True)
            gdn_view = f.nn.gated_delta_net_state_slice(gdn, layer)
            conv = f.nn.gated_delta_net_convolution(qkv, gdn_view, weight, conv_kernel_size=4,
                                                   round_products=False, round_before_activation=False)
            conv_rows, gdn_view = f.tensors.get_items(conv, 0, 1)
            scan = f.nn.gated_delta_net_recurrent_core(
                gdn_view, conv_rows, z, qkv, b, a, a_log, bias, norm,
                num_key_heads=16, num_value_heads=32, key_head_dim=128, value_head_dim=128,
                epsilon=1e-6, qk_norm_mode="add", output_gate="sigmoid", norm_math_mode="accurate", preprojected_gates=True,
            )
            score = project(f.tensors.get_item(scan, 0), scan_weight, scan_scale, "scan_projection")
            ple, updated = f.tensors.get_items(f.nn.ple_short_conv(qkv, history, weight, dilation=3), 0, 1)
            stored = []
            for src, state, name in ((index_key, index, "index_snapshot"), (cache_rows, cache, "kv_update")):
                stored.append(f.nn.update_paged_attention_kv_cache(
                    f.tensors.pack(src, 8, axis=-1), state, layer, advance, cache_kind="key",
                    layout=("seq", "head", "dim"), name=name,
                ))
            topk = f.nn.qsa_indexer(index_query, stored[0], layer, index_norm,
                                    compress_ratio=4, token_budget=2048, rotary_dim=64,
                                    theta=1e7, epsilon=1e-6, name="qsa_indices")
            query = f.tensors.reshape(z, (tokens, 16, 256))
            flash = f.nn.dsa_paged_attention_gated(
                query, topk, stored[1], layer, query, scale=256**-0.5, layout=("seq", "head", "dim"),
                hidden_size=4096, prefix_topk=True, name="flash",
            )
            self.function("main", (gdn, index, cache, qkv, z, ba_weight, q6_weight, q6_scale, scan_weight, scan_scale,
                                   a_log, bias, norm, weight, history, index_key, index_query, index_norm,
                                   cache_rows, head, codes, scales),
                          (score, ple, updated, mixed, tap, topk, flash, left, right, *stored))

    declaration = {
        "schema": "flagmega.shape-bucket/v2", "enable": True, "bucket": bucket, "buckets": [
            {"id": "prefill_short", "ranges": {"tokens": [2, 8]}},
            {"id": "verify", "ranges": {"tokens": [8, 8]}, "role": "speculative_verify"},
        ],
    }
    if bucket == "small_t":
        declaration["buckets"] = [
            {"id": "small_t", "ranges": {"tokens": [1, capacity]}, "execution_mode": "cuda_graph",
             "role": "speculative_verify"},
        ]
    module = TransactionGraph(dialect="high_level", stage="imported", entry="main",
                              metadata={"shape_bucket": declaration, "speculative_state_abi": 1}).build()
    checkpoint = ir.emit_module(module, tmp_path / "input.py")
    artifact = tmp_path / "artifact"
    cli("verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
    cli("compile", "--input", checkpoint, "--output", artifact, "--target", "nvidia-sm120", "--emit-executable")
    cli("artifact", "verify", artifact)
    sources = "\n".join(file.read_text() for file in artifact.rglob("*.py"))
    verify_calls = (
        "_verify_conv(", "_verify_scan(", "_verify_ple(", "_kv_row(", "_index_pool(",
        "hc8_up_tc_m8(",
    )
    assert all((call in sources) == transactional for call in verify_calls)
    assert "hc8_up_collapse_m8(" not in sources
    manifest = json.loads((artifact / "artifact.json").read_text())
    if bucket == "small_t":
        assert not any(pool.get("affine") for pool in manifest["codegen"]["runtime_binding"]["pools"])
        assert not any(spec["entry_symbol"].endswith("_union") for spec in manifest["codegen"]["kernels"]
                       if "flash" in spec["calls"])
        split_phases = [spec for spec in manifest["codegen"]["kernels"]
                        if "flash" in spec["calls"] and spec["entry_symbol"].endswith(("_kv_maximum", "_kv_partials"))]
        assert len(split_phases) == 2
        assert split_phases[0]["entry_symbol"].endswith("_kv_maximum")
        assert all(p["grid"] == [16 * capacity, 1, 1] and p["num_warps"] == 8 for p in split_phases)
    core, = (spec for spec in manifest["codegen"]["kernels"]
             if "flash" in spec["calls"] and not spec["entry_symbol"].endswith(("_union", "_kv_maximum", "_kv_partials")))
    assert core["compile_options"] == {"num_stages": 1}
    assert core["num_warps"] == (8 if transactional else 4)
    if bucket == "prefill_short":
        assert "mixed.to(tl.bfloat16)" in sources
    else:
        assert "NUM_TAPS=1, STREAM_SCALE=0.5, TILE_N=32," in sources
        assert "hc8_prepare_up_q8_m8" not in sources
        launches = manifest["codegen"]["kernels"]
        for op in ("input_projection", "scan_projection"):
            (launch,) = [launch for launch in launches if op in launch["calls"]]
            assert launch["num_warps"] == 4
        for copy in ("projection_left", "projection_right", "gate_a", "gate_b"):
            assert not any(copy in launch["calls"] for launch in launches)
        assert "_store_q8_1_m8" in sources
        assert core["grid"] == [2 * capacity, 1, 1]
        for op, expected in (
            ("collapse", [[8 * capacity, 1, 1]]),
            ("gate_projection", [[capacity // 4 * (64 // 4), 1, 1]] if bucket == "small_t" else [[2, 1, 1]]),
            ("index_snapshot", [[capacity, 1, 1]]),
            ("kv_update", [[capacity, 1, 1]]),
            ("qsa_indices", [[capacity // 4, 1, 1], [3 * (capacity // 4), 1, 1], [capacity, 1, 1]]),
        ):
            assert [launch["grid"] for launch in launches if op in launch["calls"]] == expected


def test_imported_taps_come_from_zero_based_recurrent_layers(monkeypatch):
    from flagmega import ir
    from flagmega.importer.models.qwen4_moe.importer import _dflash_tap_layers, _Qwen4MoeGraph
    from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
    from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig

    monkeypatch.delenv("FLAGMEGA_QWEN4_DFLASH_TAPS", raising=False)
    layers = tuple(range(19, 37))
    kinds = tuple("full_attention" if i % 4 == 3 else "linear_attention" for i in range(40))
    tokens = ir.DimVar("tokens", 1, 8)
    gdn = GatedDeltaNetStateConfig(30, 16, 32, 128, 128, 4, 2048).ref_type
    paged = PagedAttentionStateConfig(10, 2, 256, 256, 9)
    index = PagedAttentionStateConfig(10, 1, 128, 256, 9).ref_type
    config = SimpleNamespace(layer_types=kinds, hidden_size=2048, vocab_size=32, hc_width=8192,
                             hc_count=4, rotary_dim=64, rope_theta=1e7)
    importer = SimpleNamespace(
        config=config, tokens=tokens, layers=layers, dflash_taps=_dflash_tap_layers(layers),
        dflash_verify=True, gdn_ref_type=gdn, paged_config=paged, index_ref_type=index,
        model_prefix="model.", ple_layers=(), host_token_embedding=True, expert_bank=None,
        gguf=False, int8_fp32_streams=False,
        counts={kind: sum(kinds[i] == kind for i in layers) for kind in set(kinds)},
    )

    class TapGraph(_Qwen4MoeGraph):
        def decoder(self, kind, rotary, *, deferred=False):
            f = ir.F
            value = self.input(f"{kind}_streams", ir.tensor_type("bfloat16", (tokens, 8192)))
            state = self.input(f"{kind}_state", gdn if kind == "linear_attention" else paged.ref_type)
            layer_id = self.input(f"{kind}_layer_id", ir.tensor_type("int32", ()))
            params = [value, state, layer_id]
            outputs = [value, state]
            if kind == "full_attention":
                index_state = self.input("index", index)
                outputs.append(index_state)
                params.extend((index_state, self.input("advance", ir.tensor_type("bool", ())),
                               self.input("cos", rotary), self.input("sin", rotary)))
            outputs.append(f.tensors.slice(value, starts=(0,), ends=(2048,), axes=(1,)))
            self.function(kind, params, outputs)
            return kind, (), tuple(output.type for output in outputs)

        def dense_layer_weights(self, kind, layer_prefix, ordinal, layer):
            return {}

        def _head_input(self, streams, prefix, *, pending=()):
            return ir.F.tensors.cast(streams, "float32")

        def _decode_head(self, streams, prefix, *, mixed=False):
            return streams, ir.F.nn.greedy_sample(streams)

    module = TapGraph(importer, metadata={}).build()
    output = module.node_map[module.function_map["main"].outputs[-2]]
    tap_layers = tuple(module.node_map[module.node_map[value].inputs[0]].metadata["layer_index"]
                       for value in output.inputs)
    assert tap_layers == importer.dflash_taps == (20, 24, 28, 32, 36)
    assert all(kinds[layer] == "linear_attention" for layer in tap_layers)
    assert _dflash_tap_layers(tap_layers) == tap_layers


@pytest.mark.parametrize("width", [1, 3, 8])
def test_verify_reuses_seed_storage_and_keeps_prefill_logits(monkeypatch, width):
    from contextlib import nullcontext

    from flagmega.ir.schemas.shape_bucket import BINDING_KEY
    from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime

    monkeypatch.setattr(torch.cuda, "Event", lambda: SimpleNamespace(record=lambda: None))
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: object())
    runtime = object.__new__(HostStagedMultiBucketRuntime)
    runtime._unified_small_t = width != 8
    runtime._small_t_bucket_id = "decode"
    runtime._small_t_max = 1
    runtime._verify_max = 8
    runtime._device = "cpu"
    runtime._cuda_stream = None
    runtime._verify_bucket_id = "verify"
    runtime._host_submission = nullcontext
    runtime._require_committed = lambda state: None
    submitted = []
    runtime._submit = lambda bucket, arguments: submitted.append(arguments)
    runtime.bucket_runtime = lambda bucket: SimpleNamespace(ir_module=SimpleNamespace(metadata={
        BINDING_KEY: {"role": "speculative_verify"}, "speculative_state_abi": 1, "verify_external_head": True,
    }))
    runtime._decode = SimpleNamespace(
        ir_module=SimpleNamespace(metadata={"dflash_tap_layers": (20, 24, 28, 32, 36)}),
        _config={"vocab_size": 64}, _staged_rows=[], ensure_kv_capacity=lambda *args: None,
        _prefill_rows=lambda ids, *args, **kwargs: (ids.to(torch.int32), ()),
        _prefill_arguments=lambda rt, ids, rows, logits, last, state, *, dflash_outputs: dflash_outputs,
    )
    seen = []
    runtime.bind_verify_head(lambda hidden, seeds, output: seen.append((seeds, seeds.clone())))
    state = SimpleNamespace(context=[], length=0, verify_buffers=None)
    logits = torch.full((1, 64), 0.5)
    verified = torch.empty(width, dtype=torch.int32)
    taps = torch.empty((width, 10240), dtype=torch.bfloat16)

    restores = []
    runtime._decode._tail_borrow = SimpleNamespace(
        workspace_restore_pending=False, poll_workspace_restore=lambda **kwargs: restores.append(kwargs),
    )
    runtime.verify_into(logits, verified, taps, list(range(width)), state)
    assert not restores
    runtime._decode._tail_borrow.workspace_restore_pending = True
    runtime.verify_into(logits, verified, taps, list(range(width)), state, preseed_ids=list(range(16, 16 + width)))
    assert restores == [{"stream": runtime._cuda_stream}]
    runtime._decode._tail_borrow.workspace_restore_pending = False
    assert seen[0][0] is seen[1][0] is state.verify_buffers.seeds
    assert seen[0][1].flatten().tolist() == [*range(1, width), width - 1]
    assert seen[1][1].flatten().tolist() == list(range(16, 16 + width))
    multiple = torch.arange(2 * width, dtype=torch.int32).reshape(2, width).T
    runtime.verify_into(logits, verified, taps, list(range(width)), state, preseed_ids=multiple)
    runtime.verify_into(logits, verified, taps, list(range(width)), state, preseed_ids=multiple + 1)
    assert seen[2][0] is seen[3][0]
    assert torch.equal(seen[2][1], multiple)
    assert torch.equal(seen[3][1], multiple + 1)
    assert state.verify_buffers.logits is None
    assert all(outputs[0] is taps and outputs[1] is state.verify_buffers.outputs[1] for outputs in submitted)
    assert torch.equal(logits, torch.full_like(logits, 0.5))


def test_verify_widths_capture_into_one_pool(monkeypatch):
    from contextlib import contextmanager
    from unittest.mock import Mock

    from flagmega.runtime.programs import verify_transaction

    pool = (3, 7)
    stream = SimpleNamespace(cuda_stream=12)
    captures = []
    graph_exec = Mock()
    driver = Mock()
    driver.instantiate.return_value = graph_exec

    @contextmanager
    def graph(graph, **options):
        captures.append(options)
        yield

    monkeypatch.delenv("FLAGMEGA_DISABLE_CUDA_GRAPH", raising=False)
    monkeypatch.setattr(torch.cuda, "Event", Mock())
    monkeypatch.setattr(torch.cuda, "Stream", Mock())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "graph", graph)
    monkeypatch.setattr(torch._C, "_cuda_getCurrentRawStream", lambda device: stream.cuda_stream, raising=False)
    monkeypatch.setattr(verify_transaction, "cuda_async_submit", lambda: driver)
    for width in (1, 8, 4):
        logits = torch.empty((1, 32))
        transaction = verify_transaction.VerifyTransaction(
            (), logits, 0, external_head=True, tokens=width, graph_pool=pool,
        )
        bindings = (transaction.seeds,)
        transaction.seeds = SimpleNamespace(device=torch.device("cuda:0"), get_device=lambda: 0)
        launch = Mock()
        for _ in range(3):
            transaction.replay("head", bindings, launch)
        assert launch.call_count == 2
    assert captures == [dict(stream=stream, pool=pool, capture_error_mode="thread_local")] * 3
    assert driver.instantiate.call_count == 3
    assert [call.args for call in graph_exec.launch.call_args_list] == [(stream.cuda_stream,)] * 6


def test_verify_head_graph_warmup_replay_and_output_binding(monkeypatch):
    from contextlib import contextmanager

    from flagmega.hosting import verify_head as verify_dense_m8
    from flagmega.hosting.runtime_host import _verification_head

    events = []
    capture = None
    stream = object()

    class Graph:
        def replay(self):
            events.append("replay")
            self.run()

    @contextmanager
    def graph(graph, *, stream, capture_error_mode):
        nonlocal capture
        events.append(("capture", stream, capture_error_mode))
        capture = graph
        yield
        capture = None

    def launch(hidden, planes, scales, seeds, workspace, *, result_out):
        def run():
            result_out.copy_(seeds[:, 0] + hidden[:, 0].to(torch.int32))

        if capture is None:
            events.append("eager")
            run()
        else:
            capture.run = run

    monkeypatch.delenv("FLAGMEGA_DISABLE_CUDA_GRAPH", raising=False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "graph", graph)
    monkeypatch.setattr(verify_dense_m8, "head_plane_views", lambda packed: packed)
    monkeypatch.setattr(verify_dense_m8, "head_m8_workspace", lambda hidden, count: object())
    monkeypatch.setattr(verify_dense_m8, "launch_screened_head_m8", launch)
    run = _verification_head(SimpleNamespace(verify_head_weights=lambda: (object(), torch.empty(1))))
    hidden = torch.zeros((8, 1))
    seeds = torch.zeros((8, 1), dtype=torch.int32)
    output = torch.empty(8, dtype=torch.int32)
    for value in range(3):
        seeds.fill_(value)
        run(hidden, seeds, output)
        assert output.tolist() == [value] * 8
    another = torch.empty_like(output)
    seeds.fill_(3)
    run(hidden, seeds, another)
    assert another.tolist() == [3] * 8 and output.tolist() == [2] * 8
    assert events == ["eager", ("capture", stream, "thread_local"), "replay", "replay", "eager"]


@pytest.mark.parametrize(("width", "tiles"), [(64, 2), (256, 8), (640, 20)])
def test_verify_gate_projection_uses_narrow_mma_tiles(tmp_path, width, tiles):
    from flagmega import ir

    class GateProjection(ir.Module):
        def forward(self):
            tokens = ir.DimVar("tokens", 1, 8)
            x = self.input("x", ir.tensor_type("float32", (tokens, 2048)))
            w = self.input("w", ir.tensor_type("bfloat16", (width, 2048)))
            projected = ir.F.nn.fp32_router_logits(x, w, name="gates")
            routed = ir.F.nn.staged_routing(projected, ir.F.builtin.none(), k=8, scoring="softmax", index_dtype="int32", name="route")
            self.function("main", (x, w), ir.F.tensors.get_items(routed, 0, 1))

    buckets = [
        {"id": "decode", "ranges": {"tokens": [1, 1]}},
        {"id": "prefill", "ranges": {"tokens": [2, 8]}},
        {"id": "verify", "ranges": {"tokens": [8, 8]}, "role": "speculative_verify"},
    ]
    declaration = {"schema": "flagmega.shape-bucket/v2", "enable": True, "buckets": buckets}
    module = GateProjection(dialect="high_level", stage="imported", entry="main",
                            metadata={"shape_bucket": declaration}).build()
    checkpoint = ir.emit_module(module, tmp_path / "input.py")
    artifact = tmp_path / "artifact"
    cli("verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
    cli("compile", "--input", checkpoint, "--bucket", "verify", "--output", artifact,
        "--target", "nvidia-sm120", "--emit-executable")
    cli("artifact", "verify", artifact)
    manifest = json.loads((artifact / "artifact.json").read_text())
    gate, = (spec for spec in manifest["codegen"]["kernels"] if "gates" in spec["calls"])
    assert gate["grid"] == [tiles, 1, 1]
    assert gate["num_warps"] == 4
    code = manifest["codegen"]
    source, = (artifact / spec["source"] for spec in code["program_sources"] if spec["symbol"] == gate["symbol"])
    assert "lo = (a - hi.to(tl.float32)).to(tl.bfloat16)" in source.read_text()
    route, = (spec for spec in manifest["codegen"]["kernels"] if "route" in spec["calls"])
    assert route["grid"] == [8, 1, 1] and route["num_warps"] == 4


def test_four_bucket_hc8_verify_fuses_injection_and_projections(tmp_path):
    from safetensors.torch import save_file

    from flagmega import ir
    from flagmega.evaluator import DictWeightResolver, TorchEvaluator
    from flagmega.importer.models.qwen4_moe.decoder import hyper_mix_primitives

    tokens = ir.DimVar("tokens", 1, 2048)
    f = ir.F

    class VerifyMix(ir.Module):
        def forward(self):
            parameters = []

            def arg(name, dtype, shape):
                value = self.input(name, ir.tensor_type(dtype, shape))
                parameters.append(value)
                return value

            def mix(name, streams, rows):
                affine = arg(name + "_affine", "bfloat16", (8192,))
                down = (arg(name + "_down", "uint8", (rows, 8192)),
                        arg(name + "_down_s", "float16", (rows, 256)))
                up = (arg(name + "_up", "uint8", (8192, 256)),
                      arg(name + "_up_s", "float16", (8192, 8)))
                return hyper_mix_primitives(
                    streams, affine, down, up, None, hc_count=4, epsilon=1e-6, stream_scale=0.25,
                    mix_product_cast_dtype="float32", collapsed_dtype="float32", injection_scale=2,
                    name=name, down_rows=256 if rows == 260 else None,
                )

            streams = arg("streams", "float32", (tokens, 8192))
            mixed, gate = mix("first", streams, 260)
            injected = f.nn.hyper_inject(streams, mixed, gate, name="residual_injection")
            final, _ = mix("final", injected, 256)
            tap = f.tensors.cast(final, "bfloat16", name="final_tap", metadata={"dflash_tap": True})
            self.function("main", parameters, (mixed, gate, final, injected, tap))

    buckets = [
        {"id": "decode", "ranges": {"tokens": [1, 1]}},
        {"id": "prefill_short", "ranges": {"tokens": [2, 256]}},
        {"id": "prefill", "ranges": {"tokens": [257, 2048]}},
        {"id": "verify", "ranges": {"tokens": [8, 8]}, "role": "speculative_verify"},
    ]
    metadata = {
        "shape_bucket": {"schema": "flagmega.shape-bucket/v2", "enable": True, "buckets": buckets},
        "speculative_state_abi": 1,
        "fp32_residual_fusions": True,
    }
    module = VerifyMix(dialect="high_level", stage="imported", entry="main", metadata=metadata).build()
    checkpoint = ir.emit_module(module, tmp_path / "input.py")
    artifact = tmp_path / "artifact"
    cli("verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
    weights = tmp_path / "weights.safetensors"
    save_file({}, weights)
    cli("compile", "--input", checkpoint, "--checkpoint", weights, "--output", artifact, "--target", "nvidia-sm120",
        "--topology", "nvidia-rtx5060ti", "--placement", "x=1/b", "--emit-executable")
    cli("artifact", "verify", artifact)
    formed_dir = tmp_path / "formed"
    cli("compile", "--input", checkpoint, "--bucket", "verify", "--stop-after", "form-hc-pre",
        "--output", formed_dir, "--target", "nvidia-sm120", "--topology", "nvidia-rtx5060ti", "--placement", "x=1/b")
    formed_path = formed_dir / "ir" / "final.py"
    cli("verify", formed_path, "--expect-stage", "hc_pre_formed", "--expect-dialect", "high_level")
    formed = ir.load_module(formed_path)
    assert sum(node.op == "nn.hc8_pre_mix" for node in formed.nodes) == 2

    generator = torch.Generator().manual_seed(13)
    inputs = {}
    for parameter in module.functions[0].parameters:
        node = module.node_map[parameter]
        shape = tuple(dim.fixed_value if dim.is_fixed else 8 for dim in node.type.shape)
        dtype = node.type.dtype.value
        if dtype == "uint8":
            value = torch.randint(-32, 32, shape, dtype=torch.int8, generator=generator).view(torch.uint8)
        elif dtype == "float16":
            value = (torch.rand(shape, generator=generator) / 1024).half()
        else:
            value = torch.randn(shape, generator=generator).to(getattr(torch, dtype))
        inputs[node.attrs["name"]] = value
    evaluator = TorchEvaluator(DictWeightResolver({}))
    for actual, expected in zip(evaluator.run(formed, inputs), evaluator.run(module, inputs), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)

    manifest = json.loads((artifact / "artifact.json").read_text())
    verify = manifest["buckets"][-1]["codegen"]
    sources = "\n".join((artifact / record["source"]).read_text() for record in verify["program_sources"])
    assert "hc8_mma_split" not in sources and "hc_pre_down_gate" not in sources
    assert not any("residual_injection" in spec["calls"] for spec in verify["kernels"])
    helpers = ("hc8_inject_norm_q8_m8", "hc8_down_inject_m8", "hc8_up_tc_m8")
    for helper in helpers:
        assert sources.count(f"{helper}(") == 2
    assert sorted(launch["grid"] for launch in verify["kernels"] if launch["entry_symbol"].endswith("_hc8_down")) == [
        [64, 4, 1], [65, 4, 1],
    ]
    assert [launch["grid"] for launch in verify["kernels"] if launch["entry_symbol"].endswith("_hc8_norm")] == [
        [4, 8, 1], [4, 8, 1],
    ]


@pytest.mark.gpu
def test_verify_head_graph_captures_default_seeds_with_exact_replay(monkeypatch):
    from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime
    from flagmega.runtime.programs.verify_transaction import VerifyTransaction

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    runtime = object.__new__(HostStagedMultiBucketRuntime)
    runtime._unified_small_t = False
    runtime._small_t_bucket_id = "decode"
    runtime._small_t_max = 1
    runtime._verify_max = 8
    calls = []

    def head(hidden, seeds, output):
        calls.append(torch.cuda.is_current_stream_capturing())
        output.copy_(hidden[:, 0].to(torch.int32) + seeds[:, 0])

    runtime._verify_head = head
    hidden = torch.arange(8, device="cuda", dtype=torch.float32)[:, None]
    output = torch.empty(8, device="cuda", dtype=torch.int32)
    ids = torch.empty_like(output)
    transaction = VerifyTransaction((None, hidden), hidden, 0, external_head=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    for mode in ("1", "0"):
        monkeypatch.setenv("FLAGMEGA_DISABLE_CUDA_GRAPH", mode)
        for start in (20, 25, 37, 49):
            with torch.cuda.stream(stream):
                ids.copy_(torch.arange(start, start + 8, device="cuda", dtype=torch.int32))
                runtime._run_verify_head(transaction, ids, hidden, output, None)
                actual = output.tolist()
            assert actual == [start + min(index + 1, 7) + index for index in range(8)]
    assert calls == [False, False, False, False, False, True]
