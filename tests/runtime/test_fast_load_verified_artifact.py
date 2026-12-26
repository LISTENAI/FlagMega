# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for opt-in fast loading of already-verified local artifacts."""

from __future__ import annotations

import inspect
import json
import shutil
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from flagmega.artifacts import reader as artifact_reader
from flagmega.artifacts import verify_artifact
from flagmega.errors import ArtifactError
from flagmega.runtime import load as runtime_load
from flagmega.runtime.core import loader as runtime_loader
from flagmega.serving import chat_cli
from flagmega.serving.backend import ArtifactBackend
from tests.artifacts.test_multi_bucket_artifact_v3 import compiled_buckets, multi_bucket_artifact  # noqa: F401


def _copy_artifact(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    for path in dst.rglob("*"):
        if path.is_file():
            path.chmod(0o644)
    return dst


def test_fast_load_skips_redundant_source_rerender_but_enforces_sizes(multi_bucket_artifact, monkeypatch, tmp_path):  # noqa: F811
    artifact, _, _ = multi_bucket_artifact
    copy = _copy_artifact(artifact, tmp_path / "trusted")

    def forbid(*args, **kwargs):
        raise AssertionError("Redundant verification step ran during trust_verified=True load")

    monkeypatch.setattr(artifact_reader, "verify_triton_source", forbid)
    monkeypatch.setattr(artifact_reader, "text_source", forbid)
    monkeypatch.setattr(artifact_reader, "describe_execution_package", forbid)

    runtime = runtime_load(copy, device=None, trust_verified=True)
    try:
        assert tuple(runtime.bucket_ids) == ("decode", "small", "medium")
        assert getattr(runtime, "_trust_verified", False) is True
        for bucket_id in runtime.bucket_ids:
            assert getattr(runtime.bucket_runtime(bucket_id), "_trust_verified", False) is True
    finally:
        runtime.close()

    # Truncating a referenced program file must still be rejected by size check.
    broken = _copy_artifact(artifact, tmp_path / "truncated_program")
    program = next((broken / "programs").glob("*.py"))
    program.write_bytes(program.read_bytes()[:-1])
    with pytest.raises(ArtifactError, match="size does not match"):
        runtime_load(broken, device=None, trust_verified=True)

    # Removing a referenced file must still be rejected.
    missing = _copy_artifact(artifact, tmp_path / "missing_rdata")
    (missing / "assets" / "rdata.bin").unlink()
    with pytest.raises(ArtifactError, match="missing"):
        runtime_load(missing, device=None, trust_verified=True)


def test_default_load_and_verify_artifact_still_detect_byte_corruption(multi_bucket_artifact, tmp_path):  # noqa: F811
    artifact, _, _ = multi_bucket_artifact

    # Same-size 1-byte flip in a generated program file must fail strict verify and default load.
    tampered_prog = _copy_artifact(artifact, tmp_path / "tampered_program")
    program = next((tampered_prog / "programs").glob("*.py"))
    raw = bytearray(program.read_bytes())
    raw[-1] = ord(" ") if raw[-1] != ord(" ") else ord("\n")
    program.write_bytes(bytes(raw))

    with pytest.raises(ArtifactError, match="hash does not match"):
        verify_artifact(tampered_prog)
    with pytest.raises(ArtifactError, match="hash does not match"):
        runtime_load(tampered_prog, device=None)

    # Same-size 1-byte flip in a non-zero rdata payload file must fail verify_artifact.
    tampered_rdata = _copy_artifact(artifact, tmp_path / "tampered_rdata")
    rdata_index = json.loads((tampered_rdata / "assets" / "rdata.index.json").read_text())
    sources = rdata_index.get("sources") or []
    target_bin = (
        tampered_rdata / "assets" / sources[0]["path"]
        if sources
        else tampered_rdata / "assets" / "rdata.bin"
    )
    raw_rdata = bytearray(target_bin.read_bytes())
    raw_rdata[0] ^= 0xFF
    target_bin.write_bytes(bytes(raw_rdata))
    with pytest.raises(ArtifactError):
        verify_artifact(tampered_rdata)


def test_fast_getsourcelines_and_bytecode_cache_match_exact_source(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
    source = tmp_path / "sample_kernel.py"
    code_v1 = (
        "def dec(fn):\n"
        "    return fn\n\n"
        "@dec\n"
        "def kernel_a(x, y):\n"
        '    """Docstring\n'
        "    spanning lines.\n"
        '    """\n'
        "    total = (\n"
        "        x\n"
        "        + y\n"
        "    )\n"
        "    return total\n\n"
        "def helper_b(z):\n"
        "    return z + 1\n"
    )
    source.write_text(code_v1, encoding="utf-8")

    # Baseline import without fast hook.
    base_mod = runtime_loader._import_source(source, "_test_base_mod")
    expected_a = inspect.getsourcelines(base_mod.kernel_a)
    expected_b = inspect.getsourcelines(base_mod.helper_b)

    # Fast import + bytecode cache write, then bytecode cache hit.
    with runtime_loader._fast_program_source_lines() as registered:
        fast_mod_1 = runtime_loader._import_source(
            source, "_test_fast_mod_1", registered_lines=registered, use_bytecode_cache=True,
        )
        got_a_1 = inspect.getsourcelines(fast_mod_1.kernel_a)
        got_b_1 = inspect.getsourcelines(fast_mod_1.helper_b)
        fast_mod_2 = runtime_loader._import_source(
            source, "_test_fast_mod_2", registered_lines=registered, use_bytecode_cache=True,
        )
        got_a_2 = inspect.getsourcelines(fast_mod_2.kernel_a)

    assert got_a_1 == expected_a
    assert got_b_1 == expected_b
    assert got_a_2 == expected_a
    assert fast_mod_1.kernel_a(3, 4) == 7
    assert fast_mod_2.kernel_a(3, 4) == 7

    # Modifying the file must miss the old bytecode cache entry and compile updated code.
    source.write_text(code_v1.replace("return total", "return total * 2"), encoding="utf-8")
    with runtime_loader._fast_program_source_lines() as registered:
        fast_mod_3 = runtime_loader._import_source(
            source, "_test_fast_mod_3", registered_lines=registered, use_bytecode_cache=True,
        )
    assert fast_mod_3.kernel_a(3, 4) == 14


def test_chat_cli_fast_load_flag_and_backend_forwarding(monkeypatch, tmp_path, capsys):
    seen_load_kwargs = []
    fake_backend = SimpleNamespace(
        load_ms=12.5,
        prepare_ms=3.5,
        vocab_size=32,
        num_layers=1,
        capacity=16,
        supports_incremental_prefill=False,
        supports_prefix_reuse=False,
        info=lambda: {"gpu": "test gpu"},
        close=lambda: None,
        reset=lambda: None,
    )

    def fake_backend_load(artifact, **kwargs):
        seen_load_kwargs.append((artifact, kwargs))
        return fake_backend

    class Tokenizer:
        chat_template = "test"

        def apply_chat_template(self, messages, **kwargs):
            return [1, 2]

        def decode(self, tokens, **kwargs):
            return "ok"

    monkeypatch.setattr(ArtifactBackend, "load", classmethod(lambda cls, artifact, **kw: fake_backend_load(artifact, **kw)))
    monkeypatch.setattr(chat_cli, "load_tokenizer", lambda *args: (Tokenizer(), ()))
    monkeypatch.setattr("sys.stdin", StringIO("/exit\n"))

    metrics = tmp_path / "fast_load.jsonl"
    rc = chat_cli.main([
        "--artifact", "art", "--checkpoint", "ckpt", "--fast-load", "--metrics-file", str(metrics),
    ])
    assert rc == 0
    assert seen_load_kwargs[-1][1].get("trust_verified") is True
    record = json.loads(metrics.read_text().splitlines()[0])
    assert record["trust_verified"] is True
    assert "fast-load" in capsys.readouterr().err


def test_artifact_backend_load_forwards_trust_verified(monkeypatch):
    calls = []

    def fake_runtime_load(artifact, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("stop-after-load")

    monkeypatch.setattr("flagmega.runtime.load", fake_runtime_load)
    with pytest.raises(RuntimeError, match="stop-after-load"):
        ArtifactBackend.load("art", device="cpu", trust_verified=False)
    with pytest.raises(RuntimeError, match="stop-after-load"):
        ArtifactBackend.load("art", device="cpu", trust_verified=True)
    assert "trust_verified" not in calls[0]
    assert calls[1]["trust_verified"] is True


def test_q8_host_lookup_prefetches_missing_rows_and_preserves_exact_values(tmp_path, monkeypatch):
    import struct
    import torch
    from flagmega.runtime.memory.host_staging import ArtifactHostLookupTable

    monkeypatch.setenv("FLAGMEGA_PLE_RAM", "0")
    # Create a >1 MiB Q8_0 table file so MADV_WILLNEED prefetch activates.
    row_bytes = 34 * 2  # 64 elements per row (2 Q8_0 blocks)
    num_rows = 20000
    data = bytearray(num_rows * row_bytes)
    scale_f16 = struct.pack("<e", 0.25)
    for row in range(num_rows):
        base = row * row_bytes
        for blk in range(2):
            off = base + blk * 34
            data[off:off + 2] = scale_f16
            val = ((row + blk) % 120) - 60
            data[off + 2:off + 34] = bytes([val & 0xFF]) * 32
    table_file = tmp_path / "ple.bin"
    table_file.write_bytes(data)

    descriptor = {
        "encoding": "q8_0",
        "block_size": 32,
        "row_bytes": row_bytes,
        "host_dtype": "bfloat16",
        "host_shape": [1, 4 * 64],
        "multipliers": [3, 5, 7],
        "sizes": [5000, 5000, 5000, 5000],
        "offsets": [0, 5000, 10000, 15000],
        "shards": [{"source": 0, "offset": 0, "nbytes": len(data), "row_end": num_rows}],
    }
    table = ArtifactHostLookupTable((table_file,), descriptor, eos=0, heads_per_ngram=2)
    try:
        prefetched_decode = []
        orig_prefetch_locs = table._prefetch_locations

        def spy_locs(locations):
            prefetched_decode.append(len(locations))
            return orig_prefetch_locs(locations)

        table._prefetch_locations = spy_locs
        out_fast = table.gather(42, [11, 19]).clone()
        assert prefetched_decode == [4]

        # Compare against a reference table with prefetch disabled.
        ref = ArtifactHostLookupTable((table_file,), descriptor, eos=0, heads_per_ngram=2)
        try:
            ref._prefetch_locations = lambda locs: None
            ref._prefetch_shard_rows = lambda shard, rows: None
            out_ref = ref.gather(42, [11, 19]).clone()
            assert torch.equal(out_fast, out_ref)

            # Also verify batch gather_batch_into with shard prefetch matches reference bit-exact.
            prefetched_batch = []
            orig_prefetch_shard = table._prefetch_shard_rows

            def spy_shard(shard, local_rows):
                prefetched_batch.append(len(local_rows))
                return orig_prefetch_shard(shard, local_rows)

            table._prefetch_shard_rows = spy_shard
            tokens = torch.tensor([42, 43, 44, 45], dtype=torch.int64)
            batch_fast = torch.empty((4, 4 * 64), dtype=torch.bfloat16)
            batch_ref = torch.empty_like(batch_fast)
            table.gather_batch_into(tokens, [11, 19], batch_fast)
            ref.gather_batch_into(tokens, [11, 19], batch_ref)
            assert prefetched_batch and sum(prefetched_batch) >= 16
            assert torch.equal(batch_fast, batch_ref)
        finally:
            ref.close()
    finally:
        table.close()


def test_host_staged_validate_step_skips_device_readback_when_token_value_supplied():
    import torch
    from flagmega.errors import RuntimeContractError
    from flagmega.runtime.memory.host_staging import HostStagedDecodeEntry

    class DummyEntry:
        _io_guard = staticmethod(lambda *args: True)
        _capacity = 16
        _config = {"ngram_size": 3, "vocab_size": 100}

        def read_next_token(self, token, state):
            raise AssertionError("read_next_token must not be called when token_value is supplied")

    dummy = DummyEntry()
    state = SimpleNamespace(length=1, context=[0, 5])
    ids = torch.tensor([7], dtype=torch.int32)
    got = HostStagedDecodeEntry._validate_step(dummy, ids, state, ids, ids, token_value=7)
    assert got == 7
    with pytest.raises(RuntimeContractError):
        HostStagedDecodeEntry._validate_step(dummy, ids, state, ids, ids, token_value=100)
    with pytest.raises(RuntimeContractError):
        HostStagedDecodeEntry._validate_step(dummy, ids, state, ids, ids, token_value=True)


def test_artifact_backend_append_forwards_token_value_when_supported():
    import torch

    seen = []

    class DummyHostModel:
        device = "cpu"
        result_kind = "host_staged_logits_token_state"
        manifest = {}
        ir_module = SimpleNamespace(metadata={"vocab_size": 8, "num_layers": 1})
        _capacity = 16

        def create_state(self):
            return SimpleNamespace(
                paged=SimpleNamespace(config=SimpleNamespace(num_layers=1)),
                gdn=SimpleNamespace(convolution=torch.zeros((0,))),
                length=0,
            )

        def create_outputs(self):
            return torch.zeros((1, 8)), torch.zeros((1,), dtype=torch.int32)

        def prepare(self, *args, **kwargs):
            return self

        def run_into(self, logits, next_token, input_ids, state, *, capture_graph=True, token_value=None):
            seen.append(token_value)
            state.length += 1

        def reset_state(self, state, *, preserve_graphs=False):
            state.length = 0

        def close(self):
            pass

    backend = ArtifactBackend(DummyHostModel(), cuda_graph=False, warmups=0)
    try:
        backend.append(5)
        assert seen == [5]
    finally:
        backend.close()


def test_artifact_backend_ping_pong_skips_input_fill_on_greedy_decode():
    import torch

    calls = []

    class DummyHostModel:
        device = "cpu"
        result_kind = "host_staged_logits_token_state"
        manifest = {}
        ir_module = SimpleNamespace(metadata={"vocab_size": 16, "num_layers": 1})
        _capacity = 16

        def create_state(self):
            return SimpleNamespace(
                paged=SimpleNamespace(config=SimpleNamespace(num_layers=1)),
                gdn=SimpleNamespace(convolution=torch.zeros((0,))),
                length=0,
            )

        def create_outputs(self):
            return torch.zeros((1, 16)), torch.tensor([7], dtype=torch.int32)

        def prepare(self, *args, **kwargs):
            return self

        def prefill_into(self, logits, next_token, prompt, state):
            next_token.fill_(9)
            state.length += len(prompt)

        def read_next_token(self, token, state):
            return int(token.item())

        def run_into(self, logits, next_token, input_ids, state, *, capture_graph=True, token_value=None):
            calls.append((input_ids, next_token, token_value))
            next_token.fill_(11)
            state.length += 1

        def reset_state(self, state, *, preserve_graphs=False):
            state.length = 0

        def close(self):
            pass

    backend = ArtifactBackend(DummyHostModel(), cuda_graph=False, warmups=0)
    try:
        backend.prefill((1, 2))
        first = backend.sample()
        assert first == 9
        tok_before = backend.token
        alt_before = backend._alt_token
        backend.append(first)
        # Ping-pong passes previous output token tensor directly as input_ids and swaps buffers.
        assert calls[-1][0] is tok_before
        assert calls[-1][1] is alt_before
        assert calls[-1][2] == 9
        assert backend.token is alt_before
        assert backend._alt_token is tok_before

        # Supplying a different token falls back cleanly to self.input_ids.
        second = backend.sample()
        assert second == 11
        backend.append(3)
        assert calls[-1][0] is backend.input_ids
        assert int(backend.input_ids.item()) == 3
        assert calls[-1][2] == 3
    finally:
        backend.close()


def test_tail_borrow_controller_workspace_borrow_and_coalesced_runs():
    import torch
    from flagmega.runtime.memory.expert_cache import TailBorrowController, _coalesced_shadow_runs

    slot_bytes = 512
    # 6 reclaimable tail slots packed contiguously at end of a 10-slot resident buffer.
    resident = torch.arange(10 * slot_bytes, dtype=torch.uint8)
    offsets = torch.full((2, 8, 2), -1, dtype=torch.int64)
    shadow_buf = bytearray(6 * slot_bytes)
    plan = []
    for k in range(6):
        dst_abs = (4 + k) * slot_bytes
        layer = k // 3
        exp = k % 3
        res_off = dst_abs
        shadow_off = k * slot_bytes
        shadow_buf[shadow_off:shadow_off + slot_bytes] = bytes([100 + k]) * slot_bytes
        offsets[layer, exp, 0] = res_off
        offsets[layer, exp, 1] = shadow_off
        plan.append((dst_abs, layer, exp, res_off, shadow_off))

    class DummyMapping:
        def view(self, offset, count):
            return memoryview(shadow_buf)[offset:offset + count]

    runs = _coalesced_shadow_runs(plan, slot_bytes)
    assert runs == [(4 * slot_bytes, 0, 6 * slot_bytes)]

    class DummyArena:
        def __init__(self):
            self.lendable_start = 4 * slot_bytes
            self.granularity = slot_bytes
            self.va_bytes = 10 * slot_bytes
            self._mapped = [True] * 6
            self._handles = [500 + i for i in range(6)]

        @property
        def lent_page_count(self):
            return sum(1 for m in self._mapped if not m)

        def page_byte_range(self, idx):
            start = self.lendable_start + idx * self.granularity
            return start, start + self.granularity

        def peek_high_pages(self, count):
            avail = [i for i in range(len(self._mapped) - 1, -1, -1) if self._mapped[i]]
            return avail[:count]

        def lend_pages(self, indices):
            for idx in indices:
                self._mapped[idx] = False
            return [(idx, self._handles[idx]) for idx in indices]

        def reclaim_page(self, idx, handle):
            assert self._handles[idx] == handle
            self._mapped[idx] = True

        def lowest_lent_byte_offset(self):
            for idx, mapped in enumerate(self._mapped):
                if not mapped:
                    return self.lendable_start + idx * self.granularity
            return self.va_bytes

        def close(self):
            pass

    ctrl = TailBorrowController(resident, offsets, DummyMapping(), slot_bytes, plan, vmm_arena=DummyArena())
    # Placeholder workspace and borrowed workspace share the exact same fixed data_ptr at plan[0] [4*512 .. 7*512).
    placeholder = ctrl.placeholder_workspace(3 * slot_bytes)
    assert placeholder.data_ptr() == resident.narrow(0, 4 * slot_bytes, 3 * slot_bytes).data_ptr()

    # Borrow 2 KV pages from the very end [8*512 .. 10*512).
    lent = ctrl.borrow_kv_pages(2)
    assert lent == [(5, 505), (4, 504)]
    assert ctrl.active_borrowed_slots == 2
    assert offsets[1, 1, 0].item() == -1 and offsets[1, 2, 0].item() == -1

    # Borrow 3 workspace slots at fixed low end [4*512 .. 7*512) — non-overlapping with KV and fixed data_ptr!
    ws = ctrl.borrow_workspace(3 * slot_bytes)
    assert ws.data_ptr() == placeholder.data_ptr()
    assert ctrl.active_borrowed_slots == 5
    # Slots 0..2 evicted for workspace; slot 3 (layer 1, exp 0) stays resident; slots 4..5 evicted for KV.
    assert offsets[0, 0, 0].item() == -1
    assert offsets[0, 1, 0].item() == -1
    assert offsets[0, 2, 0].item() == -1
    assert offsets[1, 0, 0].item() == 7 * slot_bytes


def test_expert_bank_unmaps_after_workspace_restore_stops():
    from flagmega.runtime.programs.call_graph_runtime import BaseCallGraphRuntime

    released = []
    runtime = object.__new__(BaseCallGraphRuntime)
    runtime._clear_step_graphs = lambda: None
    runtime._release_backend = lambda: None
    runtime._expert_bank = object()
    runtime._device = None
    runtime._bank_capture = None
    runtime._tail_borrow = SimpleNamespace(close=lambda: released.append("restore worker"))
    runtime._bank_mapping = SimpleNamespace(close=lambda: released.append("pinned weights"))
    runtime._device_dptr = runtime._device_window = None
    runtime._tensor_descriptors = {}
    runtime._release_resources()
    assert released == ["restore worker", "pinned weights"]
