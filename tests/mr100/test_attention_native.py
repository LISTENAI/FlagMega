# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Standalone CPU-only unit tests for MR-V100 native prefill attention (`mr100_attention`)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

try:
    from flagmega.runtime.backends.triton import mr100_attention as ma
except ImportError:
    import mr100_attention as ma


@dataclass(frozen=True)
class _FakeDevice:
    type: str
    index: int | None = None


class _FakeTensor:
    def __init__(
        self,
        ptr: int,
        nbytes: int,
        dtype: str,
        device: _FakeDevice,
        *,
        shape: tuple[int, ...] | None = None,
        is_cuda: bool = True,
        contiguous: bool = True,
    ) -> None:
        esize = {"torch.uint8": 1, "torch.bfloat16": 2, "torch.float32": 4, "torch.int32": 4, "torch.int64": 8}[dtype]
        self._ptr, self._nbytes, self.dtype, self.device = ptr, nbytes, dtype, device
        self._esize, self._numel = esize, nbytes // esize
        self.shape = (self._numel,) if shape is None else shape
        self.is_cuda, self._contiguous = is_cuda, contiguous

    def data_ptr(self) -> int:
        return self._ptr

    def numel(self) -> int:
        return self._numel

    def element_size(self) -> int:
        return self._esize

    def is_contiguous(self) -> bool:
        return self._contiguous

    def narrow(self, dim: int, start: int, length: int) -> _FakeTensor:
        assert dim == 0
        return _FakeTensor(self._ptr + start * self._esize, length * self._esize, self.dtype, self.device)


class _FakeCuda:
    def __init__(
        self,
        *,
        available: bool = True,
        dev_idx: int = 0,
        name: str = "Iluvatar MR-V100",
        stream: int = 0x100,
        capturing: bool = False,
    ) -> None:
        self._available, self.dev_idx, self.name, self.stream, self.capturing = (
            available,
            dev_idx,
            name,
            stream,
            capturing,
        )

    def is_available(self) -> bool:
        return self._available

    def current_device(self) -> int:
        return self.dev_idx

    def get_device_name(self, _dev) -> str:
        return self.name

    def current_stream(self, _dev):
        return SimpleNamespace(cuda_stream=self.stream, device=_FakeDevice("cuda", self.dev_idx))

    def is_current_stream_capturing(self) -> bool:
        return self.capturing


class _FakeTorch:
    Tensor = _FakeTensor
    uint8 = "torch.uint8"

    def __init__(
        self, *, cuda: _FakeCuda | None = None, alloc_base: int = 0x8000_0000_0000, alloc_align_bias: int = 0
    ) -> None:
        self.cuda = _FakeCuda() if cuda is None else cuda
        self._align_bias = alloc_align_bias
        self._next_ptr = alloc_base + alloc_align_bias

    def device(self, dev, index: int | None = None) -> _FakeDevice:
        if isinstance(dev, _FakeDevice):
            return dev
        if isinstance(dev, str):
            if ":" in dev:
                t, idx = dev.split(":", 1)
                return _FakeDevice(t, int(idx))
            return _FakeDevice(dev, index)
        raise TypeError(f"unsupported device {dev!r}")

    def empty(self, n: int, *, dtype: str, device: _FakeDevice) -> _FakeTensor:
        ptr = self._next_ptr
        self._next_ptr = ((ptr + n + 4095) // 4096) * 4096 + self._align_bias
        return _FakeTensor(ptr, n, dtype, device)


def _make_gdn_spec(lid: int, dyn_roots: set[int]) -> dict[str, object]:
    bnds = [
        {"kind": "pointer", "dtype": "bfloat16", "source": 1, "byte_offset": 0},
        {"kind": "pointer", "dtype": "float32", "source": 2, "byte_offset": 0},
        {"kind": "immediate", "dtype": "int32", "value": lid},
        {"kind": "argument", "source": 22},
        {"kind": "argument", "source": 21},
        {"kind": "argument", "source": 18},
        {"kind": "argument", "source": 19},
        {"kind": "immediate", "dtype": "int64", "value": lid * 5},
    ]
    sdyn = [p for p, s in ma._GDN_BOUND_SOURCES if s in dyn_roots]
    return {
        "entry_symbol": ma._GDN_ENTRY_SYMBOL,
        "grid": list(ma._GDN_EXPECTED_GRID),
        "num_warps": 4,
        "calls": [ma._GDN_EXPECTED_CALL],
        "argument_bindings": bnds,
        "dynamic_argument_indices": sdyn,
    }


def _make_qsa_spec(lid: int, dyn_roots: set[int]) -> dict[str, object]:
    bnds: list[dict[str, object]] = [{} for _ in range(18)]
    for p, src, dt in ma._QSA_POINTER_BINDINGS:
        bnds[p] = {"kind": "pointer", "dtype": dt, "source": src, "byte_offset": 0}
    for p, src in ma._QSA_ARG_BINDINGS:
        bnds[p] = {"kind": "argument", "source": src}
    bnds[5] = {"kind": "immediate", "dtype": "int32", "value": lid}
    bnds[11] = {"kind": "immediate", "dtype": "bool", "value": lid == ma._QSA_NUM_LAYERS - 1}
    bnds[17] = {
        "kind": "immediate",
        "dtype": "int64",
        "value": ma._QSA_CALL_OFFSET_BASE + lid * ma._QSA_CALL_OFFSET_STEP,
    }
    sdyn = [p for p, s in ma._QSA_BOUND_SOURCES if s in dyn_roots]
    dgrid = [
        {
            "kind": "expr",
            "op": "mul",
            "operands": [
                {"kind": "symbolic", "name": "tokens", "minimum": 1, "maximum": 4096},
                {"kind": "fixed", "value": ma._QSA_NUM_Q_HEADS},
            ],
        },
        1,
        1,
    ]
    return {
        "entry_symbol": ma._QSA_ENTRY_SYMBOL,
        "grid": list(ma._QSA_EXPECTED_GRID),
        "dynamic_grid_expressions": dgrid,
        "num_warps": 4,
        "calls": [ma._QSA_EXPECTED_CALL],
        "argument_bindings": bnds,
        "dynamic_argument_indices": sdyn,
    }


def _make_fixture(
    *,
    dyn_indices: tuple[int, ...] = (22,),
    include_known_hashes: bool = True,
    semantic_hash: str | None = ma._EXPECTED_SEMANTIC_HASH,
    kv_blocks: int = 8,
):
    dev = _FakeDevice("cuda", 0)
    dyn_set = set(dyn_indices)
    specs: list[dict[str, object]] = [{"entry_symbol": "flagmega_main_program_0"}]
    specs.extend(_make_gdn_spec(i, dyn_set) for i in range(ma._GDN_NUM_LAYERS))
    specs.extend(_make_qsa_spec(i, dyn_set) for i in range(ma._QSA_NUM_LAYERS))
    specs.extend({"entry_symbol": "flagmega_main_program_999"} for _ in range(ma._EXPECTED_KERNEL_COUNT - len(specs)))

    sig = [f"arg_{i}" for i in range(23)]
    for m in (ma._GDN_SIG_NAMES, ma._QSA_SIG_NAMES):
        for k, v in m.items():
            sig[k] = v

    sources = [
        {"symbol": ma._GDN_ENTRY_SYMBOL, "source_sha256": ma._EXPECTED_SOURCE_SHA256[ma._GDN_ENTRY_SYMBOL]},
        {"symbol": ma._QSA_ENTRY_SYMBOL, "source_sha256": ma._EXPECTED_SOURCE_SHA256[ma._QSA_ENTRY_SYMBOL]},
    ]
    if include_known_hashes:
        sources.extend({"symbol": sym, "source_sha256": dig} for sym, dig in ma._PROGRAM_SHA256.items())

    codegen = {
        "kernel_program_schema": ma._EXPECTED_SCHEMA,
        "semantic_hash": semantic_hash,
        "num_warps": 4,
        "signature_arguments": sig,
        "program_sources": sources,
        "dynamic_argument_indices": list(dyn_indices),
        "function_offset_tables": [
            {
                "name": "_flagmega_function_offsets",
                "dtype": "int64",
                "linear_symbol": "tokens",
                "values": [0] * ma._GDN_MIN_OFFSET_TABLE_LEN,
                "linear_strides": [0] * ma._GDN_MIN_OFFSET_TABLE_LEN,
            }
        ],
    }

    class RuntimeFixture(SimpleNamespace):
        """The runtime supports weak references, unlike SimpleNamespace."""

    runtime = RuntimeFixture(
        manifest={"platform": ma._mr100._EXPECTED_PLATFORM, "world_size": 1},
        codegen=codegen,
        kernels=[object()] * ma._EXPECTED_KERNEL_COUNT,
        ir_module=SimpleNamespace(semantic_hash=semantic_hash),
        runtime_binding={"signature": sig},
    )
    args: list[object] = [None] * 23
    args[2] = _FakeTensor(0x1_0000_0000, ma._GDN_NUM_LAYERS * ma._GDN_STATE_LAYER_BYTES, "torch.float32", dev)
    args[3] = _FakeTensor(
        0x2_0000_0000,
        kv_blocks * ma._QSA_KV_BLOCK_BYTES,
        "torch.bfloat16",
        dev,
        shape=(kv_blocks, ma._QSA_NUM_LAYERS, 2, ma._QSA_BLOCK_SIZE, ma._QSA_NUM_KV_HEADS, ma._QSA_HEAD_DIM),
    )
    args[6] = _FakeTensor(0x3_0000_0000, 8, "torch.int64", dev, shape=(1,))
    args[7] = _FakeTensor(0x4_0000_0000, kv_blocks * 4, "torch.int32", dev, shape=(1, kv_blocks))
    args[18] = _FakeTensor(0x5_0000_0000, 200 * 1024 * 1024, "torch.uint8", dev)
    args[19] = _FakeTensor(0x6_0000_0000, 200 * 1024 * 1024, "torch.uint8", dev)
    args[21] = _FakeTensor(0x7_0000_0000, ma._GDN_MIN_OFFSET_TABLE_LEN * 8, "torch.int64", dev)
    args[22] = ma._PREFILL_TOKENS
    return runtime, specs, args


def _make_fake_lib(
    *,
    gdn_rc: int = 0,
    qsa_rc: int = 0,
    gdn_scratch: int = ma._GDN_MIN_SCRATCH_BYTES,
    qsa_scratch: int = ma._QSA_MIN_SCRATCH_BYTES,
):
    calls: list[tuple[str, tuple[object, ...]]] = []

    def _gdn(*a):
        calls.append(("gdn", a))
        return gdn_rc

    def _qsa(*a):
        calls.append(("qsa", a))
        return qsa_rc

    lib = ma.AttentionLibrary(
        cdll=SimpleNamespace(),
        q4_gdn_scratch_bytes=lambda _t: gdn_scratch,
        q4_gdn_prefill_dev_offsets=_gdn,
        q4_qsa_required_scratch_bytes=lambda _c: qsa_scratch,
        q4_qsa_launch_scratch_8h=_qsa,
    )
    return lib, calls


def test_prepare_and_launch_happy_path_and_unaligned_scratch(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = _FakeTorch(alloc_align_bias=4)  # forces narrow() 16B alignment path
    monkeypatch.setattr(ma, "_torch", lambda: fake_torch)
    rt, specs, args = _make_fixture()
    lib, calls = _make_fake_lib()
    stats = ma.NativeAttentionStats()

    adapter = ma.prepare_native_attention(rt, specs, args, device="cuda:0", path=lib, stats=stats)
    assert adapter is not None
    assert (stats.gdn.prepare_skips, stats.qsa.prepare_skips) == (0, 0)
    assert stats.gdn.scratch_bytes == ma._GDN_MIN_SCRATCH_BYTES
    assert stats.qsa.scratch_bytes == ma._QSA_MIN_SCRATCH_BYTES

    fb_calls: list[tuple[tuple[object, ...], object]] = []
    wrapped = [
        SimpleNamespace(launch=lambda *a, stream=None, **_k: fb_calls.append((a, stream)))
        for _ in range(ma._EXPECTED_KERNEL_COUNT)
    ]
    prepared = tuple(adapter.wrap(i, w) for i, w in enumerate(wrapped))
    assert prepared[0] is wrapped[0]
    assert (stats.gdn.registered, stats.qsa.registered, stats.registered) == (30, 10, 40)

    prepared[1].launch(2048)
    prepared[31].launch(2048, grid=ma._QSA_EXPECTED_GRID)
    assert (stats.gdn.launched, stats.qsa.launched, stats.launched, stats.fallbacks, len(fb_calls)) == (1, 1, 2, 0, 0)
    assert [name for name, _ in calls] == ["gdn", "qsa"]
    assert calls[0][1][0] == 1 and calls[0][1][2] == 0 and calls[0][1][3] == 2048 and calls[0][1][8].value % 16 == 0
    assert calls[1][1][3] == 0 and calls[1][1][4] == 2048 and calls[1][1][8] == 64 and calls[1][1][6].value % 16 == 0


def test_non_2048_tokens_fallback_then_native_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = _FakeTorch()
    monkeypatch.setattr(ma, "_torch", lambda: fake_torch)
    rt, specs, args = _make_fixture()
    lib, calls = _make_fake_lib()
    stats = ma.NativeAttentionStats()
    adapter = ma.prepare_native_attention(rt, specs, args, device="cuda:0", path=lib, stats=stats)
    assert adapter is not None

    fb_calls: list[object] = []
    dummy = SimpleNamespace(launch=lambda *a, stream=None, **_k: fb_calls.append(a))
    gdn_peer, qsa_peer = adapter.wrap(1, dummy), adapter.wrap(31, dummy)
    tok_tensor = _FakeTensor(0x9_0000_0000, 8, "torch.int64", _FakeDevice("cuda", 0))

    for bad_tok in (1, 512, True, tok_tensor):
        gdn_peer.launch(bad_tok)
        qsa_peer.launch(bad_tok)
    assert (stats.gdn.fallbacks, stats.qsa.fallbacks, len(fb_calls), len(calls)) == (4, 4, 8, 0)
    assert stats.gdn.last_fallback_reason == "non_2048_tokens"
    assert stats.qsa.last_fallback_reason == "non_2048_tokens"

    gdn_peer.launch(2048)
    qsa_peer.launch(2048)
    assert (stats.gdn.launched, stats.qsa.launched, len(calls)) == (1, 1, 2)


def test_dynamic_buffers_and_alias_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = _FakeTorch()
    monkeypatch.setattr(ma, "_torch", lambda: fake_torch)
    rt, specs, args = _make_fixture(dyn_indices=(2, 3, 19, 22))
    lib, calls = _make_fake_lib()
    stats = ma.NativeAttentionStats()
    adapter = ma.prepare_native_attention(rt, specs, args, device="cuda:0", path=lib, stats=stats)
    assert adapter is not None

    fb: list[object] = []
    dummy = SimpleNamespace(launch=lambda *a, stream=None, **_k: fb.append(a))
    gdn_peer, qsa_peer = adapter.wrap(1, dummy), adapter.wrap(31, dummy)

    # Dynamic alias: valid-sized workspace overlapping state1 / kv.
    alias_s1_ws = _FakeTensor(args[2].data_ptr(), args[19]._nbytes, "torch.uint8", args[2].device)
    gdn_peer.launch(args[2], args[3], alias_s1_ws, 2048)
    assert stats.gdn.last_fallback_reason == "aliased_buffers"
    alias_kv_ws = _FakeTensor(args[3].data_ptr(), args[19]._nbytes, "torch.uint8", args[3].device)
    qsa_peer.launch(args[2], args[3], alias_kv_ws, 2048)
    assert stats.qsa.last_fallback_reason == "aliased_buffers"

    # Dynamic invalid dtype/size falls back; valid dynamic buffers succeed.
    bad_s1 = _FakeTensor(0x9_1000_0000, 1024, "torch.float32", args[2].device)
    gdn_peer.launch(bad_s1, args[3], args[19], 2048)
    assert stats.gdn.last_fallback_reason == "invalid_state1"
    gdn_peer.launch(args[2], args[3], args[19], 2048)
    qsa_peer.launch(args[2], args[3], args[19], 2048)
    assert (stats.gdn.launched, stats.qsa.launched, len(calls)) == (1, 1, 2)

    # Prepare-time alias detection skips cleanly.
    rt2, specs2, args2 = _make_fixture()
    args2[19] = _FakeTensor(args2[2].data_ptr(), args2[19]._nbytes, "torch.uint8", args2[2].device)
    stats2 = ma.NativeAttentionStats()
    ma.prepare_native_attention(rt2, specs2, args2, device="cuda:0", path=lib, stats=stats2)
    assert stats2.gdn.skip_reason == "aliased_buffers" and stats2.qsa.skip_reason is None


def test_device_and_stream_safety_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_cuda = _FakeCuda(dev_idx=0, stream=0x200)
    fake_torch = _FakeTorch(cuda=fake_cuda)
    monkeypatch.setattr(ma, "_torch", lambda: fake_torch)
    rt, specs, args = _make_fixture()
    lib, calls = _make_fake_lib()
    stats = ma.NativeAttentionStats()
    adapter = ma.prepare_native_attention(rt, specs, args, device="cuda:0", path=lib, stats=stats)
    assert adapter is not None

    fb: list[object] = []
    peer = adapter.wrap(1, SimpleNamespace(launch=lambda *a, stream=None, **_k: fb.append(stream)))

    # Device mismatch, capture active, invalid stream (bool / negative / wrong device).
    fake_cuda.dev_idx = 1
    peer.launch(2048)
    assert stats.gdn.last_fallback_reason == "device_mismatch"
    fake_cuda.dev_idx = 0

    fake_cuda.capturing = True
    peer.launch(2048)
    assert stats.gdn.last_fallback_reason == "stream_capturing"
    fake_cuda.capturing = False

    for bad_stream in (
        True,
        -1,
        SimpleNamespace(cuda_stream=True),
        SimpleNamespace(cuda_stream=0x200, device=_FakeDevice("cuda", 1)),
    ):
        peer.launch(2048, stream=bad_stream)
        assert stats.gdn.last_fallback_reason == "invalid_stream"

    # First valid launch binds stream 0x200; switching streams falls back without sync.
    peer.launch(2048, stream=0x200)
    peer.launch(2048, stream=0x300)
    assert stats.gdn.launched == 1 and stats.gdn.last_fallback_reason == "stream_mismatch" and len(calls) == 1


def test_contract_hashes_kv_blocks_and_composition(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = _FakeTorch()
    monkeypatch.setattr(ma, "_torch", lambda: fake_torch)
    lib, _ = _make_fake_lib()

    # Non-3049 kernel count returns base_adapter untouched without recording skips.
    sentinel = SimpleNamespace(wrap=lambda _i, e: ("base", e))
    stats = ma.NativeAttentionStats()
    rt_small = SimpleNamespace(manifest={"platform": ma._mr100._EXPECTED_PLATFORM})
    assert (
        ma.prepare_native_attention(rt_small, [], [], device="cuda:0", path=lib, stats=stats, base_adapter=sentinel)
        is sentinel
    )
    assert stats.prepare_skips == 0

    # Semantic hash mismatch on ir_module rejects both.
    rt, specs, args = _make_fixture()
    rt.ir_module = SimpleNamespace(semantic_hash="0" * 64)
    stats_bad_sem = ma.NativeAttentionStats()
    assert ma.prepare_native_attention(rt, specs, args, device="cuda:0", path=lib, stats=stats_bad_sem) is None
    assert (stats_bad_sem.gdn.skip_reason, stats_bad_sem.qsa.skip_reason) == ("manifest_mismatch", "manifest_mismatch")

    # Corrupted mr100._PROGRAM_SHA256 entry in program_sources rejects.
    rt, specs, args = _make_fixture()
    rt.codegen["program_sources"][-1]["source_sha256"] = "f" * 64
    stats_bad_src = ma.NativeAttentionStats()
    assert ma.prepare_native_attention(rt, specs, args, device="cuda:0", path=lib, stats=stats_bad_src) is None
    assert (stats_bad_src.gdn.skip_reason, stats_bad_src.qsa.skip_reason) == (
        "invalid_program_source",
        "invalid_program_source",
    )

    # Missing semantic_hash still passes when all mr100._PROGRAM_SHA256 entries verify, fails otherwise.
    rt_known, specs_known, args_known = _make_fixture(semantic_hash=None, include_known_hashes=True)
    stats_known = ma.NativeAttentionStats()
    assert (
        ma.prepare_native_attention(rt_known, specs_known, args_known, device="cuda:0", path=lib, stats=stats_known)
        is not None
    )
    assert stats_known.prepare_skips == 0

    rt_nohash, specs_nohash, args_nohash = _make_fixture(semantic_hash=None, include_known_hashes=False)
    stats_nohash = ma.NativeAttentionStats()
    assert (
        ma.prepare_native_attention(rt_nohash, specs_nohash, args_nohash, device="cuda:0", path=lib, stats=stats_nohash)
        is None
    )
    assert (stats_nohash.gdn.skip_reason, stats_nohash.qsa.skip_reason) == ("manifest_mismatch", "manifest_mismatch")

    # Less than 8 KV blocks skips QSA while GDN still composes with base_adapter.
    rt, specs, args = _make_fixture(kv_blocks=7)
    stats_partial = ma.NativeAttentionStats()
    composed = ma.prepare_native_attention(
        rt, specs, args, device="cuda:0", path=lib, stats=stats_partial, base_adapter=sentinel
    )
    assert composed is not None and composed is not sentinel
    assert stats_partial.gdn.skip_reason is None and stats_partial.qsa.skip_reason == "root_bounds_failed_3"
    assert composed.wrap(0, "p0") == ("base", "p0")


def test_library_binding_and_nonzero_rc_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(FileNotFoundError):
        ma.load_attention_library(tmp_path / "missing.so")
    with pytest.raises(ValueError, match="q4_qsa_launch_scratch_8h"):
        ma.bind_attention_library(
            SimpleNamespace(  # type: ignore[arg-type]
                q4_gdn_scratch_bytes=SimpleNamespace(),
                q4_gdn_prefill_dev_offsets=SimpleNamespace(),
                q4_qsa_required_scratch_bytes=SimpleNamespace(),
            )
        )

    fake_torch = _FakeTorch()
    monkeypatch.setattr(ma, "_torch", lambda: fake_torch)
    rt, specs, args = _make_fixture()
    lib, _ = _make_fake_lib(gdn_rc=7, qsa_rc=-2)
    adapter = ma.prepare_native_attention(rt, specs, args, device="cuda:0", path=lib, stats=ma.NativeAttentionStats())
    assert adapter is not None
    dummy = SimpleNamespace(launch=lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="q4_gdn_prefill_dev_offsets failed"):
        adapter.wrap(1, dummy).launch(2048)
    with pytest.raises(RuntimeError, match="q4_qsa_launch_scratch_8h failed"):
        adapter.wrap(31, dummy).launch(2048)
