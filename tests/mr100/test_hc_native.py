# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Focused CPU unit tests for MR-V100 native HC decode opt-in (`mr100_hc` + `mr100`)."""

from __future__ import annotations

import ctypes
import gc
import importlib.util
import struct
import sys
import types
import weakref
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

import pytest


def _load_modules():
    try:
        from flagmega.runtime.backends.triton import mr100, mr100_hc, mr100_qsa

        return mr100, mr100_qsa, mr100_hc
    except ImportError:
        here = Path(__file__).resolve().parent
        if "flagmega.runtime.entries.tensor_abi" not in sys.modules:
            for name in (
                "flagmega",
                "flagmega.runtime",
                "flagmega.runtime.entries",
                "flagmega.runtime.entries.tensor_abi",
            ):
                if name not in sys.modules:
                    mod = types.ModuleType(name)
                    if name != "flagmega.runtime.entries.tensor_abi":
                        mod.__path__ = []
                    else:
                        mod._torch = lambda: None
                    sys.modules[name] = mod
        pkg_name = "_mr100_hc_sandbox"
        pkg = sys.modules.get(pkg_name)
        if pkg is None:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(here)]
            sys.modules[pkg_name] = pkg
        loaded = []
        for mod_name in ("mr100", "mr100_qsa", "mr100_hc"):
            full = f"{pkg_name}.{mod_name}"
            mod = sys.modules.get(full)
            if mod is None:
                spec = importlib.util.spec_from_file_location(full, here / f"{mod_name}.py")
                assert spec is not None and spec.loader is not None
                mod = importlib.util.module_from_spec(spec)
                sys.modules[full] = mod
                spec.loader.exec_module(mod)
                setattr(pkg, mod_name, mod)
            loaded.append(mod)
        return tuple(loaded)


mr100, mr100_qsa, mr100_hc = _load_modules()

_ESIZE = {
    "torch.uint8": 1,
    "torch.int8": 1,
    "torch.bfloat16": 2,
    "torch.int32": 4,
    "torch.float32": 4,
    "torch.int64": 8,
}


class _FakeDevice:
    def __init__(self, dev, index: int | None = None) -> None:
        if isinstance(dev, _FakeDevice):
            self.type, self.index = dev.type, dev.index
        elif isinstance(dev, str):
            if index is not None:
                self.type, self.index = dev, int(index)
            elif ":" in dev:
                t, i = dev.split(":", 1)
                self.type, self.index = t, int(i)
            else:
                self.type, self.index = dev, None
        else:
            raise ValueError(f"Unsupported device: {dev!r}")

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeDevice) and (self.type, self.index) == (other.type, other.index)

    def __hash__(self) -> int:
        return hash((self.type, self.index))


class _FakeStream:
    def __init__(self, handle: int, device: _FakeDevice) -> None:
        self.cuda_stream = handle
        self.device = device


class _FakeTensor:
    def __init__(
        self,
        ptr: int,
        nbytes: int,
        dtype: str,
        shape: tuple[int, ...],
        device: _FakeDevice,
        *,
        is_cuda: bool = True,
        contiguous: bool = True,
        requires_grad: bool = False,
        raw_bytes: bytes | None = None,
    ) -> None:
        self._ptr = ptr
        self._nbytes = nbytes
        self.dtype = dtype
        self.shape = shape
        self.device = device
        self.is_cuda = is_cuda
        self._contiguous = contiguous
        self.requires_grad = requires_grad
        self._raw_bytes = raw_bytes

    @property
    def nbytes(self) -> int:
        return self._nbytes

    def element_size(self) -> int:
        return _ESIZE[self.dtype]

    def numel(self) -> int:
        return self._nbytes // self.element_size()

    def data_ptr(self) -> int:
        return self._ptr

    def is_contiguous(self) -> bool:
        return self._contiguous

    def detach(self) -> _FakeTensor:
        return self

    def reshape(self, *_shape: int) -> _FakeTensor:
        return self

    def view(self, dtype: str) -> _FakeTensor:
        return _FakeTensor(
            self._ptr,
            self._nbytes,
            dtype,
            (self._nbytes // _ESIZE[dtype],),
            self.device,
            is_cuda=self.is_cuda,
            contiguous=self._contiguous,
            requires_grad=self.requires_grad,
            raw_bytes=self._raw_bytes,
        )

    def narrow(self, _dim: int, start: int, length: int) -> _FakeTensor:
        es = self.element_size()
        byte_start = start * es
        byte_len = length * es
        sliced = None if self._raw_bytes is None else self._raw_bytes[byte_start : byte_start + byte_len]
        return _FakeTensor(
            self._ptr + byte_start,
            byte_len,
            self.dtype,
            (length,),
            self.device,
            is_cuda=self.is_cuda,
            contiguous=self._contiguous,
            requires_grad=self.requires_grad,
            raw_bytes=sliced,
        )

    def cpu(self) -> _FakeTensor:
        return self

    def tolist(self) -> list[int]:
        assert self.dtype == "torch.int64" and self._raw_bytes is not None
        return list(struct.unpack(f"<{len(self._raw_bytes) // 8}q", self._raw_bytes))


class _FakeCuda:
    def __init__(self) -> None:
        self.available = True
        self.current_dev = 0
        self.device_name = "Iluvatar MR-V100"
        self.stream_handle = 0x1001
        self.capturing = False

    def is_available(self) -> bool:
        return self.available

    def current_device(self) -> int:
        return self.current_dev

    def get_device_name(self, _dev) -> str:
        return self.device_name

    def current_stream(self, dev) -> _FakeStream:
        return _FakeStream(self.stream_handle, dev)

    def is_current_stream_capturing(self) -> bool:
        return self.capturing

    def device(self, _dev):
        return nullcontext()


class _FakeTorch:
    Tensor = _FakeTensor
    uint8 = "torch.uint8"
    int8 = "torch.int8"
    bfloat16 = "torch.bfloat16"
    int32 = "torch.int32"
    float32 = "torch.float32"
    int64 = "torch.int64"

    def __init__(self) -> None:
        self.cuda = _FakeCuda()

    def device(self, dev, index: int | None = None) -> _FakeDevice:
        return _FakeDevice(dev, index)


class _FakeCdll:
    def __init__(self, *, with_qsa: bool = False) -> None:
        self.calls: list[tuple[str, tuple[object, ...]]] = []
        self.rc_override: dict[str, int] = {}

        def _make(name: str):
            def _fn(*args):
                self.calls.append((name, args))
                return self.rc_override.get(name, 0)

            return _fn

        self.q4_dhc_sigmoid_mix4 = _make("q4_dhc_sigmoid_mix4")
        self.q4_dhc_mlp_prep = _make("q4_dhc_mlp_prep")
        if with_qsa:
            self.q4_idx_rank_bytes = _make("q4_idx_rank_bytes")
            self.q4_pv_variant = _make("q4_pv_variant")
            self.q4_pv_exp_mode = _make("q4_pv_exp_mode")
            self.rc_override.update(q4_idx_rank_bytes=10240, q4_pv_variant=1)
            self.q4_idx = _make("q4_idx")
            self.q4_pv = _make("q4_pv")


class _DummyProgram:
    def __init__(self, idx: int) -> None:
        self.idx = idx
        self.launches: list[tuple[tuple[object, ...], object, dict[str, object]]] = []

    def launch(self, *args, stream=None, **kwargs) -> None:
        self.launches.append((args, stream, kwargs))


class _FakeRuntime:
    def __init__(self, manifest, codegen, ir_module, runtime_binding, kernels) -> None:
        self.manifest = manifest
        self.codegen = codegen
        self.ir_module = ir_module
        self.runtime_binding = runtime_binding
        self.kernels = kernels
        self._prepared = None


def _ptr_val(arg: object) -> object:
    if isinstance(arg, ctypes.c_void_p):
        return 0 if arg.value is None else arg.value
    return arg


def _lin_bindings(layer_id: int) -> list[dict[str, object]]:
    return [
        {"kind": "pointer", "dtype": "bfloat16", "source": 1, "byte_offset": 0, "scope_stride_bytes": 0},
        {"kind": "pointer", "dtype": "float32", "source": 2, "byte_offset": 0, "scope_stride_bytes": 0},
        {"kind": "immediate", "dtype": "int32", "value": layer_id},
        {"kind": "argument", "source": 21},
        {"kind": "argument", "source": 18},
        {"kind": "argument", "source": 19},
        {"kind": "immediate", "dtype": "int64", "value": layer_id * 4},
    ]


def _qsa_bindings(layer_id: int) -> list[dict[str, object]]:
    bnds: list[dict[str, object] | None] = [None] * 17
    for pos, src, dt in mr100_qsa._POINTER_BINDINGS:
        bnds[pos] = {"kind": "pointer", "dtype": dt, "source": src, "byte_offset": 0, "scope_stride_bytes": 0}
    for pos, src in mr100_qsa._ARG_BINDINGS:
        bnds[pos] = {"kind": "argument", "source": src}
    bnds[5] = {"kind": "immediate", "dtype": "int32", "value": layer_id}
    bnds[11] = {"kind": "immediate", "dtype": "bool", "value": layer_id == 9}
    bnds[16] = {"kind": "immediate", "dtype": "int64", "value": 120 + layer_id * 3}
    return [b for b in bnds if b is not None]


def _build_decode_fixture(
    fake_torch: _FakeTorch,
    *,
    dyn_roots: Sequence[int] = (0, 11, 15, 16),
    ws_ptr: int = 0x0100_0000,
    ws_nbytes: int = 2 * 1024 * 1024,
    rd_ptr: int = 0x1_0000_0000,
    rd_nbytes: int = 24 * (1 << 30),
    ws_requires_grad: bool = False,
    device_offset_override: dict[int, int] | None = None,
):
    dev = fake_torch.device("cuda:0")
    dyn_set = set(dyn_roots)
    lin_sdyn = sorted(pos for pos, src in mr100_hc._LIN_BOUND_SOURCES if src in dyn_set)
    qsa_sdyn = sorted(pos for pos, src in mr100_qsa._BOUND_ARG_SOURCES if src in dyn_set)

    offset_vals = [0] * 150
    for lid in range(30):
        offset_vals[lid * 4 + 3] = lid * 256
    for lid in range(10):
        offset_vals[120 + lid * 3 + 2] = 131072 + lid * 256

    dev_offsets = list(offset_vals)
    if device_offset_override:
        for slot, val in device_offset_override.items():
            dev_offsets[slot] = val

    specs: list[dict[str, object]] = []
    chain_start_indices: dict[tuple[str, int], int] = {}
    qsa_site_indices: dict[tuple[str, int], int] = {}

    for lid in range(30):
        bnds = _lin_bindings(lid)
        for tmpl in mr100_hc._CHAIN_TEMPLATES:
            if tmpl.family != "linear":
                continue
            chain_start_indices[(tmpl.kind, lid)] = len(specs)
            for sym, call_name, grid in tmpl.steps:
                specs.append(
                    {
                        "entry_symbol": sym,
                        "calls": [call_name],
                        "grid": grid,
                        "num_warps": 4,
                        "argument_bindings": bnds,
                        "dynamic_argument_indices": lin_sdyn,
                    }
                )

    for lid in range(10):
        bnds = _qsa_bindings(lid)
        for tmpl in mr100_hc._CHAIN_TEMPLATES:
            if tmpl.family != "qsa":
                continue
            chain_start_indices[(tmpl.kind, lid)] = len(specs)
            for sym, call_name, grid in tmpl.steps:
                specs.append(
                    {
                        "entry_symbol": sym,
                        "calls": [call_name],
                        "grid": grid,
                        "num_warps": 4,
                        "argument_bindings": bnds,
                        "dynamic_argument_indices": qsa_sdyn,
                    }
                )
        for op_spec in (mr100_qsa._IDX_SPEC, mr100_qsa._PV_SPEC):
            qsa_site_indices[(op_spec.name, lid)] = len(specs)
            specs.append(
                {
                    "entry_symbol": op_spec.entry_symbol,
                    "calls": [op_spec.expected_call],
                    "grid": op_spec.expected_grid,
                    "num_warps": 4,
                    "argument_bindings": bnds,
                    "dynamic_argument_indices": qsa_sdyn,
                }
            )

    while len(specs) < mr100_hc.HC_DECODE_KERNEL_COUNT:
        specs.append({"entry_symbol": "flagmega_main_program_noop", "grid": (1, 1, 1)})

    sig_names = [mr100_hc._HC_EXPECTED_SIG_NAMES.get(i, f"aux_{i}") for i in range(22)]
    all_symbols = sorted(mr100_hc._ACTIVE_SYMBOLS | {mr100_qsa._IDX_SPEC.entry_symbol, mr100_qsa._PV_SPEC.entry_symbol})
    known_sources = mr100_hc._HC_SOURCE_DIGESTS | mr100_qsa._QSA_SOURCE_DIGESTS
    program_sources = [{"symbol": sym, "source_sha256": known_sources[sym]} for sym in all_symbols]

    manifest = {"target": "iluvatar-mr100", "world_size": 1}
    codegen = {
        "kernel_program_schema": mr100._EXPECTED_SCHEMA,
        "semantic_hash": mr100_qsa._EXPECTED_SEMANTIC_HASH,
        "num_warps": 4,
        "signature_arguments": sig_names,
        "dynamic_argument_indices": list(dyn_roots),
        "function_offset_tables": [{"name": "_flagmega_function_offsets", "dtype": "int64", "values": offset_vals}],
        "program_sources": program_sources,
    }
    runtime_binding = {
        "signature": sig_names,
        "runtime_dim_symbols": [],
        "pools": [
            {"name": "qsa_rank_workspace", "storage": "qsa_rank_workspace", "nbytes": mr100_qsa._RANK_WS_MIN_BYTES}
        ],
    }
    rt = _FakeRuntime(
        manifest=manifest,
        codegen=codegen,
        ir_module=types.SimpleNamespace(semantic_hash=mr100_qsa._EXPECTED_SEMANTIC_HASH),
        runtime_binding=runtime_binding,
        kernels=tuple(object() for _ in range(mr100_hc.HC_DECODE_KERNEL_COUNT)),
    )

    kv_bytes = mr100_qsa._KV_BLOCK_BYTES * 2
    arguments: list[object] = [None] * 22
    arguments[3] = _FakeTensor(0x0200_0000, kv_bytes, fake_torch.bfloat16, (kv_bytes // 2,), dev)
    arguments[11] = _FakeTensor(0x1000_0000, 8, fake_torch.int64, (1,), dev)
    arguments[18] = _FakeTensor(rd_ptr, rd_nbytes, fake_torch.uint8, (rd_nbytes,), dev)
    arguments[19] = _FakeTensor(
        ws_ptr,
        ws_nbytes,
        fake_torch.uint8,
        (ws_nbytes,),
        dev,
        requires_grad=ws_requires_grad,
    )
    arguments[20] = _FakeTensor(
        0x1100_0000,
        mr100_qsa._RANK_WS_MIN_BYTES,
        fake_torch.uint8,
        (mr100_qsa._RANK_WS_MIN_BYTES,),
        dev,
    )
    arguments[21] = _FakeTensor(
        0x1200_0000,
        len(dev_offsets) * 8,
        fake_torch.int64,
        (len(dev_offsets),),
        dev,
        raw_bytes=struct.pack(f"<{len(dev_offsets)}q", *dev_offsets),
    )

    call_args = tuple(arguments[r] if arguments[r] is not None else r for r in dyn_roots)
    return rt, specs, arguments, call_args, chain_start_indices, qsa_site_indices


def _patch_torch_and_cdll(monkeypatch, fake_torch: _FakeTorch, fake_cdll: _FakeCdll):
    monkeypatch.setattr(mr100, "_torch", lambda: fake_torch)
    monkeypatch.setattr(mr100_qsa, "_torch", lambda: fake_torch)
    monkeypatch.setattr(mr100_hc, "_torch", lambda: fake_torch)
    monkeypatch.setattr(ctypes, "CDLL", lambda _path: fake_cdll)


def test_hc_registration_dispatch_and_capture(tmp_path: Path, monkeypatch) -> None:
    dummy_so = tmp_path / "libhc.so"
    dummy_so.write_bytes(b"")
    fake_torch = _FakeTorch()
    fake_cdll = _FakeCdll(with_qsa=False)
    _patch_torch_and_cdll(monkeypatch, fake_torch, fake_cdll)

    ws_ptr, rd_ptr = 0x0100_0000, 0x1_0000_0000
    rt, specs, arguments, call_args, chain_starts, _ = _build_decode_fixture(
        fake_torch,
        ws_ptr=ws_ptr,
        rd_ptr=rd_ptr,
    )

    with mr100.native_prefill(dummy_so, dense=False, moe=False, qsa_decode=False, hc_decode=True) as stats:
        assert stats.qsa_decode is None
        assert stats.hc_decode is not None
        adapter = mr100.prepare_native_prefill(rt, specs, arguments, device="cuda:0")
        assert adapter is not None
        progs = [_DummyProgram(i) for i in range(len(specs))]
        wrapped = tuple(adapter.wrap(i, p) for i, p in enumerate(progs))
        rt._prepared = wrapped

        hc_stats = stats.hc_decode
        assert hc_stats.registered == 600
        assert hc_stats.registered_chains == 120
        assert hc_stats.skip_reason is None

        for idx, entry in enumerate(wrapped):
            if entry is not progs[idx]:
                entry.launch(*call_args)

        assert hc_stats.launched == 120
        assert hc_stats.skipped_kernels == 480
        assert hc_stats.captured == 0
        assert hc_stats.fallbacks == 0
        assert hc_stats.interrupted_chains == 0
        assert all(not p.launches for i, p in enumerate(progs) if wrapped[i] is not p)

        # Verify ABI arguments for lin_attn_mix (out_f32=NULL), lin_mlp_prep, and lin_mlp_mix (out_f32 live).
        sym0, args0 = fake_cdll.calls[0]
        assert sym0 == "q4_dhc_sigmoid_mix4"
        assert [_ptr_val(a) for a in args0] == [
            2048,
            ws_ptr + 33536,
            ws_ptr + 0,
            rd_ptr + mr100_hc._RDATA_MIX_SCALE_OFF,
            ws_ptr + 256,
            0,
            0x1001,
        ]
        sym1, args1 = fake_cdll.calls[1]
        assert sym1 == "q4_dhc_mlp_prep"
        assert [_ptr_val(a) for a in args1] == [
            4,
            2048,
            256,
            ws_ptr + 16896,
            rd_ptr + mr100_hc._RDATA_SCALE4_PRE_OFF,
            rd_ptr + mr100_hc._RDATA_SCALE4_POST_OFF,
            rd_ptr + mr100_hc._RDATA_SCALE256_OFF,
            ws_ptr + 36864,
            ws_ptr + 16384,
            0x1001,
        ]
        sym2, args2 = fake_cdll.calls[2]
        assert sym2 == "q4_dhc_sigmoid_mix4"
        assert _ptr_val(args2[5]) == ws_ptr + 4096

        # Verify CUDA graph capture tracking on a chain execution.
        fake_torch.cuda.capturing = True
        start = chain_starts[("qsa_attn_mix", 0)]
        for step in range(4):
            wrapped[start + step].launch(*call_args)
        assert hc_stats.captured == 1
        assert hc_stats.captured_by_chain["qsa_attn_mix"] == 1


def test_hc_opt_in_default_symbol_binding_and_non_decode_unchanged(tmp_path: Path, monkeypatch) -> None:
    dummy_so = tmp_path / "libhc.so"
    dummy_so.write_bytes(b"")
    fake_torch = _FakeTorch()
    fake_cdll = _FakeCdll(with_qsa=False)
    _patch_torch_and_cdll(monkeypatch, fake_torch, fake_cdll)
    rt, specs, arguments, _, _, _ = _build_decode_fixture(fake_torch)

    with pytest.raises(TypeError):
        with mr100.native_prefill(dummy_so, hc_decode=1):  # type: ignore[arg-type]
            pass

    with mr100.native_prefill(dummy_so) as stats:
        assert stats.hc_decode is None
        assert stats.qsa_decode is None
        assert mr100.prepare_native_prefill(rt, specs, arguments, device="cuda:0") is None

    with mr100.native_prefill(dummy_so, dense=False, moe=False, hc_decode=True) as stats:
        assert stats.hc_decode is not None
        assert mr100.prepare_native_prefill(rt, specs[:10], arguments, device="cuda:0") is None
        assert stats.hc_decode.prepare_skips == 0

    with pytest.raises(ValueError, match="q4_dhc_mlp_prep"):
        mr100_hc.bind_hc_decode_library(types.SimpleNamespace(q4_dhc_sigmoid_mix4=lambda *a: 0))


def test_hc_qsa_composition_and_weakref_cleanup(tmp_path: Path, monkeypatch) -> None:
    dummy_so = tmp_path / "libboth.so"
    dummy_so.write_bytes(b"")
    fake_torch = _FakeTorch()
    fake_cdll = _FakeCdll(with_qsa=True)
    _patch_torch_and_cdll(monkeypatch, fake_torch, fake_cdll)
    rt, specs, arguments, call_args, chain_starts, qsa_sites = _build_decode_fixture(fake_torch)

    with mr100.native_prefill(dummy_so, dense=False, moe=False, qsa_decode=True, hc_decode=True) as stats:
        adapter = mr100.prepare_native_prefill(rt, specs, arguments, device="cuda:0")
        assert isinstance(adapter, mr100_qsa.CompositeNativeAdapter)
        progs = [_DummyProgram(i) for i in range(len(specs))]
        wrapped = tuple(adapter.wrap(i, p) for i, p in enumerate(progs))
        rt._prepared = wrapped

        assert stats.qsa_decode is not None and stats.qsa_decode.registered == 20
        assert stats.hc_decode is not None
        assert stats.hc_decode.registered == 600
        assert stats.hc_decode.registered_chains == 120

        # Launch one QSA idx kernel and one HC chain through the composed runtime.
        idx_pos = qsa_sites[("idx", 0)]
        wrapped[idx_pos].launch(*call_args)
        hc_start = chain_starts[("lin_attn_mix", 0)]
        for step in range(4):
            wrapped[hc_start + step].launch(*call_args)
        assert stats.qsa_decode.launched == 1
        assert stats.hc_decode.launched == 1

        # Uninstall HC overlay restores HC slots while leaving QSA intact.
        adapter._overlay.uninstall()
        assert rt._prepared[hc_start] is progs[hc_start]
        assert rt._prepared[idx_pos] is wrapped[idx_pos]

        # Weakref cleanup: releasing runtime, adapter, and wrapped tuple collects cleanly.
        rt_ref = weakref.ref(rt)
        adapter_ref = weakref.ref(adapter)
        del wrapped, progs, adapter, rt
        gc.collect()
        assert rt_ref() is None
        assert adapter_ref() is None


def test_hc_prepare_guards_hash_source_device_offset_and_alias(tmp_path: Path, monkeypatch) -> None:
    dummy_so = tmp_path / "libhc.so"
    dummy_so.write_bytes(b"")
    fake_torch = _FakeTorch()
    fake_cdll = _FakeCdll(with_qsa=False)
    _patch_torch_and_cdll(monkeypatch, fake_torch, fake_cdll)

    # 1) Hash mismatch
    rt, specs, arguments, _, _, _ = _build_decode_fixture(fake_torch)
    rt.codegen["semantic_hash"] = "0" * 64
    stats = mr100_hc.NativeHcDecodeStats()
    assert (
        mr100_hc.prepare_native_hc_decode(rt, specs, arguments, device="cuda:0", library=lambda: None, stats=stats)
        is None
    )
    assert stats.skip_reason == "manifest_mismatch"

    # 2) Program source mismatch
    rt, specs, arguments, _, _, _ = _build_decode_fixture(fake_torch)
    rt.codegen["program_sources"] = [
        e for e in rt.codegen["program_sources"] if e["symbol"] != "flagmega_main_program_9"
    ]
    stats = mr100_hc.NativeHcDecodeStats()
    assert (
        mr100_hc.prepare_native_hc_decode(rt, specs, arguments, device="cuda:0", library=lambda: None, stats=stats)
        is None
    )
    assert stats.skip_reason == "invalid_program_source_flagmega_main_program_9"

    # 3) Unexpected device name
    rt, specs, arguments, _, _, _ = _build_decode_fixture(fake_torch)
    fake_torch.cuda.device_name = "Other GPU"
    stats = mr100_hc.NativeHcDecodeStats()
    assert (
        mr100_hc.prepare_native_hc_decode(rt, specs, arguments, device="cuda:0", library=lambda: None, stats=stats)
        is None
    )
    assert stats.skip_reason == "unexpected_device_name"
    fake_torch.cuda.device_name = "Iluvatar MR-V100"

    # 4) Device offset table mismatch
    rt, specs, arguments, _, _, _ = _build_decode_fixture(fake_torch, device_offset_override={3: 512})
    stats = mr100_hc.NativeHcDecodeStats()
    assert (
        mr100_hc.prepare_native_hc_decode(rt, specs, arguments, device="cuda:0", library=lambda: None, stats=stats)
        is None
    )
    assert stats.skip_reason == "offset_table_mismatch_lin_attn_mix_l0_slot3"

    # 5) Workspace requires_grad guard
    rt, specs, arguments, _, _, _ = _build_decode_fixture(fake_torch, ws_requires_grad=True)
    stats = mr100_hc.NativeHcDecodeStats()
    assert (
        mr100_hc.prepare_native_hc_decode(rt, specs, arguments, device="cuda:0", library=lambda: None, stats=stats)
        is None
    )
    assert stats.skip_reason == "invalid_workspace_lin_attn_mix_l0"

    # 6) Alias guard: ws output overlapping rdata mix_scale
    rd_ptr = 0x1_0000_0000
    alias_ws_ptr = rd_ptr + mr100_hc._RDATA_MIX_SCALE_OFF - 256
    rt, specs, arguments, _, _, _ = _build_decode_fixture(fake_torch, ws_ptr=alias_ws_ptr, rd_ptr=rd_ptr)
    stats = mr100_hc.NativeHcDecodeStats()
    assert (
        mr100_hc.prepare_native_hc_decode(rt, specs, arguments, device="cuda:0", library=lambda: None, stats=stats)
        is None
    )
    assert stats.skip_reason == "unsupported_alias_lin_attn_mix_l0"


def test_hc_runtime_fallbacks_and_interrupted_chains(tmp_path: Path, monkeypatch) -> None:
    dummy_so = tmp_path / "libhc.so"
    dummy_so.write_bytes(b"")
    fake_torch = _FakeTorch()
    fake_cdll = _FakeCdll(with_qsa=False)
    _patch_torch_and_cdll(monkeypatch, fake_torch, fake_cdll)

    rt, specs, arguments, call_args, chain_starts, _ = _build_decode_fixture(
        fake_torch,
        dyn_roots=(0, 11, 15, 16, 19),
    )
    lib = mr100_hc.bind_hc_decode_library(fake_cdll)
    stats = mr100_hc.NativeHcDecodeStats()
    adapter = mr100_hc.prepare_native_hc_decode(rt, specs, arguments, device="cuda:0", library=lib, stats=stats)
    assert adapter is not None
    progs = [_DummyProgram(i) for i in range(len(specs))]
    wrapped = tuple(adapter.wrap(i, p) for i, p in enumerate(progs))

    start = chain_starts[("lin_attn_mix", 0)]

    # Step-0 fallback on unexpected grid -> entire chain runs original Triton cleanly.
    wrapped[start].launch(*call_args, grid=(1, 1, 1))
    assert stats.fallbacks == 1
    assert stats.last_fallback_reason == "unexpected_grid"
    for step in range(1, 4):
        wrapped[start + step].launch(*call_args)
    assert all(len(progs[start + step].launches) == 1 for step in range(4))

    # Step-0 fallback on device mismatch.
    fake_torch.cuda.current_dev = 1
    wrapped[start].launch(*call_args)
    assert stats.fallbacks == 2
    assert stats.last_fallback_reason == "device_mismatch"
    fake_torch.cuda.current_dev = 0

    # Step-0 fallback on dynamic workspace out-of-bounds.
    tiny_ws = _FakeTensor(0x0100_0000, 64, fake_torch.uint8, (64,), fake_torch.device("cuda:0"))
    bad_args = (*call_args[:-1], tiny_ws)
    wrapped[start].launch(*bad_args)
    assert stats.fallbacks == 3
    assert stats.last_fallback_reason == "workspace_out_of_bounds"

    # Mid-chain stream change at step > 0 raises RuntimeError and increments interrupted_chains.
    wrapped[start].launch(*call_args)
    with pytest.raises(RuntimeError, match="stream/capture changed"):
        wrapped[start + 1].launch(*call_args, stream=0x2002)
    assert stats.interrupted_chains == 1

    # Unfinished previous chain when a new step 0 begins increments interrupted_chains.
    wrapped[start].launch(*call_args)
    next_start = chain_starts[("lin_mlp_prep", 0)]
    wrapped[next_start].launch(*call_args)
    assert stats.interrupted_chains == 2
    for step in range(1, 6):
        wrapped[next_start + step].launch(*call_args)
    assert stats.launched == 3
