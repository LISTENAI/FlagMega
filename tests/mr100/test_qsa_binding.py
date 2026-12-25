# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for MR-V100 opt-in QSA decode (`q4_idx` and `q4_pv`) binding."""

from __future__ import annotations

import ctypes
import gc
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

from flagmega.runtime.backends.triton import mr100, mr100_qsa

_ELEM_SIZE: dict[str, int] = {
    "uint8": 1,
    "int8": 1,
    "bfloat16": 2,
    "int32": 4,
    "float32": 4,
    "int64": 8,
}
_WS_STRIDE = 1 << 20


class _FakeRuntime(SimpleNamespace):
    """Match the weak-reference support of the real call graph runtime."""


class _FakeDevice:
    def __init__(self, spec: object, index: int | None = None) -> None:
        if isinstance(spec, _FakeDevice):
            self.type, self.index = spec.type, spec.index
        elif isinstance(spec, str):
            parts = spec.split(":", 1)
            self.type = parts[0]
            self.index = int(parts[1]) if len(parts) == 2 else index
        else:
            raise ValueError(f"invalid device: {spec!r}")

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeDevice) and (self.type, self.index) == (other.type, other.index)


class _FakeStream:
    def __init__(self, handle: int, device: _FakeDevice | None = None) -> None:
        self.cuda_stream = handle
        self.device = device


class _FakeTensor:
    def __init__(
        self,
        *,
        ptr: int,
        nbytes: int,
        dtype: str,
        device: _FakeDevice,
        shape: tuple[int, ...] | None = None,
        contiguous: bool = True,
        is_cuda: bool = True,
    ) -> None:
        self._ptr = ptr
        self._nbytes = nbytes
        self.dtype = dtype
        self.device = device
        self.shape = shape if shape is not None else (nbytes // _ELEM_SIZE[dtype],)
        self._contiguous = contiguous
        self.is_cuda = is_cuda

    def data_ptr(self) -> int:
        return self._ptr

    def is_contiguous(self) -> bool:
        return self._contiguous

    def element_size(self) -> int:
        return _ELEM_SIZE[self.dtype]

    def numel(self) -> int:
        return self._nbytes // _ELEM_SIZE[self.dtype]


class _FakeWrapper:
    def __init__(
        self,
        base: _FakeTensor,
        *,
        byte_offset: int = 0,
        nbytes: int | None = None,
        contiguous: bool = True,
    ) -> None:
        self.base = base
        self.byte_offset = byte_offset
        self.nbytes = nbytes
        self._contiguous = contiguous

    def is_contiguous(self) -> bool:
        return self._contiguous


class _FakeCuda:
    def __init__(
        self,
        *,
        available: bool = True,
        device_name: str = "Iluvatar MR-V100",
        current_dev: int = 0,
        stream_handle: int = 0x1234,
        capturing: bool = False,
    ) -> None:
        self.available = available
        self.device_name = device_name
        self.current_dev = current_dev
        self.stream_handle = stream_handle
        self.capturing = capturing

    def is_available(self) -> bool:
        return self.available

    def current_device(self) -> int:
        return self.current_dev

    def get_device_name(self, _device: object) -> str:
        return self.device_name

    def current_stream(self, device: object) -> _FakeStream:
        return _FakeStream(self.stream_handle, _FakeDevice(device))

    def is_current_stream_capturing(self) -> bool:
        return self.capturing


class _FakeTorch:
    Tensor = _FakeTensor
    int32 = "int32"

    def __init__(self, cuda: _FakeCuda | None = None) -> None:
        self.cuda = cuda or _FakeCuda()

    def device(self, spec: object, index: int | None = None) -> _FakeDevice:
        return _FakeDevice(spec, index)

    def empty(self, count: int, *, dtype: str, device: object) -> _FakeTensor:
        return _FakeTensor(
            ptr=0x9000_0000,
            nbytes=count * _ELEM_SIZE[dtype],
            dtype=dtype,
            device=_FakeDevice(device),
        )


class _FakeSymbol:
    def __init__(self, name: str, rc: int = 0) -> None:
        self.name = name
        self.rc = rc
        self.argtypes: tuple[object, ...] = ()
        self.restype: object = None
        self.calls: list[list[object]] = []

    def __call__(self, *args: object) -> int:
        unwrapped = [arg.value if isinstance(arg, ctypes.c_void_p) else arg for arg in args]
        self.calls.append(unwrapped)
        return self.rc


class _FakeCDLL:
    def __init__(
        self,
        *,
        include_prefill: bool = True,
        include_qsa: bool = True,
        include_pv_contract: bool = True,
        pv_variant: int = 1,
        pv_exp_mode: int = 0,
    ) -> None:
        if include_prefill:
            self.fm_dense = _FakeSymbol("fm_dense")
            self.fm_group = _FakeSymbol("fm_group")
            self.fm_gate = _FakeSymbol("fm_gate")
            self.fm_down = _FakeSymbol("fm_down")
        if include_qsa:
            self.q4_idx = _FakeSymbol("q4_idx")
            self.q4_idx_rank_bytes = _FakeSymbol("q4_idx_rank_bytes", rc=10240)
            self.q4_pv = _FakeSymbol("q4_pv")
        if include_pv_contract:
            self.q4_pv_variant = _FakeSymbol("q4_pv_variant", rc=pv_variant)
            self.q4_pv_exp_mode = _FakeSymbol("q4_pv_exp_mode", rc=pv_exp_mode)


class _FakeProgram:
    def __init__(self, label: str = "prog") -> None:
        self.label = label
        self.calls: list[tuple[tuple[object, ...], object, dict[str, object]]] = []

    def launch(self, *args: object, stream: object = None, **kwargs: object) -> None:
        self.calls.append((args, stream, kwargs))


def _make_site_bindings(layer_id: int) -> list[dict[str, object]]:
    bnds: list[dict[str, object]] = [{} for _ in range(17)]
    for pos, src, dt in mr100_qsa._POINTER_BINDINGS:
        bnds[pos] = {"kind": "pointer", "dtype": dt, "source": src, "byte_offset": 0}
    for pos, src in mr100_qsa._ARG_BINDINGS:
        bnds[pos] = {"kind": "argument", "source": src}
    bnds[5] = {"kind": "immediate", "dtype": "int32", "value": layer_id}
    bnds[11] = {"kind": "immediate", "dtype": "bool", "value": layer_id == mr100_qsa._NUM_LAYERS - 1}
    bnds[16] = {
        "kind": "immediate",
        "dtype": "int64",
        "value": mr100_qsa._CALL_OFFSET_BASE + layer_id * mr100_qsa._CALL_OFFSET_STEP,
    }
    return bnds


def _make_decode_specs(dynamic_roots: tuple[int, ...]) -> tuple[list[dict[str, object]], list[int], list[int]]:
    dyn_set = set(dynamic_roots)
    sdyn = [pos for pos, src in mr100_qsa._BOUND_ARG_SOURCES if src in dyn_set]
    specs: list[dict[str, object]] = []
    idx_positions: list[int] = []
    pv_positions: list[int] = []
    for lid in range(mr100_qsa._NUM_LAYERS):
        idx_positions.append(len(specs))
        specs.append(
            {
                "entry_symbol": mr100_qsa._IDX_SPEC.entry_symbol,
                "grid": list(mr100_qsa._IDX_SPEC.expected_grid),
                "num_warps": 4,
                "calls": [mr100_qsa._IDX_SPEC.expected_call],
                "argument_bindings": _make_site_bindings(lid),
                "dynamic_argument_indices": list(sdyn),
            }
        )
        pv_positions.append(len(specs))
        specs.append(
            {
                "entry_symbol": mr100_qsa._PV_SPEC.entry_symbol,
                "grid": list(mr100_qsa._PV_SPEC.expected_grid),
                "num_warps": 4,
                "calls": [mr100_qsa._PV_SPEC.expected_call],
                "argument_bindings": _make_site_bindings(lid),
                "dynamic_argument_indices": list(sdyn),
            }
        )
    while len(specs) < mr100_qsa.QSA_DECODE_KERNEL_COUNT:
        specs.append({"entry_symbol": "flagmega_main_program_other"})
    return specs, idx_positions, pv_positions


def _make_decode_arguments(dev: _FakeDevice) -> list[object]:
    args: list[object] = [None] * mr100_qsa._EXPECTED_SIG_LEN
    args[mr100_qsa._KV_ROOT] = _FakeTensor(
        ptr=0x1000_0000,
        nbytes=mr100_qsa._KV_BLOCK_BYTES * 2,
        dtype="bfloat16",
        device=dev,
        shape=(2, 10, 2, 256, 2, 256),
    )
    args[mr100_qsa._IDX_SEQ_ROOT] = _FakeTensor(
        ptr=0x2000_0000,
        nbytes=8,
        dtype="int64",
        device=dev,
        shape=(1,),
    )
    args[mr100_qsa._WS_ROOT] = _FakeTensor(
        ptr=0x3000_0000,
        nbytes=12 * _WS_STRIDE,
        dtype="uint8",
        device=dev,
    )
    args[mr100_qsa._RANK_WS_ROOT] = _FakeTensor(
        ptr=0x4000_0000,
        nbytes=mr100_qsa._RANK_WS_MIN_BYTES,
        dtype="uint8",
        device=dev,
        shape=(mr100_qsa._RANK_WS_MIN_BYTES,),
    )
    args[mr100_qsa._OFFSETS_ROOT] = _FakeTensor(
        ptr=0x5000_0000,
        nbytes=mr100_qsa._MIN_OFFSET_TABLE_LEN * 8,
        dtype="int64",
        device=dev,
        shape=(mr100_qsa._MIN_OFFSET_TABLE_LEN,),
    )
    return args


def _make_decode_bundle(
    dev: _FakeDevice | None = None,
    *,
    dynamic_roots: tuple[int, ...] = (3, 11, 19, 20),
) -> dict[str, object]:
    resolved_dev = dev or _FakeDevice("cuda", 0)
    specs, idx_pos, pv_pos = _make_decode_specs(dynamic_roots)
    sig = [f"arg_{i}" for i in range(mr100_qsa._EXPECTED_SIG_LEN)]
    for pos, name in mr100_qsa._EXPECTED_SIG_NAMES.items():
        sig[pos] = name
    offsets = [0] * mr100_qsa._MIN_OFFSET_TABLE_LEN
    for lid in range(mr100_qsa._NUM_LAYERS):
        offsets[mr100_qsa._CALL_OFFSET_BASE + lid * mr100_qsa._CALL_OFFSET_STEP + mr100_qsa._WS_OFFSET_INDEX] = (
            lid * _WS_STRIDE
        )
    codegen = {
        "kernel_program_schema": mr100._EXPECTED_SCHEMA,
        "semantic_hash": mr100_qsa._EXPECTED_SEMANTIC_HASH,
        "num_warps": 4,
        "signature_arguments": sig,
        "program_sources": [
            {
                "symbol": mr100_qsa._IDX_SPEC.entry_symbol,
                "source_sha256": mr100_qsa._QSA_SOURCE_DIGESTS[mr100_qsa._IDX_SPEC.entry_symbol],
            },
            {
                "symbol": mr100_qsa._PV_SPEC.entry_symbol,
                "source_sha256": mr100_qsa._QSA_SOURCE_DIGESTS[mr100_qsa._PV_SPEC.entry_symbol],
            },
        ],
        "function_offset_tables": [
            {
                "name": "_flagmega_function_offsets",
                "dtype": "int64",
                "values": offsets,
                "linear_symbol": None,
                "linear_strides": None,
            }
        ],
        "dynamic_argument_indices": list(dynamic_roots),
    }
    runtime = _FakeRuntime(
        manifest={"target": "iluvatar-mr100", "world_size": 1},
        codegen=codegen,
        kernels=tuple(object() for _ in range(mr100_qsa.QSA_DECODE_KERNEL_COUNT)),
        ir_module=SimpleNamespace(semantic_hash=mr100_qsa._EXPECTED_SEMANTIC_HASH),
        runtime_binding={
            "signature": sig[:-1],
            "pools": [{"name": "qsa_rank_workspace", "storage": "qsa_rank_workspace", "nbytes": 10240}],
        },
    )
    arguments = _make_decode_arguments(resolved_dev)
    return {
        "runtime": runtime,
        "specs": specs,
        "arguments": arguments,
        "idx_pos": idx_pos,
        "pv_pos": pv_pos,
        "dyn_args": tuple(arguments[r] for r in dynamic_roots),
    }


def _make_prefill_bundle(dev: _FakeDevice | None = None) -> dict[str, object]:
    resolved_dev = dev or _FakeDevice("cuda", 0)
    specs: list[dict[str, object]] = []
    for layer in sorted(mr100._LINEAR_LAYERS):
        for symbol in mr100._EXPECTED_LINEAR_SYMBOLS:
            specs.append({"entry_symbol": symbol, "argument_bindings": [{"kind": "immediate", "value": layer}]})
    for layer in sorted(mr100._QSA_LAYERS):
        for symbol in mr100._EXPECTED_QSA_SYMBOLS:
            specs.append({"entry_symbol": symbol, "argument_bindings": [{"kind": "immediate", "value": layer}]})
    while len(specs) < mr100._EXPECTED_KERNEL_COUNT:
        specs.append({"entry_symbol": "flagmega_main_program_other"})
    codegen = {
        "kernel_program_schema": mr100._EXPECTED_SCHEMA,
        "program_sources": [
            {"symbol": symbol, "source_sha256": digest} for symbol, digest in mr100._PROGRAM_SHA256.items()
        ],
        "function_offset_tables": [{"values": [0] * 150, "linear_strides": [0] * 150}],
        "dynamic_argument_indices": [mr100._TOKENS_ROOT_INDEX],
    }
    runtime = _FakeRuntime(
        manifest={"target": "iluvatar-mr100", "world_size": 1},
        codegen=codegen,
        kernels=tuple(object() for _ in range(mr100._EXPECTED_KERNEL_COUNT)),
    )
    arguments: list[object] = [None] * 23
    arguments[mr100._RDATA_ROOT_INDEX] = _FakeTensor(
        ptr=0x6000_0000, nbytes=32 << 30, dtype="uint8", device=resolved_dev
    )
    arguments[mr100._WORKSPACE_ROOT_INDEX] = _FakeTensor(
        ptr=0x7000_0000, nbytes=4 << 30, dtype="uint8", device=resolved_dev
    )
    return {"runtime": runtime, "specs": specs, "arguments": arguments}


def _patch_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    cuda: _FakeCuda | None = None,
    cdll: _FakeCDLL | None = None,
) -> tuple[Path, _FakeTorch, _FakeCDLL]:
    lib_path = tmp_path / "libmr100_fake.so"
    lib_path.write_bytes(b"fake")
    fake_torch = _FakeTorch(cuda)
    fake_cdll = cdll or _FakeCDLL()
    monkeypatch.setattr(mr100, "_torch", lambda: fake_torch)
    monkeypatch.setattr(mr100_qsa, "_torch", lambda: fake_torch)
    monkeypatch.setattr(ctypes, "CDLL", lambda _path: fake_cdll)
    return lib_path, fake_torch, fake_cdll


def test_default_disabled_and_validation_errors(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    lib_path, _, fake_cdll = _patch_env(monkeypatch, tmp_path)
    bundle = _make_decode_bundle()

    with pytest.raises(TypeError):
        with mr100.native_prefill(lib_path, qsa_decode=1):  # type: ignore[arg-type]
            pass
    with pytest.raises(FileNotFoundError):
        with mr100.native_prefill(tmp_path / "missing.so", qsa_decode=True):
            pass

    with mr100.native_prefill(lib_path) as stats:
        assert stats.qsa_decode is None
        adapter = mr100.prepare_native_prefill(bundle["runtime"], bundle["specs"], bundle["arguments"], device="cuda:0")
        assert adapter is None
        assert not fake_cdll.q4_idx.calls
        assert not fake_cdll.q4_pv.calls


def test_opt_in_qsa_decode_register_launch_and_capture(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cuda = _FakeCuda(stream_handle=0xCAFE)
    lib_path, _, fake_cdll = _patch_env(monkeypatch, tmp_path, cuda=cuda)
    bundle = _make_decode_bundle()

    with mr100.native_prefill(lib_path, dense=False, moe=False, qsa_decode=True) as stats:
        assert isinstance(stats.qsa_decode, mr100_qsa.NativeQsaDecodeStats)
        adapter = mr100.prepare_native_prefill(bundle["runtime"], bundle["specs"], bundle["arguments"], device="cuda:0")
        assert adapter is not None
        wrapped = [adapter.wrap(i, _FakeProgram(f"p{i}")) for i in range(len(bundle["specs"]))]
        qstats = stats.qsa_decode
        assert (qstats.registered, qstats.idx_registered, qstats.pv_registered) == (20, 10, 10)
        assert qstats.prepare_skips == 0 and qstats.skip_reason is None

        idx3 = wrapped[bundle["idx_pos"][3]]
        pv3 = wrapped[bundle["pv_pos"][3]]
        other = wrapped[-1]
        assert isinstance(other, _FakeProgram)
        assert idx3.label == f"p{bundle['idx_pos'][3]}"

        idx3.launch(*bundle["dyn_args"])
        pv3.launch(*bundle["dyn_args"])
        assert fake_cdll.q4_idx.calls == [[0x2000_0000, 0x4000_0000, 0x3000_0000 + 3 * _WS_STRIDE, 0xCAFE]]
        assert fake_cdll.q4_pv.calls == [[0x3000_0000 + 3 * _WS_STRIDE, 0x1000_0000, 0xCAFE]]
        assert (qstats.launched, qstats.idx_launched, qstats.pv_launched, qstats.captured) == (2, 1, 1, 0)

        cuda.capturing = True
        idx3.launch(*bundle["dyn_args"], stream=0xCAFE)
        pv3.launch(*bundle["dyn_args"])
        assert (qstats.captured, qstats.idx_captured, qstats.pv_captured) == (2, 1, 1)

        pv3.launch(*bundle["dyn_args"], stream=0xBEEF)
        assert qstats.fallbacks == 1 and qstats.last_fallback_reason == "capture_stream_mismatch"
        assert len(pv3._wrapped.calls) == 1


@pytest.mark.parametrize("decode_first", [False, True])
def test_prefill_and_decode_independent_regardless_of_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, decode_first: bool
) -> None:
    lib_path, _, fake_cdll = _patch_env(monkeypatch, tmp_path)
    prefill = _make_prefill_bundle()
    decode = _make_decode_bundle()

    with mr100.native_prefill(lib_path, dense=True, moe=True, qsa_decode=True) as stats:
        if decode_first:
            dec_adapter = mr100.prepare_native_prefill(
                decode["runtime"], decode["specs"], decode["arguments"], device="cuda:0"
            )
            pre_adapter = mr100.prepare_native_prefill(
                prefill["runtime"], prefill["specs"], prefill["arguments"], device="cuda:0"
            )
        else:
            pre_adapter = mr100.prepare_native_prefill(
                prefill["runtime"], prefill["specs"], prefill["arguments"], device="cuda:0"
            )
            dec_adapter = mr100.prepare_native_prefill(
                decode["runtime"], decode["specs"], decode["arguments"], device="cuda:0"
            )

        assert pre_adapter is not None and dec_adapter is not None
        pre_peer = pre_adapter.wrap(0, _FakeProgram("dense0"))
        dec_peer = dec_adapter.wrap(decode["idx_pos"][0], _FakeProgram("idx0"))
        pre_peer.launch(mr100._PREFILL_TOKENS)
        dec_peer.launch(*decode["dyn_args"])

        assert stats.dense_launched == 1 and len(fake_cdll.fm_dense.calls) == 1
        assert stats.qsa_decode is not None and stats.qsa_decode.idx_launched == 1
        assert len(fake_cdll.q4_idx.calls) == 1


def test_qsa_decode_when_prefill_disabled_requires_only_qsa_symbols(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cdll = _FakeCDLL(include_prefill=False, include_qsa=True)
    lib_path, _, _ = _patch_env(monkeypatch, tmp_path, cdll=cdll)
    prefill = _make_prefill_bundle()
    decode = _make_decode_bundle()

    with mr100.native_prefill(lib_path, dense=False, moe=False, qsa_decode=True) as stats:
        assert (
            mr100.prepare_native_prefill(prefill["runtime"], prefill["specs"], prefill["arguments"], device="cuda:0")
            is None
        )
        assert stats.prepare_skips == 0
        dec_adapter = mr100.prepare_native_prefill(
            decode["runtime"], decode["specs"], decode["arguments"], device="cuda:0"
        )
        assert dec_adapter is not None
        peer = dec_adapter.wrap(decode["pv_pos"][0], _FakeProgram("pv0"))
        peer.launch(*decode["dyn_args"])
        assert stats.qsa_decode is not None and stats.qsa_decode.pv_launched == 1


def test_direct_composition_with_existing_adapter(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    lib_path, _, fake_cdll = _patch_env(monkeypatch, tmp_path)
    bundle = _make_decode_bundle()
    lib = mr100_qsa.load_qsa_decode_library(lib_path)
    stats = mr100_qsa.NativeQsaDecodeStats()

    class _OtherAdapter:
        custom_flag = "preserved"

        def __init__(self) -> None:
            self.wrapped_indices: list[int] = []

        def wrap(self, index: int, entry: object) -> object:
            self.wrapped_indices.append(index)
            return SimpleNamespace(inner=entry, launch=entry.launch)

    base = _OtherAdapter()
    composed = mr100_qsa.prepare_native_qsa_decode(
        bundle["runtime"],
        bundle["specs"],
        bundle["arguments"],
        device="cuda:0",
        library=lib,
        stats=stats,
        base_adapter=base,
    )
    assert isinstance(composed, mr100_qsa.CompositeNativeAdapter)
    assert composed.custom_flag == "preserved"
    p_idx = composed.wrap(bundle["idx_pos"][0], _FakeProgram("idx0"))
    p_other = composed.wrap(500, _FakeProgram("other500"))
    assert base.wrapped_indices == [bundle["idx_pos"][0], 500]
    assert hasattr(p_other, "inner")
    p_idx.launch(*bundle["dyn_args"])
    assert len(fake_cdll.q4_idx.calls) == 1

    bundle["runtime"].manifest["target"] = "nvidia-sm120"
    passthrough = mr100_qsa.prepare_native_qsa_decode(
        bundle["runtime"],
        bundle["specs"],
        bundle["arguments"],
        device="cuda:0",
        library=lib,
        stats=stats,
        base_adapter=base,
    )
    assert passthrough is base


def test_library_symbol_and_pv_contract_checks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    lib_path = tmp_path / "lib.so"
    lib_path.write_bytes(b"x")

    missing_idx = _FakeCDLL(include_qsa=False)
    monkeypatch.setattr(ctypes, "CDLL", lambda _p: missing_idx)
    with pytest.raises(ValueError, match="q4_idx"):
        mr100_qsa.load_qsa_decode_library(lib_path)

    bad_pv = _FakeCDLL(include_pv_contract=True, pv_variant=2, pv_exp_mode=0)
    monkeypatch.setattr(ctypes, "CDLL", lambda _p: bad_pv)
    with pytest.raises(ValueError, match="contract mismatch"):
        mr100_qsa.load_qsa_decode_library(lib_path)

    good_pv = _FakeCDLL(include_pv_contract=True, pv_variant=1, pv_exp_mode=0)
    monkeypatch.setattr(ctypes, "CDLL", lambda _p: good_pv)
    loaded = mr100_qsa.load_qsa_decode_library(lib_path)
    assert loaded.q4_idx is good_pv.q4_idx and loaded.q4_pv is good_pv.q4_pv


def _prepare_with_mutation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mutate,
    *,
    cuda: _FakeCuda | None = None,
) -> tuple[object | None, mr100_qsa.NativeQsaDecodeStats]:
    lib_path, _, _ = _patch_env(monkeypatch, tmp_path, cuda=cuda)
    bundle = _make_decode_bundle()
    mutate(bundle)
    with mr100.native_prefill(lib_path, dense=False, moe=False, qsa_decode=True) as stats:
        adapter = mr100.prepare_native_prefill(bundle["runtime"], bundle["specs"], bundle["arguments"], device="cuda:0")
    assert stats.qsa_decode is not None
    return adapter, stats.qsa_decode


def test_prepare_guards_fingerprint_offsets_and_modes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cases = [
        (lambda b: setattr(b["runtime"], "_frozen_native", object()), "incompatible_runtime_mode"),
        (lambda b: setattr(b["runtime"], "_needs_device_dptr", True), "distributed_not_supported"),
        (lambda b: b["runtime"].codegen.__setitem__("semantic_hash", "0" * 64), "manifest_mismatch"),
        (lambda b: b["runtime"].codegen.__setitem__("program_sources", []), "invalid_program_source"),
        (lambda b: b["runtime"].codegen["signature_arguments"].__setitem__(0, "dim_tokens"), "signature_mismatch"),
        (
            lambda b: b["runtime"].codegen["function_offset_tables"][0].__setitem__("linear_strides", [0] * 150),
            "invalid_offset_table_entries",
        ),
        (
            lambda b: b["runtime"].codegen["dynamic_argument_indices"].append(mr100_qsa._OFFSETS_ROOT),
            "dynamic_offset_table",
        ),
        (lambda b: b["specs"][b["idx_pos"][0]].__setitem__("grid", [2, 1, 1]), "invalid_idx_spec"),
        (
            lambda b: b["specs"][b["pv_pos"][0]]["argument_bindings"][16].__setitem__("value", 999),
            "invalid_pv_immediates",
        ),
        (
            lambda b: b["runtime"].codegen["function_offset_tables"][0]["values"].__setitem__(122, 128),
            "invalid_workspace_offset",
        ),
    ]
    for mutate, expected_reason in cases:
        adapter, qstats = _prepare_with_mutation(monkeypatch, tmp_path, mutate)
        assert adapter is None
        assert qstats.prepare_skips == 1 and qstats.skip_reason == expected_reason

    adapter, qstats = _prepare_with_mutation(
        monkeypatch, tmp_path, lambda _b: None, cuda=_FakeCuda(device_name="NVIDIA RTX 4090")
    )
    assert adapter is None and qstats.skip_reason == "unexpected_device_name"


def test_prepare_guards_buffers_contiguity_aliasing_and_wrappers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dev = _FakeDevice("cuda", 0)
    bad_cases = [
        (
            lambda b: b["arguments"].__setitem__(
                mr100_qsa._WS_ROOT,
                _FakeTensor(ptr=0x3000_0000, nbytes=12 * _WS_STRIDE, dtype="uint8", device=dev, contiguous=False),
            ),
            "invalid_root_buffer_19",
        ),
        (
            lambda b: b["arguments"].__setitem__(
                mr100_qsa._IDX_SEQ_ROOT, _FakeTensor(ptr=0x2000_0000, nbytes=8, dtype="int32", device=dev, shape=(2,))
            ),
            "invalid_seq_lens_dtype",
        ),
        (
            lambda b: b["arguments"].__setitem__(
                mr100_qsa._KV_ROOT,
                _FakeTensor(ptr=0x1000_0008, nbytes=mr100_qsa._KV_BLOCK_BYTES, dtype="bfloat16", device=dev),
            ),
            "root_bounds_failed_3",
        ),
        (
            lambda b: b["arguments"].__setitem__(
                mr100_qsa._RANK_WS_ROOT,
                _FakeTensor(ptr=0x3000_0000, nbytes=mr100_qsa._RANK_WS_MIN_BYTES, dtype="uint8", device=dev),
            ),
            "aliased_private_scratch",
        ),
        (
            lambda b: b["arguments"].__setitem__(
                mr100_qsa._IDX_SEQ_ROOT, _FakeTensor(ptr=0x3000_0000, nbytes=8, dtype="int64", device=dev, shape=(1,))
            ),
            "aliased_buffers",
        ),
    ]
    for mutate, expected_reason in bad_cases:
        adapter, qstats = _prepare_with_mutation(monkeypatch, tmp_path, mutate)
        assert adapter is None and qstats.skip_reason == expected_reason

    def wrap_ws(bundle: dict[str, object]) -> None:
        base_ws = _FakeTensor(ptr=0x3000_0000, nbytes=13 * _WS_STRIDE, dtype="uint8", device=dev)
        bundle["arguments"][mr100_qsa._WS_ROOT] = _FakeWrapper(base_ws, byte_offset=256, nbytes=12 * _WS_STRIDE)

    adapter, qstats = _prepare_with_mutation(monkeypatch, tmp_path, wrap_ws)
    assert adapter is not None and qstats.prepare_skips == 0


def test_launch_guards_fallback_errors_and_lifetime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cuda = _FakeCuda(stream_handle=0x4444)
    lib_path, _, fake_cdll = _patch_env(monkeypatch, tmp_path, cuda=cuda)
    bundle = _make_decode_bundle()
    dev0 = _FakeDevice("cuda", 0)
    dev1 = _FakeDevice("cuda", 1)

    with mr100.native_prefill(lib_path, dense=False, moe=False, qsa_decode=True) as stats:
        adapter = mr100.prepare_native_prefill(bundle["runtime"], bundle["specs"], bundle["arguments"], device="cuda:0")
    assert adapter is not None and stats.qsa_decode is not None
    qstats = stats.qsa_decode
    idx_prog = _FakeProgram("idx0")
    pv_prog = _FakeProgram("pv0")
    idx_peer = adapter.wrap(bundle["idx_pos"][0], idx_prog)
    pv_peer = adapter.wrap(bundle["pv_pos"][0], pv_prog)
    kv, seq, ws, rk = bundle["dyn_args"]

    idx_peer.launch(kv, seq)
    assert qstats.last_fallback_reason == "unexpected_call_shape"
    idx_peer.launch(kv, seq, ws, rk, grid=(2, 1, 1))
    assert qstats.last_fallback_reason == "unexpected_grid"
    idx_peer.launch(kv, seq, ws, rk, stream=_FakeStream(0x5555, dev1))
    assert qstats.last_fallback_reason == "invalid_stream"

    cuda.current_dev = 1
    idx_peer.launch(kv, seq, ws, rk)
    assert qstats.last_fallback_reason == "device_mismatch"
    cuda.current_dev = 0

    aliased_rk = _FakeTensor(ptr=ws.data_ptr(), nbytes=mr100_qsa._RANK_WS_MIN_BYTES, dtype="uint8", device=dev0)
    idx_peer.launch(kv, seq, ws, aliased_rk)
    assert qstats.last_fallback_reason == "aliased_private_scratch"
    bad_kv = _FakeTensor(ptr=0x1000_0000, nbytes=16, dtype="bfloat16", device=dev0)
    pv_peer.launch(bad_kv, seq, ws, rk)
    assert qstats.last_fallback_reason == "invalid_kv_cache"
    assert len(idx_prog.calls) == 5 and len(pv_prog.calls) == 1

    fake_cdll.q4_idx.rc = -7
    with pytest.raises(RuntimeError, match="q4_idx failed"):
        idx_peer.launch(kv, seq, ws, rk)
    fake_cdll.q4_idx.rc = 0

    prepared_list: list[object] = [_FakeProgram() for _ in range(mr100_qsa.QSA_DECODE_KERNEL_COUNT)]
    prepared_list[bundle["idx_pos"][0]] = idx_peer
    bundle["runtime"]._prepared = tuple(prepared_list)
    rt_ref = weakref.ref(bundle["runtime"])
    adapter.uninstall()
    assert bundle["runtime"]._prepared[bundle["idx_pos"][0]] is idx_prog
    idx_peer.launch(kv, seq, ws, rk)
    assert len(idx_prog.calls) == 6

    bundle.clear()
    gc.collect()
    assert rt_ref() is None


def test_r39_rank_workspace_is_not_sort_network_width():
    pool = {"name": "qsa_rank_workspace", "storage": "qsa_rank_workspace", "nbytes": 10240}
    assert mr100_qsa._rank_contract_matches({"pools": [pool]})
    assert not mr100_qsa._rank_contract_matches({})
    assert not mr100_qsa._rank_contract_matches({"pools": [pool, pool]})
    for n in (10232, 16384, 20971520):
        assert not mr100_qsa._rank_contract_matches({"pools": [dict(pool, nbytes=n)]})


def test_wrong_program_never_uses_r39_qsa_kernels():
    sources = [{"symbol": k, "source_sha256": v} for k, v in mr100_qsa._QSA_SOURCE_DIGESTS.items()]
    assert mr100_qsa._check_program_sources({"program_sources": sources}) is None
    assert mr100_qsa._check_program_sources({}) == "invalid_program_source"
    sources[0]["source_sha256"] = "f" * 64
    assert mr100_qsa._check_program_sources({"program_sources": sources}) == "invalid_program_source"


def test_qsa_incompatible_libraries():
    lib = _FakeCDLL()
    lib.q4_idx_rank_bytes = _FakeSymbol("q4_idx_rank_bytes", rc=16384)
    with pytest.raises(ValueError, match="rank storage"):
        mr100_qsa.bind_qsa_decode_library(lib)
    del lib.q4_idx_rank_bytes
    with pytest.raises(ValueError, match="rank storage"):
        mr100_qsa.bind_qsa_decode_library(lib)
    with pytest.raises(ValueError, match="q4_pv contract"):
        mr100_qsa.bind_qsa_decode_library(_FakeCDLL(include_pv_contract=False))
