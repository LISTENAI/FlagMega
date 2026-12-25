# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Targeted unit tests for MR100 FlagMega prefill grouped direct source boundary."""

from __future__ import annotations

import ctypes
import tempfile
import unittest
from pathlib import Path
from unittest import mock


from flagmega.runtime.backends.triton import mr100


_RDATA_PTR = 0x1_0000_0000
_RDATA_NBYTES = 32 * 1024 * 1024 * 1024
_WORKSPACE_PTR = 0x10_0000_0000
_WORKSPACE_NBYTES = 256 * 1024 * 1024
_SCRATCH_PTR = 0x20_0000_0000
_STREAM_HANDLE = 0x7000


class _FakeDevice:
    def __init__(self, spec, index: int | None = None) -> None:
        if isinstance(spec, _FakeDevice):
            self.type = spec.type
            self.index = spec.index if index is None else index
            return
        text = str(spec)
        if ":" in text:
            dev_type, idx_str = text.split(":", 1)
            self.type = dev_type
            self.index = int(idx_str)
        else:
            self.type = text
            self.index = index

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeDevice) and self.type == other.type and self.index == other.index


class _FakeTensor:
    def __init__(
        self,
        ptr: int,
        numel: int,
        element_size: int = 1,
        *,
        device: _FakeDevice | None = None,
        is_cuda: bool = True,
        contiguous: bool = True,
    ) -> None:
        self._ptr = ptr
        self._numel = numel
        self._element_size = element_size
        self.device = device if device is not None else _FakeDevice("cuda", 0)
        self.is_cuda = is_cuda
        self._contiguous = contiguous

    def is_contiguous(self) -> bool:
        return self._contiguous

    def data_ptr(self) -> int:
        return self._ptr

    def numel(self) -> int:
        return self._numel

    def element_size(self) -> int:
        return self._element_size


class _FakeStream:
    def __init__(self, handle: int) -> None:
        self.cuda_stream = handle


class _FakeCuda:
    def __init__(self, device_name: str = "Iluvatar MR-V100") -> None:
        self._device_name = device_name

    def is_available(self) -> bool:
        return True

    def current_device(self) -> int:
        return 0

    def get_device_name(self, device) -> str:
        del device
        return self._device_name

    def current_stream(self, device) -> _FakeStream:
        del device
        return _FakeStream(_STREAM_HANDLE)


class _FakeTorch:
    Tensor = _FakeTensor
    int32 = "int32"

    def __init__(self, *, scratch_ptr: int = _SCRATCH_PTR) -> None:
        self.cuda = _FakeCuda()
        self._scratch_ptr = scratch_ptr

    def device(self, spec, index: int | None = None) -> _FakeDevice:
        return _FakeDevice(spec, index)

    def empty(self, numel: int, *, dtype, device) -> _FakeTensor:
        elem_size = 4 if dtype == self.int32 else 2
        return _FakeTensor(self._scratch_ptr, numel, elem_size, device=device)


class _FakeCFunc:
    def __init__(self, name: str, calls: list[tuple[str, tuple[object, ...]]], rc: int = 0) -> None:
        self.name = name
        self._calls = calls
        self._rc = rc
        self.argtypes = None
        self.restype = None

    def __call__(self, *args) -> int:
        self._calls.append((self.name, args))
        return self._rc


class _FakeCDLL:
    def __init__(self, *, with_direct: bool = True, fail_rcs: dict[str, int] | None = None) -> None:
        self.calls: list[tuple[str, tuple[object, ...]]] = []
        rcs = fail_rcs or {}
        self.fm_dense = _FakeCFunc("fm_dense", self.calls, rcs.get("fm_dense", 0))
        self.fm_group = _FakeCFunc("fm_group", self.calls, rcs.get("fm_group", 0))
        self.fm_gate = _FakeCFunc("fm_gate", self.calls, rcs.get("fm_gate", 0))
        self.fm_down = _FakeCFunc("fm_down", self.calls, rcs.get("fm_down", 0))
        if with_direct:
            self.fm_gate_direct = _FakeCFunc("fm_gate_direct", self.calls, rcs.get("fm_gate_direct", 0))


class _FakeProgram:
    def __init__(self, index: int, symbol: str) -> None:
        self.index = index
        self.symbol = symbol
        self.launches: list[tuple[tuple[object, ...], object, dict[str, object]]] = []

    def launch(self, *args, stream=None, **kwargs) -> None:
        self.launches.append((args, stream, kwargs))


class _FakeRuntime:
    def __init__(self, manifest: dict[str, object], codegen: dict[str, object], kernels: list[object]) -> None:
        self.manifest = manifest
        self.codegen = codegen
        self.kernels = kernels


def _make_bindings(symbol: str, layer: int, *, minimal: bool = False) -> list[dict[str, object]]:
    if minimal:
        return [{"kind": "immediate", "value": layer}]
    if symbol in ("flagmega_main_program_57", "flagmega_main_program_168"):
        return [
            {"kind": "root", "index": mr100._WORKSPACE_ROOT_INDEX, "name": "workspace", "position": 0},
            {"kind": "root", "index": mr100._TOKENS_ROOT_INDEX, "name": "dim_tokens", "position": 1},
            {"kind": "immediate", "value": 0, "name": "shard_coord0", "position": 2},
            {"kind": "immediate", "value": layer, "position": 3},
        ]
    return [
        {"kind": "root", "index": mr100._RDATA_ROOT_INDEX, "name": "rdata", "position": 0},
        {"kind": "root", "index": mr100._WORKSPACE_ROOT_INDEX, "name": "workspace", "position": 1},
        {"kind": "root", "index": mr100._TOKENS_ROOT_INDEX, "name": "dim_tokens", "position": 2},
        {"kind": "immediate", "value": layer, "position": 3},
    ]


def _build_prefill_fixture(
    *,
    include_dispatch_specs: bool = True,
    include_dispatch_hashes: bool = True,
    minimal_bindings: bool = False,
    workspace_ptr: int = _WORKSPACE_PTR,
    workspace_nbytes: int = _WORKSPACE_NBYTES,
):
    values = [0] * mr100._MIN_OFFSET_TABLE_LEN
    strides = [0] * mr100._MIN_OFFSET_TABLE_LEN
    for idx, layer in enumerate(sorted(mr100._LINEAR_LAYERS)):
        values[layer + 1] = idx * 600_000_000
        values[layer + 4] = idx * 4096

    specs: list[dict[str, object]] = []
    dispatch_indices: dict[tuple[str, int], int] = {}
    gate_indices: dict[tuple[str, int], int] = {}

    for layer in sorted(mr100._LINEAR_LAYERS):
        for symbol in (
            "flagmega_main_program_12",
            "flagmega_main_program_18",
            "flagmega_main_program_29",
            "flagmega_main_program_48",
        ):
            specs.append(
                {"entry_symbol": symbol, "argument_bindings": _make_bindings(symbol, layer, minimal=minimal_bindings)}
            )
        if include_dispatch_specs:
            dispatch_indices[("linear", layer)] = len(specs)
            specs.append(
                {
                    "entry_symbol": "flagmega_main_program_57",
                    "argument_bindings": _make_bindings("flagmega_main_program_57", layer, minimal=minimal_bindings),
                }
            )
        gate_indices[("linear", layer)] = len(specs)
        specs.append(
            {
                "entry_symbol": "flagmega_main_program_58",
                "argument_bindings": _make_bindings("flagmega_main_program_58", layer, minimal=minimal_bindings),
            }
        )
        specs.append(
            {
                "entry_symbol": "flagmega_main_program_59",
                "argument_bindings": _make_bindings("flagmega_main_program_59", layer, minimal=minimal_bindings),
            }
        )

    for layer in sorted(mr100._QSA_LAYERS):
        for symbol in (
            "flagmega_main_program_106",
            "flagmega_main_program_126",
            "flagmega_main_program_140",
            "flagmega_main_program_159",
        ):
            specs.append(
                {"entry_symbol": symbol, "argument_bindings": _make_bindings(symbol, layer, minimal=minimal_bindings)}
            )
        if include_dispatch_specs:
            dispatch_indices[("qsa", layer)] = len(specs)
            specs.append(
                {
                    "entry_symbol": "flagmega_main_program_168",
                    "argument_bindings": _make_bindings("flagmega_main_program_168", layer, minimal=minimal_bindings),
                }
            )
        gate_indices[("qsa", layer)] = len(specs)
        specs.append(
            {
                "entry_symbol": "flagmega_main_program_169",
                "argument_bindings": _make_bindings("flagmega_main_program_169", layer, minimal=minimal_bindings),
            }
        )
        specs.append(
            {
                "entry_symbol": "flagmega_main_program_170",
                "argument_bindings": _make_bindings("flagmega_main_program_170", layer, minimal=minimal_bindings),
            }
        )

    while len(specs) < mr100._EXPECTED_KERNEL_COUNT:
        specs.append({"entry_symbol": "flagmega_main_program_other", "argument_bindings": []})

    program_sources = [{"symbol": symbol, "source_sha256": digest} for symbol, digest in mr100._PROGRAM_SHA256.items()]
    if include_dispatch_hashes:
        program_sources.extend(
            {"symbol": symbol, "source_sha256": digest} for symbol, digest in mr100._MOE_DISPATCH_PROGRAM_SHA256.items()
        )

    codegen = {
        "kernel_program_schema": mr100._EXPECTED_SCHEMA,
        "program_sources": program_sources,
        "function_offset_tables": [{"values": values, "linear_strides": strides}],
        "dynamic_argument_indices": [mr100._TOKENS_ROOT_INDEX],
        "kernels": specs,
    }
    manifest = {
        "target": mr100._EXPECTED_PLATFORM,
        "platform": mr100._EXPECTED_PLATFORM,
        "world_size": 1,
    }
    runtime = _FakeRuntime(manifest=manifest, codegen=codegen, kernels=list(specs))

    device = _FakeDevice("cuda", 0)
    arguments: list[object] = [None] * (mr100._TOKENS_ROOT_INDEX + 1)
    arguments[mr100._RDATA_ROOT_INDEX] = _FakeTensor(_RDATA_PTR, _RDATA_NBYTES, 1, device=device)
    arguments[mr100._WORKSPACE_ROOT_INDEX] = _FakeTensor(workspace_ptr, workspace_nbytes, 1, device=device)
    arguments[mr100._TOKENS_ROOT_INDEX] = mr100._PREFILL_TOKENS

    return {
        "runtime": runtime,
        "specs": specs,
        "arguments": arguments,
        "values": values,
        "strides": strides,
        "dispatch_indices": dispatch_indices,
        "gate_indices": gate_indices,
    }


def _ptr_val(arg: object) -> int | None:
    if isinstance(arg, ctypes.c_void_p):
        return arg.value
    return None


class TestMr100DirectSourceBoundary(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.lib_path = Path(self._tmpdir.name) / "libmr100_test.so"
        self.lib_path.write_bytes(b"fake-so")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _prepare_and_wrap(
        self,
        fixture: dict[str, object],
        *,
        cdll: _FakeCDLL,
        fake_torch: _FakeTorch | None = None,
        dense: bool = True,
        moe: bool = True,
    ):
        torch_obj = fake_torch if fake_torch is not None else _FakeTorch()
        specs = fixture["specs"]
        raw_programs = [_FakeProgram(i, str(spec.get("entry_symbol", ""))) for i, spec in enumerate(specs)]
        with (
            mock.patch.object(mr100, "_torch", return_value=torch_obj),
            mock.patch.object(mr100.ctypes, "CDLL", return_value=cdll),
            mr100.native_prefill(self.lib_path, dense=dense, moe=moe) as stats,
        ):
            adapter = mr100.prepare_native_prefill(
                fixture["runtime"],
                specs,
                fixture["arguments"],
                device="cuda:0",
            )
            self.assertIsNotNone(adapter)
            wrapped = [adapter.wrap(i, prog) for i, prog in enumerate(raw_programs)]
            return adapter, stats, raw_programs, wrapped

    def _run_all_wrapped(self, wrapped: list[object], *launch_args, stream=None) -> None:
        for prog in wrapped:
            prog.launch(*launch_args, stream=stream)

    def test_direct_mode_4k_stats_dispatch_skip_and_pointers(self) -> None:
        fixture = _build_prefill_fixture()
        cdll = _FakeCDLL(with_direct=True)
        adapter, stats, raw_programs, wrapped = self._prepare_and_wrap(fixture, cdll=cdll)

        # Registered stats remain unchanged for the 240 prefill ops (480 launches per 4K).
        self.assertEqual(stats.registered, 240)
        self.assertEqual(stats.dense_registered, 160)
        self.assertEqual(stats.moe_registered, 80)
        self.assertEqual(stats.prepare_skips, 0)
        self.assertIsNone(stats.skip_reason)

        # Verify ABI of fm_gate_direct matches fm_gate.
        self.assertEqual(cdll.fm_gate_direct.argtypes, cdll.fm_gate.argtypes)
        self.assertEqual(cdll.fm_gate_direct.restype, cdll.fm_gate.restype)

        # Two 2048-token chunks = 4K prompt.
        self._run_all_wrapped(wrapped, mr100._PREFILL_TOKENS)
        self._run_all_wrapped(wrapped, mr100._PREFILL_TOKENS)

        self.assertEqual(stats.launched, 480)
        self.assertEqual(stats.dense_launched, 320)
        self.assertEqual(stats.moe_launched, 160)
        self.assertEqual(stats.moe_dispatch_skips, 80)
        self.assertEqual(stats.moe_direct_launched, 80)
        self.assertEqual(stats.fallbacks, 0)

        # No dispatch Triton kernel should have launched at 2048 tokens.
        for idx in fixture["dispatch_indices"].values():
            self.assertEqual(len(raw_programs[idx].launches), 0)

        # fm_gate is never called; fm_gate_direct is called 80 times (40 per chunk).
        gate_calls = [args for name, args in cdll.calls if name == "fm_gate"]
        direct_calls = [args for name, args in cdll.calls if name == "fm_gate_direct"]
        group_calls = [args for name, args in cdll.calls if name == "fm_group"]
        down_calls = [args for name, args in cdll.calls if name == "fm_down"]
        self.assertEqual(len(gate_calls), 0)
        self.assertEqual(len(direct_calls), 80)
        self.assertEqual(len(group_calls), 80)
        self.assertEqual(len(down_calls), 80)

        # Verify exact raw_x pointer selection for every linear and QSA layer in chunk 1.
        expected_raw_x_ptrs: list[int] = []
        values = fixture["values"]
        for layer in sorted(mr100._LINEAR_LAYERS):
            ws_frame = values[layer + 4]
            expected_raw_x_ptrs.append(_WORKSPACE_PTR + ws_frame + mr100._LINEAR_MOE.base_bytes + 2048 * 2 * 57344)
        for _ in sorted(mr100._QSA_LAYERS):
            expected_raw_x_ptrs.append(
                _WORKSPACE_PTR + mr100._QSA_WORKSPACE_FRAME + mr100._QSA_MOE.base_bytes + 2048 * 2 * 57344
            )

        actual_chunk1_x_ptrs = [_ptr_val(args[0]) for args in direct_calls[:40]]
        self.assertEqual(actual_chunk1_x_ptrs, expected_raw_x_ptrs)

        # Verify raw_x_ptr is distinct from expanded gate_x_ptr and matches scratch/stream args.
        for (kind, layer), gate_idx in fixture["gate_indices"].items():
            op = adapter._ops[gate_idx]
            self.assertIsNotNone(op.raw_x_ptr)
            self.assertNotEqual(op.raw_x_ptr.value, op.x_ptr.value)
            if kind == "linear":
                ws_frame = values[layer + 4]
                expected_base = _WORKSPACE_PTR + ws_frame + mr100._LINEAR_MOE.base_bytes
            else:
                expected_base = _WORKSPACE_PTR + mr100._QSA_WORKSPACE_FRAME + mr100._QSA_MOE.base_bytes
            self.assertEqual(op.raw_x_ptr.value, expected_base + 2048 * 2 * 57344)
        for args in direct_calls:
            self.assertEqual(_ptr_val(args[3]), _SCRATCH_PTR)
            self.assertEqual(_ptr_val(args[5]), _STREAM_HANDLE)

    def test_direct_mode_minimal_single_binding_specs(self) -> None:
        fixture = _build_prefill_fixture(minimal_bindings=True)
        cdll = _FakeCDLL(with_direct=True)
        _, stats, raw_programs, wrapped = self._prepare_and_wrap(fixture, cdll=cdll)
        self._run_all_wrapped(wrapped, mr100._PREFILL_TOKENS)

        self.assertEqual(stats.launched, 240)
        self.assertEqual(stats.moe_dispatch_skips, 40)
        self.assertEqual(stats.moe_direct_launched, 40)
        for idx in fixture["dispatch_indices"].values():
            self.assertEqual(len(raw_programs[idx].launches), 0)

    def test_direct_mode_moe_only_dense_disabled(self) -> None:
        fixture = _build_prefill_fixture()
        cdll = _FakeCDLL(with_direct=True)
        _, stats, raw_programs, wrapped = self._prepare_and_wrap(fixture, cdll=cdll, dense=False, moe=True)
        self._run_all_wrapped(wrapped, mr100._PREFILL_TOKENS)

        self.assertEqual(stats.registered, 80)
        self.assertEqual(stats.dense_registered, 0)
        self.assertEqual(stats.moe_registered, 80)
        self.assertEqual(stats.launched, 80)
        self.assertEqual(stats.moe_launched, 80)
        self.assertEqual(stats.moe_dispatch_skips, 40)
        self.assertEqual(stats.moe_direct_launched, 40)
        for idx in fixture["dispatch_indices"].values():
            self.assertEqual(len(raw_programs[idx].launches), 0)

    def test_older_library_without_fm_gate_direct_preserves_old_behavior(self) -> None:
        fixture = _build_prefill_fixture()
        cdll = _FakeCDLL(with_direct=False)
        _, stats, raw_programs, wrapped = self._prepare_and_wrap(fixture, cdll=cdll)

        # Dispatch programs are not wrapped when library lacks fm_gate_direct.
        for idx in fixture["dispatch_indices"].values():
            self.assertIs(wrapped[idx], raw_programs[idx])

        self._run_all_wrapped(wrapped, mr100._PREFILL_TOKENS)

        self.assertEqual(stats.registered, 240)
        self.assertEqual(stats.launched, 240)
        self.assertEqual(stats.moe_dispatch_skips, 0)
        self.assertEqual(stats.moe_direct_launched, 0)
        self.assertEqual(stats.prepare_skips, 0)
        for idx in fixture["dispatch_indices"].values():
            self.assertEqual(len(raw_programs[idx].launches), 1)

        gate_calls = [args for name, args in cdll.calls if name == "fm_gate"]
        self.assertEqual(len(gate_calls), 40)
        # First linear gate op uses expanded gate_x_col = 12288.
        expected_expanded_x0 = _WORKSPACE_PTR + 0 + mr100._LINEAR_MOE.base_bytes + 2048 * 2 * 12288
        self.assertEqual(_ptr_val(gate_calls[0][0]), expected_expanded_x0)

    def test_moe_disabled_does_not_skip_dispatch_even_with_direct_library(self) -> None:
        fixture = _build_prefill_fixture()
        cdll = _FakeCDLL(with_direct=True)
        _, stats, raw_programs, wrapped = self._prepare_and_wrap(fixture, cdll=cdll, dense=True, moe=False)

        for idx in fixture["dispatch_indices"].values():
            self.assertIs(wrapped[idx], raw_programs[idx])

        self._run_all_wrapped(wrapped, mr100._PREFILL_TOKENS)

        self.assertEqual(stats.registered, 160)
        self.assertEqual(stats.dense_launched, 160)
        self.assertEqual(stats.moe_launched, 0)
        self.assertEqual(stats.moe_dispatch_skips, 0)
        self.assertEqual(stats.moe_direct_launched, 0)
        for idx in fixture["dispatch_indices"].values():
            self.assertEqual(len(raw_programs[idx].launches), 1)

    def test_warmup_and_unsupported_tokens_fallback_not_shadowed(self) -> None:
        fixture = _build_prefill_fixture()
        cdll = _FakeCDLL(with_direct=True)
        _, stats, raw_programs, wrapped = self._prepare_and_wrap(fixture, cdll=cdll)

        # Warmup / unsupported token shapes and missing token arg must run original dispatch + gate.
        self._run_all_wrapped(wrapped, 1)
        self._run_all_wrapped(wrapped, 64)
        self._run_all_wrapped(wrapped, True)
        self._run_all_wrapped(wrapped)

        self.assertEqual(stats.launched, 0)
        self.assertEqual(stats.moe_dispatch_skips, 0)
        self.assertEqual(stats.moe_direct_launched, 0)
        self.assertEqual(stats.fallbacks, 240 * 4)
        self.assertEqual(len(cdll.calls), 0)
        for idx in fixture["dispatch_indices"].values():
            self.assertEqual(len(raw_programs[idx].launches), 4)
        for idx in fixture["gate_indices"].values():
            self.assertEqual(len(raw_programs[idx].launches), 4)

        # Subsequent 2048-token prefill on the same wrapped runtime activates direct mode.
        self._run_all_wrapped(wrapped, mr100._PREFILL_TOKENS)
        self.assertEqual(stats.launched, 240)
        self.assertEqual(stats.moe_dispatch_skips, 40)
        self.assertEqual(stats.moe_direct_launched, 40)
        for idx in fixture["dispatch_indices"].values():
            self.assertEqual(len(raw_programs[idx].launches), 4)

    def test_dispatch_not_suppressed_if_gate_not_wrapped(self) -> None:
        fixture = _build_prefill_fixture()
        cdll = _FakeCDLL(with_direct=True)
        torch_obj = _FakeTorch()
        with (
            mock.patch.object(mr100, "_torch", return_value=torch_obj),
            mock.patch.object(mr100.ctypes, "CDLL", return_value=cdll),
            mr100.native_prefill(self.lib_path) as stats,
        ):
            adapter = mr100.prepare_native_prefill(
                fixture["runtime"],
                fixture["specs"],
                fixture["arguments"],
                device="cuda:0",
            )
            self.assertIsNotNone(adapter)
            dispatch_idx = fixture["dispatch_indices"][("linear", 0)]
            raw_dispatch = _FakeProgram(dispatch_idx, "flagmega_main_program_57")
            wrapped_dispatch = adapter.wrap(dispatch_idx, raw_dispatch)
            # Gate was never wrapped on this adapter -> must NOT suppress dispatch.
            wrapped_dispatch.launch(mr100._PREFILL_TOKENS)
            self.assertEqual(len(raw_dispatch.launches), 1)
            self.assertEqual(stats.moe_dispatch_skips, 0)

    def test_fm_gate_direct_nonzero_status_raises(self) -> None:
        fixture = _build_prefill_fixture()
        cdll = _FakeCDLL(with_direct=True, fail_rcs={"fm_gate_direct": -7})
        _, stats, _, wrapped = self._prepare_and_wrap(fixture, cdll=cdll)

        gate_idx = fixture["gate_indices"][("linear", 0)]
        with self.assertRaises(RuntimeError):
            wrapped[gate_idx].launch(mr100._PREFILL_TOKENS)
        self.assertEqual(stats.launched, 0)
        self.assertEqual(stats.moe_launched, 0)
        self.assertEqual(stats.moe_direct_launched, 0)

    def _assert_falls_back_to_old_fm_gate(self, fixture: dict[str, object]) -> None:
        cdll = _FakeCDLL(with_direct=True)
        _, stats, raw_programs, wrapped = self._prepare_and_wrap(fixture, cdll=cdll)
        self._run_all_wrapped(wrapped, mr100._PREFILL_TOKENS)

        self.assertEqual(stats.prepare_skips, 0)
        self.assertIsNone(stats.skip_reason)
        self.assertEqual(stats.registered, 240)
        self.assertEqual(stats.launched, 240)
        self.assertEqual(stats.moe_dispatch_skips, 0)
        self.assertEqual(stats.moe_direct_launched, 0)

        direct_calls = [args for name, args in cdll.calls if name == "fm_gate_direct"]
        gate_calls = [args for name, args in cdll.calls if name == "fm_gate"]
        self.assertEqual(len(direct_calls), 0)
        self.assertEqual(len(gate_calls), 40)
        for i, spec in enumerate(fixture["specs"]):
            if spec.get("entry_symbol") in ("flagmega_main_program_57", "flagmega_main_program_168"):
                self.assertEqual(len(raw_programs[i].launches), 1)

    def test_missing_dispatch_program_hash_fails_closed(self) -> None:
        for missing_symbol in ("flagmega_main_program_57", "flagmega_main_program_168"):
            with self.subTest(missing_symbol=missing_symbol):
                fixture = _build_prefill_fixture()
                sources = fixture["runtime"].codegen["program_sources"]
                fixture["runtime"].codegen["program_sources"] = [
                    entry for entry in sources if entry.get("symbol") != missing_symbol
                ]
                self._assert_falls_back_to_old_fm_gate(fixture)

    def test_wrong_or_malformed_dispatch_program_hash_fails_closed(self) -> None:
        mutations = (
            ("wrong_57", "flagmega_main_program_57", "0" * 64),
            ("wrong_168", "flagmega_main_program_168", "f" * 64),
            ("none_57", "flagmega_main_program_57", None),
            ("int_168", "flagmega_main_program_168", 12345),
        )
        for label, target_symbol, bad_digest in mutations:
            with self.subTest(case=label):
                fixture = _build_prefill_fixture()
                for entry in fixture["runtime"].codegen["program_sources"]:
                    if entry.get("symbol") == target_symbol:
                        entry["source_sha256"] = bad_digest
                self._assert_falls_back_to_old_fm_gate(fixture)

        with self.subTest(case="duplicate_conflicting_57"):
            fixture = _build_prefill_fixture()
            fixture["runtime"].codegen["program_sources"].append(
                {"symbol": "flagmega_main_program_57", "source_sha256": "a" * 64}
            )
            # Conflicting digests invalidate the entire manifest, including the legacy native plan.
            with (
                mock.patch.object(mr100, "_torch", return_value=_FakeTorch()),
                mr100.native_prefill(self.lib_path) as stats,
            ):
                plan = mr100.prepare_native_prefill(
                    fixture["runtime"], fixture["specs"], fixture["arguments"], device="cuda:0"
                )
                self.assertIsNone(plan)
                self.assertEqual(stats.skip_reason, "program_source_hash_mismatch")
                self.assertEqual(stats.moe_dispatch_skips, 0)

    def test_non_adjacent_dispatch_and_gate_fails_closed(self) -> None:
        for pair_key in (("linear", 0), ("qsa", 150)):
            with self.subTest(pair_key=pair_key):
                fixture = _build_prefill_fixture()
                specs = fixture["specs"]
                gate_idx = fixture["gate_indices"][pair_key]
                # Insert an inert op between dispatch and gate while keeping total length 3049.
                specs.pop()
                specs.insert(gate_idx, {"entry_symbol": "flagmega_main_program_other", "argument_bindings": []})
                fixture["runtime"].kernels = list(specs)
                self._assert_falls_back_to_old_fm_gate(fixture)

    def test_missing_single_dispatch_pair_fails_closed(self) -> None:
        for pair_key in (("linear", 145), ("qsa", 168)):
            with self.subTest(pair_key=pair_key):
                fixture = _build_prefill_fixture()
                dispatch_idx = fixture["dispatch_indices"][pair_key]
                fixture["specs"][dispatch_idx] = {
                    "entry_symbol": "flagmega_main_program_other",
                    "argument_bindings": [],
                }
                self._assert_falls_back_to_old_fm_gate(fixture)

    def test_stray_extra_dispatch_spec_fails_closed(self) -> None:
        for stray_symbol, layer in (("flagmega_main_program_57", 0), ("flagmega_main_program_168", 150)):
            with self.subTest(stray_symbol=stray_symbol):
                fixture = _build_prefill_fixture()
                fixture["specs"][-1] = {
                    "entry_symbol": stray_symbol,
                    "argument_bindings": _make_bindings(stray_symbol, layer),
                }
                self._assert_falls_back_to_old_fm_gate(fixture)

    def test_wrong_dispatch_symbol_for_gate_kind_fails_closed(self) -> None:
        fixture = _build_prefill_fixture()
        linear_dispatch_idx = fixture["dispatch_indices"][("linear", 0)]
        fixture["specs"][linear_dispatch_idx]["entry_symbol"] = "flagmega_main_program_168"
        self._assert_falls_back_to_old_fm_gate(fixture)

    def test_layer_mismatch_between_dispatch_and_gate_fails_closed(self) -> None:
        fixture = _build_prefill_fixture()
        dispatch_idx = fixture["dispatch_indices"][("linear", 0)]
        fixture["specs"][dispatch_idx]["argument_bindings"][-1]["value"] = 5
        self._assert_falls_back_to_old_fm_gate(fixture)

    def test_binding_mismatch_between_dispatch_and_gate_fails_closed(self) -> None:
        def mutate_ws_root(specs, idx):
            specs[idx]["argument_bindings"][0]["index"] = 20

        def mutate_ws_offset(specs, idx):
            specs[idx]["argument_bindings"][0]["offset"] = 128

        def mutate_missing_tokens_root(specs, idx):
            specs[idx]["argument_bindings"].pop(1)

        def mutate_malformed_bindings(specs, idx):
            specs[idx]["argument_bindings"] = []

        def mutate_non_immediate_last(specs, idx):
            specs[idx]["argument_bindings"][-1]["kind"] = "root"

        def mutate_inconsistent_signature(specs, idx):
            specs[idx]["argument_bindings"].insert(2, {"kind": "immediate", "value": 99})

        def mutate_metadata_mismatch(specs, idx):
            specs[idx]["offset_table_index"] = 999

        cases = (
            ("workspace_root_mismatch", mutate_ws_root),
            ("workspace_offset_mismatch", mutate_ws_offset),
            ("missing_tokens_root", mutate_missing_tokens_root),
            ("malformed_bindings", mutate_malformed_bindings),
            ("non_immediate_last", mutate_non_immediate_last),
            ("inconsistent_signature", mutate_inconsistent_signature),
            ("metadata_mismatch", mutate_metadata_mismatch),
        )
        for name, mutator in cases:
            with self.subTest(case=name):
                fixture = _build_prefill_fixture()
                dispatch_idx = fixture["dispatch_indices"][("linear", 0)]
                mutator(fixture["specs"], dispatch_idx)
                self._assert_falls_back_to_old_fm_gate(fixture)

    def test_raw_x_alignment_and_bounds_guards(self) -> None:
        valid_frame = (0, mr100._QSA_WORKSPACE_FRAME, mr100._QSA_BASE_BYTES)
        valid_buffers = mr100._BufferBounds(
            rdata_ptr=_RDATA_PTR,
            rdata_nbytes=_RDATA_NBYTES,
            workspace_ptr=_WORKSPACE_PTR,
            workspace_nbytes=_WORKSPACE_NBYTES,
        )
        ok_ptr = mr100._resolve_moe_direct_raw_x_ptr(mr100._QSA_MOE, valid_frame, valid_buffers)
        self.assertIsNotNone(ok_ptr)
        expected_offset = mr100._QSA_WORKSPACE_FRAME + mr100._QSA_BASE_BYTES + 2048 * 2 * 57344
        self.assertEqual(ok_ptr.value, _WORKSPACE_PTR + expected_offset)

        # Unaligned workspace_frame (odd byte offset).
        odd_frame = (0, mr100._QSA_WORKSPACE_FRAME + 1, mr100._QSA_BASE_BYTES)
        self.assertIsNone(mr100._resolve_moe_direct_raw_x_ptr(mr100._QSA_MOE, odd_frame, valid_buffers))

        # Unaligned workspace_ptr (odd base pointer).
        odd_ptr_buffers = mr100._BufferBounds(
            rdata_ptr=_RDATA_PTR,
            rdata_nbytes=_RDATA_NBYTES,
            workspace_ptr=_WORKSPACE_PTR + 1,
            workspace_nbytes=_WORKSPACE_NBYTES,
        )
        self.assertIsNone(mr100._resolve_moe_direct_raw_x_ptr(mr100._QSA_MOE, valid_frame, odd_ptr_buffers))

        # Out-of-bounds workspace (1 byte short of raw_x_offset + 8 MiB).
        tight_buffers = mr100._BufferBounds(
            rdata_ptr=_RDATA_PTR,
            rdata_nbytes=_RDATA_NBYTES,
            workspace_ptr=_WORKSPACE_PTR,
            workspace_nbytes=expected_offset + mr100._MOE_RAW_X_BYTES - 1,
        )
        self.assertIsNone(mr100._resolve_moe_direct_raw_x_ptr(mr100._QSA_MOE, valid_frame, tight_buffers))

        # Exact fit succeeds.
        exact_buffers = mr100._BufferBounds(
            rdata_ptr=_RDATA_PTR,
            rdata_nbytes=_RDATA_NBYTES,
            workspace_ptr=_WORKSPACE_PTR,
            workspace_nbytes=expected_offset + mr100._MOE_RAW_X_BYTES,
        )
        self.assertIsNotNone(mr100._resolve_moe_direct_raw_x_ptr(mr100._QSA_MOE, valid_frame, exact_buffers))

        # Negative workspace_frame causing negative offset fails closed.
        neg_frame = (0, -(mr100._QSA_BASE_BYTES + 2048 * 2 * 57344 + 2), mr100._QSA_BASE_BYTES)
        self.assertIsNone(mr100._resolve_moe_direct_raw_x_ptr(mr100._QSA_MOE, neg_frame, valid_buffers))

    def test_raw_x_alias_guards_fail_closed(self) -> None:
        valid_frame = (0, mr100._QSA_WORKSPACE_FRAME, mr100._QSA_BASE_BYTES)
        valid_buffers = mr100._BufferBounds(
            rdata_ptr=_RDATA_PTR,
            rdata_nbytes=_RDATA_NBYTES,
            workspace_ptr=_WORKSPACE_PTR,
            workspace_nbytes=_WORKSPACE_NBYTES,
        )

        # Confirm real specs have raw_x contiguous with ids without overlapping.
        for moe_spec in (mr100._LINEAR_MOE, mr100._QSA_MOE):
            raw_end = moe_spec.base_bytes + 2048 * 2 * mr100._MOE_RAW_X_COL + mr100._MOE_RAW_X_BYTES
            ids_start = moe_spec.base_bytes + 2048 * mr100._MOE_IDS_COL * mr100._INT64_BYTES
            self.assertEqual(raw_end, ids_start)
            self.assertFalse(
                mr100._ranges_overlap(
                    moe_spec.base_bytes + 2048 * 2 * mr100._MOE_RAW_X_COL,
                    mr100._MOE_RAW_X_BYTES,
                    ids_start,
                    mr100._MOE_IDS_BYTES,
                )
            )

        # Overlapping gate_x, gate_y, or down_y fails closed.
        alias_gate_x = mr100._MoeLayerSpec(
            layer_kind=mr100._QSA_MOE.layer_kind,
            base_bytes=mr100._QSA_MOE.base_bytes,
            gate_x_col=mr100._MOE_RAW_X_COL,
            gate_y_col=mr100._QSA_MOE.gate_y_col,
            down_y_col=mr100._QSA_MOE.down_y_col,
            gate_delta=mr100._QSA_MOE.gate_delta,
            up_delta=mr100._QSA_MOE.up_delta,
        )
        self.assertIsNone(mr100._resolve_moe_direct_raw_x_ptr(alias_gate_x, valid_frame, valid_buffers))

        alias_gate_y = mr100._MoeLayerSpec(
            layer_kind=mr100._QSA_MOE.layer_kind,
            base_bytes=mr100._QSA_MOE.base_bytes,
            gate_x_col=mr100._QSA_MOE.gate_x_col,
            gate_y_col=mr100._MOE_RAW_X_COL,
            down_y_col=mr100._QSA_MOE.down_y_col,
            gate_delta=mr100._QSA_MOE.gate_delta,
            up_delta=mr100._QSA_MOE.up_delta,
        )
        self.assertIsNone(mr100._resolve_moe_direct_raw_x_ptr(alias_gate_y, valid_frame, valid_buffers))

        alias_down_y = mr100._MoeLayerSpec(
            layer_kind=mr100._QSA_MOE.layer_kind,
            base_bytes=mr100._QSA_MOE.base_bytes,
            gate_x_col=mr100._QSA_MOE.gate_x_col,
            gate_y_col=mr100._QSA_MOE.gate_y_col,
            down_y_col=mr100._MOE_RAW_X_COL // 2,
            gate_delta=mr100._QSA_MOE.gate_delta,
            up_delta=mr100._QSA_MOE.up_delta,
        )
        self.assertIsNone(mr100._resolve_moe_direct_raw_x_ptr(alias_down_y, valid_frame, valid_buffers))

        # Scratch buffer overlapping raw_x fails closed in full preparation.
        fixture = _build_prefill_fixture()
        overlapping_scratch_ptr = _WORKSPACE_PTR + mr100._LINEAR_MOE.base_bytes + 2048 * 2 * 57344
        cdll = _FakeCDLL(with_direct=True)
        _, stats, raw_programs, wrapped = self._prepare_and_wrap(
            fixture,
            cdll=cdll,
            fake_torch=_FakeTorch(scratch_ptr=overlapping_scratch_ptr),
        )
        self._run_all_wrapped(wrapped, mr100._PREFILL_TOKENS)
        self.assertEqual(stats.moe_dispatch_skips, 0)
        self.assertEqual(stats.moe_direct_launched, 0)
        self.assertEqual(stats.launched, 240)
        for idx in fixture["dispatch_indices"].values():
            self.assertEqual(len(raw_programs[idx].launches), 1)


if __name__ == "__main__":
    unittest.main()
