# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for MR-V100 native prefill planning and dispatch."""

from __future__ import annotations

import ctypes
from pathlib import Path
from types import SimpleNamespace

import pytest

from flagmega.runtime.backends.triton import mr100


def _make_full_specs() -> list[dict[str, object]]:
    specs: list[dict[str, object]] = [{"entry_symbol": "flagmega_main_program_0"}]
    for layers, syms in (
        (sorted(mr100._LINEAR_LAYERS), mr100._EXPECTED_LINEAR_SYMBOLS),
        (sorted(mr100._QSA_LAYERS), mr100._EXPECTED_QSA_SYMBOLS),
    ):
        for layer in layers:
            binding = [{"kind": "immediate", "value": layer}]
            specs.extend({"entry_symbol": sym, "argument_bindings": binding} for sym in syms)
    return specs


def _make_codegen() -> dict[str, object]:
    vals = [4096] * mr100._MIN_OFFSET_TABLE_LEN
    strs = [16] * mr100._MIN_OFFSET_TABLE_LEN
    return {
        "program_sources": [
            {"symbol": sym, "source_sha256": digest}
            for sym, digest in mr100._PROGRAM_SHA256.items()
        ],
        "function_offset_tables": [{"values": vals, "linear_strides": strs}],
        "dynamic_argument_indices": [0, mr100._TOKENS_ROOT_INDEX],
    }


def _plan(
    specs: list[dict[str, object]] | None = None, *, values: list[int] | None = None,
    rdata: int = 1 << 35, workspace: int = 1 << 30, dense: bool = True, moe: bool = True,
):
    vals = [4096] * mr100._MIN_OFFSET_TABLE_LEN if values is None else values
    strs = [16] * mr100._MIN_OFFSET_TABLE_LEN
    bounds = mr100._BufferBounds(0x1000_0000, rdata, 0x2000_0000, workspace)
    cfg = mr100._NativePrefillConfig(Path("fake.so"), dense, moe, mr100.NativePrefillStats())
    target = _make_full_specs() if specs is None else specs
    return mr100._build_op_plan(target, cfg, vals, strs, bounds)


def test_full_spec_and_routing_plan_validation() -> None:
    assert len(mr100._DENSE_SPECS) == 8
    assert all(spec.cfg == 2 for spec in mr100._DENSE_SPECS.values())

    codegen = _make_codegen()
    assert mr100._verify_program_sources(codegen)
    assert mr100._extract_offset_table(codegen) is not None
    assert mr100._extract_token_arg_pos(codegen) == 1
    bad_dyn = {"dynamic_argument_indices": [mr100._RDATA_ROOT_INDEX, mr100._TOKENS_ROOT_INDEX]}
    assert mr100._extract_token_arg_pos(bad_dyn) is None

    specs = _make_full_specs()
    ops = _plan(specs)
    assert ops is not None
    assert len(ops) == len(mr100._EXPECTED_CALLS)
    assert 0 not in ops
    dense_ops = [op for op in ops.values() if isinstance(op, mr100._DenseOp)]
    assert len(dense_ops) == 160
    assert all(op.cfg == 2 for op in dense_ops)
    assert sum(isinstance(op, mr100._MoeGateOp) for op in ops.values()) == 40
    assert sum(isinstance(op, mr100._MoeDownOp) for op in ops.values()) == 40

    assert len(_plan(specs, moe=False) or {}) == 160
    assert len(_plan(specs, dense=False) or {}) == 80
    swapped = list(specs)
    swapped[5], swapped[6] = swapped[6], swapped[5]
    assert _plan(swapped) is None


def test_bounds_and_alignment_checks() -> None:
    assert mr100._check_bounds(16, 32, 48, 8)
    for bad_case in ((-8, 16, 64, 8), (16, 0, 64, 8), (40, 32, 64, 8), (10, 16, 64, 8)):
        assert not mr100._check_bounds(*bad_case)
    assert _plan(rdata=1 << 30) is None
    assert _plan(workspace=1 << 20) is None
    unaligned = [4096] * mr100._MIN_OFFSET_TABLE_LEN
    unaligned[4] = 2
    assert _plan(values=unaligned) is None


def test_missing_and_mismatched_hashes() -> None:
    sources = list(_make_codegen()["program_sources"])
    assert not mr100._verify_program_sources({"program_sources": sources[:-1]})
    bad = list(sources)
    bad[0] = {"symbol": bad[0]["symbol"], "source_sha256": "0" * 64}
    assert not mr100._verify_program_sources({"program_sources": bad})
    conflict = [*sources, {"symbol": sources[0]["symbol"], "source_sha256": "f" * 64}]
    assert not mr100._verify_program_sources({"program_sources": conflict})


def test_duplicate_and_missing_calls() -> None:
    specs = _make_full_specs()
    assert _plan([*specs, specs[1]]) is None
    assert _plan(specs[:-1]) is None


def test_fallback_for_non_2048_and_native_dispatch() -> None:
    calls: list[tuple[str, tuple[object, ...]]] = []

    def _rec(name: str):
        def _fn(*args: object) -> int:
            calls.append((name, args))
            return 0

        return _fn

    lib = mr100._NativeLibrary(None, _rec("dense"), _rec("group"), _rec("gate"), _rec("down"))
    ops = _plan()
    assert ops is not None
    stats = mr100.NativePrefillStats()
    pinned = mr100._PinnedBuffers(None, None, None, ctypes.c_void_p(0x3000))
    adapter = mr100._Mr100NativePrefillAdapter(
        torch=None, device=None, library=lib, stats=stats, token_arg_pos=1, pinned=pinned, ops=ops
    )
    fb_calls: list[tuple[tuple[object, ...], object]] = []
    wrapped = SimpleNamespace(launch=lambda *a, stream=None, **_kw: fb_calls.append((a, stream)))
    dense_peer, gate_peer, down_peer = (adapter.wrap(i, wrapped) for i in (1, 5, 6))
    assert adapter.wrap(0, wrapped) is wrapped

    for bad_args in ((0, 1024), (0, True), (0,)):
        dense_peer.launch(*bad_args, stream=77)
    assert (len(fb_calls), stats.fallbacks, stats.launched) == (3, 3, 0)

    for peer in (dense_peer, gate_peer, down_peer):
        peer.launch(0, 2048, stream=77)
    assert [name for name, _ in calls] == ["dense", "group", "gate", "down"]
    assert calls[0][1][0] == 2
    assert (stats.dense_launched, stats.moe_launched, stats.launched) == (1, 2, 3)


def test_opt_in_context_default(tmp_path: Path) -> None:
    runtime = SimpleNamespace(manifest={"platform": mr100._EXPECTED_PLATFORM})
    assert mr100._ACTIVE_CONFIG.get() is None
    assert mr100.prepare_native_prefill(runtime, [], [], device="cpu") is None
    with pytest.raises(FileNotFoundError):
        mr100.native_prefill(tmp_path / "missing.so").__enter__()

    lib_file = tmp_path / "libmr100.so"
    lib_file.write_bytes(b"")
    with pytest.raises(TypeError):
        mr100.native_prefill(lib_file, dense=1).__enter__()  # type: ignore[arg-type]
    with mr100.native_prefill(lib_file) as stats:
        cfg = mr100._ACTIVE_CONFIG.get()
        assert cfg is not None
        assert (cfg.dense, cfg.moe, stats.registered) == (True, True, 0)
        assert mr100.prepare_native_prefill(runtime, [], [], device="cpu") is None
    assert mr100._ACTIVE_CONFIG.get() is None
