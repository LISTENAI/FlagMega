# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks verifying all 14 MR100 MMA libraries are generated from FlagMega Jinja templates."""

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import jinja2
import pytest

_ROOT = Path(__file__).resolve().parents[2]
_EXAMPLE = _ROOT / "examples/04-qwen4-35b-a3b/iluvatar-mr100-w4a16"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

_EXPECTED_EXPORTS: dict[str, tuple[str, ...]] = {
    "dense_mma": ("fm_dense", "fm_hcdown", "fm_extra", "fm_unpack_tiled16_inplace"),
    "moe_mma": ("fm_group", "fm_gate", "fm_gate_direct", "fm_down", "fm_down_bf16", "fm_pack_q4_0"),
    "compact_gemv_mma": ("q4_compact_gemv", "q4_compact_gemv_b2", "q4_bf16_gemv_mma", "q4_compact_verify"),
    "shared_mma": ("fm_shared_gate", "fm_shared_down"),
    "decmoe_packed": (
        "fm_dec_gate",
        "fm_dec_down",
        "fm_dec_down_sum",
        "fm_dec_gate_b2",
        "fm_dec_down_sum_b2",
        "fm_dec_down_sum_fp32",
        "fm_dec_down_sum_b2_fp32",
        "fm_dec_shared_down_b2",
        "fm_pack_q4_0_inplace",
    ),
    "qsa_prefill_mma": ("q4_qsa_required_scratch_bytes", "q4_qsa_launch_scratch_8h"),
    "score_flash": ("q4_score_flash",),
    "gdn_prefill_mma": ("q4_gdn_scratch_bytes", "q4_gdn_prefill_dev_offsets"),
    "prefill_turbo": (
        "fm_pf_embedding",
        "fm_pf_kv_write",
        "fm_pf_gdn_conv",
        "fm_pf_router_mma",
        "fm_pf_qsa_indices",
        "fm_pf_qsa_slice_q",
        "fm_pf_moe_routed_sum_bf16",
        "fm_pf_shared_gate_copy",
        "fm_pf_moe_combine_hc_add",
    ),
    "decfuse_mma": (
        "q4_df_hc_rmsnorm",
        "q4_df_hc_rmsnorm_b2",
        "q4_df_hc_post_add_norm",
        "q4_df_hc_post_add_norm_b2",
        "q4_df_moe_shared_gate_copy_b2",
        "q4_df_moe_combine_hc_add_b2",
        "q4_df_dec_gdn_conv_b2",
        "q4_df_dec_kv_write_b2",
        "q4_df_qsa_idx_q_norm_rope_b2",
        "q4_df_qsa_k_norm_rope_write_b2",
        "q4_df_qsa_q_slice_norm_rope_b2",
        "q4_df_qsa_gate_mul_b2",
        "q4_df_uses_rowmajor_hc",
        "q4_df_hc_up_mix4_b2",
        "q4_df_hcdown_w8_b2",
    ),
    "decfast_mma": (
        "q4_argmax_f32",
        "q4_router_gemv_f32",
        "q4_router_gemv_f32_b2",
        "q4_router_topk8",
        "q4_router_topk8_b2",
        "q4_qsa_idx_score",
        "q4_qsa_idx_score_b2",
    ),
    "hc_prefill_mma": ("q4_hc_group_rmsnorm", "q4_hc_sigmoid_mix4", "q4_hc_sigmoid_mix4_dual"),
    "decgdn": ("q4_decgdn_scratch_bytes_for_cfg", "q4_decgdn_decode", "q4_decgdn_decode_b2"),
    "rope": ("fm_rope",),
}


@pytest.fixture
def mma_builder():
    spec = importlib.util.spec_from_file_location("build_mr100_mma", _EXAMPLE / "build_mr100_mma.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_all_mma_templates_render_deterministically(mma_builder):
    assert mma_builder.default_repo_root() == _ROOT
    assert len(mma_builder.MMA_TEMPLATE_SPECS) == 14
    for spec in mma_builder.MMA_TEMPLATE_SPECS:
        tpl_path = _ROOT / spec.template_rel
        assert tpl_path.is_file(), f"Missing Jinja template: {tpl_path}"
        assert tpl_path.name.endswith(".cu.jinja")
        assert "src/flagmega/codegen/triton/kernels/" in str(spec.template_rel)
        assert "/platforms/iluvatar/mr100/" in spec.template_rel.as_posix()
        code = mma_builder.render_mma_target(_ROOT, spec)
        assert code == mma_builder.render_mma_target(_ROOT, spec)
        assert "{{" not in code and "{%" not in code
        assert str(_ROOT) not in code
        assert 'extern "C"' in code, f"{spec.name} missing extern C block"
        for sym in _EXPECTED_EXPORTS[spec.name]:
            pattern = re.compile(rf"\b{re.escape(sym)}\s*\(")
            assert pattern.search(code), f"{spec.name} missing exported function definition {sym}(...)"


def test_build_reuse_is_bound_to_inputs(mma_builder, tmp_path):
    spec = mma_builder.MMA_TEMPLATE_SPECS[0]
    src = mma_builder.render_mma_target(_ROOT, spec)
    so_path = tmp_path / spec.so_name
    so_path.write_bytes(b"fake-elf-binary-v1")
    flags = ("clang++", "-O3")
    rec = mma_builder.compute_build_input_record(
        _ROOT, spec, src, compiler_flags=flags, compiler_version="clang 19.0"
    )
    manifest = {
        "schema": mma_builder.BUILD_INPUTS_SCHEMA,
        "targets": {spec.name: {**rec, "so_sha256": mma_builder.sha256_file(so_path)}},
    }
    assert mma_builder.can_reuse_built_library(tmp_path, rec, manifest) is True
    for key, bad_val in (
        ("template_sha256", "0" * 64),
        ("context_sha256", "0" * 64),
        ("rendered_cu_sha256", "0" * 64),
        ("compiler_flags", ["clang++", "-O2"]),
        ("compiler_version", "clang 20.0"),
    ):
        assert mma_builder.can_reuse_built_library(tmp_path, dict(rec, **{key: bad_val}), manifest) is False
    so_path.write_bytes(b"corrupted-same-size!")
    assert mma_builder.can_reuse_built_library(tmp_path, rec, manifest) is False
    # Corrupt build_inputs.json must raise RuntimeError rather than silently reusing
    bad_manifest = tmp_path / "build_inputs.json"
    bad_manifest.write_text("{not-json", encoding="utf-8")
    with pytest.raises(RuntimeError):
        mma_builder.load_build_manifest(bad_manifest)


def test_no_raw_handwritten_cu_assets():
    for rel in (
        "src/flagmega/codegen/triton/assets/cuda/iluvatar/ivcore11/mma",
        "src/flagmega/codegen/triton/assets/cuda/iluvatar/ivcore11/groups",
    ):
        asset_dir = _ROOT / rel
        assert not asset_dir.exists(), f"Raw non-Jinja CUDA asset directory should not exist: {asset_dir}"


def test_strict_undefined_rejects_empty_context(mma_builder):
    for spec in mma_builder.MMA_TEMPLATE_SPECS:
        with pytest.raises(jinja2.UndefinedError):
            mma_builder.render_template_file(_ROOT / spec.template_rel, {})


@pytest.mark.parametrize(
    ("name", "key", "bad_value"),
    [
        ("dense_mma", "m_total", 1024),
        ("moe_mma", "num_experts", 128),
        ("compact_gemv_mma", "group_size", 64),
        ("shared_mma", "m_prefill", 512),
        ("decmoe_packed", "q4_bytes", 16),
        ("qsa_prefill_mma", "head_dim", 128),
        ("score_flash", "splits", 16),
        ("gdn_prefill_mma", "chunk_size", 32),
        ("prefill_turbo", "vocab_size", 32000),
        ("decfuse_mma", "wave_size", 32),
        ("decfast_mma", "wave_size", 32),
        ("hc_prefill_mma", "num_streams", 2),
        ("decgdn", "num_value_heads", 16),
        ("rope", "rotary_dim", 32),
    ],
)
def test_reject_invalid_mma_contract(mma_builder, name, key, bad_value):
    spec = next(s for s in mma_builder.MMA_TEMPLATE_SPECS if s.name == name)
    bad_ctx = dict(mma_builder.MMA_CONTEXTS[name])
    bad_ctx[key] = bad_value
    with pytest.raises(ValueError):
        mma_builder.render_mma_target(_ROOT, spec, bad_ctx)


def test_native_prefill_explicit_numerical_contract_and_incomplete_bundle(tmp_path):
    from flagmega.runtime.backends.triton.mr100 import native_prefill
    from flagmega.runtime.backends.triton.mr100_groups import create_extra_groups

    for fname in ("tuned.so", "dense_mma.so", "moe_mma.so", "prefill_turbo.so"):
        (tmp_path / fname).write_bytes(b"placeholder")

    with native_prefill(tmp_path / "tuned.so", mma=False) as st_default:
        assert st_default.numerical_contract == "qwen4-gguf-w4a16-g32"

    # Without extra_libs_dir (prefill_turbo adapter inactive), MMA must keep strict FP32 contract
    with native_prefill(tmp_path / "tuned.so", mma=True, bf16_routed_moe=True) as st_no_extra:
        assert st_no_extra.numerical_contract == "qwen4-gguf-w4a16-g32"

    with native_prefill(tmp_path / "tuned.so", mma=True, bf16_routed_moe=False) as st_strict:
        assert st_strict.numerical_contract == "qwen4-gguf-w4a16-g32"

    # Incomplete MMA bundle directory must fail fast with FileNotFoundError
    with pytest.raises(FileNotFoundError):
        create_extra_groups(tmp_path, mma=True)

    with pytest.raises(TypeError):
        with native_prefill(tmp_path / "tuned.so", bf16_routed_moe="yes"):  # type: ignore[arg-type]
            pass


def test_run_py_preserves_default_tuned_signature(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("mr100_run_script", _EXAMPLE / "run.py")
    run_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_mod)

    tuned_lib = tmp_path / "tuned.so"
    tuned_lib.write_bytes(b"so")
    artifact_dir = tmp_path / "artifact"
    artifact_dir.mkdir()
    (artifact_dir / "artifact.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(run_mod, "_sha256_file", lambda _p: run_mod._MR100_ARTIFACT_SHA256)

    recorded: list[tuple[tuple, dict]] = []
    import flagmega.runtime.backends.triton.mr100 as mr100_mod

    def _fake_native(*pos, **kw):
        recorded.append((pos, kw))
        return "sentinel-ctx"

    monkeypatch.setattr(mr100_mod, "native_prefill", _fake_native)
    args = argparse.Namespace(
        mr100_tuned_lib=tuned_lib,
        mr100_prefill_lib=None,
        mr100_extra_libs_dir=None,
        mr100_mma=False,
        mr100_strict_fp32_moe=False,
        fixture_cpu=None,
        artifact=artifact_dir,
    )
    assert run_mod._native_prefill_context(args) == "sentinel-ctx"
    assert recorded == [((tuned_lib,), {"qsa_decode": True, "hc_decode": True, "attention": True})]


def test_batched_decode_graph_key():
    from flagmega.runtime.backends.triton.mr100_adapters.batched_decode import MR100BatchedDecodeRunner

    class _FakeTensor:
        def __init__(self, base):
            self._base = base

        def data_ptr(self):
            return self._base

    # Verify buffer-pointer graph key distinguishes mixed odd/even history states
    runner = object.__new__(MR100BatchedDecodeRunner)
    runner.logits0 = _FakeTensor(0x300000)
    runner.logits1 = _FakeTensor(0x310000)
    s0_even = argparse.Namespace(history=(_FakeTensor(0x10),))
    s0_odd = argparse.Namespace(history=(_FakeTensor(0x20),))
    s1_even = argparse.Namespace(history=(_FakeTensor(0x30),))
    s1_odd = argparse.Namespace(history=(_FakeTensor(0x40),))
    in0, in1, nt0, nt1 = _FakeTensor(0x400), _FakeTensor(0x500), _FakeTensor(0x600), _FakeTensor(0x700)
    k_ee = runner._graph_key(s0_even, s1_even, in0, in1, nt0, nt1)
    k_eo = runner._graph_key(s0_even, s1_odd, in0, in1, nt0, nt1)
    k_oo = runner._graph_key(s0_odd, s1_odd, in0, in1, nt0, nt1)
    assert len({k_ee, k_eo, k_oo}) == 3


def test_compact_w8a16_meta_and_sha256_validation(tmp_path: Path):
    from flagmega.runtime.backends.triton.mr100_adapters.compact_gemv import _load_and_validate_compact_meta

    bin_path = tmp_path / "compact_w8a16.bin"
    meta_path = tmp_path / "compact_w8a16.json"
    payload = b"\x01\x02\x03\x04" * 16
    bin_path.write_bytes(payload)
    good_sha = hashlib.sha256(payload).hexdigest()

    meta_path.write_text(
        json.dumps({"schema": "flagmega_mr100_compact_w8a16_v1", "total_bytes": len(payload), "bin_sha256": good_sha}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="artifact_sha256 mismatch"):
        _load_and_validate_compact_meta(meta_path, bin_path)
    from flagmega.runtime.backends.triton.mr100_adapters.bindings import ARTIFACT_SHA256

    meta = json.loads(meta_path.read_text())
    meta["artifact_sha256"] = ARTIFACT_SHA256
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="quantization"):
        _load_and_validate_compact_meta(meta_path, bin_path)
    meta["quantization"] = "w8a16_g128"
    meta_path.write_text(json.dumps(meta))
    loaded = _load_and_validate_compact_meta(meta_path, bin_path)
    meta["quantization"] = "q4_k_m"
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="quantization"):
        _load_and_validate_compact_meta(meta_path, bin_path)
    del meta["quantization"]
    del meta["bin_sha256"]
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Invalid bin_sha256"):
        _load_and_validate_compact_meta(meta_path, bin_path)
    assert loaded["bin_sha256"] == good_sha

    meta_path.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid compact_w8a16 metadata JSON"):
        _load_and_validate_compact_meta(meta_path, bin_path)

    meta_path.write_text(
        json.dumps({"schema": "wrong", "total_bytes": len(payload), "bin_sha256": good_sha}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Unsupported compact_w8a16 schema"):
        _load_and_validate_compact_meta(meta_path, bin_path)

    meta_path.write_text(
        json.dumps({"schema": "flagmega_mr100_compact_w8a16_v1", "total_bytes": len(payload) + 4}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="size mismatch"):
        _load_and_validate_compact_meta(meta_path, bin_path)

    meta_path.write_text(
        json.dumps(
            {"schema": "flagmega_mr100_compact_w8a16_v1", "total_bytes": len(payload), "bin_sha256": "0" * 64}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _load_and_validate_compact_meta(meta_path, bin_path)


def test_run_b2_input_guards(tmp_path: Path):
    run_b2_mod = _load_module("mr100_run_b2_guard_test", _EXAMPLE / "run_b2.py")
    artifact = tmp_path / "art"
    artifact.mkdir()
    lib_dir = tmp_path / "libs"
    lib_dir.mkdir()
    ids0 = tmp_path / "ids0.txt"
    ids1 = tmp_path / "ids1.txt"
    ids0.write_text("1 2 3\n", encoding="utf-8")
    ids1.write_text("4 5 6\n", encoding="utf-8")
    args = argparse.Namespace(artifact=artifact, lib_dir=lib_dir, ids_0=ids0, ids_1=ids1)

    with pytest.raises(FileNotFoundError, match="Missing artifact manifest"):
        run_b2_mod._validate_b2_inputs(args)

    (artifact / "artifact.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported artifact.json SHA256"):
        run_b2_mod._validate_b2_inputs(args)


def test_pack_compact_w8a16_rejects_overlap_and_accepts_artifact_flag(tmp_path: Path):
    pack_mod = _load_module("mr100_pack_guard_test", _EXAMPLE / "pack_compact_w8a16.py")
    model_dir = tmp_path / "model"
    art_dir = tmp_path / "artifact"
    model_dir.mkdir()
    art_dir.mkdir()
    with pytest.raises(ValueError, match="must not overlap"):
        pack_mod._check_non_overlapping(art_dir / "nested", (model_dir, art_dir))


def test_mr100_benchmark_figure_reproducible_lf_provenance():
    from flagmega.optimize.render.workspace import render, validate

    render_mod = _load_module("mr100_render_fig_test", _EXAMPLE / "figures" / "render_figures.py")
    bench = json.loads((_EXAMPLE / "benchmark" / "mr100-qwen4-w4a16-bench.json").read_text(encoding="utf-8"))
    src = render_mod.build_decode_figure_source(bench)
    src_path = _EXAMPLE / "figures" / "sources" / "mr100-qwen4-throughput.json"
    assert json.loads(src_path.read_text(encoding="utf-8")) == src
    validate(src, src_path)
    expected_svg = render(src).replace("\r\n", "\n")
    actual_svg = (_EXAMPLE / "figures" / "mr100-qwen4-throughput.svg").read_bytes()
    assert b"\r\n" not in actual_svg
    assert actual_svg.decode("utf-8") == expected_svg


def test_compact_projection_ranges_checked_before_native_load():
    from flagmega.runtime.backends.triton.mr100_adapters.compact_gemv import _validate_compact_layout

    entries = []
    cursor = 0
    for eid, count, k, n in ((13, 30, 2048, 12288), (21, 30, 4096, 2048), (103, 10, 2048, 8192), (116, 10, 4096, 2048)):
        for layer in range(count):
            entries.append({
                "entry_id": eid, "layer_id": layer, "K": k, "N": n, "rdata_off": 0,
                "q_off": cursor, "q_nbytes": k * n, "s_off": cursor + k * n, "s_nbytes": k * n // 64,
            })
            cursor += k * n + k * n // 64
    meta = {"entries": entries, "num_entries": len(entries), "total_bytes": cursor}
    _validate_compact_layout(meta)
    for field, bad in (("s_off", cursor), ("q_off", -1), ("q_nbytes", 0), ("layer_id", 0)):
        original = entries[-1][field]
        entries[-1][field] = bad
        with pytest.raises(ValueError):
            _validate_compact_layout(meta)
        entries[-1][field] = original


@pytest.mark.parametrize(
    ("option", "requires"),
    [
        ("mr100_mma", "--mr100-tuned-lib"),
        ("mr100_strict_fp32_moe", "--mr100-mma"),
        ("mr100_extra_libs_dir", "--mr100-tuned-lib"),
    ],
)
def test_native_options_cannot_silently_use_the_default_path(option, requires):
    run = _load_module("mr100_missing_tuned", _EXAMPLE / "run.py")
    args = argparse.Namespace(mr100_prefill_lib=None)
    setattr(args, option, True)
    with pytest.raises(ValueError, match=requires):
        run._native_prefill_context(args)


def test_benchmark_logs_match_published_runs():
    directory = _EXAMPLE / "benchmark"
    summary = json.loads((directory / "mr100-qwen4-w4a16-bench.json").read_text())
    for case, info in summary["raw_logs"].items():
        raw = (directory / info["path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == info["sha256"]
        records = [json.loads(line) for line in raw.splitlines()]
        for record, published in zip(records, summary["runs"][case], strict=True):
            if case == "b2_pair":
                assert all(record["finite_logits"])
                assert record["tg_tok_s"] == published["tg_tok_s"]
                assert len(record["decode_step_ms"]) == 1023
                assert record["stats"]["eager_steps"] == 0
                assert record["stats"]["graph_replays"] == 1023 * (record["run"] + 1)
                for index, standalone in enumerate(("b1_4096", "b1_reading32")):
                    ids = record[f"tokens_{index}"]
                    assert len(ids) == 1024
                    assert hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest() == record[f"sha_{index}"]
                    assert record[f"sha_{index}"] == summary["runs"][standalone][0]["sha256"]
                continue
            assert record["finite_logits"]
            assert len(record["prompt_tokens"]) == 4096
            assert len(record["decode_step_ms"]) == published["decode_tokens"]
            assert record["decode_tokens_per_second"] == published["decode_tokens_per_second"]
            encoded = ",".join(map(str, record["token_ids"])).encode()
            assert hashlib.sha256(encoded).hexdigest() == published["sha256"]


@pytest.mark.parametrize("field", ["convolution", "index", "recurrent"])
def test_b2_rejects_shared_state(field):
    from types import SimpleNamespace

    import torch

    from flagmega.runtime.backends.triton.mr100_adapters.batched_decode import MR100BatchedDecodeRunner

    def state():
        return SimpleNamespace(
            gdn=SimpleNamespace(recurrent=torch.empty(1), convolution=torch.empty(1)),
            paged=SimpleNamespace(kv_caches=torch.empty(1)),
            index=SimpleNamespace(kv_caches=torch.empty(1)),
        )

    runner = object.__new__(MR100BatchedDecodeRunner)
    runner._torch = torch
    runner._ws0_ptr, runner._ws1_ptr, runner._qsa_ws0 = 1, 2, None
    runner.state0, runner.state1 = state(), state()
    runner.logits0, runner.logits1 = torch.empty(1), torch.empty(1)
    runner.token0, runner.token1 = torch.empty(1), torch.empty(1)
    runner.input_ids0, runner.input_ids1 = torch.empty(1), torch.empty(1)
    runner._verify_isolated_buffers()
    if field == "index":
        runner.state1.index.kv_caches = runner.state0.index.kv_caches
    else:
        setattr(runner.state1.gdn, field, getattr(runner.state0.gdn, field))
    with pytest.raises(RuntimeError, match=field):
        runner._verify_isolated_buffers()


@pytest.mark.parametrize("failure", ["pack", "missing_moe", "factory"])
def test_mma_prepare_aborts_and_uninstalls(monkeypatch, failure):
    from unittest.mock import Mock

    from flagmega.runtime.backends.triton import mr100_groups as groups

    bundle = object.__new__(groups.Mr100ExtraGroups)
    bundle.inplace_fl_packed = True
    bundle._adapter_refs = []
    bundle._libs = dict.fromkeys(("score", "gemv", "moe", "decgdn"), ())
    bundle._gemv_selected = bundle._moe_selected = {}
    bundle.use_score_flash = False
    bundle.stats = Mock()
    adapter = Mock(_uninstalled=False)
    pack = Mock(return_value=False)
    monkeypatch.setattr(bundle, "ensure_inplace_fl_packed", pack)
    monkeypatch.setattr(groups.score49, "_prepare_score_adapter", Mock(return_value=adapter))
    monkeypatch.setattr(groups.gemv61, "_prepare_gemv_adapter", Mock(return_value=None))
    moe = Mock(return_value=None if failure == "missing_moe" else Mock(_uninstalled=False))
    monkeypatch.setattr(groups.moe57, "_prepare_moe_adapter", moe)
    gdn = Mock(return_value=None, side_effect=RuntimeError("factory") if failure == "factory" else None)
    monkeypatch.setattr(groups.dg68, "_prepare_decgdn_adapter", gdn)
    message = {"pack": "could not pack", "missing_moe": "MoE", "factory": "factory"}[failure]
    with pytest.raises(RuntimeError, match=message):
        bundle.prepare(None, [{}] * groups.QSA_DECODE_KERNEL_COUNT, (), device="cpu")
    assert pack.call_count == int(failure == "pack")
    adapter.uninstall.assert_called_once()
    if moe.return_value is not None:
        moe.return_value.uninstall.assert_called_once()
    assert not bundle._adapter_refs


def test_b2_reference_requires_exact_tokens(tmp_path):
    mod = _load_module("mr100_ref_test", _EXAMPLE / "run_b2.py")
    ref = tmp_path / "prompt-1.json"
    with pytest.raises(FileNotFoundError):
        mod._load_reference(ref, 2)
    ref.write_text('{"output_ids":[4,5]}', encoding="utf-8")
    expected = mod._load_reference(ref, 2)
    assert mod._check_reference(0, [4, 5], expected) == 2
    with pytest.raises(ValueError, match="length"):
        mod._load_reference(ref, 3)
    for tokens in ([4], [4, 6], [4, 5, 6]):
        with pytest.raises(ValueError, match="sequence 0"):
            mod._check_reference(0, tokens, expected)


def test_b2_output_protects_inputs(tmp_path):
    mod = _load_module("mr100_output_test", _EXAMPLE / "run_b2.py")
    art, lib = tmp_path / "art", tmp_path / "lib"
    art.mkdir()
    lib.mkdir()
    ids = tmp_path / "prompt.jsonl"
    ids.write_text("1 2", encoding="utf-8")
    alias = tmp_path / "alias.jsonl"
    alias.symlink_to(ids)
    args = argparse.Namespace(artifact=art, lib_dir=lib, ids_0=ids, ids_1=ids, ref_dir=None, tokenizer=None)
    for dest in (ids, alias, art / "artifact.json", lib / "tuned.so", lib / "compact_w8a16.bin"):
        args.jsonl_out = dest
        with pytest.raises(ValueError):
            mod._validate_output(args)
    args.jsonl_out = lib / "result.jsonl"
    mod._validate_output(args)
    assert ids.read_text(encoding="utf-8") == "1 2"


def test_mma_no_packed_prefill_without_projection(monkeypatch):
    from unittest.mock import Mock

    from flagmega.runtime.backends.triton import mr100

    config = Mock(dense=True, moe=True, qsa_decode=False, hc_decode=False)
    config.extra_groups.inplace_fl_packed = True
    monkeypatch.setattr(mr100, "_ACTIVE_CONFIG", Mock(get=lambda: config))
    monkeypatch.setattr(mr100, "_prepare_projections", lambda *args: None)
    with pytest.raises(RuntimeError, match="MoE projection"):
        mr100.prepare_native_prefill(None, [{}] * mr100._EXPECTED_KERNEL_COUNT, (), device="cpu")
    config.extra_groups.prepare.assert_not_called()


def test_mma_partial_pack_marks_weights_corrupt(monkeypatch):
    from unittest.mock import Mock

    from flagmega.runtime.backends.triton import mr100_groups as groups

    bundle = object.__new__(groups.Mr100ExtraGroups)
    bundle.inplace_fl_packed = True
    bundle._pack_inplace_fn = Mock(side_effect=[0, 1])
    data = Mock()
    data.numel.return_value = 1 << 30
    data.element_size.return_value = 1
    data.data_ptr.return_value = 4096
    torch = Mock()
    torch.cuda.current_stream.return_value.cuda_stream = 1
    torch.empty.return_value.data_ptr.return_value = 8192
    monkeypatch.setattr(groups, "_validate_rdata_for_inplace", lambda *args: (torch, None, data, False))
    monkeypatch.setattr(groups, "_extract_frame_bases", lambda *args: ([0], []))
    monkeypatch.setattr(groups, "_RDATA_FL_PACKED_STATE", {})
    with pytest.raises(RuntimeError, match="fm_pack_q4_0_inplace failed"):
        bundle.ensure_inplace_fl_packed(None, groups.QSA_DECODE_KERNEL_COUNT, (), None)
    assert groups._RDATA_FL_PACKED_STATE[groups._rdata_key(data)] == "corrupt"


@pytest.mark.parametrize("length", [2, 2047, 2048, 2050, 4096])
def test_mma_prefill_uses_decode_for_partial_chunks(length):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch

    from flagmega.runtime.backends.triton import mr100
    from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime

    model = SimpleNamespace(max_prefill_tokens=2048, _decode=SimpleNamespace(required_prefill_chunk_size=2048))
    tokens = torch.arange(length)
    split = HostStagedMultiBucketRuntime._prefill_chunks
    chunks = split(model, tokens)
    assert [len(chunk) for chunk in chunks] == [2048] * (length // 2048) + [1] * (length % 2048)
    assert torch.equal(torch.cat(chunks), tokens)
    model._decode.required_prefill_chunk_size = None
    assert [len(chunk) for chunk in split(model, tokens)] == [len(chunk) for chunk in tokens.split(2048)]

    adapter, original = Mock(token_arg_pos=0, packed_weights=True), Mock()
    peer = mr100._NativeLaunchPeer(original, adapter, object())
    if length == 2048:
        peer.launch(length)
        adapter.launch_op.assert_called_once()
    else:
        with pytest.raises(RuntimeError, match="full prefill chunk"):
            peer.launch(length)
        adapter.launch_op.assert_not_called()
    original.launch.assert_not_called()


@pytest.mark.parametrize("strict", [True, False])
def test_mma_route_precision_selects_both_decode_symbols(monkeypatch, strict):
    from unittest.mock import Mock

    from flagmega.runtime.backends.triton.mr100_adapters import batched_decode, moe57

    lib = Mock()
    monkeypatch.setattr(moe57.ctypes, "CDLL", lambda _: lib)
    functions = moe57._load_library(Path("decmoe_packed.so"), strict_routes=strict, require_sum=True)
    suffix = "_fp32" if strict else ""
    assert functions[3] is getattr(lib, "fm_dec_down_sum" + suffix)
    b2 = batched_decode._bind_b2_symbols(lib, lib, lib, lib, lib, lib, functions[4])
    assert b2["moe_down_sum_b2"] is getattr(lib, "fm_dec_down_sum_b2" + suffix)
    if strict:
        del lib.fm_dec_down_sum_fp32
        with pytest.raises(AttributeError):
            moe57._load_library(Path("old.so"), strict_routes=True)


def test_mma_bundle_validates_receipts_before_loading(tmp_path, monkeypatch):
    from flagmega.runtime.backends.triton import mr100_groups
    from flagmega.runtime.backends.triton.mr100_adapters import bindings

    targets = {}
    for name in set(mr100_groups.MMA_LIB_FILENAMES.values()):
        path = tmp_path / name
        path.write_bytes(name.encode())
        targets[path.stem] = {"name": path.stem, "so_name": name, "so_sha256": hashlib.sha256(name.encode()).hexdigest()}
    for name in ("compact_w8a16.bin", "compact_w8a16.json"):
        (tmp_path / name).touch()
    stamp = tmp_path / "build_inputs.json"
    stamp.write_text(json.dumps({"schema": bindings.BUILD_INPUTS_SCHEMA, "targets": targets}))
    mr100_groups._resolve_bundle_paths(tmp_path, mma=True)
    monkeypatch.setattr(mr100_groups.ctypes, "CDLL", lambda *_: pytest.fail("loaded an unchecked library"))
    (tmp_path / "rope.so").write_bytes(b"bad-lib")
    with pytest.raises(ValueError, match="rope.so"):
        mr100_groups.create_extra_groups(tmp_path, mma=True)
    tuned = tmp_path / "tuned.so"
    tuned.write_bytes(b"tuned")
    (tmp_path / "tuned.so.json").write_text(json.dumps({
        "name": tuned.name, "target": "iluvatar-mr100", "sha256": hashlib.sha256(b"tuned").hexdigest(),
    }))
    bindings.validate_tuned_library(tuned)
    tuned.write_bytes(b"stale")
    with pytest.raises(ValueError, match="does not match"):
        bindings.validate_tuned_library(tuned)


def test_b2_accepts_standalone_logs_and_catalog_has_no_unmatched_baseline(tmp_path):
    mod = _load_module("mr100_tracked_refs", _EXAMPLE / "run_b2.py")
    for name in ("4096", "reading32"):
        ref = tmp_path / f"{name}-1.json"
        ref.write_text((_EXAMPLE / "benchmark" / f"b1_{name}.jsonl").read_text().splitlines()[0])
        assert mod._load_reference(ref, 1024) == json.loads(ref.read_text())["token_ids"]
    assert json.loads((_EXAMPLE / "model.json").read_text())["performance"]["baseline"] is None
