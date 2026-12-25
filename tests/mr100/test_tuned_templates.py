# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for the ivcore11 template build contract."""

import importlib.util
import subprocess
from pathlib import Path

import jinja2
import pytest

_ROOT = Path(__file__).resolve().parents[2]
_EXAMPLE = _ROOT / "examples/04-qwen4-35b-a3b/iluvatar-mr100-w4a16"


@pytest.fixture
def renderer():
    spec = importlib.util.spec_from_file_location("render_mr100", _EXAMPLE / "render_mr100.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_explicit_template_selection(renderer):
    assert renderer.default_repo_root() == _ROOT
    code = renderer.render_combined_cu(_ROOT)
    assert code == renderer.render_combined_cu(_ROOT)
    assert "{{" not in code and "{%" not in code
    assert str(_ROOT) not in code
    assert "fm_mr100_gate_up::launch_gate_up" in code
    assert "fm_hcup_mr100::launch_hcup" in code
    assert "fm_r43_dense_impl(cfg, k, n, x, w, y, st)" in code
    assert "fm_mr100_gate_up::launch_down" in code
    for symbol in ("fm_gate", "fm_down", "fm_dense"):
        assert code.count(f"#undef {symbol}") == 1


def test_no_implicit_template_default(renderer, tmp_path):
    with pytest.raises(FileNotFoundError):
        renderer.render_combined_cu(tmp_path)
    with pytest.raises(jinja2.UndefinedError):
        renderer.render_template_file(_ROOT / renderer.GATE_UP_TEMPLATE_REL, {})


@pytest.mark.parametrize("config,name,value", [
    ("GATE_UP_CONTEXT", "valid_tokens", 4096),
    ("GATE_UP_CONTEXT", "num_experts", 128),
    ("HCUP_CONTEXT", "m_total", 256),
    ("HCUP_CONTEXT", "wave_size", 32),
])
def test_reject_unknown_schedule(renderer, monkeypatch, config, name, value):
    monkeypatch.setitem(getattr(renderer, config), name, value)
    with pytest.raises(ValueError):
        renderer.render_combined_cu(_ROOT)


@pytest.mark.parametrize("options", [[], ["--tuned"]])
def test_build_does_not_overwrite(options, tmp_path):
    dest = tmp_path / "existing.so"
    dest.write_bytes(b"keep")
    result = subprocess.run(["bash", str(_EXAMPLE / "build_mr100.sh"), *options, str(dest)],
                            text=True, capture_output=True, check=False)
    assert result.returncode != 0 and "already exists" in result.stderr
    assert dest.read_bytes() == b"keep"


def test_big_schedule_specializations(renderer):
    import re

    source = renderer.render_combined_cu(_ROOT)
    sizes = [tuple(map(int, row)) for row in re.findall(
        r"kShapeK = (\d+);\s+constexpr int kShapeN = (\d+);\s+"
        r"constexpr int kShapeBM = (\d+);\s+constexpr int kShapeBN = (\d+);", source
    )]
    assert sorted(sizes) == [(2048, 2048, 8, 4), (2048, 8192, 8, 4),
                             (2048, 12288, 8, 4), (4096, 2048, 8, 8)]
    assert "fm_big_mr100::launch_big" in source


def test_reject_bad_big_schedule(renderer, monkeypatch):
    monkeypatch.setitem(renderer.BIG_CONTEXT["shapes"][0], "bn", 64)
    with pytest.raises(ValueError):
        renderer.render_combined_cu(_ROOT)


@pytest.mark.parametrize(
    ("config", "field", "value"),
    [
        ("QSA_TOPK_CONTEXT", "num_rank_keys", 1280),
        ("QSA_PV_CONTEXT", "num_slots", 2052),
        ("HC_DECODE_CONTEXT", "num_streams", 2),
    ],
)
def test_decode_template_rejects_different_contract(renderer, monkeypatch, config, field, value):
    monkeypatch.setitem(getattr(renderer, config), field, value)
    with pytest.raises(ValueError, match=field):
        renderer.render_combined_cu(_ROOT)


def test_decode_exports_selected_only(renderer):
    code = renderer.render_combined_cu(_ROOT)
    for symbol in ("q4_idx", "q4_pv", "q4_dhc_sigmoid_mix4", "q4_dhc_mlp_prep"):
        assert f"int {symbol}(" in code
    for unused in ("q4_dhc_attn_norm", "q4_dhc_res_norm", "q4_dhc_res_merge"):
        assert f"int {unused}(" not in code


def test_reference_sources(renderer, tmp_path):
    assert renderer.main(["--reference-dir", str(tmp_path)]) == 0
    for name in ("q4_dense_exact.cu", "q4_grouped_exact.cu"):
        source = (tmp_path / name).read_text()
        assert "fm_" in source
        assert "{{" not in source and "{%" not in source
