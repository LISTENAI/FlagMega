# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""TTGIR structural facts and the triton-ttgir-v1 rule pack.

These tests pin ``collect_ttgir_facts`` (parsing pinned evidence) and the
``ttgir/convert-layout`` rule without needing a GPU or a live Triton build.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from flagmega.analyze import (
    registered_packs,
    run_ttgir_analysis,
    select_packs,
)
from flagmega.analyze.ttgir import (
    TTGIR_SCHEMA,
    TtgirFacts,
    collect_ttgir_facts,
    parse_convert_layouts,
)
from flagmega.errors import ArtifactError, UnsupportedSelectionError

_DIRTY = """module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:120"} {
  %0 = ttg.convert_layout %arg0 : tensor<8x128xf32, #blocked> -> tensor<8x128xf32, #nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4]}>>
  %1 = arith.addf %0, %0 : tensor<8x128xf32, #nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4]}>>
  %2 = ttg.convert_layout %1 : tensor<8x128xf32, #nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4]}>> -> tensor<8x128xf32, #blocked1>
}
"""

_CLEAN = """module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:120"} {
  %0 = arith.addf %arg0, %arg0 : tensor<8x128xf32, #blocked>
}
"""

_MMA = "#nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4]}>"


def _make_evidence_dir(
    root: Path,
    entries: list[tuple[str, str, bool]],
    target: str = "nvidia-sm120",
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    manifest: dict = {
        "schema": TTGIR_SCHEMA,
        "artifact": "/tmp/artifact",
        "manifest_sha256": "0" * 64,
        "target": target,
        "triton_target": "cuda:120",
        "entries": [],
    }
    for index, (symbol, source, primary) in enumerate(entries):
        raw = source.encode()
        sha = hashlib.sha256(raw).hexdigest()
        name = f"{symbol}.{index}.ttgir"
        (root / name).write_bytes(raw)
        manifest["entries"].append({
            "symbol": symbol,
            "kind": "ttgir",
            "path": name,
            "sha256": sha,
            "target": "cuda:120",
            "num_warps": 4,
            "primary": primary,
        })
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


# ---------------------------------------------------------------------------
# parsing


def test_parse_convert_layouts_reads_nested_layouts_and_line_numbers():
    ops = parse_convert_layouts(_DIRTY)

    assert [(op.line, op.in_layout, op.out_layout) for op in ops] == [
        (2, "#blocked", _MMA),
        (4, _MMA, "#blocked1"),
    ]


def test_parse_convert_layouts_survives_a_multiline_operation():
    text = (
        'module attributes {ttg.target = "cuda:120"} {\n'
        "  %0 = ttg.convert_layout %arg0 : tensor<128xf32, #blocked>\n"
        "      -> tensor<128xf32, #nvidia_mma<{versionMajor = 3,\n"
        "        versionMinor = 0, warpsPerCTA = [4]}>>\n"
        "}\n"
    )

    ops = parse_convert_layouts(text)

    assert len(ops) == 1
    assert ops[0].line == 2
    assert ops[0].in_layout == "#blocked"
    assert ops[0].out_layout == _MMA


def test_parse_convert_layouts_reads_flagtree_encoding_annotations():
    text = """module {
  %0 = ttg.convert_layout %arg0 {tle.explicit_encoding.0 = #ttg.slice<{dim = 1, parent = #blocked}>}
    : tensor<8xi32, #blocked> -> tensor<8xi32, #blocked>
  %1 = ttg.convert_layout %0 {tle.inferred_encoding.0}
    : tensor<8xi32, #blocked> -> tensor<8xi32, #blocked1>
}
"""
    identity, transition = parse_convert_layouts(text)
    assert (identity.line, identity.in_layout, identity.out_layout) == (2, "#blocked", "#blocked")
    assert (transition.line, transition.in_layout, transition.out_layout) == (4, "#blocked", "#blocked1")


def test_parse_convert_layouts_ignores_clean_ir():
    assert parse_convert_layouts(_CLEAN) == ()


# ---------------------------------------------------------------------------
# facts


def test_collect_ttgir_facts_summarizes_every_program(tmp_path: Path):
    evidence = _make_evidence_dir(
        tmp_path / "evidence",
        [("program_0", _DIRTY, True), ("program_1", _CLEAN, True)],
    )

    facts = collect_ttgir_facts(evidence)

    assert isinstance(facts, TtgirFacts)
    assert facts.target == "nvidia-sm120"
    assert facts.triton_target == "cuda:120"
    assert [program.symbol for program in facts.programs] == ["program_0", "program_1"]
    dirty, clean = facts.programs
    assert dirty.convert_layout_count == 2
    assert dirty.transitions == (
        {"from": "#blocked", "to": _MMA, "count": 1},
        {"from": _MMA, "to": "#blocked1", "count": 1},
    )
    assert clean.convert_layout_count == 0
    assert clean.transitions == ()
    data = facts.to_data()
    assert data["schema"] == TTGIR_SCHEMA
    assert data["programs"][0]["convert_layouts"][0]["line"] == 2


def test_collect_ttgir_facts_is_deterministic(tmp_path: Path):
    evidence = _make_evidence_dir(tmp_path / "evidence", [("program_0", _DIRTY, True)])

    first = collect_ttgir_facts(evidence).to_data()
    second = collect_ttgir_facts(evidence).to_data()

    assert first == second


def test_collect_ttgir_facts_rejects_a_changed_dump(tmp_path: Path):
    evidence = _make_evidence_dir(tmp_path / "evidence", [("program_0", _DIRTY, True)])
    (evidence / "program_0.0.ttgir").write_text(_DIRTY + "\n", encoding="utf-8")

    with pytest.raises(ArtifactError, match="changed"):
        collect_ttgir_facts(evidence)


def test_collect_ttgir_facts_rejects_a_path_that_leaves_the_evidence_directory(tmp_path: Path):
    evidence = _make_evidence_dir(tmp_path / "evidence", [("program_0", _DIRTY, True)])
    outside = tmp_path / "outside.ttgir"
    outside.write_text(_DIRTY, encoding="utf-8")
    manifest = json.loads((evidence / "manifest.json").read_text(encoding="utf-8"))
    manifest["entries"][0]["path"] = "../outside.ttgir"
    (evidence / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ArtifactError, match="escape|outside|relative|path"):
        collect_ttgir_facts(evidence)


def test_collect_ttgir_facts_requires_exactly_one_primary_per_symbol(tmp_path: Path):
    evidence = _make_evidence_dir(
        tmp_path / "evidence",
        [("program_0", _DIRTY, True), ("program_0", _DIRTY + "\n", True)],
    )

    with pytest.raises(ArtifactError, match="primary"):
        collect_ttgir_facts(evidence)


# ---------------------------------------------------------------------------
# rules


def test_ttgir_pack_warns_on_convert_layout(tmp_path: Path):
    evidence = _make_evidence_dir(
        tmp_path / "evidence",
        [("program_0", _DIRTY, True), ("program_1", _CLEAN, True)],
    )

    document = run_ttgir_analysis(collect_ttgir_facts(evidence))

    assert document.subject["kind"] == "ttgir"
    assert [(finding.rule, finding.location["entry_symbol"]) for finding in document.findings] == [
        ("ttgir/convert-layout", "program_0")
    ]
    finding = document.findings[0]
    assert finding.severity == "warning"
    assert finding.evidence["convert_layouts"] == 2
    assert finding.evidence["transitions"] == [
        {"from": "#blocked", "to": _MMA, "count": 1},
        {"from": _MMA, "to": "#blocked1", "count": 1},
    ]
    assert finding.remedy


def test_convert_layout_fingerprint_follows_the_pattern_not_the_bytes(tmp_path: Path):
    first = collect_ttgir_facts(
        _make_evidence_dir(tmp_path / "first", [("program_0", _DIRTY, True)]))
    second = collect_ttgir_facts(
        _make_evidence_dir(
            tmp_path / "second",
            [("program_0", _DIRTY.replace("arith.addf", "arith.mulf"), True)],
        )
    )

    first_finding = run_ttgir_analysis(first).findings[0]
    second_finding = run_ttgir_analysis(second).findings[0]

    assert first.programs[0].sha256 != second.programs[0].sha256
    assert first_finding.fingerprint == second_finding.fingerprint


def test_a_pack_is_selected_only_for_its_own_subject():
    with pytest.raises(UnsupportedSelectionError, match="ttgir"):
        select_packs(packs=("triton-ttgir-v1",))
    with pytest.raises(UnsupportedSelectionError, match="artifact"):
        select_packs(packs=("kernel-v1",), subject="ttgir")
    assert [pack.name for pack in select_packs(subject="ttgir")] == ["triton-ttgir-v1"]


def test_the_ttgir_pack_declares_its_own_subject():
    ttgir_pack = next(pack for pack in registered_packs() if pack.name == "triton-ttgir-v1")

    assert ttgir_pack.subject == "ttgir"
    assert [rule.name for rule in ttgir_pack.rules] == ["ttgir/convert-layout"]


def test_a_rule_filtered_pack_keeps_its_subject_and_prefix():
    """Narrowing a pack to named rules must not re-default the pack's subject."""

    selected = select_packs(packs=("triton-ttgir-v1",), rules=("ttgir/convert-layout",), subject="ttgir")

    assert [(pack.subject, pack.prefix) for pack in selected] == [("ttgir", "ttgir")]


# ---------------------------------------------------------------------------
# CLI


def _executable_artifact(tmp_path: Path, first_variant: str = "tir.dense_matmul.packed_k_major_mma") -> Path:
    from flagmega.artifacts import write_artifact
    from tests.codegen.triton.test_program_source_cache import compile_pair

    module = compile_pair(first_variant)
    return write_artifact(module, tmp_path / "artifact", target="nvidia-sm90", emit_executable=True)


def _pin_dumps(artifact: Path, evidence: Path, *, dirty: bool) -> Path:
    from flagmega.analyze import collect_artifact_facts
    from flagmega.analyze.ttgir import collect_ttgir_evidence, write_ttgir_evidence

    raw = evidence / "raw"
    raw.mkdir(parents=True)
    symbols = [kernel.entry_symbol for kernel in collect_artifact_facts(artifact).kernels]
    for index, symbol in enumerate(symbols):
        body = _DIRTY if dirty and index == 0 else _CLEAN
        body = body.replace('ttg.target = "cuda:120"', 'ttg.target = "cuda:90"')
        (raw / f"{symbol}.ttgir").write_text(body, encoding="utf-8")
    collected = collect_ttgir_evidence(artifact, raw)
    write_ttgir_evidence(collected, evidence / "pinned", dump_dir=raw)
    return evidence / "pinned"


def test_cli_joins_pinned_ttgir_findings_to_the_artifact_analysis(tmp_path: Path, capsys):
    from flagmega.cli import main

    artifact = _executable_artifact(tmp_path)
    evidence = _pin_dumps(artifact, tmp_path / "evidence", dirty=True)

    assert main([
        "analyze", "--artifact", str(artifact),
        "--ttgir-evidence", str(evidence), "--json",
    ]) == 0
    envelope = json.loads(capsys.readouterr().out)

    assert envelope["analysis"]["subject"]["kind"] == "artifact"
    assert envelope["ttgir"]["analysis"]["subject"]["kind"] == "ttgir"
    assert "# TTGIR analysis" in envelope["ttgir"]["report"]
    assert [(finding["rule"], finding["severity"])
            for finding in envelope["ttgir"]["analysis"]["findings"]] == [
        ("ttgir/convert-layout", "warning")
    ]
    assert envelope["ttgir"]["analysis"]["findings"][0]["location"]["entry_symbol"] == (
        envelope["ttgir"]["analysis"]["facts"]["programs"][0]["symbol"])

    assert main([
        "analyze", "--artifact", str(artifact), "--ttgir-evidence", str(evidence),
        "--pack", "triton-ttgir-v1", "--json",
    ]) == 0
    selected = json.loads(capsys.readouterr().out)
    assert selected["analysis"]["subject"]["kind"] == "ttgir"
    assert selected["analysis"]["summary"]["total"] == 1


def test_cli_refuses_ttgir_evidence_from_another_artifact(tmp_path: Path, capsys):
    from flagmega.cli import main

    first = _executable_artifact(tmp_path / "first")
    second = _executable_artifact(tmp_path / "second", "tir.dense_matmul.packed_k_major_gemv")
    evidence = _pin_dumps(first, tmp_path / "evidence", dirty=True)

    code = main([
        "analyze", "--artifact", str(second),
        "--ttgir-evidence", str(evidence), "--json",
    ])
    envelope = json.loads(capsys.readouterr().out)

    assert code == 50
    assert envelope["ok"] is False
    assert "different build" in envelope["error"]["message"]
