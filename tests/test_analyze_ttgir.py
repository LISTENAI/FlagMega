# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""TTGIR evidence: the compiler's own IR, captured and pinned per program.

The optimizer may only reason about ``ttg.convert_layout`` from files the
tool collected and hashed, never from a dump an agent pasted in.  These tests
pin the collector, its strictness, and the CLI envelope without a GPU.
"""

import json

import pytest

from flagmega.analyze.ttgir import (
    TTGIR_SCHEMA,
    collect_ttgir_dumps,
    collect_ttgir_evidence,
    write_ttgir_evidence,
)
from flagmega.errors import ArtifactError

_HEADER = """\
#blocked = #ttg.blocked<{{sizePerThread = [1], threadsPerWarp = [32]}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = {warps} : i32, ttg.target = "cuda:{arch}", "ttg.threads-per-warp" = 32 : i32}} {{
  tt.func public @{symbol}() {{
    {marker}
    tt.return
  }}
}}
"""


def _dump(root, key, symbol, *, arch=120, warps=4, marker="tt.return"):
    directory = root / key
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{symbol}.ttgir"
    path.write_text(_HEADER.format(warps=warps, arch=arch, symbol=symbol, marker=marker))
    return path


def _artifact(tmp_path, *, target="nvidia-sm120", symbols=("flagmega_main_program_0", "flagmega_main_program_1")):
    path = tmp_path / "artifact"
    path.mkdir()
    manifest = {
        "status": "executable",
        "target": target,
        "codegen": {"kernels": [{"entry_symbol": symbol, "symbol": symbol} for symbol in symbols]},
    }
    (path / "artifact.json").write_text(json.dumps(manifest))
    return path


def test_parses_each_program_dump(tmp_path):
    dumps = tmp_path / "dumps"
    _dump(dumps, "KEY_B", "flagmega_main_program_1", warps=8)
    _dump(dumps, "KEY_A", "flagmega_main_program_0")

    collected = collect_ttgir_dumps(dumps)

    assert [(dump.symbol, dump.target, dump.num_warps) for dump in collected] == [
        ("flagmega_main_program_0", "cuda:120", 4),
        ("flagmega_main_program_1", "cuda:120", 8),
    ]
    assert [dump.to_data() for dump in collected] == [dump.to_data() for dump in collect_ttgir_dumps(dumps)]


def test_evidence_requires_every_program_and_matching_target(tmp_path):
    artifact = _artifact(tmp_path)
    dumps = tmp_path / "dumps"
    _dump(dumps, "KEY_A", "flagmega_main_program_0")
    _dump(dumps, "KEY_B", "flagmega_main_program_1")

    evidence = collect_ttgir_evidence(artifact, dumps)
    assert [entry.symbol for entry in evidence.entries] == [
        "flagmega_main_program_0",
        "flagmega_main_program_1",
    ]
    assert evidence.triton_target == "cuda:120"
    assert all(entry.primary for entry in evidence.entries)

    with pytest.raises(ArtifactError, match="flagmega_main_program_1"):
        collect_ttgir_evidence(artifact, dumps / "KEY_A")

    wrong = tmp_path / "wrong-target"
    _dump(wrong, "KEY_A", "flagmega_main_program_0", arch=110)
    _dump(wrong, "KEY_B", "flagmega_main_program_1")
    with pytest.raises(ArtifactError, match="target"):
        collect_ttgir_evidence(artifact, wrong)


def test_evidence_writes_pinned_copy_and_manifest(tmp_path):
    artifact = _artifact(tmp_path)
    dumps = tmp_path / "dumps"
    first = _dump(dumps, "KEY_A", "flagmega_main_program_0")
    _dump(dumps, "KEY_B", "flagmega_main_program_1")
    evidence = collect_ttgir_evidence(artifact, dumps)
    output = tmp_path / "evidence"

    manifest = write_ttgir_evidence(evidence, output, dump_dir=dumps)

    assert manifest["schema"] == TTGIR_SCHEMA
    assert manifest["target"] == "nvidia-sm120"
    assert manifest["triton_target"] == "cuda:120"
    stored = json.loads((output / "manifest.json").read_text())
    assert stored == manifest
    entry = manifest["entries"][0]
    copied = (output / entry["path"]).read_bytes()
    assert copied == first.read_bytes()
    assert entry["sha256"] == __import__("hashlib").sha256(copied).hexdigest()
    assert write_ttgir_evidence(evidence, output, dump_dir=dumps) == manifest


def test_multiple_specializations_are_all_kept(tmp_path):
    artifact = _artifact(tmp_path, symbols=("program_0", ))
    dumps = tmp_path / "dumps"
    _dump(dumps, "KEY_A", "program_0", warps=4, marker="%a = arith.addf %b, %c : f32")
    _dump(dumps, "KEY_B", "program_0", warps=8, marker="%d = arith.mulf %b, %c : f32")

    evidence = collect_ttgir_evidence(artifact, dumps)

    assert len(evidence.entries) == 2
    assert sum(entry.primary for entry in evidence.entries) == 1
    manifest = write_ttgir_evidence(evidence, tmp_path / "evidence", dump_dir=dumps)
    assert [entry["primary"] for entry in manifest["entries"]].count(True) == 1
    assert len({entry["path"] for entry in manifest["entries"]}) == 2


def test_failed_collection_writes_nothing(tmp_path):
    artifact = _artifact(tmp_path)
    dumps = tmp_path / "dumps"
    _dump(dumps, "KEY_A", "flagmega_main_program_0")
    output = tmp_path / "evidence"

    with pytest.raises(ArtifactError):
        evidence = collect_ttgir_evidence(artifact, dumps)
        write_ttgir_evidence(evidence, output, dump_dir=dumps)
    assert not output.exists()


def test_cli_collects_ttgir_evidence(tmp_path, capsys):
    from flagmega.cli import main

    artifact = _artifact(tmp_path)
    dumps = tmp_path / "dumps"
    _dump(dumps, "KEY_A", "flagmega_main_program_0")
    _dump(dumps, "KEY_B", "flagmega_main_program_1")
    output = tmp_path / "evidence"

    assert main(
        [
            "analyze",
            "ttgir",
            "--artifact",
            str(artifact),
            "--dump-dir",
            str(dumps),
            "--output",
            str(output),
            "--json",
        ]
    ) == 0
    envelope = json.loads(capsys.readouterr().out)

    assert envelope["schema"] == "flagmega.cli/v1"
    assert envelope["ok"] is True
    assert envelope["command"] == "analyze.ttgir"
    assert envelope["evidence"]["schema"] == TTGIR_SCHEMA
    assert (output / "manifest.json").is_file()


def _facts(artifact, manifest_sha256):
    from flagmega.analyze.ttgir import TtgirFacts

    return TtgirFacts(
        evidence="/evidence",
        artifact=str(artifact),
        manifest_sha256=manifest_sha256,
        target="nvidia-sm120",
        triton_target="cuda:120",
        programs=(),
    )


def test_evidence_from_an_identical_copy_of_the_artifact_is_accepted(tmp_path):
    """The evidence is pinned to the build, not to the directory it was captured in.

    A hardlinked or copied artifact directory has the same ``artifact.json``
    bytes; refusing it would force a re-capture of evidence that provably
    describes the same build.
    """

    from types import SimpleNamespace

    from flagmega.analyze.ttgir import require_matching_artifact

    facts = _facts(tmp_path / "captured" / "artifact", "b6ac9edadf06")
    analyzed = SimpleNamespace(artifact=str(tmp_path / "shipped" / "artifact"), manifest_sha256="b6ac9edadf06")

    require_matching_artifact(facts, analyzed)


def test_evidence_from_another_build_is_refused(tmp_path):
    from types import SimpleNamespace

    from flagmega.analyze.ttgir import require_matching_artifact

    facts = _facts(tmp_path / "artifact", "b6ac9edadf06")
    analyzed = SimpleNamespace(artifact=str(tmp_path / "artifact"), manifest_sha256="487566e26d5f")

    with pytest.raises(ArtifactError, match="different build"):
        require_matching_artifact(facts, analyzed)
