# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from flagmega import cli
from flagmega.importer import DirectoryCheckpoint


class _Checkpoint:
    pass


def _args(*extra):
    return cli._parser().parse_args((
        "resume",
        "--input",
        "checkpoint.py",
        "--output",
        "build/artifacts/result",
        "--checkpoint",
        "model",
        *extra,
    ))


def test_cli_rdata_cache_defaults_to_artifact_parent_filesystem(monkeypatch):
    monkeypatch.delenv("FLAGMEGA_OPT_RDATA_CACHE_DIR", raising=False)
    assert cli._rdata_cache_dir(_args(), _Checkpoint()) == Path("build/artifacts/.flagmega-rdata-cache")


def test_cli_rdata_cache_can_be_relocated_or_disabled():
    assert cli._rdata_cache_dir(_args("--rdata-cache-dir", "build/cache"), _Checkpoint()) == Path("build/cache")
    assert cli._rdata_cache_dir(_args("--no-rdata-cache"), _Checkpoint()) is None


def test_cli_does_not_create_an_unused_cache_without_checkpoint():
    assert cli._rdata_cache_dir(_args(), None) is None


def test_cli_exposes_verified_input_report_for_artifact_generation():
    assert _args("--checkpoint-integrity-report", "audit.json").checkpoint_integrity_report == "audit.json"


def test_compile_accepts_a_safetensors_integrity_report(tmp_path):
    import json

    from flagmega import ir

    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    (checkpoint / "model.safetensors.index.json").write_text(
        '{"weight_map": {"unused": "model.safetensors"}}'
    )
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"ok": True, "checkpoint": str(checkpoint), "shards": []}))

    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    tensor = ir.tensor_type("bfloat16", (1, 64))
    value = builder.var("input", tensor, id="input")
    result = builder.call("math.silu", (value,), tensor, id="result")
    builder.function("main", (value,), (result,))
    source = tmp_path / "input.py"
    ir.emit_module(builder.build(entry="main"), source)

    assert cli.main([
        "compile", "--input", str(source), "--checkpoint", str(checkpoint),
        "--checkpoint-integrity-report", str(audit), "--output", str(tmp_path / "artifact"), "--json",
    ]) == 0


def test_cli_attaches_integrity_report_before_writing_artifact(monkeypatch):
    module = SimpleNamespace(semantic_hash="source", metadata={})
    checkpoint = object.__new__(DirectoryCheckpoint)
    attached = []

    def write_artifact(*args, **kwargs):
        assert kwargs["checkpoint"] is checkpoint
        assert attached == ["audit.json"]
        raise RuntimeError("artifact writer reached")

    monkeypatch.setattr(cli, "load_module", lambda _: module)
    monkeypatch.setattr(cli.Compiler, "compile", lambda *args, **kwargs: SimpleNamespace(module=module, diagnostics=SimpleNamespace(dumper=None)))
    monkeypatch.setattr(cli, "checkpoint_from_path", lambda _: checkpoint)
    monkeypatch.setattr(DirectoryCheckpoint, "attach_integrity_report", lambda _, path: attached.append(path))
    monkeypatch.setattr(cli, "write_artifact", write_artifact)
    with pytest.raises(RuntimeError, match="artifact writer reached"):
        cli._run(_args("--checkpoint-integrity-report", "audit.json"))


def test_cli_integrity_report_requires_checkpoint(tmp_path, capsys):
    import json

    from flagmega import ir

    source = tmp_path / "input.py"
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    value = builder.var("value", ir.tensor_type("bfloat16", (1, 128)))
    result = builder.call("math.silu", (value,), value.type)
    builder.function("main", (value,), (result,))
    ir.emit_module(builder.build(entry="main"), source)

    code = cli.main(("compile", "--input", str(source), "--output", str(tmp_path / "artifact"),
                     "--checkpoint-integrity-report", str(tmp_path / "audit.json"), "--json"))
    assert code != 0
    assert json.loads(capsys.readouterr().out)["error"]["message"] == (
        "Checkpoint integrity reports require a safetensors or GGUF checkpoint."
    )
