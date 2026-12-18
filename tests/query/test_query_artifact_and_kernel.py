# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only generated program and compiler-chain queries."""

import hashlib
import json
from pathlib import Path

import pytest

from flagmega.artifacts import write_artifact
from flagmega.cli import main
from flagmega.query import build_codebase_graph, query_artifact, query_kernel
from tests.codegen.triton.test_program_source_cache import compile_pair

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def artifact(tmp_path_factory):
    directory = tmp_path_factory.mktemp("query-artifact")
    return write_artifact(compile_pair("tir.dense_matmul.packed_k_major_mma"), directory,
                          target="nvidia-sm90", emit_executable=True)


def test_artifact_sections(artifact):
    summary = query_artifact(artifact)
    assert summary["target"] == "nvidia-sm90"
    assert summary["codegen_backend"] == "triton"
    assert summary["launches"] == sum(row["launches"] for row in summary["kernels"])
    kernel = next(row for row in summary["kernels"] if row["semantic_ops"])
    name = kernel["entry_symbol"]
    assert kernel["line_count"] > 1
    assert kernel["source_path"].startswith("program_sources/")
    assert query_artifact(artifact, kernel=name.upper())["kernels"] == [kernel]
    source, = query_artifact(artifact, kernel=name, section="source", max_lines=1)["sources"]
    assert source["truncated"]
    path = artifact / source["path"]
    expected = path.read_text().splitlines(keepends=True)
    assert source["code"] == expected[source["line_start"] - 1]
    full, = query_artifact(artifact, kernel=name, section="source", max_lines=0)["sources"]
    assert not full["truncated"]
    assert full["code"] == "".join(expected[full["line_start"] - 1:full["line_end"]])
    snippets = query_artifact(artifact, kernel=name, section="ir", max_lines=14)["snippets"]
    assert snippets and sum(len(item["code"].splitlines()) for item in snippets) <= 14
    assert all(item["path"] == "ir/final.py" for item in snippets)


def test_kernel_chain_with_and_without_artifact(artifact):
    graph = build_codebase_graph(ROOT)
    result = query_kernel(graph, ROOT, "nn.rms_norm")
    assert any(item["id"] == "nn.rms_norm" for item in result["definitions"])
    assert result["passes"] and result["tests"]
    first = next(row for row in query_artifact(artifact)["kernels"] if row["semantic_ops"])
    result = query_kernel(graph, ROOT, first["entry_symbol"], artifact=artifact)
    assert result["generated"] == [first]
    assert result["definitions"] and any(result[key] for key in ("candidates", "microkernels", "templates"))
    for row in result["tests"]:
        assert (ROOT / row["path"]).is_file() and row["line"] > 0
    for row in result["benchmarks"]:
        assert "/.local/" not in row["path"]


def test_example_benchmark_scan_skips_dot_directories(tmp_path):
    from flagmega.query.artifact import _example_benchmarks

    tracked = tmp_path / "examples" / "01-demo" / "nvidia-sm90" / "benchmark" / "kernels" / "bench_demo.py"
    tracked.parent.mkdir(parents=True)
    tracked.write_text("# tracked\n")
    ignored = tmp_path / "examples" / "01-demo" / ".local" / "jobs" / "benchmark" / "kernels" / "bench_demo.py"
    ignored.parent.mkdir(parents=True)
    ignored.write_text("# ignored\n")
    assert _example_benchmarks(tmp_path) == [tracked]


def test_published_artifact_is_read_without_executing_code(tmp_path):
    source = tmp_path / "generated" / "generated_kernels.py"
    source.parent.mkdir()
    source.write_text(
        "raise RuntimeError('generated source must not execute')\n"
        "FLAGMEGA_KERNEL_PROGRAMS = [{'entry_symbol': 'kernel_a', 'grid': [1], 'num_warps': 4}]\n"
        "@triton.jit\ndef kernel_a():\n    pass\n"
    )
    ir = tmp_path / "ir" / "bufferized_tir" / "final.py"
    ir.parent.mkdir(parents=True)
    ir.write_text("raise RuntimeError('IR must not execute')\n")
    (tmp_path / "published.json").write_text(json.dumps({
        "schema": "flagmega.optimize.published-artifacts/v1",
        "entries": {".": {"artifact_sha256": "a" * 64, "target": "nvidia-sm90", "files": {
            path.relative_to(tmp_path).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (source, ir)
        }}},
    }))
    row, = query_artifact(tmp_path)["kernels"]
    assert row["entry_symbol"] == "kernel_a"
    assert row["line_start"] == 3


def test_query_cli_errors_and_envelope(artifact, capsys):
    for argv in (["artifact", str(artifact)], ["kernel", "nn.rms_norm"]):
        assert main(["query", *argv, "--json"]) == 0
        envelope = json.loads(capsys.readouterr().out)
        assert envelope["schema"] == "flagmega.cli/v1" and envelope["ok"] is True
        assert envelope["subcommand"] == argv[0]
    for argv in (["artifact", str(artifact), "--section", "ir"],
                 ["artifact", str(artifact / "absent")], ["artifact", str(artifact), "--max-lines", "-1"]):
        assert main(["query", *argv, "--json"]) == 1
        assert json.loads(capsys.readouterr().out)["error"]["code"] == "query_error"
