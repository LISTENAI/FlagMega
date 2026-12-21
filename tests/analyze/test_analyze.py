# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Analysis findings are deterministic facts about an artifact's kernels.

The analyzer's subject is the executable artifact: every kernel in the launch
graph is one operator.  These tests pin the finding model, the kernel-level
rules and the artifact fact collector without requiring a GPU.
"""

import hashlib
import json

import pytest

from flagmega.analyze import (
    ArtifactFacts,
    CallFact,
    Finding,
    KernelFact,
    collect_artifact_facts,
    registered_packs,
    run_analysis,
)
from flagmega.analyze.facts import _literal_assignment
from flagmega.errors import UnsupportedSelectionError


def _call(name, op=None, candidate=None):
    return CallFact(
        name=name,
        semantic_op=op,
        semantic_candidate=candidate,
        kernel=None if op is None else f"kernel_{name}",
    )


def _kernel(entry, *calls, launches=2, functions=("main",), program_kind="ordinary"):
    return KernelFact(
        entry_symbol=entry,
        program_kind=program_kind,
        invocation_kind="program",
        grid=(4, 1, 1),
        num_warps=4,
        maxnreg=None,
        requires_grid_wide_sync=False,
        launches=launches,
        calls=tuple(calls),
        functions=tuple(functions),
    )


def _facts(*kernels):
    ops = {}
    for kernel in kernels:
        for op in kernel.semantic_ops:
            ops[op] = ops.get(op, 0) + 1
    return ArtifactFacts(
        artifact="/tmp/artifact",
        target="nvidia-sm90",
        entry="main",
        semantic_hash="0" * 64,
        manifest_sha256="1" * 64,
        codegen_backend="triton",
        functions=("main", ),
        kernels=tuple(kernels),
        launches=sum(kernel.launches for kernel in kernels),
        semantic_ops=ops,
        program_execution_schema="flagmega.structured-program-execution/v1",
    )


def test_standalone_elementwise_kernel_is_a_warning():
    facts = _facts(_kernel("program_0", _call("add", "math.vectorized_binary", "tir.elementwise.add")))

    document = run_analysis(facts)

    assert [(finding.rule, finding.severity) for finding in document.findings] == [
        ("kernel/standalone-elementwise", "warning")
    ]
    finding = document.findings[0]
    assert finding.location == {"kind": "kernel", "entry_symbol": "program_0"}
    assert finding.evidence["calls"][0]["semantic_candidate"] == "tir.elementwise.add"
    assert finding.remedy
    assert document.summary["by_severity"]["warning"] == 1
    assert document.summary["by_rule"] == {"kernel/standalone-elementwise": 1}


def test_elementwise_work_inside_a_fused_program_is_not_reported():
    facts = _facts(
        _kernel(
            "program_0",
            _call("add", "math.vectorized_binary", "tir.elementwise.add"),
            _call("matmul", "math.matmul", "tir.dense_matmul"),
        )
    )

    assert run_analysis(facts).findings == ()


def test_concat_and_slice_kernels_are_reported():
    facts = _facts(
        _kernel("program_concat", _call("concat", "tensors.concat", "tir.concat.concat")),
        _kernel("program_slice", _call("slice", "tensors.slice", "tir.slice.slice")),
    )

    document = run_analysis(facts)

    assert [finding.rule for finding in document.findings] == ["kernel/concat", "kernel/slice"]
    assert [finding.location["entry_symbol"] for finding in document.findings] == [
        "program_concat",
        "program_slice",
    ]


def test_standalone_reduce_kernel_is_reported():
    facts = _facts(_kernel("program_stats", _call("stats", "nn.norm_stats", "tir.norm_stats.local")))

    document = run_analysis(facts)

    assert [finding.rule for finding in document.findings] == ["kernel/standalone-reduce"]


def test_document_is_deterministic_and_canonical():
    facts = _facts(
        _kernel("program_concat", _call("concat", "tensors.concat", "tir.concat.concat")),
        _kernel("program_stats", _call("stats", "nn.norm_stats", "tir.norm_stats.local")),
    )

    first = run_analysis(facts)
    second = run_analysis(facts)

    assert first.to_data() == second.to_data()
    assert first.sha256 == second.sha256
    assert json.loads(json.dumps(first.to_data())) == first.to_data()
    assert [finding.fingerprint for finding in first.findings] == sorted(
        finding.fingerprint for finding in first.findings
    )


def test_unknown_pack_or_rule_is_rejected():
    facts = _facts(_kernel("program_0", _call("add", "math.vectorized_binary", "tir.elementwise.add")))

    with pytest.raises(UnsupportedSelectionError, match="pack"):
        run_analysis(facts, packs=("graph-v1", ))
    with pytest.raises(UnsupportedSelectionError, match="rule"):
        run_analysis(facts, rules=("kernel/no-such-rule", ))


def test_rule_selection_limits_the_document():
    facts = _facts(
        _kernel("program_add", _call("add", "math.vectorized_binary", "tir.elementwise.add")),
        _kernel("program_stats", _call("stats", "nn.norm_stats", "tir.norm_stats.local")),
    )

    document = run_analysis(facts, rules=("kernel/standalone-reduce", ))

    assert [finding.rule for finding in document.findings] == ["kernel/standalone-reduce"]
    assert [rule["name"] for pack in document.to_data()["ruleset"]["packs"] for rule in pack["rules"]] == [
        "kernel/standalone-reduce"
    ]


def test_finding_fingerprint_tracks_evidence():
    location = {"kind": "kernel", "entry_symbol": "program_0"}
    first = Finding(rule="kernel/concat", severity="warning", location=location, evidence={"launches": 1})
    second = Finding(rule="kernel/concat", severity="warning", location=location, evidence={"launches": 2})
    repeat = Finding(rule="kernel/concat", severity="warning", location=location, evidence={"launches": 1})

    assert first.fingerprint != second.fingerprint
    assert first.fingerprint == repeat.fingerprint
    with pytest.raises(ValueError, match="severity"):
        Finding(rule="kernel/concat", severity="fatal")


def test_literal_assignment_never_executes_source(tmp_path):
    literal = tmp_path / "literal.py"
    literal.write_text("FLAGMEGA_KERNEL_PROGRAMS = [{'entry_symbol': 'program_0'}]\n")
    hostile = tmp_path / "hostile.py"
    hostile.write_text("FLAGMEGA_KERNEL_PROGRAMS = __import__('os').system('false')\n")

    assert _literal_assignment(literal, "FLAGMEGA_KERNEL_PROGRAMS") == [{"entry_symbol": "program_0"}]
    assert _literal_assignment(hostile, "FLAGMEGA_KERNEL_PROGRAMS") is None


def test_collects_facts_from_a_real_executable_artifact(tmp_path):
    from flagmega.artifacts import write_artifact
    from tests.codegen.triton.test_program_source_cache import compile_pair

    module = compile_pair("tir.dense_matmul.packed_k_major_mma")
    artifact = write_artifact(module, tmp_path / "artifact", target="nvidia-sm90", emit_executable=True)

    facts = collect_artifact_facts(artifact)

    assert facts.target == "nvidia-sm90"
    assert facts.launches == sum(kernel.launches for kernel in facts.kernels)
    assert facts.launches > 0
    symbols = [kernel.entry_symbol for kernel in facts.kernels]
    assert len(symbols) == len(set(symbols))
    assert all(kernel.calls for kernel in facts.kernels)
    assert facts.manifest_sha256 == hashlib.sha256((artifact / "artifact.json").read_bytes()).hexdigest()


@pytest.mark.parametrize("declare_program", [False, True], ids=["entry-events", "source-declaration"])
def test_collects_facts_from_a_single_kernel_artifact(tmp_path, monkeypatch, declare_program):
    from flagmega.artifacts import write_artifact
    from flagmega.codegen.triton import backend as triton_backend, renderer
    from flagmega.compiler import CompileOptions, Compiler
    from tests.codegen.triton.test_kernel_programs import graph

    module = Compiler(CompileOptions(target="nvidia-sm90")).compile(graph()).module
    if declare_program:
        render_program_sources = renderer.render_program_source_files
        render_package = triton_backend.render_triton_package

        def program_sources(descriptor, version, render, destination, source):
            symbol = descriptor["symbol"]
            program = {
                "symbol": symbol, "calls": ["first", "second"], "program_kind": "ordinary",
                "invocation_kind": "program", "maxnreg": 64, "requires_grid_wide_sync": True,
            }
            execution = {
                "schema": "flagmega.structured-program-execution/v1",
                "functions": [{"function": "main", "steps": [{"kind": "program", "symbol": symbol}]}],
            }
            source += f"\nFLAGMEGA_KERNEL_PROGRAMS = {[program]!r}\nFLAGMEGA_PROGRAM_EXECUTION = {execution!r}\n"
            return render_program_sources(descriptor, version, render, destination, source)

        def package(*args, **kwargs):
            # Keep the call list in the source declaration for this fixture.
            return {**render_package(*args, **kwargs), "kernels": [], "entry_events": []}

        monkeypatch.setattr(renderer, "render_program_source_files", program_sources)
        monkeypatch.setattr(triton_backend, "render_triton_package", package)

    artifact = write_artifact(module, tmp_path / "artifact", target="nvidia-sm90", emit_executable=True)
    codegen = json.loads((artifact / "artifact.json").read_text())["codegen"]
    source, = codegen["program_sources"]
    assert source["symbol"] == codegen["symbol"]
    declaration = _literal_assignment(artifact / source["source"], "FLAGMEGA_KERNEL_PROGRAMS")
    if declare_program:
        assert codegen["kernels"] == codegen["entry_events"] == []
        assert declaration[0]["calls"] == ["first", "second"]
    else:
        assert "kernels" not in codegen
        assert declaration is None

    facts = collect_artifact_facts(artifact)

    kernel, = facts.kernels
    assert kernel.entry_symbol == codegen["symbol"]
    assert kernel.grid == tuple(codegen["grid"])
    assert kernel.num_warps == codegen["num_warps"]
    assert kernel.launches == facts.launches == 1
    assert kernel.functions == facts.functions == ("main",)
    assert kernel.calls == kernel.resolved_calls
    assert tuple(call.name for call in kernel.calls) == ("first", "second")
    assert all(call.kernel and call.lowered_from for call in kernel.calls)
    assert kernel.semantic_ops == ("math.matmul",)
    assert facts.semantic_ops == {"math.matmul": 1}
    if declare_program:
        assert kernel.program_kind == "ordinary"
        assert kernel.invocation_kind == "program"
        assert kernel.maxnreg == 64
        assert kernel.requires_grid_wide_sync
        assert facts.program_execution_schema == "flagmega.structured-program-execution/v1"


def test_cli_prints_the_analysis_envelope(tmp_path, capsys):
    from flagmega.artifacts import write_artifact
    from flagmega.cli import main
    from tests.codegen.triton.test_program_source_cache import compile_pair

    module = compile_pair("tir.dense_matmul.packed_k_major_mma")
    artifact = write_artifact(module, tmp_path / "artifact", target="nvidia-sm90", emit_executable=True)

    assert main(["analyze", "--artifact", str(artifact), "--json"]) == 0
    envelope = json.loads(capsys.readouterr().out)

    assert envelope["schema"] == "flagmega.cli/v1"
    assert envelope["ok"] is True
    assert envelope["command"] == "analyze"
    assert envelope["analysis"]["schema"] == "flagmega.analysis/v1"
    assert envelope["analysis"]["subject"]["manifest_sha256"] == collect_artifact_facts(artifact).manifest_sha256


def test_registered_packs_are_stable():
    packs = registered_packs()

    assert [pack.name for pack in packs] == ["kernel-v1", "triton-ttgir-v1", "triton-cubin-v1"]
    assert [rule.name for rule in packs[0].rules] == [
        "kernel/concat",
        "kernel/slice",
        "kernel/standalone-elementwise",
        "kernel/standalone-reduce",
    ]


def test_collects_facts_from_multi_bucket_v3_artifact(tmp_path):
    import torch
    from safetensors.torch import save_file

    from flagmega.analyze.ttgir import _program_symbols
    from flagmega.artifacts import write_multi_bucket_artifact
    from flagmega.compiler import CompileOptions, Compiler
    from flagmega.io.checkpoint_storage import SafetensorsStorage
    from tests.artifacts.test_multi_bucket_artifact_v3 import imported_model
    from tests.runtime.test_dynamic_shape_triton_e2e import HIDDEN, VOCAB

    compiled = Compiler(CompileOptions(target="nvidia-sm120", codegen_backend="triton")).compile_buckets(
        imported_model()
    )
    storage = tmp_path / "weights.safetensors"
    save_file(
        {
            "embedding": torch.zeros(VOCAB, HIDDEN, dtype=torch.bfloat16),
            "scale": torch.ones(HIDDEN, dtype=torch.bfloat16),
            "weight": torch.zeros(HIDDEN, HIDDEN, dtype=torch.bfloat16),
        },
        storage,
    )
    artifact = write_multi_bucket_artifact(
        compiled, tmp_path / "multi_bucket", target="nvidia-sm120", checkpoint=SafetensorsStorage(storage),
    )

    facts = collect_artifact_facts(artifact)
    static_facts = collect_artifact_facts(artifact, static_only=True)
    manifest = json.loads((artifact / "artifact.json").read_text(encoding="utf-8"))

    assert manifest["schema"] == "flagmega.artifact/v3"
    assert facts.target == "nvidia-sm120"
    assert facts.entry == "main"
    assert facts.launches > 0
    assert facts.kernels
    assert static_facts.kernels == facts.kernels
    assert static_facts.manifest_sha256 == facts.manifest_sha256
    assert set(_program_symbols(manifest)) == {kernel.entry_symbol for kernel in facts.kernels}
