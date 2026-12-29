# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Legacy bufferized TIR checkpoints retain catalog-owned rendering defaults."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace

import pytest

from flagmega import cli, ir
from flagmega.codegen.triton.tir_package import describe_tir_package
from flagmega.targets.listenai.nebula import ListenAINebulaTarget
from tests.compiler_host import compiler_for_target

_NEW_LISTENAI_PARAMETERS = (
    "scalar_access_mode",
    "output_dtype_source",
    "simplify_scalar_offsets",
)


def _module(kind):
    class Graph(ir.Module):
        def forward(self):
            if kind == "gemv":
                source = self.input("source", ir.tensor_type("float32", (1, 16)))
                weight = self.input("weight", ir.tensor_type("float32", (8, 16)))
                result = ir.F.math.matmul(source, weight, transpose_b=True, name="gemv")
                self.function("main", (source, weight), (result,))
            elif kind == "embedding":
                indices = self.input("indices", ir.tensor_type("int32", (2,)))
                table = self.input("table", ir.tensor_type("float32", (8, 16)))
                result = ir.F.nn.embedding(indices, table, name="embedding")
                self.function("main", (indices, table), (result,))
            elif kind == "norm":
                source = self.input("source", ir.tensor_type("float32", (1, 16)))
                scale = self.input("scale", ir.tensor_type("float32", (16,)))
                bias = self.input("bias", ir.tensor_type("float32", (16,)))
                stats = ir.F.nn.norm_stats(source, axis=-1, use_mean=False, name="stats")
                result = ir.F.nn.norm_apply(
                    source, stats, scale, bias, axis=-1, epsilon=1e-5, use_mean=False, name="norm",
                )
                self.function("main", (source, scale, bias), (result,))
            else:
                raise AssertionError(f"unknown test graph {kind!r}")

    imported = Graph(dialect="high_level", stage="imported", entry="main").build()
    return compiler_for_target(ListenAINebulaTarget()).compile(imported).module


def _legacy_checkpoint(kind, path):
    """Emit bufferized TIR with the new catalog parameters removed."""
    module = _module(kind)
    definitions = []
    removed = set()
    for definition in module.kernel_definitions:
        dispatch = definition.dispatch
        selection = dispatch.microkernel
        parameters = dict(selection.parameters)
        removed.update(key for key in _NEW_LISTENAI_PARAMETERS if key in parameters)
        for key in _NEW_LISTENAI_PARAMETERS:
            parameters.pop(key, None)
        definitions.append(
            replace(definition, dispatch=replace(dispatch, microkernel=replace(selection, parameters=parameters)))
        )
    expected = {
        "gemv": {"scalar_access_mode"},
        "embedding": {"output_dtype_source"},
        "norm": {"simplify_scalar_offsets"},
    }[kind]
    assert removed == expected
    legacy = replace(module, kernel_definitions=tuple(definitions))
    ir.verify_module(legacy)
    return ir.emit_module(legacy, path)


def _cli(*args):
    stdout, stderr = io.StringIO(), io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        result = cli.main([*map(str, args), "--json"])
    assert result == 0, stdout.getvalue() + stderr.getvalue()
    return json.loads(stdout.getvalue())


def test_catalog_loader_surfaces_builtin_target_configuration_error(monkeypatch):
    """A failed builtin target bootstrap must not look like an unknown target."""
    monkeypatch.setenv("FLAGMEGA_QKV_PIPELINE_STAGES", "3")
    result = subprocess.run(
        [sys.executable, "-c", (
            "from flagmega import _load_target_implementation_catalog; "
            "_load_target_implementation_catalog('iluvatar-mr100')"
        )],
        capture_output=True,
        text=True,
        env=os.environ.copy(),
        check=False,
    )
    assert result.returncode != 0
    assert "ValueError" in result.stderr
    assert "FLAGMEGA_QKV_PIPELINE_STAGES" in result.stderr


@pytest.fixture
def resume_legacy_checkpoint(tmp_path):
    def resume(kind):
        checkpoint = _legacy_checkpoint(kind, tmp_path / f"{kind}.py")
        artifact = tmp_path / f"{kind}-artifact"
        _cli(
            "resume", "--input", checkpoint, "--target", "listenai-nebula", "--output", artifact,
            "--emit-executable",
        )
        _cli("artifact", "verify", artifact)
        return artifact

    return resume


def test_legacy_gemv_checkpoint_resumes_and_verifies(resume_legacy_checkpoint):
    artifact = resume_legacy_checkpoint("gemv")
    source = (artifact / "generated_kernels.py").read_text(encoding="utf-8")

    assert "dense_global_n_scalar =" in source
    assert "dense_global_k_scalar =" in source


def test_legacy_embedding_checkpoint_preserves_result_dtype(resume_legacy_checkpoint):
    artifact = resume_legacy_checkpoint("embedding")
    source = (artifact / "generated_kernels.py").read_text(encoding="utf-8")

    assert ".to(tl.float32)" in source
    assert ".to(tl.bfloat16)" not in source


def test_legacy_norm_checkpoint_restores_scalar_offset_simplification(resume_legacy_checkpoint):
    artifact = resume_legacy_checkpoint("norm")
    module = ir.load_module(artifact / "ir" / "final.py")
    package = describe_tir_package(module)
    call = next(value for value in package["render_calls"] if value["family"] == "norm_apply")
    source = (artifact / "generated_kernels.py").read_text(encoding="utf-8")

    assert call["scale_offset"] == "norm_apply_local_offsets"
    assert call["bias_offset"] == "norm_apply_local_offsets"
    assert "n1 + (norm_apply_local_offsets)" in source
