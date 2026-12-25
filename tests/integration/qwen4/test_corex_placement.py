# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check ordinary CoreX source emission from a trusted full-model import."""

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("bucket", ["decode", "prefill"])
def test_corex_qwen4_single_owner(bucket, tmp_path, monkeypatch):
    imported = os.environ.get("FLAGMEGA_TEST_QWEN4_IMPORTED_IR")
    if not imported:
        pytest.skip("Set FLAGMEGA_TEST_QWEN4_IMPORTED_IR to a trusted Qwen4 35B W4A16 full import.")
    flagmega = Path(sys.executable).parent / "flagmega"
    monkeypatch.setenv("FLAGMEGA_QKV_PIPELINE", "0")

    def run_cli(*arguments):
        result = subprocess.run(
            [flagmega, *arguments, "--json"], capture_output=True, text=True, check=False,
        )
        assert result.returncode == 0, result.stderr or result.stdout
        assert json.loads(result.stdout)["ok"]

    run_cli("verify", imported, "--expect-stage", "imported", "--expect-dialect", "high_level")
    artifact = tmp_path / bucket
    run_cli(
        "resume", "--input", imported, "--target", "iluvatar-bi-v150", "--placement", "x=1/b",
        "--codegen-backend", "triton", "--bucket", bucket, "--emit-source", "--output", artifact,
    )
    run_cli(
        "verify", artifact / "ir" / "final.py", "--expect-stage", "bufferized_tir",
        "--expect-dialect", "bufferized_tir",
    )
    run_cli("artifact", "verify", artifact)

    source = (artifact / "generated_kernels.py").read_text()
    declaration = next(line for line in source.splitlines() if line.startswith("FLAGMEGA_KERNEL_PROGRAMS = "))
    launches = ast.literal_eval(declaration.partition(" = ")[2])
    assert all(launch["program_kind"] == "ordinary" and not launch["requires_grid_wide_sync"] for launch in launches)
    assert "tle.distributed_barrier" not in source
    assert "FLAGMEGA_GRID_AXIS_GROUP" not in source
    assert "tl.debug_barrier()" in source
    assert any(launch["grid"][0] > 1 and launch.get("launch_recipe") for launch in launches)
    if bucket == "prefill":
        assert "for recurrent_token in tl.range(0, dim_tokens)" in source
        assert "cache_position + dim_tokens" in source
        assert any(
            launch["grid"][0] > 1 and any(call.endswith("_qsa_indices") for call in launch["calls"])
            for launch in launches
        )
