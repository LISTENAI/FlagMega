# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import shlex
import subprocess
import sys
from pathlib import Path

import pytest


EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "04-qwen4-35b-a3b" / "nvidia-h800-iq4"


def _flagmega(*args: str) -> None:
    command = [sys.executable, "-m", "flagmega", *args]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, (
        f"{shlex.join(command)} exited with {result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


@pytest.mark.full_model
def test_qwen4_h800_tir_decisions_match_published_ir(tmp_path):
    published_ir = EXAMPLE / "artifacts" / "ir" / "unused_functions_removed" / "final.py"
    if not published_ir.is_file():
        pytest.skip("requires the local H800 decision input checkpoint")
    proposal = tmp_path / "proposal"
    proposal_ir = proposal / "ir" / "final.py"
    selected_ir = tmp_path / "selected.py"

    _flagmega(
        "compile",
        "--input", str(published_ir),
        "--target", "nvidia-sm90",
        "--codegen-backend", "triton",
        "--stop-after", "propose-tir",
        "--dump-stages", "none",
        "--output", str(proposal),
    )
    _flagmega(
        "verify", str(proposal_ir),
        "--expect-stage", "selected_tir_variants",
        "--expect-dialect", "high_level",
    )
    _flagmega(
        "stage", "lower-tir",
        "--input", str(proposal_ir),
        "--target", "nvidia-sm90",
        "--decisions", str(EXAMPLE / "tir_decisions.py"),
        "--output", str(selected_ir),
    )
    _flagmega(
        "verify", str(selected_ir),
        "--expect-stage", "selected_tir",
        "--expect-dialect", "semantic_tir",
    )
