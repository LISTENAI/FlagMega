# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""qwen4_bench.sh measurement contract.

The harness must fail loudly (set -euo pipefail plus explicit llama-bench exit
checks) and must reject the provider's fallback to llama.cpp kernels, salvaged
from a removed development script before its deletion. It must not cite an
external report or carry non-English measurement jargon. The forbidden tokens are
assembled below so a repo-wide grep for them stays clean.
"""

from pathlib import Path

_BENCH = Path(__file__).resolve().parents[2] / (
    "examples/04-qwen4-35b-a3b/radxa-orion-o6n-q4_0/benchmark/benchmark.sh"
)
# Assembled, not literal, so the repo-wide residue grep does not match this guard.
_EXTERNAL_REPORT = "FINAL_" + "REPORT"
_JARGON = "\u53e3\u5f84"


def test_bench_fails_loudly():
    text = _BENCH.read_text()
    assert "set -euo pipefail" in text
    assert "llama-bench failed" in text
    assert "BENCH_DONE" in text


def test_bench_guards_the_provider_fallback():
    assert "FM_MANIFEST is set but unusable" in _BENCH.read_text()


def test_bench_has_no_external_report_or_jargon():
    text = _BENCH.read_text()
    assert _EXTERNAL_REPORT not in text
    assert _JARGON not in text