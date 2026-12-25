# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

EXAMPLE = (Path(__file__).resolve().parents[3] / "examples" / "04-qwen4-35b-a3b"
           / "spacemit-k3-q4_k_m" / "benchmark")


@pytest.fixture(autouse=True)
def _isolate_k3_benchmark_modules(monkeypatch):
    # Prevent K3's benchmark/numerics.py from leaking into sys.modules across xdist tests.
    for name in ("board", "numerics", "scoring"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield
    for name in ("board", "numerics", "scoring"):
        sys.modules.pop(name, None)


@pytest.mark.parametrize(("override", "threads"), [(None, 16), ("8", 8)])
def test_k3_board_uses_same_thread_count_for_execution_and_reporting(monkeypatch, override, threads):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    import board

    if override is None:
        monkeypatch.delenv("FLAGMEGA_K3_THREADS", raising=False)
    else:
        monkeypatch.setenv("FLAGMEGA_K3_THREADS", override)
    monkeypatch.setattr(board, "wait_idle", lambda: None)
    commands = []

    def run(argv, **kwargs):
        commands.append(argv)
        return SimpleNamespace(returncode=0, stdout='{"finite":true}\n')

    monkeypatch.setattr(board.subprocess, "run", run)
    monkeypatch.setattr(board.subprocess, "check_output", lambda *args, **kwargs: "k3\nMemTotal: 1\n")
    manifest = {"target": "spacemit-k3", "buckets": [{"codegen": {"build_provenance": {"compiler": "stub"}}}]}
    board.execute("/board", [42])
    assert f"FLAGMEGA_K3_THREADS={threads}" in commands[0][-1].split()
    assert board.environment(manifest)["threads"] == threads


def test_k3_benchmark_accepts_two_runs_and_keeps_both_records(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    import board
    import numerics

    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "artifact.json").write_text("{}")
    prompts = {"512": list(range(512))}
    monkeypatch.setattr(numerics, "inputs", lambda: (prompts, {}))
    monkeypatch.setattr(numerics, "passed_gate", lambda *_: True)
    monkeypatch.setattr(board, "deploy", lambda *_: ("board", {}))
    monkeypatch.setattr(board, "environment", lambda *_: {})
    calls = []

    def execute(destination, tokens, *, steps, runs, warmup, run_log):
        assert run_log == tmp_path / "benchmark-samples.jsonl"
        calls.append((destination, tokens, runs, warmup, steps))
        return [{"prefill_ns": 2_000_000_000, "decode_ns": 1_000_000_000},
                {"prefill_ns": 4_000_000_000, "decode_ns": 2_000_000_000}], None

    monkeypatch.setattr(board, "execute", execute)
    script = EXAMPLE / "benchmark.py"
    monkeypatch.setattr(sys, "argv", [str(script), "--artifact", str(artifact),
                                      "--output", str(tmp_path), "--runs", "2", "--warmup", "1"])
    runpy.run_path(str(script), run_name="__main__")
    assert calls == [("board", prompts["512"], 2, 1, 128)]
    for name in ("runs.json", "result.json"):
        data = json.loads((tmp_path / name).read_text())
        assert data["status"] == "succeeded" and data["numerics"] == "pass"
        assert data["artifact"] == str(artifact)
        assert data["runs"] == [128, 64] and data["runs_ms"] == [1000 / 128, 1000 / 64]
        assert data["scenarios"]["pp512"]["runs"] == [256, 128]
    assert data["runs_file"] == "runs.json"


def test_k3_teacher_gate_keeps_exact_short_and_score_thresholds(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    from numerics import fixed_checks, teacher_checks

    short = list(range(32))
    long = list(range(128))
    reference = {"16": {"tokens": short}, "512": {"tokens": long}}
    report = {
        "cases": {
            "16": {"finite": True, "actual": short, "expected": short, "first_token": 0,
                   "token_scan": {"cosine": 0.999, "tokens": short}},
            "512": {"finite": True, "expected": long, "actual": long[:1], "first_token": 0},
        },
        "teacher_forced": {
            "reference_first_token": 0,
            "first_logit_cosine": 0.985, "relative_perplexity_delta": 0.01,
            "native": {"tokens": 128}, "llama_cpu": {"tokens": 128},
        },
    }
    assert fixed_checks(report, reference) and teacher_checks(report)
    evidence = report["teacher_forced"]
    for key, value in (("first_logit_cosine", 0.98499), ("relative_perplexity_delta", 0.01001),
                       ("reference_first_token", 1)):
        original = evidence[key]
        evidence[key] = value
        assert not teacher_checks(report)
        evidence[key] = original
    evidence["llama_cpu"]["tokens"] = 127
    assert not teacher_checks(report)
    del report["teacher_forced"]
    assert not teacher_checks(report)
    report["cases"]["16"]["token_scan"]["cosine"] = 0.998
    assert not fixed_checks(report, reference)


def test_k3_runner_profiles_only_measured_prefill_in_mode_two(tmp_path):
    import os
    import shutil
    import subprocess

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    header = tmp_path / "ftt/arch/spacemit/runtime.h"
    header.parent.mkdir(parents=True)
    header.write_text(r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace ftt::k3 {
using Index = int;
inline std::uint64_t monotonic_ns() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return std::uint64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}
inline void require(bool valid, const char *message) {
    if (!valid) throw std::runtime_error(message);
}
class Runtime {
    int iteration = -1;
    float output[2]{1.f, 0.f};

public:
    explicit Runtime(const char *) {}
    void reset() { ++iteration; }
    int step(const std::vector<int> &tokens, std::vector<std::uint64_t> *timing = nullptr) {
        require(!timing || iteration > 0, "warmup must be unprofiled");
        if (timing) *timing = {tokens.size(), tokens.size() + 10};
        return 0;
    }
    const float *logits() const { return output; }
    Index vocab() const { return 2; }
    Index max_batch() const { return 512; }
};
}
""")
    source = (EXAMPLE.parents[3] / "src/flagmega/codegen/cpp/platforms/spacemit/k3/runner.c")
    runner = tmp_path / "runner"
    subprocess.run([compiler, "-std=c++20", "-x", "c++", "-I", str(tmp_path), str(source),
                    "-o", str(runner)], check=True)
    for mode, decode in (("0", []), ("1", [1, 11]), ("2", [])):
        cmd = [str(runner), "artifact", "1,2", "--steps", "1", "--warmup", "1"]
        run = subprocess.run(cmd, env={**os.environ, "FLAGMEGA_K3_PROFILE": mode},
                             capture_output=True, text=True, check=True)
        row = json.loads(run.stdout)
        assert row["operator_spans_ns"] == decode
        if mode == "2":
            assert row["prefill_operator_spans_ns"] == [2, 12]
        else:
            assert "prefill_operator_spans_ns" not in row
