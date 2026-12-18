#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure complete host-visible greedy NextN MTP decode after its numerical gate."""

import argparse
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path

for _path in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1] / "benchmark"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import torch

from benchmark import environment
from build_mtp_suite import BASELINE_SUITE, BASELINE_T6, HERE, PROFILE_INPUT, seed_triton_cache
from numerics_mtp import (
    DECODE_TOKENS, DRAFT_COUNTS, numerical_gate, open_session, open_verifier, prefix_match, verify_suite,
)

TARGET_WEIGHT_BYTES = 14_298_102_272
DRAFT_WEIGHT_BYTES = 901_145_248
PEAK_BYTES_PER_SECOND = 448e9
BOUNDARY = ("Batch-one greedy, 32-token untimed prefill, then 127 host-visible tokens. "
            "Timing includes draft proposals, batched verification, greedy acceptance, rollback, "
            "target replay, draft KV synchronization and host readback. "
            "Final speculative step is executed in full; output is capped at 127 timed tokens.")
TRANSACTION_BOUNDARY = ("Batch-one greedy, 32-token untimed prefill, then 127 host-visible tokens. "
                        "Timing includes draft proposals, batched verification, greedy acceptance, "
                        "GDN prefix commit, headless draft KV synchronization and host readback. "
                        "Final speculative step is executed in full and output is capped at 127 tokens.")


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def measurements(k, run, result, first_token):
    elapsed = result.elapsed_ms
    if elapsed is None or not math.isfinite(elapsed) or elapsed <= 0:
        raise RuntimeError(f"Invalid elapsed time for mtp={k}, run {run}: {elapsed}")
    step_ms = elapsed / result.steps
    step_weight_bytes = TARGET_WEIGHT_BYTES + k * DRAFT_WEIGHT_BYTES
    timed_tokens = len(result.tokens)
    return {
        "mtp": k,
        "run": run,
        "first_token": first_token,
        "elapsed_ms": elapsed,
        "steps": result.steps,
        "accepted_tokens": result.accepted_tokens,
        "drafted_tokens": result.drafted_tokens,
        "acceptance_rate": result.accepted_tokens / result.drafted_tokens,
        "committed_tokens": result.committed_tokens,
        "timed_tokens": timed_tokens,
        "token_ids": result.tokens,
        "ms_per_token": elapsed / timed_tokens,
        "tokens_per_s": timed_tokens * 1000.0 / elapsed,
        "step_ms": step_ms,
        "step_weight_bytes": step_weight_bytes,
        "bw_util_pct": 100.0 * step_weight_bytes / ((step_ms * 1e-3) * PEAK_BYTES_PER_SECOND),
    }


def summarize(rows):
    return "; ".join(
        f"mtp={k} " + ", ".join(f"{row['tokens_per_s']} tok/s / {row['step_ms']} ms/step / {row['bw_util_pct']}% BW"
                                for row in rows if row["mtp"] == k)
        for k in DRAFT_COUNTS
    )


def aggregate_rounds(command, rows, count, run_environment):
    rounds = [[row for row in rows if row["run"] == index] for index in range(count)]
    complete = [group for group in rounds if len(group) == len(DRAFT_COUNTS)]
    return {"command": command,
            "runs": [min(row["bw_util_pct"] for row in group) for group in complete],
            "runs_ms": [sum(row["ms_per_token"] for row in group) / len(DRAFT_COUNTS) for group in complete],
            "unit": "%", "environment": run_environment}


def run(args):
    suite = args.suite.resolve()
    job_dir = Path(os.environ.get("FLAGMEGA_JOB_DIR") or args.runs_json.parent)
    result_path = job_dir / "result.json"
    baseline = suite == BASELINE_SUITE
    profile = suite.parent / "g001_verify_t6"
    artifact = BASELINE_T6 if baseline else profile if profile.resolve() == suite / "verify_t6" else suite / "verify_t6"
    files = [str(HERE / "mtp" / name) for name in ("build_mtp_suite.py", "benchmark_mtp.py", "numerics_mtp.py")]
    repo = HERE.parents[2]
    if baseline:
        files.extend(str(repo / name) for name in (
            "src/flagmega/codegen/triton/kernel_call_renderers.py",
            "src/flagmega/codegen/triton/renderers/matmul/interleaved_projection.py",
            "src/flagmega/runtime/programs/speculative.py",
            "tests/codegen/triton/test_owner_local_rows_t6.py",
        ))
    else:
        files.extend(str(repo / name) for name in (
            "src/flagmega/runtime/backends/triton/kernels/nvidia/sm120/gdn_q8.py",
            "tests/codegen/triton/candidates/test_gdn_fused_2launch_q8.py",
        ))
    files.extend(map(str, (suite / "suite.json", args.runs_json, args.detail_json, result_path)))
    if (suite / "verify_t6/artifact.json").is_file():
        files.append(str(suite / "verify_t6"))
    if (artifact / "artifact.json").is_file():
        files.append(str(artifact))
    if baseline and PROFILE_INPUT.is_file():
        files.append(str(PROFILE_INPUT))
    command = shlex.join([sys.executable, *sys.argv])
    detail = {"command": command, "suite": str(suite), "artifact": str(artifact),
              "boundary": BOUNDARY, "numerics": "pending", "warmups": [], "measurements": []}
    rows = detail["measurements"]
    artifact_digest = None
    active_run = None
    try:
        detail["environment"] = environment(torch)
        seed_triton_cache()
        detail["suite_config"] = json.loads((suite / "suite.json").read_text())
        config = verify_suite(suite)
        transactional = config.get("transactional_commit", False)
        if transactional:
            detail["boundary"] = TRANSACTION_BOUNDARY
        artifact_digest = hashlib.sha256((artifact / "artifact.json").read_bytes()).hexdigest()
        detail["artifact_sha256"] = artifact_digest
        with torch.cuda.device(args.device), open_session(suite, config, args.device) as (session, shared):
            detail.update(first_token=session.first_token, prefill_logits_finite=True)
            if transactional:
                gate = numerical_gate(suite, session, shared, max_steps=12)
                detail["numerical_gate"] = gate
                verified_tokens = {case["mtp"]: case["full_transaction_tokens"] for case in gate["cases"]}
                detail["numerics"] = "pass"
            for k in DRAFT_COUNTS:
                with open_verifier(suite, session, shared, k) as verify:
                    warmup = session.decode(verify, max_steps=4, check=True)
                    warmup_record = {"mtp": k, "steps": warmup.steps, "logits_finite": True,
                                     "token_ids": warmup.tokens}
                    detail["warmups"].append(warmup_record)
                    print(json.dumps({"phase": "warmup", **warmup_record}), flush=True)
                    expected = None
                    for index in range(args.runs):
                        active_run = {"mtp": k, "run": index}
                        print(json.dumps({**active_run, "status": "started"}), flush=True)
                        result = session.decode(verify, measure=True)
                        row = measurements(k, index, result, session.first_token)
                        rows.append(row)
                        save_json(args.detail_json, detail)
                        session.check_final_logits(verify)
                        row["final_logits_finite"] = True
                        if row["timed_tokens"] < DECODE_TOKENS:
                            raise RuntimeError(f"mtp={k}, run {index} emitted only {row['timed_tokens']} timed tokens")
                        if transactional and result.tokens != verified_tokens[k]:
                            difference = prefix_match(result.tokens, verified_tokens[k])
                            raise RuntimeError(f"mtp={k}, run {index} differs from verified decode: {difference}")
                        if expected is None:
                            expected = result.tokens
                        elif result.tokens != expected:
                            difference = prefix_match(result.tokens, expected)
                            raise RuntimeError(f"mtp={k}, run {index} differs from run 0: {difference}")
                        row["matches_run_0"] = True
                        print(json.dumps(row), flush=True)
                        save_json(args.detail_json, detail)
                        active_run = None
            reference = session.plain_greedy(DECODE_TOKENS)
            detail["t1_token_ids"] = reference
            for record in (*detail["warmups"], *rows):
                record["prefix_vs_t1"] = prefix_match(record["token_ids"], reference)
            detail["numerics"] = "pass"
            detail["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(args.device)
            detail["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(args.device)
            detail["max_sampled_device_used_bytes"] = session.device_used_bytes
        detail["status"] = "succeeded"
        runs = aggregate_rounds(command, rows, args.runs, detail["environment"])
        summary = summarize(rows)
        save_json(args.runs_json, runs)
        save_json(args.detail_json, detail)
        save_json(result_path, {"status": "succeeded", "summary": summary, "numerics": "pass",
                                "runs_file": args.runs_json.name, "artifact": str(artifact), "files": files,
                                "notes": f"artifact_sha256={artifact_digest}; {summary}"})
        print(json.dumps(runs, indent=2), flush=True)
    except Exception as error:
        numerics = "pass" if detail["numerics"] == "pass" else "fail"
        detail.update(status="failed", numerics=numerics, error=str(error))
        if active_run is not None:
            detail["failed_run"] = active_run
        completed = [row for row in rows if active_run != {"mtp": row["mtp"], "run": row["run"]}]
        save_json(args.runs_json, aggregate_rounds(command, completed, args.runs, detail.get("environment", {})))
        save_json(args.detail_json, detail)
        save_json(result_path, {"status": "failed", "summary": str(error), "numerics": numerics,
                                "runs_file": args.runs_json.name, "artifact": str(artifact), "files": files,
                                "notes": f"artifact_sha256={artifact_digest or 'unavailable'}; "
                                + f"Recorded {len(rows)} timed runs in {args.detail_json.name}."})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--runs-json", type=Path, required=True)
    parser.add_argument("--detail-json", type=Path, required=True)
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must be at least 2")
    try:
        run(args)
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from error


if __name__ == "__main__":
    main()
