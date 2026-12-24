# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gate K3 timing on short greedy parity and long teacher-forced agreement."""

import argparse
import hashlib
import json
import math
import shlex
from pathlib import Path

import numpy as np

from board import ARTIFACT, JOB, MODEL, REMOTE_ROOT, SSH, deploy, execute, pin, write_json
from scoring import CHECKOUT, SHARD, cosine, native_scores, perplexity, tokens

HERE = Path(__file__).resolve().parent
PROMPTS = HERE / "prompts.json"
REFERENCE = HERE / "reference_tokens.json"
SCORING_EVIDENCE = ARTIFACT.parents[1] / "jobs" / "s0-baseline-measure"
POLICY = "qwen4-k3-canonical-cpu-v1"


def inputs():
    prompts = json.loads(PROMPTS.read_text())
    reference = json.loads(REFERENCE.read_text())
    if reference["temperature"] != 0 or reference["mtp"] is not False:
        raise ValueError("The llama.cpp reference must use greedy decoding with MTP disabled.")
    return prompts, reference


def fixture_digest(prompts, reference):
    payload = json.dumps([prompts, reference], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def fixed_checks(report, reference):
    short, long = (report["cases"][length] for length in ("16", "512"))
    scan = short["token_scan"]
    for length, count, case in (("16", 32, short), ("512", 128, long)):
        expected = reference[length]["tokens"]
        if (len(expected) != count or case["finite"] is not True or case["expected"] != expected
                or case["first_token"] != expected[0] or case["actual"][:1] != expected[:1]):
            return False
    return (short["actual"] == short["expected"] == scan["tokens"]
            and math.isfinite(scan["cosine"]) and scan["cosine"] >= 0.999)


def teacher_checks(report):
    evidence = report.get("teacher_forced", {})
    return (
        evidence.get("reference_first_token") == report["cases"]["512"]["first_token"]
        and 0.985 <= evidence.get("first_logit_cosine", 0) <= 1.0
        and 0 <= evidence.get("relative_perplexity_delta", 1) <= 0.01
        and evidence.get("llama_cpu", {}).get("tokens") == 128
        and evidence.get("native", {}).get("tokens") == 128
    )


def passed_gate(path, artifact, prompts, reference):
    if not path.is_file():
        return False
    report = json.loads(path.read_text())
    return (report.get("status") == "pass" and report.get("policy") == POLICY
            and report.get("artifact") == pin(artifact)
            and report.get("reference_revision") == reference["llama_cpp_revision"]
            and report.get("fixture_sha256") == fixture_digest(prompts, reference)
            and fixed_checks(report, reference) and teacher_checks(report))


def canonical_scores(directory, prompt, targets, revision):
    # Reuse the canonical CPU capture from the diagnostic job. Recompute every
    # comparison from its FP32 logits and per-target losses.
    capture = directory / "llama-canonical-cpu.json"
    logits = directory / "llama-canonical-cpu-first-logits.f32"
    diagnosis = json.loads((directory / "canonical-cpu-diagnosis.json").read_text())
    data = json.loads(capture.read_text())
    argv = [
        "env", "-u", "GGML_BACKEND_PATH", "GGML_SPACEMIT_BACKEND=0",
        f"{REMOTE_ROOT}/diagnostics/llama_score_cpu", f"{CHECKOUT}/build/bin",
        f"{MODEL}/{SHARD}", tokens(prompt), tokens(targets), f"{REMOTE_ROOT}/diagnostics/llama-cpu-first-logits.f32",
    ]
    if diagnosis["reference_revision"] != revision or data["command"] != [*SSH, shlex.join(argv)]:
        raise ValueError("Canonical CPU capture does not match the pinned llama.cpp revision and fixture.")
    return data["rows"], logits.read_bytes()


def captured_native(directory, evidence, prompt, targets):
    report_path = directory / "numerics.json"
    if not report_path.is_file():
        return None
    report = json.loads(report_path.read_text())
    if any(report.get(key) != evidence[key] for key in ("artifact", "reference_revision", "fixture_sha256")):
        return None
    capture = json.loads((directory / "k3-teacher.json").read_text())
    command = capture["command"]
    argv = shlex.split(command[-1])
    destination = argv[3]
    scorer = hashlib.sha256((directory / "k3_score_runner").read_bytes()).hexdigest()[:16]
    expected = [
        "env", "FLAGMEGA_K3_THREADS=8", f"{destination}/k3-score-{scorer}", destination, tokens(prompt),
        "--teacher-force", tokens(targets), "--logits", f"{destination}/teacher-first-logits.f32",
    ]
    if command[:-1] != list(SSH) or not destination.startswith(f"{REMOTE_ROOT}/") or argv != expected:
        raise ValueError("Native capture does not match the pinned scoring runner and fixture.")
    greedy_raw = (directory / "k3-greedy-first-logits.f32").read_bytes()
    teacher_raw = (directory / "k3-teacher-first-logits.f32").read_bytes()
    return report["cases"], greedy_raw, capture["rows"], teacher_raw


def live_greedy(destination, output, evidence, cases):
    for length, prompt, expected in cases:
        steps = len(expected) - 1 if length == "16" else 0
        results, raw = execute(destination, prompt, steps=steps, logits=True)
        row = results[0]
        logits = np.frombuffer(raw, dtype="<f4")
        finite = logits.size > 0 and bool(np.isfinite(logits).all()) and row["finite"] is True
        if not finite or np.argmax(logits) != expected[0] or row["tokens"][:1] != expected[:1]:
            raise RuntimeError(f"K3 finite logits or first-token agreement failed for the {length}-token prompt.")
        case = {
            "expected": expected, "actual": row["tokens"], "finite": finite, "first_token": int(np.argmax(logits)),
            "rss_kib": row["max_rss_kib"], "prefill_ns": row["prefill_ns"],
        }
        evidence["cases"][length] = case
        if length == "16":
            scan, raw_scan = execute(destination, prompt, steps=steps, scan=True, logits=True)
            scan_cosine = cosine(raw, raw_scan)
            case["token_scan"] = {"cosine": scan_cosine, "tokens": scan[0]["tokens"]}
            if case["actual"] != expected or scan[0]["tokens"] != expected or scan_cosine < 0.999:
                raise RuntimeError("K3 short greedy parity or prefill-versus-scan cosine failed.")
            write_json(output, evidence)
    return raw


def gate(artifact, destination, output, *, prompts=None, reference=None, scoring_dir=SCORING_EVIDENCE):
    if prompts is None or reference is None:
        prompts, reference = inputs()
    evidence = {
        "status": "running", "policy": POLICY, "artifact": pin(artifact),
        "reference_revision": reference["llama_cpp_revision"], "cases": {},
        "fixture_sha256": fixture_digest(prompts, reference),
    }
    write_json(output, evidence)
    try:
        short_prompt, long_prompt = prompts["16"], prompts["512"]
        short_targets, long_targets = reference["16"]["tokens"], reference["512"]["tokens"]
        if (len(short_prompt), len(long_prompt), len(short_targets), len(long_targets)) != (16, 512, 32, 128):
            raise ValueError("Expected 16/512 prompt tokens and 32/128 continuation tokens.")
        reference_rows, reference_raw = canonical_scores(
            scoring_dir, long_prompt, long_targets, reference["llama_cpp_revision"],
        )
        capture = captured_native(scoring_dir, evidence, long_prompt, long_targets)
        if capture is None:
            cases = (("16", short_prompt, short_targets), ("512", long_prompt, long_targets))
            raw = live_greedy(destination, output, evidence, cases)
            native_rows, native_raw = native_scores(
                destination, scoring_dir / "k3_score_runner", long_prompt, long_targets, output.parent,
            )
        else:
            evidence["cases"], raw, native_rows, native_raw = capture
            evidence["native_capture"] = str(scoring_dir)

        output.with_name("k3-greedy-first-logits.f32").write_bytes(raw)
        first_cosine = cosine(raw, reference_raw)
        reference_first = int(np.argmax(np.frombuffer(reference_raw, dtype="<f4")))
        if reference_first != long_targets[0] or reference_rows[0]["argmax"] != reference_first or first_cosine < 0.985:
            raise RuntimeError(f"K3 long first-token agreement or FP32 logit cosine failed (cosine {first_cosine}).")
        reference_ppl = perplexity(reference_rows, long_targets)
        if (native_raw != raw or native_rows[0]["argmax"] != reference_first
                or np.argmax(np.frombuffer(raw, dtype="<f4")) != reference_first):
            raise RuntimeError("Teacher forcing did not reproduce the native runner's first logits and token.")
        native_ppl = perplexity(native_rows, long_targets)
        evidence["teacher_forced"] = {
            "reference_capture": str(scoring_dir), "reference_first_token": reference_first,
            "first_logit_cosine": first_cosine, "llama_cpu": reference_ppl, "native": native_ppl,
            "relative_perplexity_delta": abs(native_ppl["perplexity"] / reference_ppl["perplexity"] - 1),
        }
        if not fixed_checks(evidence, reference) or not teacher_checks(evidence):
            raise RuntimeError("K3 numerical acceptance failed, including the 1% teacher-forced perplexity limit.")
    except Exception as error:
        evidence["status"] = "fail"
        evidence["error"] = str(error)
        write_json(output, evidence)
        raise
    evidence["status"] = "pass"
    write_json(output, evidence)
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=ARTIFACT)
    parser.add_argument("--output", type=Path, default=JOB / "numerics.json")
    parser.add_argument("--scoring-dir", type=Path, default=SCORING_EVIDENCE,
                        help="Diagnostic output containing the canonical CPU capture and native scoring runner.")
    args = parser.parse_args()
    artifact = args.artifact.resolve()
    remote, _ = deploy(artifact)
    gate(artifact, remote, args.output, scoring_dir=args.scoring_dir.resolve())
