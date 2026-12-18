#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Enforce the Example 04 NVFP4 numerical acceptance specification."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
from unittest.mock import patch

from benchmark import OUTPUT_TOKENS, PROMPTS, generate, read_prompts, warm_up
from flagmega.errors import FlagMegaError, ReviewRequired
from flagmega.importer.models.qwen4_moe.importer import NUMERICAL_ACCEPTANCE

EXAMPLE = Path(__file__).resolve().parents[1]
BASELINE = EXAMPLE / NUMERICAL_ACCEPTANCE["baseline_artifact"]
BASELINE_CACHE = EXAMPLE / ".local/optimize/baseline_ppl_cache.json"
WAVE1_LOGITS = EXAMPLE / ".local/optimize/jobs/j1797285592-5ec5/first_logits_wave1.pt"
PPL_SPEC = NUMERICAL_ACCEPTANCE["perplexity"]
PPL_LENGTHS = tuple(PPL_SPEC["prompt_lengths"])


def verify_artifact(artifact, report):
    command = [sys.executable, "-m", "flagmega", "artifact", "verify", str(artifact), "--json"]
    print(f"Verifying {artifact}", file=sys.stderr, flush=True)
    completed = subprocess.run(command, stdout=subprocess.PIPE, text=True)
    try:
        result = json.loads(completed.stdout)
    except ValueError:
        result = {"stdout": completed.stdout}
    report.update(command=command, exit_code=completed.returncode, ok=result.get("ok") is True)
    if completed.returncode != 0 or not report["ok"]:
        report["response"] = result
        raise subprocess.CalledProcessError(completed.returncode or 1, command)
    report["target"] = result["artifact"]["target"]
    report["manifest_sha256"] = hashlib.sha256((artifact / "artifact.json").read_bytes()).hexdigest()


def loss_summary(losses):
    mean_nll = math.fsum(losses) / len(losses) if losses and all(map(math.isfinite, losses)) else None
    try:
        ppl = math.exp(mean_nll) if mean_nll is not None else None
    except OverflowError:
        ppl = None
    return {"target_tokens": len(losses), "mean_nll": mean_nll, "ppl": ppl}


def _nll_on_cpu(torch, logits, target_token_id):
    logits_cpu = logits.detach().cpu().double().reshape(1, -1)
    target = torch.tensor([target_token_id], dtype=torch.long)
    return float(torch.nn.functional.cross_entropy(logits_cpu, target, reduction="sum").item())


def evaluate_runtime(runtime, torch, prompts, device, *, check_graph=True):
    """Evaluate PPL, first-token logits, eager==graph parity, and 3,484-step self-argmax reusing one state."""
    state = runtime.create_state()
    eager_128 = None
    if check_graph:
        with patch.dict(os.environ, {"FLAGMEGA_DISABLE_CUDA_GRAPH": "1"}):
            eager_128, _ = generate(runtime, torch, prompts[128], device=device, count=OUTPUT_TOKENS, state=state)
        if hasattr(state, "_bench_io"):
            delattr(state, "_bench_io")
        if hasattr(runtime, "_clear_step_graphs"):
            runtime._clear_step_graphs()
        warm_up(runtime, torch, device, prompts[128], state=state)

    summaries = {}
    all_losses = []
    first_tokens = {}
    rows = {}
    first_logits_128 = None
    rollout_128 = None

    with torch.inference_mode():
        for length, prompt in prompts.items():
            step = 0
            prompt_finite_steps = 0
            greedy_finite_steps = 0
            invalid_logits_steps = []
            argmax_mismatch_steps = []
            losses = []
            final_logits_summary = None

            def check_token(logits, token):
                nonlocal step, prompt_finite_steps, greedy_finite_steps, final_logits_summary, first_logits_128
                step += 1
                finite = logits.dtype == torch.float32 and bool(torch.isfinite(logits).all().item())
                if not finite:
                    invalid_logits_steps.append(step)
                if logits.argmax().item() != int(token.item()):
                    argmax_mismatch_steps.append(step)
                if step <= length:
                    prompt_finite_steps += int(finite)
                    if length in PPL_LENGTHS and step < length:
                        losses.append(_nll_on_cpu(torch, logits, prompt[step]))
                    if step == length:
                        cpu_f32 = logits.detach().cpu().flatten()
                        if length == 128:
                            first_logits_128 = cpu_f32
                        next_tok = int(cpu_f32.argmax().item()) if finite else int(token.item())
                        final_logits_summary = {
                            "shape": list(logits.shape),
                            "dtype": str(logits.dtype),
                            "finite": finite,
                            "min": float(cpu_f32.min().item()) if finite else None,
                            "max": float(cpu_f32.max().item()) if finite else None,
                            "mean": float(cpu_f32.double().mean().item()) if finite else None,
                            "next_token": next_tok,
                        }
                        greedy_finite_steps += int(finite)
                else:
                    greedy_finite_steps += int(finite)

            graph = {}
            count = OUTPUT_TOKENS if check_graph or length == 128 else 1
            ids, _ = generate(runtime, torch, prompt, device=device, count=count,
                              check_token=check_token, graph_report=graph if check_graph else None, state=state)
            key = str(length)
            first_tokens[key] = ids[0]
            summary = {
                "finite": prompt_finite_steps == length,
                "finite_steps": prompt_finite_steps,
                "steps": length,
                "final_logits": final_logits_summary,
            }
            if losses:
                summary.update(loss_summary(losses))
                all_losses.extend(losses)
            summaries[key] = summary
            if length == 128:
                rollout_128 = {
                    "prompt_length": 128,
                    "token_ids": ids,
                    "finite_steps": greedy_finite_steps,
                    "finite": greedy_finite_steps == OUTPUT_TOKENS,
                }
            expected_steps = length + count - 1
            rows[key] = {
                "checked_steps": step,
                "expected_steps": expected_steps,
                "finite_fp32_logits": not invalid_logits_steps,
                "exact_greedy": not argmax_mismatch_steps,
                "invalid_logits_steps": invalid_logits_steps,
                "argmax_mismatch_steps": argmax_mismatch_steps,
                "generated_token_ids": ids,
                **graph,
            }
            print(f"Checked {step} teacher-forced + decode steps for prompt {length}", file=sys.stderr, flush=True)

    ppl_doc = {
        "finite": rollout_128["finite"] and all(summary["finite"] for summary in summaries.values()),
        "aggregate": loss_summary(all_losses),
        "prompts": summaries,
        "first_tokens": first_tokens,
        "greedy_rollout": rollout_128,
    }
    return ppl_doc, rows, eager_128, first_logits_128


def baseline_perplexity(torch, load, prompts, device, manifest_sha256):
    if manifest_sha256 != NUMERICAL_ACCEPTANCE["baseline_manifest_sha256"]:
        raise ValueError("The verified baseline manifest does not match the pinned SHA-256.")
    identity = {
        "schema": "flagmega.qwen4-perplexity/v1",
        "artifact_sha256": manifest_sha256,
        "prompts_sha256": hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest(),
    }
    if BASELINE_CACHE.exists():
        cached = json.loads(BASELINE_CACHE.read_text())
        if any(cached.get(key) != value for key, value in identity.items()):
            raise ValueError(f"Baseline cache {BASELINE_CACHE} does not match the artifact, prompts, and protocol.")
        first_tokens = cached.get("first_tokens", {})
        if (first_tokens.keys() != {str(length) for length in prompts}
                or any(type(token) is not int or token < 0 for token in first_tokens.values())
                or not compare_perplexity(cached, cached)["pass"]):
            raise ValueError(f"Baseline cache {BASELINE_CACHE} is incomplete or invalid.")
        return cached

    print(f"Measuring baseline {BASELINE}", file=sys.stderr, flush=True)
    runtime = load(BASELINE, device=device)
    try:
        ppl_doc, _, _, _ = evaluate_runtime(runtime, torch, prompts, device, check_graph=False)
        baseline = {**identity, "artifact": str(BASELINE.resolve()), **ppl_doc}
    finally:
        runtime.close()
    del runtime
    gc.collect()
    if torch.device(device).type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    if compare_perplexity(baseline, baseline)["pass"]:
        with NamedTemporaryFile(mode="w", dir=BASELINE_CACHE.parent, delete=False) as tmp:
            temporary = Path(tmp.name)
            try:
                tmp.write(json.dumps(baseline, indent=2, allow_nan=False) + "\n")
                tmp.flush()
                temporary.replace(BASELINE_CACHE)
            finally:
                temporary.unlink(missing_ok=True)
    return baseline


def compare_perplexity(candidate, baseline):
    def compare(actual, expected, target_tokens, limit):
        candidate_ppl, baseline_ppl = actual["ppl"], expected["ppl"]
        delta = relative = None
        if all(ppl is not None and math.isfinite(ppl) and ppl > 0 for ppl in (candidate_ppl, baseline_ppl)):
            delta = candidate_ppl - baseline_ppl
            relative = delta / baseline_ppl
        return {
            "target_tokens": actual["target_tokens"],
            "baseline_mean_nll": expected["mean_nll"],
            "candidate_mean_nll": actual["mean_nll"],
            "baseline_ppl": baseline_ppl,
            "candidate_ppl": candidate_ppl,
            "delta_ppl": delta,
            "rel_delta_ppl_pct": relative * 100 if relative is not None else None,
            "max_rel_ppl_increase": limit,
            "pass": (relative is not None and relative <= limit
                     and actual["target_tokens"] == expected["target_tokens"] == target_tokens),
        }

    aggregate = compare(candidate["aggregate"], baseline["aggregate"], PPL_SPEC["target_tokens"],
                        PPL_SPEC["max_aggregate_rel_increase"])
    per_prompt = {
        str(length): compare(candidate["prompts"][str(length)], baseline["prompts"][str(length)], length - 1,
                             PPL_SPEC["max_prompt_rel_increase"])
        for length in PPL_LENGTHS
    }
    finite = candidate["finite"] and baseline["finite"]
    passed = finite and aggregate["pass"] and all(row["pass"] for row in per_prompt.values())
    return {
        "numerics": "pass" if passed else "fail",
        "finite": finite,
        **aggregate,
        "pass": passed,
        "per_prompt": per_prompt,
        "baseline": baseline,
        "candidate": candidate,
    }


def wave1_cosine(torch, logits):
    if not WAVE1_LOGITS.exists():
        return {"status": "skipped", "reason": "Wave-1 reference logits are absent", "pass": True}
    reference = torch.load(WAVE1_LOGITS, map_location="cpu", weights_only=True)[128].flatten()
    valid = (logits is not None and reference.shape == logits.shape and reference.dtype == logits.dtype == torch.float32
             and torch.isfinite(reference).all().item() and torch.isfinite(logits).all().item())
    cosine = float(torch.nn.functional.cosine_similarity(reference, logits, dim=0)) if valid else None
    if cosine is not None and not math.isfinite(cosine):
        cosine = None
    top1 = bool(valid and reference.argmax().item() == logits.argmax().item())
    limit = NUMERICAL_ACCEPTANCE["wave1_first_token_logits"]["min_fp32_cosine"]
    passed = top1 and cosine is not None and cosine >= limit
    return {"status": "passed" if passed else "failed", "reference": str(WAVE1_LOGITS), "prompt_length": 128,
            "cosine": cosine, "min_cosine": limit, "top1_agreement": top1, "pass": passed}


def first_token_agreement(rows, baseline):
    comparisons = {}
    for length, row in rows.items():
        actual = row["generated_token_ids"][0]
        expected = baseline["first_tokens"][length]
        comparisons[length] = {"baseline": expected, "candidate": actual, "match": actual == expected}
    matched = sum(row["match"] for row in comparisons.values())
    required = NUMERICAL_ACCEPTANCE["first_token_greedy_agreement"]["required_matches"]
    return {"matched": matched, "required": required, "prompts": comparisons, "pass": matched == required}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--prompts", type=Path, default=PROMPTS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = {
        "artifact": str(args.artifact.resolve()), "device": args.device, "acceptance_spec": NUMERICAL_ACCEPTANCE,
        "status": "failed", "numerics": "fail", "artifact_verification": {}, "baseline_verification": {},
    }
    exit_code = 1
    try:
        prompts = read_prompts(args.prompts)
        if prompts != read_prompts(PROMPTS):
            raise ValueError("The pinned baseline and Wave-1 reference require the official Example 04 prompt IDs.")
        with ThreadPoolExecutor(max_workers=2) as workers:
            candidate_verification = workers.submit(verify_artifact, args.artifact, report["artifact_verification"])
            baseline_verification = workers.submit(verify_artifact, BASELINE, report["baseline_verification"])
            candidate_verification.result()
            baseline_verification.result()

        import torch
        from flagmega.runtime import load

        baseline = baseline_perplexity(torch, load, prompts, args.device,
                                       report["baseline_verification"]["manifest_sha256"])
        print(f"Measuring candidate {args.artifact}", file=sys.stderr, flush=True)
        runtime = load(args.artifact, device=args.device)
        try:
            ppl_doc, rows, eager_128, first_logits_128 = evaluate_runtime(
                runtime, torch, prompts, args.device, check_graph=True
            )
            candidate = {"artifact": report["artifact"], **ppl_doc}
            report["perplexity"] = compare_perplexity(candidate, baseline)
            report["prompts"] = rows
            graph_row = rows["128"]
            replayed = bool(graph_row.get("cuda_graph_replay"))
            graph_ids = graph_row["generated_token_ids"]
            report["eager_vs_graph"] = {
                "prompt_length": 128,
                "eager_token_ids": eager_128,
                "graph_token_ids": graph_ids,
                "two_phase_cuda_graph_replay": replayed,
                "pass": replayed and len(eager_128) == OUTPUT_TOKENS and eager_128 == graph_ids,
            }
            checked_steps = sum(row["checked_steps"] for row in rows.values())
            report["finite_fp32_self_argmax"] = {
                "checked_steps": checked_steps,
                "pass": (checked_steps == NUMERICAL_ACCEPTANCE["finite_fp32_self_argmax"]["steps"]
                         and all(row["checked_steps"] == row["expected_steps"] and row["finite_fp32_logits"]
                                 and row["exact_greedy"] for row in rows.values())),
            }
            report["wave1_logit_cosine"] = wave1_cosine(torch, first_logits_128)
            report["first_token_agreement"] = first_token_agreement(rows, baseline)
        finally:
            runtime.close()
        gates = ("perplexity", "first_token_agreement", "wave1_logit_cosine", "eager_vs_graph",
                 "finite_fp32_self_argmax")
        report["failed_gates"] = [gate for gate in gates if not report[gate]["pass"]]
        if not report["failed_gates"]:
            report.update(status="passed", numerics="pass")
            exit_code = 0
    except (FlagMegaError, OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        report["error"] = str(error)
        if isinstance(error, subprocess.CalledProcessError):
            exit_code = error.returncode
        elif isinstance(error, ReviewRequired):
            exit_code = 30

    document = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(document)
    print(document, end="")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
