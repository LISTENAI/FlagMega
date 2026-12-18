#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check decode numerics against the saved HF BF16 reference, or prepare a profile input."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile


BENCH = Path(__file__).resolve().parent
PROMPTS = BENCH / "prompts.json"
REFERENCE = BENCH / "reference_ppl.json"
PROMPT_LEN = 32
GEN_LEN = 256
EVAL_LEN = 256
GREEDY_LEN = 64


def write_json(path, payload):
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as output:
        output.write(text)
    os.replace(output.name, path)


def tokens_from(document, key, length):
    tokens = document[key]
    if not isinstance(tokens, list) or len(tokens) != length or any(
        type(token) is not int or token < 0 for token in tokens
    ):
        raise ValueError(f"{key} must contain exactly {length} nonnegative integer token IDs")
    return tokens


def read_prompt(path):
    prompt = json.loads(path.read_text())
    if prompt["prompt_len"] != PROMPT_LEN or prompt["gen_len"] != GEN_LEN:
        raise ValueError("Benchmark prompts must specify ISL 32 and OSL 256")
    return tokens_from(prompt, "prompt_ids", PROMPT_LEN)


def verify_artifact(artifact):
    command = [sys.executable, "-m", "flagmega", "artifact", "verify", str(artifact), "--json"]
    verification = subprocess.run(command, capture_output=True, text=True, check=True)
    if verification.stderr:
        print(verification.stderr, end="", file=sys.stderr)
    report = json.loads(verification.stdout)
    if report.get("ok") is not True or report["artifact"]["status"] != "executable":
        raise ValueError("FlagMega verification must pass for an executable artifact")
    return {key: report["module"][key] for key in ("stage", "dialect", "semantic_hash")}


def record_step(backend, token, logits, lengths, index):
    backend.append(token)
    logits[index].copy_(backend.logits[0])
    lengths[index].copy_(backend.state.seq_lens[0])


def check(artifact, prompts, reference_path, device, verification):
    import torch
    from torch.nn import functional as F

    from flagmega.serving.backend import ArtifactBackend

    prompt = read_prompt(prompts)
    reference = json.loads(reference_path.read_text())
    eval_ids = tokens_from(reference, "eval_token_ids", EVAL_LEN)
    hf_tokens = tokens_from(reference, "hf_greedy_tokens", GEN_LEN)
    hf_ppl = float(reference["hf_ppl"])
    if not math.isfinite(hf_ppl) or hf_ppl <= 0:
        raise ValueError("hf_ppl must be finite and positive")
    if hf_tokens[0] != reference["hf_first_token"]:
        raise ValueError("The first token in the HF reference is inconsistent")
    rollout_steps = len(prompt) + GREEDY_LEN - 1

    with torch.inference_mode(), torch.cuda.device(device):
        backend = ArtifactBackend.load(artifact, device=device)
        try:
            if max(EVAL_LEN, rollout_steps) > backend.capacity:
                raise ValueError("The numerical workloads exceed KV capacity")
            if max(eval_ids + prompt + hf_tokens) >= backend.vocab_size:
                raise ValueError("Reference or prompt token exceeds the artifact vocabulary")

            teacher_logits = torch.empty((EVAL_LEN, backend.vocab_size), device=device,
                                         dtype=torch.float32)
            teacher_lengths = torch.empty(EVAL_LEN, device=device, dtype=torch.int32)
            backend.reset()
            for i, token in enumerate(eval_ids):
                record_step(backend, token, teacher_logits, teacher_lengths, i)
            labels = torch.tensor(eval_ids[1:], device=device, dtype=torch.long)
            mean_nll = F.cross_entropy(teacher_logits[:-1], labels, reduction="mean").item()
            nan_count = int(torch.isnan(teacher_logits).sum().item())
            inf_count = int(torch.isinf(teacher_logits).sum().item())
            teacher_state_ok = teacher_lengths.tolist() == list(range(1, EVAL_LEN + 1))

            backend.reset()
            rollout_logits = torch.empty((rollout_steps, backend.vocab_size), device=device,
                                         dtype=torch.float32)
            rollout_lengths = torch.empty(rollout_steps, device=device, dtype=torch.int32)
            for i, token in enumerate(prompt):
                record_step(backend, token, rollout_logits, rollout_lengths, i)
            generated = [backend.sample()]
            for i in range(len(prompt), rollout_steps):
                record_step(backend, generated[-1], rollout_logits, rollout_lengths, i)
                generated.append(backend.sample())
            nan_count += int(torch.isnan(rollout_logits).sum().item())
            inf_count += int(torch.isinf(rollout_logits).sum().item())
            rollout_state_ok = rollout_lengths.tolist() == list(range(1, rollout_steps + 1))
        finally:
            backend.close()

    try:
        candidate_ppl = math.exp(mean_nll) if math.isfinite(mean_nll) else None
    except OverflowError:
        candidate_ppl = None
    delta = None if candidate_ppl is None else candidate_ppl - hf_ppl
    relative = None if delta is None else abs(delta) / hf_ppl
    finite = nan_count == 0 and inf_count == 0
    state_ok = teacher_state_ok and rollout_state_ok
    unique_tokens = len(set(generated))
    match_prefix = next((i for i, (actual, expected) in enumerate(zip(generated[:32], hf_tokens[:32]))
                         if actual != expected), 32)
    passed = (finite and state_ok and unique_tokens >= 8 and delta is not None
              and abs(delta) <= 0.20 and relative <= 0.02)
    return {
        "numerics": "pass" if passed else "fail",
        "candidate_ppl": candidate_ppl,
        "hf_ppl": hf_ppl,
        "delta_ppl": delta,
        "rel_ppl_error": relative,
        "first_token": generated[0],
        "hf_first_token": hf_tokens[0],
        "greedy_match_prefix_32": match_prefix,
        "greedy_unique_tokens": unique_tokens,
        "logits_finite": finite,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "sequence_length_ok": state_ok,
        "teacher_forced_predictions": EVAL_LEN - 1,
        "verification": verification,
    }


def make_profile_input(artifact, out, device):
    import torch

    from flagmega.runtime import load

    token_ids = torch.tensor([read_prompt(PROMPTS)[0]], dtype=torch.int32)
    # opt profile capture and opt kernel trace load a tensor for the stateful
    # ABI. The runner allocates its own state and output buffers.
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(token_ids, out)
    with torch.cuda.device(device):
        runtime = load(artifact, device=device)
        try:
            loaded = torch.load(out, map_location=device, weights_only=True)
            state = runtime.create_state()
            outputs = runtime.create_outputs()
            if runtime.result_kind == "logits_token_state":
                runtime.prepare(loaded, state, logits=outputs[0], next_token=outputs[1])
            elif runtime.result_kind == "tensor_state":
                runtime.prepare(loaded, state, output=outputs)
            else:
                raise ValueError(f"Unsupported profile input ABI: {runtime.result_kind}")
            if loaded.shape != (1,) or loaded.dtype != torch.int32 or not torch.equal(
                loaded.cpu(), token_ids
            ):
                raise ValueError("Profile input did not round-trip as the expected int32[1] token")
        finally:
            runtime.close()
    return {"profile_input": str(out), "shape": list(token_ids.shape),
            "dtype": "int32", "token_ids": token_ids.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    check_parser = modes.add_parser("check")
    check_parser.add_argument("--prompts", type=Path, default=PROMPTS)
    check_parser.add_argument("--reference", type=Path, default=REFERENCE)
    profile = modes.add_parser("make-profile-input")
    profile.add_argument("--out", type=Path, required=True)
    for command in (check_parser, profile):
        command.add_argument("artifact", type=Path)
        command.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    try:
        verification = verify_artifact(args.artifact)
        if args.mode == "check":
            result = check(args.artifact, args.prompts, args.reference, args.device, verification)
            status = 0 if result["numerics"] == "pass" else 1
        else:
            result = make_profile_input(args.artifact, args.out, args.device)
            status = 0
    except subprocess.CalledProcessError as error:
        result = {"numerics": "fail", "error": str(error), "verification_stdout": error.stdout,
                  "verification_stderr": error.stderr}
        status = error.returncode
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        result = {"numerics": "fail", "error": str(error)}
        status = 1

    print(json.dumps(result, indent=2, allow_nan=False))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
