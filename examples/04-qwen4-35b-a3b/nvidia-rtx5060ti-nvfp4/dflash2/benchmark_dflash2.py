#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure host-visible prefill and greedy decode for a verified FlagMega artifact."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter_ns

from _benchmark_common import (
    add_options,
    benchmark,
    gpu_environment,
    parse_args,
    read_prompts,
    read_references,
    timing_metrics,
    write_json,
)


def generate(runtime, prompt, state, logits, outputs, gen_len, *, check_logits=None):
    token, destination = outputs
    start = perf_counter_ns()
    runtime.prefill_into(logits, token, prompt, state, require_logits=check_logits is not None)
    first_token = runtime.read_next_token(token, state)
    first = perf_counter_ns()
    tokens = [first_token]
    if check_logits is not None:
        check_logits(logits)
    for _ in range(gen_len - 1):
        runtime.run_into(logits, destination, token, state, require_logits=check_logits is not None)
        tokens.append(runtime.read_next_token(destination, state))
        if check_logits is not None:
            check_logits(logits)
        token, destination = destination, token
    last = perf_counter_ns()
    return {"token_ids": tokens, **timing_metrics(len(prompt), gen_len, start, first, last)}


def expert_cache_counters(runtime):
    from flagmega.runtime.memory.expert_cache import CACHE_HEADER, HITS, MAX_SLOTS, MISSES

    decode = runtime.bucket_runtime(runtime._small_t_bucket_id)
    bank = decode._expert_bank
    if bank is None or bank.nvfp4 is None:
        return None
    layout = bank.nvfp4
    table = next(decode._pool_values[pool["name"]] for pool in decode.runtime_binding["pools"]
                 if pool["storage"] == "expert_offsets")
    start = 2 * layout.num_layers * layout.num_experts + 1
    stride = CACHE_HEADER + MAX_SLOTS + layout.top_k
    if table.untyped_storage().nbytes() < (start + layout.num_layers * stride) * 8:
        return None
    entries = table.as_strided((layout.num_layers, stride), (stride, 1), start).cpu()
    return int(entries[:, HITS].sum()), int(entries[:, MISSES].sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--trust-verified", action="store_true",
                        help="Reuse the verification of this exact local artifact.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--no-dflash2", action="store_true", help="Use standard prefill and decode (the default).")
    mode.add_argument("--dflash2-checkpoint", type=Path, help="DFlash2 checkpoint for a supported runtime.")
    parser.add_argument("--draft-vocab", type=Path, help="Override the draft vocabulary ID file.")
    parser.add_argument("--reference-tokens", type=Path)
    parser.add_argument("--save-reference-tokens", type=Path)
    parser.add_argument("--strict-first-to-last", action="store_true",
                        help="Include post-prefill host work in the decode interval and skip cache snapshots.")
    add_options(parser, allow_single_run=True)
    args = parse_args(parser, reference_smoke=True)
    prompts = read_prompts(args.prompts, args.workload)

    import torch
    import triton

    from flagmega.runtime import load
    from flagmega.runtime.programs.dflash2_speculative import DFlash2SpeculativeSession

    artifact = args.artifact.resolve()
    manifest_bytes = (artifact / "artifact.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    gpu_uuid = str(torch.cuda.get_device_properties(args.device).uuid).removeprefix("GPU-")
    environment = gpu_environment(f"GPU-{gpu_uuid}")
    triton_path = Path(triton.__file__).resolve()
    environment.update(
        torch=torch.__version__,
        flagtree=subprocess.check_output(
            ["git", "-C", str(triton_path.parent), "rev-parse", "HEAD"], text=True,
        ).strip(),
        triton_path=str(triton_path),
    )
    runtime = load(artifact, device=args.device, trust_verified=args.trust_verified)
    try:
        state = runtime.create_state()
        session = None
        if args.dflash2_checkpoint is not None:
            session = DFlash2SpeculativeSession.load(
                runtime, args.dflash2_checkpoint, draft_vocab_path=args.draft_vocab,
                max_context=max(4096, max(map(len, prompts.values())) + args.gen_len - 1),
            )
        logits, token = runtime.create_outputs()
        outputs = token, torch.empty_like(token)
        vocab_size = manifest.get("host_staging", {}).get("vocab_size", logits.shape[-1])
        references = None
        if args.reference_tokens:
            references = read_references(args.reference_tokens, prompts, args.gen_len, vocab_size)

        def check_logits(value):
            if not torch.isfinite(value).all().item():
                raise RuntimeError("Nonfinite FlagMega warmup logits.")

        def run(prompt, *, warmup):
            if session is not None:
                if warmup:
                    # The logits check uses dense prefill. Record warmup on the timed path.
                    session.reset(state)
                    session.generate(prompt, state, gen_len=1, check_logits=check_logits)
                session.reset(state)
                before = None
                verify = runtime.bucket_runtime(runtime._verify_bucket_id)
                replays = verify.graph_replay_count

                def snapshot():
                    nonlocal before
                    before = expert_cache_counters(runtime)

                result = session.generate(
                    prompt, state, gen_len=args.gen_len, warmup_windows=warmup,
                    after_prefill=None if args.strict_first_to_last else snapshot,
                )
                if before is not None:
                    after = expert_cache_counters(runtime)
                    hits, misses = (end - start for start, end in zip(before, after, strict=True))
                    if hits + misses:
                        result.update(gpu_cache_hits=hits, gpu_cache_misses=misses,
                                      gpu_cache_hit_pct=100 * hits / (hits + misses))
                result["ms_per_round"] = result["decode_ms"] / result["rounds"]
                result["verify_graph_replays"] = verify.graph_replay_count - replays
                result["small_t_cpu_cold"] = getattr(verify, "_small_t_cpu", None) is not None
                if warmup:
                    result["finite_logits"] = True
                result.update(
                    prefill_tokens_per_s=1000.0 * len(prompt) / result["ttft_ms"],
                    decode_tokens_per_s=1000.0 * (args.gen_len - 1) / result["decode_ms"],
                )
                return result
            runtime.reset_state(state, preserve_graphs=True)
            prompt_tensor = torch.tensor(prompt, dtype=token.dtype, device=args.device)
            torch.cuda.synchronize(args.device)
            return generate(
                runtime, prompt_tensor, state, logits, outputs, args.gen_len,
                check_logits=check_logits if warmup else None,
            )

        tokens = benchmark(args, prompts, {
            "engine": "flagmega",
            "dflash2": session is not None,
            "adaptive_window": session is not None and session.adaptive_window,
            "measurement_boundary": (
                "request start to first host-visible token, then first to last host-visible token"
                if session is None or args.strict_first_to_last else
                "request start to first host-visible token, then after the prefill snapshot to last host-visible token"
            ),
            "artifact": str(artifact),
            "artifact_json_sha256": sha256(manifest_bytes).hexdigest(),
            "target": manifest["target"],
            "stage": manifest.get("stage"),
            "vocab_size": vocab_size,
            "expert_profile": os.environ.get("FLAGMEGA_EXPERT_PROFILE"),
            "environment": environment,
        }, run, vocab_size, references=references)
        if args.save_reference_tokens:
            write_json(args.save_reference_tokens, tokens)
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
