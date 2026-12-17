#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Host-visible batch-one greedy decode benchmark driver for reference SOTA engines."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
from statistics import median
import subprocess
import sys
import threading
import time
import urllib.request

from benchmark import OUTPUT_TOKENS, PROMPTS, SOTA_REF_TOK_PER_S, read_prompts


def _sample_vram(stop_evt: threading.Event, peak_box: list[int], device_index: str) -> None:
    while not stop_evt.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "-i", device_index, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=2,
            ).strip()
            val = int(out.splitlines()[0].strip())
            if val > peak_box[0]:
                peak_box[0] = val
        except Exception:
            pass
        stop_evt.wait(0.25)


def _wait_health(url: str, proc: subprocess.Popen[str], timeout_s: int) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Server at {url} did not become healthy within {timeout_s}s")


def _stream_llamacpp(port: int, token_ids: list[int], max_new: int) -> tuple[int, int, int]:
    url = f"http://127.0.0.1:{port}/completion"
    payload = {
        "prompt": token_ids,
        "n_predict": max_new,
        "temperature": 0.0,
        "top_k": 1,
        "cache_prompt": False,
        "ignore_eos": True,
        "stream": True,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    ts_by_count: list[tuple[int, int]] = []
    last_count = 0
    final_obj: dict[str, object] = {}
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if not body or body == "[DONE]":
                break
            obj = json.loads(body)
            now = time.perf_counter_ns()
            count = int(obj.get("tokens_predicted", 0))
            if count > last_count:
                ts_by_count.append((count, now))
                last_count = count
            if obj.get("stop", False):
                final_obj = obj
    if last_count != max_new:
        raise RuntimeError(f"Expected {max_new} tokens, got {last_count}")
    evaluated = int(final_obj.get("tokens_evaluated", 0))
    if evaluated != len(token_ids):
        raise RuntimeError(f"Expected tokens_evaluated == {len(token_ids)} without prompt cache, got {evaluated}")
    intervals = max(1, last_count - ts_by_count[0][0])
    return ts_by_count[0][1], ts_by_count[-1][1], intervals


def _stream_sglang(port: int, token_ids: list[int], max_new: int) -> tuple[int, int, int]:
    url = f"http://127.0.0.1:{port}/generate"
    payload = {
        "input_ids": token_ids,
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": max_new,
            "ignore_eos": True,
        },
        "stream": True,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    ts_by_count: list[tuple[int, int]] = []
    last_count = 0
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if not body or body == "[DONE]":
                break
            obj = json.loads(body)
            now = time.perf_counter_ns()
            meta = obj.get("meta_info") or {}
            count = int(meta.get("completion_tokens", 0))
            if count > last_count:
                ts_by_count.append((count, now))
                last_count = count
    if last_count != max_new:
        raise RuntimeError(f"Expected {max_new} tokens, got {last_count}")
    intervals = max(1, last_count - ts_by_count[0][0])
    return ts_by_count[0][1], ts_by_count[-1][1], intervals


def _stream_basalt(port: int, token_ids: list[int], max_new: int) -> tuple[int, int, int]:
    url = f"http://127.0.0.1:{port}/v1/completions"
    payload = {
        "prompt": token_ids,
        "max_tokens": max_new,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    timestamps: list[int] = []
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if not body or body == "[DONE]":
                break
            obj = json.loads(body)
            choices = obj.get("choices") or []
            if choices and (choices[0].get("text") is not None or choices[0].get("token_ids")):
                timestamps.append(time.perf_counter_ns())
    if len(timestamps) < 2:
        raise RuntimeError(f"Expected streamed token events, got {len(timestamps)}")
    return timestamps[0], timestamps[-1], len(timestamps) - 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("llamacpp", "sglang", "basalt"), required=True,
                        help="Reference engine protocol and launcher.")
    parser.add_argument("--binary", type=Path, required=True,
                        help="Path to llama-server, python interpreter (for sglang), or basalt binary.")
    parser.add_argument("--model", type=Path, required=True,
                        help="Path to GGUF file, ModelOpt checkpoint directory, or .basalt pack.")
    parser.add_argument("--prompts", type=Path, default=PROMPTS)
    parser.add_argument("--port", type=int, default=30429)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--startup-timeout", type=int, default=900)
    parser.add_argument("--label", default="")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs-json", type=Path)
    parser.add_argument("extra", nargs=argparse.REMAINDER,
                        help="Engine-specific server CLI flags placed after '--'.")
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must be at least 2.")

    extra = list(args.extra)
    if extra and extra[0] == "--":
        extra = extra[1:]

    prompts = read_prompts(args.prompts)
    env = dict(os.environ)
    device_index = env.get("CUDA_VISIBLE_DEVICES", "0").split(",", 1)[0] or "0"
    env["CUDA_VISIBLE_DEVICES"] = device_index

    binary = str(args.binary.resolve())
    model = str(args.model.resolve())
    if args.engine == "llamacpp":
        lib_dir = str(args.binary.resolve().parent)
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (lib_dir, env.get("LD_LIBRARY_PATH"))))
        cmd = [binary, "-m", model, "--host", "127.0.0.1", "--port", str(args.port),
               "-c", "4096", "-np", "1", "--cache-ram", "0", "-fa", "on", *extra]
        health_url = f"http://127.0.0.1:{args.port}/health"
        stream_fn = _stream_llamacpp
    elif args.engine == "sglang":
        cmd = [binary, "-m", "sglang.launch_server", "--model-path", model,
               "--host", "127.0.0.1", "--port", str(args.port), "--disable-radix-cache", *extra]
        health_url = f"http://127.0.0.1:{args.port}/health"
        stream_fn = _stream_sglang
    else:
        cmd = [binary, "--serve", model, "--host", "127.0.0.1", "--port", str(args.port),
               "--spec", "0", "--suffix-draft", "0", "--max-context", "4096",
               "--prompt-cache", "0", "--greedy", *extra]
        health_url = f"http://127.0.0.1:{args.port}/health"
        stream_fn = _stream_basalt

    print(shlex.join(cmd), flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    drain = threading.Thread(
        target=lambda: [sys.stderr.write(f"[{args.engine}] {line}") for line in (proc.stdout or ())],
        daemon=True,
    )
    drain.start()

    stop_evt = threading.Event()
    peak_vram = [0]
    vram_thread = threading.Thread(target=_sample_vram, args=(stop_evt, peak_vram, device_index), daemon=True)
    vram_thread.start()

    try:
        _wait_health(health_url, proc, args.startup_timeout)
        for _ in range(args.warmup_runs):
            stream_fn(args.port, prompts[128], 16)
        results: dict[str, dict[str, object]] = {}
        for length, token_ids in prompts.items():
            runs = []
            for run_idx in range(args.runs):
                t_first, t_last, intervals = stream_fn(args.port, token_ids, OUTPUT_TOKENS)
                interval_ms = (t_last - t_first) / intervals / 1_000_000.0
                tps = 1_000.0 / interval_ms
                runs.append({
                    "run": run_idx + 1,
                    "decode_interval_ms": interval_ms,
                    "tokens_per_second": tps,
                    "intervals": intervals,
                })
            med_ms = median(r["decode_interval_ms"] for r in runs)
            results[str(length)] = {
                "runs": runs,
                "median_decode_interval_ms": med_ms,
                "tokens_per_second": 1_000.0 / med_ms,
            }
    finally:
        stop_evt.set()
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        drain.join(timeout=2)
        vram_thread.join(timeout=2)

    gpu, driver = subprocess.check_output(
        ["nvidia-smi", "-i", device_index, "--query-gpu=name,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip().split(", ", 1)
    document = {
        "engine": args.engine,
        "label": args.label,
        "model": model,
        "command": shlex.join(cmd),
        "batch_size": 1,
        "sampling": "greedy",
        "output_tokens": OUTPUT_TOKENS,
        "decode_intervals": OUTPUT_TOKENS - 1,
        "measurement_boundary": "host-visible first to last generated token",
        "peak_vram_mib": peak_vram[0],
        "environment": {"gpu": gpu, "driver": driver},
        "prompts": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2) + "\n")
    if args.runs_json is not None:
        r128 = results["128"]["runs"]
        rates = [r["tokens_per_second"] for r in r128]
        args.runs_json.parent.mkdir(parents=True, exist_ok=True)
        args.runs_json.write_text(json.dumps({
            "command": document["command"],
            "unit": "%",
            "sota_ref_tok_per_s": SOTA_REF_TOK_PER_S,
            "runs": [100.0 * rate / SOTA_REF_TOK_PER_S for rate in rates],
            "runs_tok_per_s": rates,
            "runs_ms": [r["decode_interval_ms"] for r in r128],
            "environment": document["environment"],
        }, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
