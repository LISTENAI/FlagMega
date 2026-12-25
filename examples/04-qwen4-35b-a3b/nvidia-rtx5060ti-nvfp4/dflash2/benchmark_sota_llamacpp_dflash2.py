#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure DFlash2 through llama-server's streaming completion endpoint."""

import argparse
from contextlib import closing
import http.client
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
from time import monotonic, perf_counter_ns, sleep

from _benchmark_common import add_options, benchmark, default_gpu, gpu_environment, parse_args, read_prompts, timing_metrics

HOST = "127.0.0.1"
LLAMA_BIN = Path("llama-cpp/build/bin/llama-server")
MODEL = Path("llama-cpp/qwen4-35b-a3b-nvfp4-q6k.gguf")
DRAFT_MODEL = Path("sota-packs/qwen4-35b-a3b-dflash2-q8_0.gguf")


def free_port():
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        return sock.getsockname()[1]


def server_command(args, port):
    return [
        str(args.llama_bin), "--model", str(args.model), "--spec-draft-model", str(args.draft_model),
        "--spec-type", "draft-dflash2", "--spec-draft-n-max", "8", "--spec-draft-ngl", "all",
        "--cpu-moe", "--n-gpu-layers", "all", "--moe-cache-mib", str(args.moe_cache_mib),
        "--ctx-size", str(args.ctx), "--threads", str(args.threads), "--parallel", "1",
        "--cache-ram", "0", "--no-context-shift", "--host", HOST, "--port", str(port), "--no-webui",
    ]


def wait_ready(proc, port, timeout):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with status {proc.returncode}. See server stderr.")
        try:
            with closing(http.client.HTTPConnection(HOST, port, timeout=1)) as conn:
                conn.request("GET", "/health")
                with conn.getresponse() as response:
                    if response.status == 200:
                        return
        except (OSError, http.client.HTTPException):
            pass
        sleep(0.25)
    raise TimeoutError("Timed out waiting for llama-server readiness.")


def model_vocab_size(port):
    with closing(http.client.HTTPConnection(HOST, port, timeout=10)) as conn:
        conn.request("GET", "/v1/models")
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"llama-server model metadata returned HTTP {response.status}.")
            return int(json.load(response)["data"][0]["meta"]["n_vocab"])


def stream_events(response):
    data = []
    for line in response:
        if line.startswith(b"data:"):
            data.append(line[5:].strip())
        elif not line.strip() and data:
            timestamp = perf_counter_ns()
            payload = b"\n".join(data)
            data.clear()
            if payload == b"[DONE]":
                break
            yield timestamp, json.loads(payload)


def read_completion(events, *, prompt_len, gen_len, start):
    token_ids = []
    first = last = None
    for timestamp, event in events:
        if "error" in event:
            raise RuntimeError(f"llama-server returned {event['error']}")
        if event.get("stop"):
            if (
                event.get("stop_type") != "limit" or event.get("tokens_predicted") != gen_len
                or event.get("tokens_evaluated") != prompt_len or len(token_ids) != gen_len
            ):
                raise RuntimeError(
                    f"Unexpected llama-server completion after {len(token_ids)} streamed token IDs: "
                    f"stop={event.get('stop_type')}, predicted={event.get('tokens_predicted')}, "
                    f"prompt={event.get('tokens_evaluated')}."
                )
            timings = event["timings"]
            if timings.get("cache_n", 0):
                raise RuntimeError("llama-server reused cached prompt tokens.")
            return {
                "token_ids": token_ids,
                "timings": {**timings, "draft_n": timings.get("draft_n", 0),
                            "draft_n_accepted": timings.get("draft_n_accepted", 0)},
                **timing_metrics(prompt_len, gen_len, start, first, last),
            }
        tokens = event.get("tokens", [])
        if tokens:
            if first is None:
                first = timestamp
            last = timestamp
            token_ids.extend(tokens)
    raise RuntimeError("llama-server closed the SSE stream without a completion event.")


def generate(port, prompt, gen_len, timeout):
    body = json.dumps({
        "stream": True,
        "prompt": prompt,
        "n_predict": gen_len,
        "temperature": 0.0,
        "ignore_eos": True,
        "cache_prompt": False,
        "return_tokens": True,
    }).encode()
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    with closing(http.client.HTTPConnection(HOST, port, timeout=timeout)) as conn:
        start = perf_counter_ns()
        conn.request("POST", "/completion", body, headers)
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"llama-server returned HTTP {response.status}: {response.read().decode()}")
            return read_completion(stream_events(response), prompt_len=len(prompt), gen_len=gen_len, start=start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama-bin", type=Path, default=LLAMA_BIN)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--draft-model", type=Path, default=DRAFT_MODEL)
    parser.add_argument("--moe-cache-mib", type=int, default=9000)
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--port", type=int, default=0, help="Loopback HTTP port. Zero selects a free port.")
    parser.add_argument("--device", default=default_gpu(), help="Physical GPU index or UUID for nvidia-smi.")
    parser.add_argument("--startup-timeout", type=float, default=300)
    parser.add_argument("--request-timeout", type=float, default=120)
    add_options(parser, runs=2)
    args = parse_args(parser)
    prompts = read_prompts(args.prompts, args.workload)
    if max(map(len, prompts.values())) + args.gen_len > args.ctx:
        parser.error("Prompt plus generation exceeds the server context.")
    environment = gpu_environment(args.device)
    port = args.port or free_port()
    command = server_command(args, port)
    version = subprocess.check_output([str(args.llama_bin), "--version"], stderr=subprocess.STDOUT, text=True).strip()
    environment["llamacpp_version"] = version
    print(shlex.join(command), file=sys.stderr, flush=True)
    with subprocess.Popen(
        command, stdin=subprocess.DEVNULL, env={**os.environ, "CUDA_VISIBLE_DEVICES": environment["gpu_uuid"]},
    ) as proc:
        try:
            wait_ready(proc, port, args.startup_timeout)
            vocab_size = model_vocab_size(port)

            def run(prompt, *, warmup):
                return generate(port, prompt, args.gen_len, args.request_timeout)

            benchmark(args, prompts, {
                "engine": "llama.cpp",
                "dflash2": True,
                "model": str(args.model),
                "draft_model": str(args.draft_model),
                "server_command": shlex.join(command),
                "environment": environment,
            }, run, vocab_size, require_deterministic=False)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    main()
