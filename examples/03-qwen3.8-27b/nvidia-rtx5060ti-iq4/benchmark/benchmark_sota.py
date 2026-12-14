#!/usr/bin/env python3
"""Measure the pinned RTX 5060 Ti end-to-end greedy decode baseline."""

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark import (
    DECODE_INTERVALS,
    GENERATED_TOKENS,
    MEMORY_BANDWIDTH_BYTES_PER_SECOND,
    WORKING_SET_BYTES,
    environment,
)
from numerics import read_prompt

LLAMA = Path("/tmp/llama-latest")
LLAMA_BIN = LLAMA / "build/bin"
STRATA = Path("/mnt/home-nas/work/repo/strata-q36-r2")
MODEL = Path("/home/sunnycase/.cache/flagtree-gguf-validation/qwen3.8-27b-IQ4_XS-pure.gguf")
HELPER_SOURCE = r'''
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "llama.h"

using Clock = std::chrono::steady_clock;
using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;

struct StartupLog {
    bool auto_flash_enabled = false;
    bool full_gpu_offload = false;
};

static void log_message(ggml_log_level, const char * text, void * data) {
    std::fputs(text, stderr);
    auto & log = *static_cast<StartupLog *>(data);
    if (std::strstr(text, "Flash Attention enabled")) {
        log.auto_flash_enabled = true;
    }
    if (const char * offload = std::strstr(text, "offloaded ")) {
        int count = 0, total = 0;
        if (std::sscanf(offload, "offloaded %d/%d layers to GPU", &count, &total) == 2) {
            log.full_gpu_offload = count > 0 && count == total;
        }
    }
}

static llama_token next_token(llama_context * ctx, llama_token input) {
    if (llama_decode(ctx, llama_batch_get_one(&input, 1)) != 0) {
        throw std::runtime_error("llama_decode failed");
    }
    // This API synchronizes the device and returns the backend sampler's token.
    const llama_token output = llama_get_sampled_token_ith(ctx, -1);
    if (output == LLAMA_TOKEN_NULL) {
        throw std::runtime_error("backend greedy sampler returned no token");
    }
    return output;
}

static void decode_run(llama_context * ctx, const std::vector<llama_token> & prompt,
                       int expected, int intervals, const char * mode, int run) {
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_synchronize(ctx);
    // Keep one-token graph shapes through prefill and decode so prefill can
    // reuse the same CUDA graph as the discarded warmup and the timed runs.
    llama_token token = LLAMA_TOKEN_NULL;
    for (const llama_token input : prompt) {
        token = next_token(ctx, input);
    }
    if (token != expected) {
        std::printf("{\"phase\":\"gate\",\"flash_attention\":\"%s\",\"run\":%d,"
                    "\"first_token\":%d,\"expected\":%d}\n", mode, run, token, expected);
        throw std::runtime_error("first-token numerical gate failed");
    }
    const llama_token first = token;
    const auto start = run ? Clock::now() : Clock::time_point{};
    for (int i = 0; i < intervals; ++i) {
        token = next_token(ctx, token);
    }
    const auto elapsed = run ? std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   Clock::now() - start).count() : 0;
    std::printf("{\"phase\":\"%s\",\"flash_attention\":\"%s\",\"run\":%d,"
                "\"first_token\":%d,\"last_token\":%d,\"elapsed_ns\":%lld}\n",
                run ? "timed" : "warmup", mode, run, first, token, static_cast<long long>(elapsed));
    std::fflush(stdout);
}

int main(int argc, char ** argv) {
    if (argc != 37) {
        std::fprintf(stderr, "usage: llama_e2e_bench MODEL EXPECTED RUNS INTERVALS TOKEN_ID... (32)\n");
        return 2;
    }
    try {
        const int expected = std::stoi(argv[2]);
        const int runs = std::stoi(argv[3]);
        const int intervals = std::stoi(argv[4]);
        std::vector<llama_token> prompt;
        for (int i = 5; i < argc; ++i) {
            prompt.push_back(std::stoi(argv[i]));
        }
        StartupLog log;
        llama_backend_init();
        llama_log_set(log_message, &log);
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 999;
        const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1], mp), llama_model_free);
        if (!model || !log.full_gpu_offload) {
            throw std::runtime_error("could not load all model layers on the leased GPU");
        }
        const auto benchmark_mode = [&](llama_flash_attn_type flash, const char * mode) {
            const std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
                llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free);
            llama_sampler_chain_add(sampler.get(), llama_sampler_init_greedy());
            llama_sampler_seq_config config{0, sampler.get()};
            auto cp = llama_context_default_params();
            cp.n_ctx = 512;
            cp.n_batch = 512;
            cp.flash_attn_type = flash;
            cp.samplers = &config;
            cp.n_samplers = 1;
            Context ctx(llama_init_from_model(model.get(), cp), llama_free);
            if (!ctx) {
                throw std::runtime_error(std::string("could not create flash-attention context: ") + mode);
            }
            decode_run(ctx.get(), prompt, expected, intervals, mode, 0);
            // When auto resolves to enabled, confirm the explicit setting with
            // a fresh context and time only that setting.
            if (flash == LLAMA_FLASH_ATTN_TYPE_AUTO && log.auto_flash_enabled) {
                return;
            }
            for (int run = 1; run <= runs; ++run) {
                decode_run(ctx.get(), prompt, expected, intervals, mode, run);
            }
        };
        benchmark_mode(LLAMA_FLASH_ATTN_TYPE_AUTO, "auto");
        if (log.auto_flash_enabled) {
            benchmark_mode(LLAMA_FLASH_ATTN_TYPE_ENABLED, "enabled");
        }
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
'''


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def run_command(details, name, argv, *, env=None):
    argv = list(map(str, argv))
    print(shlex.join(argv), flush=True)
    record = {"command": shlex.join(argv), "argv": argv}
    details["commands"][name] = record
    completed = subprocess.run(argv, env=env, text=True, capture_output=True)
    record.update(exit_code=completed.returncode, stdout=completed.stdout, stderr=completed.stderr)
    return record


def require_success(record):
    if record["exit_code"] != 0:
        raise RuntimeError(f"{record['command']} exited {record['exit_code']}: {record['stderr'].strip().splitlines()[-1:]}")


def verify_pins(details):
    for name, path, pin in [("llama.cpp", LLAMA, "aa631e0"), ("strata", STRATA, "379f0950")]:
        record = run_command(details, f"{name}_revision", ["git", "-C", path, "rev-parse", "HEAD"])
        require_success(record)
        revision = record["stdout"].strip()
        if not revision.startswith(pin):
            raise RuntimeError(f"Expected {name}@{pin}, found {revision}")
        details["revisions"][name] = revision


def build_helper(details):
    cache = Path(__file__).resolve().parents[1] / ".local/cache"
    cache.mkdir(parents=True, exist_ok=True)
    helper = cache / "llama_e2e_bench"
    record = {"command": "cmake --build /tmp/llama-latest/build --target llama-bench -j 8"}
    build_log = Path(os.environ.get("FLAGMEGA_JOB_DIR", "")) / "llama-bench-build.log"
    if build_log.is_file() and (LLAMA_BIN / "llama-bench").is_file():
        details["llama_bench_prebuild"] = {**record, "log": str(build_log)}
    if not (LLAMA_BIN / "llama-bench").is_file():
        require_success(run_command(details, "llama_bench_build", shlex.split(record["command"])))
    source = helper.with_suffix(".cpp")
    source.write_text(HELPER_SOURCE)
    require_success(run_command(details, "helper_build", [
        "c++", "-std=c++17", "-O2", "-Wall", "-Wextra", source,
        "-I", LLAMA / "include", "-I", LLAMA / "ggml/include",
        LLAMA_BIN / "libllama.so", f"-Wl,-rpath-link,{LLAMA_BIN}", "-o", helper,
    ]))
    return helper


def check_strata(details, prompt):
    binary = STRATA / "build/strata"
    families = run_command(details, "strata_families", [binary, "--families"])
    require_success(families)
    check = run_command(details, "strata_e2e", [
        binary, "--native", MODEL, "--tokens", ",".join(map(str, prompt)),
        "--max-context", "512", "--max-new", "1", "--greedy",
    ])
    supported = families["stdout"].split()
    details["strata"] = {
        "supported_gguf_architectures": supported,
        "stage1_kernel_paths": [str(STRATA / relative) for relative in (
            "build/libstrata_kernels.a", "build/libstrata_qwen35.a",
            "src/kernels/b6_mmvq_bench.cpp", "src/qwen35/",
        )],
    }
    reason = check["stderr"].strip()
    if ("qwen35" in supported or check["exit_code"] != 2
            or "no shard of the model holds per_layer_token_embd.weight" not in reason):
        raise RuntimeError("Unexpected result from the pinned Strata dense qwen35 capability check")
    details["strata"].update(status="unsupported", reason=reason)
    return f"Strata E2E exit {check['exit_code']}: {reason} Supported GGUF architectures: {', '.join(supported)}."


def measure(details, helper, prompt, expected, runs, env):
    record = run_command(details, "llama_e2e", [
        helper, MODEL, expected, runs, DECODE_INTERVALS, *prompt,
    ], env=env)
    entries = details["llama_e2e_sequences"] = [
        json.loads(line) for line in record["stdout"].splitlines() if line.startswith('{"phase":')
    ]
    measured = details["llama_e2e_runs"] = []
    for entry in entries:
        if entry["phase"] != "timed":
            continue
        ms = entry["elapsed_ns"] / DECODE_INTERVALS / 1_000_000.0
        if not math.isfinite(ms) or ms <= 0 or entry["first_token"] != expected:
            raise RuntimeError(f"Invalid timing record: {entry}")
        measured.append({
            **entry,
            "ms_per_token": ms,
            "tokens_per_second": 1000.0 / ms,
            "bandwidth_utilization": 100.0 * WORKING_SET_BYTES / (ms * 1e-3 * MEMORY_BANDWIDTH_BYTES_PER_SECOND),
        })
        print(json.dumps(measured[-1]), flush=True)
    if any(entry["phase"] == "gate" for entry in entries):
        details["numerics"] = "fail"
    elif any(entry["phase"] == "warmup" and entry["first_token"] == expected for entry in entries):
        details["numerics"] = "pass"
    require_success(record)
    if [entry["run"] for entry in measured] != list(range(1, runs + 1)):
        raise RuntimeError(f"Expected {runs} sequential measurements")
    return measured


def cross_check(details, env):
    record = run_command(details, "llama_bench", [
        LLAMA_BIN / "llama-bench", "-m", MODEL, "-p", "0", "-n", str(GENERATED_TOKENS),
        "-r", "3", "-ngl", "999", "-o", "json",
    ], env=env)
    require_success(record)
    (measurement,) = json.loads(record["stdout"])
    details["llama_bench"] = measurement
    samples = measurement["samples_ns"]
    if len(samples) != 3 or any(ns <= 0 for ns in samples):
        raise RuntimeError("llama-bench did not return three valid samples")
    return [GENERATED_TOKENS * 1_000_000_000 / ns for ns in samples]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--runs-json", type=Path, required=True)
    parser.add_argument("--details-json", type=Path, required=True)
    args = parser.parse_args()
    if args.runs != 3:
        parser.error("The frozen benchmark requires exactly 3 timed runs.")
    command = shlex.join([sys.executable, *sys.argv])
    details = {"command": command, "commands": {}, "revisions": {}, "numerics": "not_run"}
    receipt = {"artifact": None, "files": ["benchmark_sota.py"], "runs_file": None}
    notes = ["software=llama.cpp@aa631e0"]
    try:
        prompt = read_prompt(args.prompts)
        expected = json.loads(args.reference.read_text())["32"]["first_token"]
        if expected != 4763:
            raise ValueError("Expected reference first token 4763")
        import torch

        details["environment"] = environment(torch)
        details["cuda_visible_devices"] = os.environ["CUDA_VISIBLE_DEVICES"]
        if details["environment"]["gpu"] != "NVIDIA GeForce RTX 5060 Ti":
            raise RuntimeError(f"Unexpected leased GPU: {details['environment']['gpu']}")
        details["workload"] = {
            "checkpoint": str(MODEL), "prompt_tokens": prompt, "expected_first_token": expected,
            "generated_tokens": GENERATED_TOKENS, "host_visible_intervals": DECODE_INTERVALS,
            "working_set_bytes": WORKING_SET_BYTES, "peak_bandwidth_bytes_per_second": MEMORY_BANDWIDTH_BYTES_PER_SECOND,
            "n_ctx": 512, "n_batch": 512, "n_gpu_layers": 999, "sampler": "GPU greedy argmax",
        }
        verify_pins(details)
        helper = build_helper(details)
        notes.append(check_strata(details, prompt))
        notes.append("Stage 1 Strata kernel libraries and sources: " + ", ".join(details["strata"]["stage1_kernel_paths"]))
        env = {**os.environ, "LD_LIBRARY_PATH": str(LLAMA_BIN)}
        measured = measure(details, helper, prompt, expected, args.runs, env)
        runs = [record["bandwidth_utilization"] for record in measured]
        runs_ms = [record["ms_per_token"] for record in measured]
        tokens_per_second = [record["tokens_per_second"] for record in measured]
        write_json(args.runs_json, {
            "command": command, "runs": runs, "runs_ms": runs_ms, "unit": "%",
            "environment": details["environment"],
        })
        receipt["runs_file"] = args.runs_json.name
        notes.append(f"runs={runs}%; runs_ms={runs_ms}; tokens/s={tokens_per_second}")
        bench_tps = cross_check(details, env)
        notes.append(f"llama-bench tg128 cross-check (synthetic, no greedy argmax or shared prompt): {bench_tps} tokens/s")
        receipt.update(status="succeeded", summary=f"Measured pinned llama.cpp at {runs}% bandwidth utilization over three gated decode runs.")
        return 0
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
        receipt.update(status="failed", summary=str(error))
        print(error, file=sys.stderr)
        return 1
    finally:
        receipt.update(numerics=details["numerics"], notes=" | ".join(notes))
        write_json(args.details_json, details)
        write_json(args.details_json.with_name("result.json"), receipt)


if __name__ == "__main__":
    raise SystemExit(main())
