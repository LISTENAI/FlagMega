#!/usr/bin/env python3
"""Benchmark the pinned llama.cpp NextN decoder and probe Strata CLI support."""

import argparse
import hashlib
import json
import math
import os
import shlex
import shutil
import stat
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from benchmark import (
    DECODE_INTERVALS,
    GENERATED_TOKENS,
    MEMORY_BANDWIDTH_BYTES_PER_SECOND,
    environment,
)
from benchmark_sota import LLAMA, LLAMA_BIN, MODEL, STRATA, require_success, run_command, verify_pins
from numerics import read_prompt

ROOT = BENCH_DIR.parent
CACHE = ROOT / ".local/cache"
REFERENCE = BENCH_DIR / "reference_tokens.json"
DETAIL_NAME = "sota_e2e_mtp1_5.json"
DEPTHS = (1, 2, 3, 4, 5)
FIRST_TOKEN = 4763
TRUNK_BYTES = 14_298_102_272
DRAFT_BYTES = 901_145_248

HELPER_SOURCE = r'''
#include "build-info.h"
#include "speculative.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>

using Clock = std::chrono::steady_clock;
using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;
using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using Sampler = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;

constexpr int prompt_size = 32;
constexpr int timed_tokens = 127;
constexpr int max_depth = 5;
constexpr int first_token = 4763;
constexpr llama_seq_id sequence = 0;

struct BackendLog {
    bool full_gpu_offload = false;
    std::atomic<int> graph_captures{0};
};

static void backend_log(ggml_log_level level, const char * message, void * data) {
    auto & log = *static_cast<BackendLog *>(data);
    if (std::strstr(message, "CUDA graph warmup complete")) {
        ++log.graph_captures;
    }
    if (level == GGML_LOG_LEVEL_DEBUG) {
        return;
    }
    std::fputs(message, stderr);
    if (const char * offload = std::strstr(message, "offloaded ")) {
        int count = 0, total = 0;
        if (std::sscanf(offload, "offloaded %d/%d layers to GPU", &count, &total) == 2) {
            log.full_gpu_offload = count == 66 && total == 66;
        }
    }
}

static void decode(llama_context * ctx, common_batch & batch) {
    const int code = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (code != 0) {
        throw std::runtime_error("llama_process failed, exit code " + std::to_string(code));
    }
}

static llama_token greedy(llama_context * target, int row) {
    const llama_token token = llama_get_sampled_token_ith(target, row);
    if (token == LLAMA_TOKEN_NULL) {
        throw std::runtime_error("target CUDA greedy sampler returned no token");
    }
    return token;
}

static void clear(llama_context * ctx) {
    llama_synchronize(ctx);
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_synchronize(ctx);
}

static void trim(llama_context * ctx, llama_pos next) {
    if (!llama_memory_seq_rm(llama_get_memory(ctx), sequence, next, -1)) {
        throw std::runtime_error("could not roll back context to position " + std::to_string(next));
    }
}

static llama_token prefill(llama_context * target, common_batch & batch,
                           const llama_tokens & prompt, common_speculative * spec = nullptr) {
    for (int i = 0; i < prompt_size; ++i) {
        batch.clear();
        batch.add(prompt[i], i, sequence, !spec || i + 1 == prompt_size);
        decode(target, batch);
        if (!common_speculative_process(spec, batch)) {
            throw std::runtime_error("MTP prompt KV sync failed");
        }
    }
    return greedy(target, -1);
}

static llama_tokens plain_greedy(llama_context * target, const llama_tokens & prompt) {
    clear(target);
    common_batch batch(target);
    llama_tokens output{prefill(target, batch, prompt)};
    for (int i = 0; i < timed_tokens; ++i) {
        batch.clear();
        batch.add(output.back(), prompt_size + i, sequence, true);
        decode(target, batch);
        output.push_back(greedy(target, 0));
    }
    return output;
}

static common_speculative_ptr make_spec(llama_context * target, llama_context * draft, int depth) {
    common_params_speculative params;
    params.types = {COMMON_SPECULATIVE_TYPE_DRAFT_MTP};
    // The pinned MTP implementation truncates dp.n_max only after drafting.
    // Set the actual proposal count at initialization.
    params.draft.n_max = depth;
    params.draft.ctx_tgt = target;
    params.draft.ctx_dft = draft;
    common_speculative_ptr spec(common_speculative_init(params, 1));
    if (!spec || common_speculative_n_max(spec.get()) != depth) {
        throw std::runtime_error("could not initialize built-in MTP at requested depth");
    }
    return spec;
}

struct Run {
    llama_tokens tokens;
    int steps = 0;
    int accepted = 0;
    int drafted = 0;
    int verify_rows = 0;
    int graph_captures = 0;
    long long elapsed_ns = 0;
};

struct PromptState {
    std::vector<uint8_t> target;
    std::vector<uint8_t> draft;
    std::vector<uint8_t> hidden;
    llama_token pending = LLAMA_TOKEN_NULL;
};

static void save_sequence(llama_context * ctx, std::vector<uint8_t> & state) {
    llama_synchronize(ctx);
    state.resize(llama_state_seq_get_size(ctx, sequence));
    if (state.empty() || llama_state_seq_get_data(ctx, state.data(), state.size(), sequence) != state.size()) {
        throw std::runtime_error("could not save the prefilled sequence");
    }
}

static void restore_sequence(llama_context * ctx, const std::vector<uint8_t> & state) {
    if (llama_state_seq_set_data(ctx, state.data(), state.size(), sequence) != state.size()) {
        throw std::runtime_error("could not restore the prefilled sequence");
    }
    llama_synchronize(ctx);
}

static PromptState prepare_prompt(llama_context * target, llama_context * draft, common_speculative * spec,
                                  const llama_tokens & prompt) {
    clear(target);
    clear(draft);
    // The upstream process hook carries one hidden row between batches.
    std::vector<uint8_t> empty(llama_model_n_embd_out(llama_get_model(target)) * sizeof(float));
    common_speculative_set_state(spec, sequence, empty);
    common_batch batch(target);
    PromptState state;
    state.pending = prefill(target, batch, prompt, spec);
    save_sequence(target, state.target);
    save_sequence(draft, state.draft);
    if (!common_speculative_get_state(spec, sequence, state.hidden)) {
        throw std::runtime_error("could not save the pending MTP hidden row");
    }
    return state;
}

static Run speculative_run(llama_context * target, llama_context * draft, common_speculative * spec,
                           const llama_tokens & prompt, const PromptState & state,
                           int depth, bool timed, const BackendLog & log) {
    clear(target);
    clear(draft);
    // Restoring the exact prefill leaves the warmed verify graph in place.
    restore_sequence(target, state.target);
    restore_sequence(draft, state.draft);
    common_speculative_set_state(spec, sequence, state.hidden);
    common_speculative_begin(spec, sequence, prompt);
    common_batch batch(target);
    Run run;
    run.tokens.reserve(1 + timed_tokens + depth);
    run.tokens.push_back(state.pending);
    if (run.tokens.front() != first_token) {
        return run;
    }

    llama_tokens history = prompt;
    history.reserve(prompt_size + timed_tokens + depth);
    llama_tokens proposals;
    proposals.reserve(depth);
    const int captures_before = log.graph_captures.load();
    const auto start = timed ? Clock::now() : Clock::time_point{};
    while (run.tokens.size() - 1 < timed_tokens) {
        const llama_pos pos = history.size();
        const llama_token pending = run.tokens.back();
        proposals.clear();
        common_speculative_get_draft_params(spec, sequence) = {
            true, depth, pos, pending, &history, &proposals,
            nullptr, 0.0f, LLAMA_DEFAULT_SEED,
        };
        common_speculative_draft(spec);
        if (static_cast<int>(proposals.size()) != depth) {
            throw std::runtime_error("MTP produced the wrong number of drafts at depth " + std::to_string(depth));
        }
        // Match the server's MTP catch-up path. Replace proposal KV with KV
        // computed from the corresponding target hidden rows during verify.
        trim(draft, pos);
        batch.clear();
        batch.add(pending, pos, sequence, true);
        for (int i = 0; i < depth; ++i) {
            batch.add(proposals[i], pos + i + 1, sequence, true);
        }
        decode(target, batch);
        if (!common_speculative_process(spec, batch)) {
            throw std::runtime_error("MTP verify KV sync failed");
        }

        int accepted = 0;
        while (true) {
            // Each proposal can extend the accepted prefix only if it matches
            // the target's greedy token for that row.
            const llama_token token = greedy(target, accepted);
            run.tokens.push_back(token);
            if (accepted == depth || token != proposals[accepted]) {
                break;
            }
            ++accepted;
        }
        common_speculative_accept(spec, sequence, accepted);
        const llama_pos next = pos + accepted + 1;
        trim(target, next);
        trim(draft, next);
        history.push_back(pending);
        history.insert(history.end(), proposals.begin(), proposals.begin() + accepted);
        ++run.steps;
        run.accepted += accepted;
        run.drafted += proposals.size();
        run.verify_rows += batch.size();
    }
    // Include completion of any draft catch-up remaining on the device,
    // including on the last step when the target accepts the entire draft.
    llama_synchronize(draft);
    run.elapsed_ns = timed
        ? std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count() : 0;
    run.graph_captures = log.graph_captures.load() - captures_before;
    return run;
}

static void emit(const char * phase, int depth, int round, const Run & run) {
    std::printf("{\"phase\":\"%s\",\"k\":%d,\"run_idx\":%d,\"elapsed_ns\":%lld,"
                "\"steps\":%d,\"accepted_tokens\":%d,\"drafted_tokens\":%d,\"verify_rows\":%d,"
                "\"cuda_graph_captures\":%d,\"token_ids\":[",
                phase, depth, round, run.elapsed_ns, run.steps, run.accepted, run.drafted,
                run.verify_rows, run.graph_captures);
    for (size_t i = 0; i < run.tokens.size(); ++i) {
        std::printf("%s%d", i == 0 ? "" : ",", run.tokens[i]);
    }
    std::puts("]}");
    std::fflush(stdout);
}

static bool valid_tokens(const llama_tokens & tokens) {
    return tokens.size() >= 1 + timed_tokens && tokens.front() == first_token
        && std::all_of(tokens.begin(), tokens.end(), [](llama_token token) { return token >= 0; });
}

int main(int argc, char ** argv) {
    try {
        if (argc != 3 + prompt_size) {
            throw std::runtime_error("usage: llama_mtp_e2e_bench MODEL RUNS TOKEN_ID... (32 IDs)");
        }
        const int rounds = std::stoi(argv[2]);
        llama_tokens prompt;
        for (int i = 3; i < argc; ++i) {
            prompt.push_back(std::stoi(argv[i]));
        }

        llama_print_build_info("llama_mtp_e2e_bench");
        if (std::strncmp(llama_commit(), "aa631e0", 7) != 0) {
            throw std::runtime_error("linked llama.cpp does not match aa631e0");
        }
        BackendLog log;
        llama_backend_init();
        llama_log_set(backend_log, &log);
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 999;
        mp.load_mtp = true;
        Model model(llama_model_load_from_file(argv[1], mp), llama_model_free);
        if (!model || !log.full_gpu_offload || llama_model_n_layer_nextn(model.get()) != 1) {
            throw std::runtime_error("expected 66/66 layers offloaded to GPU and one NextN layer");
        }

        auto cp = llama_context_default_params();
        cp.n_ctx = 256;
        cp.n_batch = 32;
        cp.n_ubatch = 32;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = GGML_TYPE_BF16;
        cp.type_v = GGML_TYPE_BF16;
        cp.n_outputs_max = max_depth + 1;
        cp.n_outputs_max_per_seq = max_depth + 1;
        llama_tokens reference;
        {
            Sampler sampler(llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free);
            llama_sampler_chain_add(sampler.get(), llama_sampler_init_greedy());
            llama_sampler_seq_config config{sequence, sampler.get()};
            cp.samplers = &config;
            cp.n_samplers = 1;
            Context plain(llama_init_from_model(model.get(), cp), llama_free);
            if (!plain) {
                throw std::runtime_error("could not create the plain decode-1 context");
            }
            reference = plain_greedy(plain.get(), prompt);
        }
        Run plain_run;
        plain_run.tokens = reference;
        emit("reference", 0, -1, plain_run);
        if (!valid_tokens(reference)) {
            return 3;
        }

        cp.n_rs_seq = max_depth;
        Sampler sampler(llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free);
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_greedy());
        llama_sampler_seq_config config{sequence, sampler.get()};
        cp.samplers = &config;
        cp.n_samplers = 1;
        Context target(llama_init_from_model(model.get(), cp), llama_free);
        if (!target || llama_n_rs_seq(target.get()) < max_depth) {
            throw std::runtime_error("could not provision target recurrent rollback");
        }
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cp.ctx_other = target.get();
        cp.n_rs_seq = 0;
        cp.n_outputs_max = 1;
        cp.n_outputs_max_per_seq = 1;
        cp.samplers = nullptr;
        cp.n_samplers = 0;
        Context draft(llama_init_from_model(model.get(), cp), llama_free);
        if (!draft || llama_get_model(target.get()) != llama_get_model(draft.get())) {
            throw std::runtime_error("could not create the MTP context with shared weights");
        }

        llama_tokens gate_tokens[max_depth + 1];
        bool passed = true;
        for (int k = 1; k <= max_depth; ++k) {
            const auto spec = make_spec(target.get(), draft.get(), k);
            const auto state = prepare_prompt(target.get(), draft.get(), spec.get(), prompt);
            const auto run = speculative_run(target.get(), draft.get(), spec.get(), prompt, state, k, false, log);
            emit("gate", k, -1, run);
            passed = valid_tokens(run.tokens) && passed;
            gate_tokens[k] = run.tokens;
        }
        if (!passed) {
            return 3;
        }
        for (int k = 1; k <= max_depth; ++k) {
            const auto spec = make_spec(target.get(), draft.get(), k);
            const auto state = prepare_prompt(target.get(), draft.get(), spec.get(), prompt);
            const auto warmup = speculative_run(
                target.get(), draft.get(), spec.get(), prompt, state, k, false, log);
            emit("warmup", k, -1, warmup);
            if (warmup.tokens != gate_tokens[k]) {
                return 3;
            }
            for (int round = 0; round < rounds; ++round) {
                const auto run = speculative_run(
                    target.get(), draft.get(), spec.get(), prompt, state, k, true, log);
                emit("timed", k, round, run);
                if (run.tokens != gate_tokens[k]) {
                    return 3;
                }
                if (run.graph_captures != 0) {
                    std::fprintf(stderr, "CUDA graph capture inside the timed loop at k=%d, round=%d\n", k, round);
                    return 4;
                }
            }
        }
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
'''


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        try:
            json.dump(payload, file, indent=2, allow_nan=False)
            file.write("\n")
            file.close()
            if path.exists():
                os.chmod(file.name, stat.S_IMODE(path.stat().st_mode))
            os.replace(file.name, path)
        finally:
            Path(file.name).unlink(missing_ok=True)


def build_helper(details):
    CACHE.mkdir(parents=True, exist_ok=True)
    helper = CACHE / "llama_mtp_e2e_bench"
    signature = helper.with_suffix(".sha256")
    compiler = Path(shutil.which("c++") or "/usr/bin/c++")
    inputs = [compiler, *(LLAMA_BIN / name for name in (
        "libllama.so", "libllama-common.so", "libggml.so", "libggml-base.so", "libggml-cuda.so",
    ))]
    key = hashlib.sha256(HELPER_SOURCE.encode())
    for path in inputs:
        info = path.stat()
        key.update(f"{path.resolve()}:{info.st_size}:{info.st_mtime_ns}\n".encode())
    key.update(details["revisions"]["llama.cpp"].encode())
    if helper.is_file() and signature.is_file() and signature.read_text() == key.hexdigest():
        details["helper_build"] = {"cached": True, "path": str(helper)}
        return helper

    with tempfile.TemporaryDirectory(dir=CACHE) as directory:
        directory = Path(directory)
        source = directory / "llama_mtp_e2e_bench.cpp"
        source.write_text(HELPER_SOURCE)
        binary = directory / helper.name
        require_success(run_command(details, "helper_build", [
            compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", source,
            "-I", LLAMA / "include", "-I", LLAMA / "ggml/include", "-I", LLAMA / "common",
            "-L", LLAMA_BIN, "-lllama-common", "-lllama", "-lggml-base",
            f"-Wl,-rpath,{LLAMA_BIN}", f"-Wl,-rpath-link,{LLAMA_BIN}", "-o", binary,
        ]))
        os.replace(binary, helper)
        digest = directory / signature.name
        digest.write_text(key.hexdigest())
        os.replace(digest, signature)
    details["helper_build"] = {"cached": False, "path": str(helper)}
    return helper


def probe_strata(details, prompt):
    binary = STRATA / "build/strata"
    families = run_command(details, "strata_families", [binary, "--families"])
    architectures = families["stdout"].split()
    tokens = ",".join(map(str, prompt))
    probe = run_command(details, "strata_e2e", [
        binary, "--native", MODEL, "--tokens", tokens, "--max-context", "512",
        "--max-new", str(GENERATED_TOKENS), "--greedy",
    ])
    reason = probe["stderr"].strip()
    status = "inconclusive"
    if probe["exit_code"] == 0:
        status = "supported"
    elif (families["exit_code"] == 0 and "qwen35" not in architectures
          and "no shard of the model holds per_layer_token_embd.weight" in reason):
        status = "unsupported"
    details["strata"] = {
        "status": status, "gguf_architecture": "qwen35",
        "advertised_architectures": architectures, "exit_code": probe["exit_code"],
        "reason": reason,
    }
    print(f"Strata dense qwen35: {status} (exit {probe['exit_code']}). {reason}", flush=True)


def metric_record(entry):
    k = entry["k"]
    steps = entry["steps"]
    emitted = len(entry["token_ids"]) - 1
    accepted = entry["accepted_tokens"]
    drafted = entry["drafted_tokens"]
    elapsed = entry["elapsed_ns"] / 1_000_000
    if (steps <= 0 or drafted != k * steps or not 0 <= accepted <= drafted
            or entry["verify_rows"] != (k + 1) * steps or emitted != accepted + steps
            or not DECODE_INTERVALS <= emitted <= DECODE_INTERVALS + k
            or not math.isfinite(elapsed) or elapsed <= 0):
        raise ValueError(f"Invalid timed run: {entry}")
    step_ms = elapsed / steps
    weight_bytes = TRUNK_BYTES + k * DRAFT_BYTES
    return {
        **entry, "target_rows_per_step": k + 1, "elapsed_ms": elapsed,
        "emitted_tokens": emitted, "emitted_per_step": emitted / steps,
        "acceptance_rate": accepted / drafted, "step_ms": step_ms,
        "ms_per_token": elapsed / DECODE_INTERVALS,
        "tokens_per_s": 1000 * DECODE_INTERVALS / elapsed,
        "step_weight_bytes": weight_bytes,
        "bw_util_pct": 100 * weight_bytes / (step_ms * 1e-3 * MEMORY_BANDWIDTH_BYTES_PER_SECOND),
        "token_ids": entry["token_ids"][:GENERATED_TOKENS],
        "overshoot_token_ids": entry["token_ids"][GENERATED_TOKENS:],
    }


def prefix_match_length(expected, actual):
    return next((i for i, (left, right) in enumerate(zip(expected, actual)) if left != right),
                min(len(expected), len(actual)))


def collect(details, record, reference, rounds):
    entries = details["sequences"] = []
    for line in record["stdout"].splitlines():
        if line.startswith('{"phase":'):
            entries.append(json.loads(line))
    measured = details["per_k"]
    mismatch = []
    tokens = next((entry["token_ids"] for entry in entries if entry["phase"] == "reference"), [])
    details["reference_tokens_128"] = tokens
    details["reference_matches_existing_prefix"] = tokens[:len(reference["tokens"])] == reference["tokens"]
    gate_tokens = {}
    for entry in entries:
        phase, k, actual = entry["phase"], entry["k"], entry["token_ids"]
        entry["prefix_match_length_vs_mtp0"] = prefix_match_length(tokens, actual)
        if (len(actual) < GENERATED_TOKENS or actual[0] != FIRST_TOKEN
                or any(token < 0 for token in actual)):
            mismatch.append({
                "phase": phase, "k": k, "run_idx": entry["run_idx"],
                "reason": f"expected at least {GENERATED_TOKENS} nonnegative tokens starting with {FIRST_TOKEN}",
            })
        if phase == "gate":
            gate_tokens[k] = actual
        expected = gate_tokens.get(k) if phase in ("warmup", "timed") else None
        if expected is not None and actual != expected:
            index = prefix_match_length(expected, actual)
            mismatch.append({
                "phase": phase, "k": k, "run_idx": entry["run_idx"],
                "output_index": index, "expected": expected[index] if index < len(expected) else None,
                "actual": actual[index] if index < len(actual) else None,
            })
        if phase == "timed" and entry["elapsed_ns"] > 0:
            measured[str(k)].append(metric_record(entry))
    details["mismatches"] = mismatch
    gated = [entry["k"] for entry in entries if entry["phase"] == "gate"]
    if mismatch:
        details["numerics"] = "fail"
        raise RuntimeError(f"MTP numerical gate failed: {mismatch}")
    require_success(record)
    if len(tokens) != GENERATED_TOKENS or gated != list(DEPTHS):
        raise RuntimeError("Missing an untimed depth from the numerical gate")
    if [entry["k"] for entry in entries if entry["phase"] == "warmup"] != list(DEPTHS):
        raise RuntimeError("Missing a warmup from the completed sweep")
    for k in DEPTHS:
        if [run["run_idx"] for run in measured[str(k)]] != list(range(rounds)):
            raise RuntimeError(f"Incomplete timing rounds for k={k}")
        if any(run["cuda_graph_captures"] for run in measured[str(k)]):
            raise RuntimeError(f"CUDA graph capture inside the timed loop at k={k}")
    details["numerics"] = "pass"
    details["rounds"] = []
    for index in range(rounds):
        runs = [measured[str(k)][index] for k in DEPTHS]
        details["rounds"].append({
            "run_idx": index,
            "bw_util_pct": min(run["bw_util_pct"] for run in runs),
            "ms_per_token": sum(run["ms_per_token"] for run in runs) / len(DEPTHS),
        })


def summarize(per_k):
    columns = ("tokens_per_s", "step_ms", "acceptance_rate", "bw_util_pct")
    summary = []
    notes = ["k | median tok/s | median step ms | median acceptance | median BW utilization (%)",
             "--- | --- | --- | --- | ---"]
    for k in DEPTHS:
        tps, step_ms, acceptance, bandwidth = (
            statistics.median(run[column] for run in per_k[str(k)]) for column in columns
        )
        summary.append(f"k={k} {tps} tok/s, {bandwidth}% BW")
        notes.append(f"{k} | {tps} | {step_ms} | {acceptance} | {bandwidth}")
    return " | ".join(summary), "\n".join(notes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3, choices=[3])
    parser.add_argument("--runs-json", type=Path, required=True)
    parser.add_argument("--detail-json", type=Path, required=True)
    args = parser.parse_args()
    job = Path(os.environ["FLAGMEGA_JOB_DIR"]) if "FLAGMEGA_JOB_DIR" in os.environ else args.detail_json.parent
    provenance = shlex.join([sys.executable, *sys.argv])
    details = {
        "command": provenance, "commands": {}, "revisions": {}, "numerics": "not_run",
        "per_k": {str(k): [] for k in DEPTHS},
    }
    result = {"artifact": None, "files": [Path(__file__).name], "runs_file": None, "notes": ""}
    try:
        import torch

        details["environment"] = environment(torch)
        details["cuda_visible_devices"] = os.environ["CUDA_VISIBLE_DEVICES"]
        if details["environment"]["gpu"] != "NVIDIA GeForce RTX 5060 Ti":
            raise RuntimeError(f"Unexpected leased GPU: {details['environment']['gpu']}")
        prompt = read_prompt(BENCH_DIR / "prompts.json")
        reference = json.loads(REFERENCE.read_text())
        if reference["32"]["first_token"] != FIRST_TOKEN:
            raise ValueError(f"Expected first token {FIRST_TOKEN}")
        details["workload"] = {
            "checkpoint": str(MODEL), "prompt_token_ids": prompt, "temperature": 0,
            "batch": 1, "n_ctx": 256, "n_batch": 32, "n_ubatch": 32,
            "plain_kv_type": "bf16", "target_kv_type": "bf16", "draft_kv_type": "bf16",
            "target_recurrent_rollback": max(DEPTHS), "warmups_per_depth": 1,
            "first_token": FIRST_TOKEN, "output_tokens": GENERATED_TOKENS,
            "timed_host_visible_tokens": DECODE_INTERVALS, "depths": list(DEPTHS),
            "trunk_weight_bytes": TRUNK_BYTES, "draft_weight_bytes": DRAFT_BYTES,
            "peak_bandwidth_bytes_per_second": MEMORY_BANDWIDTH_BYTES_PER_SECOND,
            "flash_attention": "enabled", "target_sampler": "CUDA greedy argmax",
            "prompt_state": "clear memory, then restore the warmup's prefill before each timed run",
        }
        verify_pins(details)
        helper = build_helper(details)
        probe_strata(details, prompt)
        env = {**os.environ, "LD_LIBRARY_PATH": str(LLAMA_BIN), "GGML_CUDA_GRAPH_DEBUG": "1"}
        details["backend_environment"] = {
            key: env[key] for key in (
                "CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES", "CUDA_MODULE_LOADING", "CUDA_LAUNCH_BLOCKING",
                "GGML_CUDA_GRAPH_DEBUG", "GGML_CUDA_DISABLE_GRAPHS", "GGML_CUDA_DISABLE_FUSION",
                "LLAMA_KV_ROWS_DISABLE", "NVIDIA_TF32_OVERRIDE",
            ) if key in env
        }
        record = run_command(details, "llama_mtp_e2e", [helper, MODEL, args.runs, *prompt], env=env)
        try:
            collect(details, record, reference["32"], args.runs)
        finally:
            tokens = details.get("reference_tokens_128", [])
            if (len(tokens) == GENERATED_TOKENS and tokens[0] == FIRST_TOKEN
                    and "tokens_128" not in reference["32"]):
                reference["32"]["tokens_128"] = tokens
                write_json(REFERENCE, reference)
                result["files"].append(REFERENCE.name)
        payload = {
            "command": provenance,
            "runs": [round_["bw_util_pct"] for round_ in details["rounds"]],
            "runs_ms": [round_["ms_per_token"] for round_ in details["rounds"]],
            "unit": "%",
            "environment": details["environment"],
        }
        write_json(args.runs_json, payload)
        summary, notes = summarize(details["per_k"])
        result.update(status="succeeded", summary=f"BF16 KV | {summary}", runs_file=args.runs_json.name, notes=notes)
        print(json.dumps(payload, allow_nan=False), flush=True)
        return 0
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
        result.update(status="failed", summary=str(error))
        print(error, file=sys.stderr)
        return 1
    finally:
        if "strata" in details:
            strata = details["strata"]
            result["notes"] = "\n".join(filter(None, (
                result["notes"],
                f"Strata dense qwen35 CLI probe: {strata['status']} (exit {strata['exit_code']}). {strata['reason']}",
            )))
        result["numerics"] = details["numerics"]
        for path in {args.detail_json.resolve(), (job / DETAIL_NAME).resolve(), CACHE / DETAIL_NAME}:
            write_json(path, details)
        write_json(job / "result.json", result)


if __name__ == "__main__":
    raise SystemExit(main())
