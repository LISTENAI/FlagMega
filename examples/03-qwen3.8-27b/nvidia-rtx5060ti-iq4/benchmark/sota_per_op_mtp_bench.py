#!/usr/bin/env python3
"""Measure paired, numerically gated SM120 operator benchmarks for MTP verification."""

import argparse
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from sota_per_op_bench import GPU, LLAMA, ROOT, SOFTWARE, STRATA, environment
from sota_per_op_bench import read_command, recorded_command, strata_prep, write_json

LLAMA_SOFTWARE, STRATA_SOFTWARE = SOFTWARE.values()
STRATA_PATHS = ("native_iq4_xs_mmvq", "native_mmvq_il")
FINDING = "ddbc01c811fc0e4402d588943c93eb28317d60d59f69de9bc6a2846a9b73db9b"
WORKLOAD = {
    "iq4_q8_mlp_glu_m6": (
        "64-layer multi-row T={t} MLP SwiGLU total GPU kernel time per verify step "
        "(64x [Q8_1 prepare K=5120, M={t} + IQ4_XS gate+up 17408x5120, M={t} + SiLU*mul "
        "-> fp32], >=128MB cold-DRAM rotating weights, CUDA events)"
    ),
    "iq4_q8_mlp_down_m6": (
        "64-layer multi-row T={t} MLP down total GPU kernel time per verify step "
        "(64x [Q8_1 prepare K=17408, M={t} + IQ4_XS 5120x17408, M={t} + residual add "
        "-> fp32], >=128MB cold-DRAM rotating weights, CUDA events)"
    ),
    "iq4_q8_attn_proj_m6": (
        "64-layer multi-row T={t} GDN+GQA IQ4_XS projection suite total GPU kernel time per verify "
        "step (shared Q8_1 prepare (M={t}) + 48x[10240,5120] + 48x[6144,5120] + 64x[5120,6144] "
        "+ 16x[12288,5120] + 32x[1024,5120] at M={t}, >=128MB cold-DRAM rotating weights, CUDA events)"
    ),
    "iq4_q8_lm_head_m6": (
        "multi-row T={t} vocab LM-head IQ4_XS projection GPU kernel time per verify step "
        "(1x [Q8_1 prepare K=5120, M={t} + IQ4_XS 248320x5120, M={t} -> fp32], "
        "cold-DRAM 675.4MB weight buffer + 64 MB L2 flush outside the timed window, CUDA events)"
    ),
    "gdn_layer_core_m6": (
        "48-layer multi-row T={t} GDN core total GPU kernel time per verify step "
        "(48x [causal Conv1d+SiLU C=10240, K=4, T={t} + IQ4_XS a/b 48x5120, T={t} + Q/K L2-norm "
        "+ fp32 state [48,128,128] {t}-token delta-rule update + SiLU(z)-gated RMSNorm], "
        "48 independent layer states reset outside timed window, CUDA events)"
    ),
    "gqa_decode_attn_m6": (
        "16-layer multi-row T={t} causal GQA verification attention block total GPU kernel time "
        "per verify step at seq_len=96 (positions 96..{last}, 16x [per-head Q/K RMSNorm + partial NEOX RoPE "
        "64/256 + {t}-row KV cache store + causal GQA H_q=24, H_kv=4, D=256 + sigmoid gate mul], "
        "16 independent layer KV caches, CUDA events)"
    ),
    "fused_norm_q8_m6": (
        "64-layer + final_norm multi-row T={t} residual-add + RMSNorm + Q8_1 quantization total "
        "GPU kernel time per verify step (64x [2x (residual add + RMSNorm D=5120 + Q8_1 prepare K=5120)] "
        "+ 1x [final RMSNorm D=5120 + Q8_1 prepare K=5120] at M={t}, CUDA events)"
    ),
}
LINEAR = tuple(WORKLOAD)[:4]


def engine_snippets():
    source = (STRATA / "src/qwen35/q36_engine.cu").read_text()
    sections = [
        ("constexpr int kConvTile =", "\n"),
        *[("__device__ __forceinline__ float " + name + "(", "\n")
          for name in ("silu", "sigm", "softplus")],
        *[(name, "\n}") for name in (
            "__global__ void k_rms(",
            "__global__ void k_add(",
            "__global__ void k_swiglu(",
            "__global__ void k_gdn_gb(",
            "__global__ void __launch_bounds__(128) k_conv_seq(",
            "__global__ void __launch_bounds__(512) k_gdn_seq(",
        )],
    ]
    snippets = []
    for start, end in sections:
        offset = source.index(start)
        stop = source.index(end, offset)
        snippets.append(source[offset:stop + len(end)])
    return "\n".join([strata_prep(), *snippets])


def build(attempt):
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError("nvcc is required")
    libs = LLAMA / "build/bin"
    binaries = [
        *(libs / f"libggml{suffix}.so" for suffix in ("-cuda", "", "-base")),
        STRATA / "build/libstrata_kernels.a",
    ]
    source = attempt / "bench.cu"
    source.write_text(CUDA_SOURCE.replace("/* STRATA_ENGINE */", engine_snippets()))
    helper = attempt / "bench"
    command = [
        nvcc, "-O3", "-std=c++17", "-arch=sm_120", "--cudart=shared",
        "-DGGML_CUDA_USE_GRAPHS", "-I", LLAMA / "ggml/include", "-I", LLAMA / "ggml/src",
        "-I", STRATA / "include", "-I", STRATA / "src/qwen35",
        source, *binaries, "-lcublas", "-lcuda", "-Xlinker", f"-rpath={libs}", "-o", helper,
    ]
    if recorded_command(attempt, "build", command):
        raise RuntimeError("CUDA helper build failed")
    return helper


def parse_output(output, details):
    for line in output.splitlines():
        kind, *fields = line.split("\t")
        if kind in {"device", "method"}:
            details[kind] = fields
            continue
        if kind == "bytes":
            kid, footprint = fields
            details["kernels"][kid]["rotated_weight_or_state_bytes"] = int(footprint)
            continue
        if kind not in {"gate", "kernels", "time"}:
            continue
        kid, side, *values = fields
        path = details["kernels"][kid]["paths"][int(side)]
        if kind == "gate":
            passed, checks, cos, rel = values
            path["numerics"] = {
                "pass": passed == "1", "compared_groups": int(checks),
                "min_cosine": float(cos), "max_rel_err": float(rel),
            }
        elif kind == "kernels":
            counts = {}
            for launch in values:
                count, name = launch.split(":", 1)
                counts[name] = int(count)
            path["cuda_graph_kernel_counts"] = counts
            path["cuda_graph_kernel_count"] = sum(counts.values())
        else:
            run, ms = values
            runs = path["runs"]
            if int(run) != len(runs) + 1:
                raise RuntimeError(f"Out-of-order samples for {kid}, {path['path']}")
            runs.append(float(ms))


def make_pinned_plan(job, receipts, kernels):
    plan = json.loads((ROOT / ".local/optimize/plans/g001/plan.json").read_text())
    if {kernel["id"] for kernel in plan["kernels"]} != receipts.keys():
        raise RuntimeError("The g001 plan kernel IDs differ from the benchmark")
    for kernel in plan["kernels"]:
        kid = kernel["id"]
        receipt = receipts[kid]
        winner = receipt["winner_software"]
        stacks = kernels[kid]["stacks"]
        loser = next(stack for stack in stacks if stack != winner)
        first, second = stacks[winner]["median_ms"], stacks[loser]["median_ms"]
        note = f"Faster of {winner} ({first} ms) vs {loser} ({second} ms) at T=6"
        if first == second:
            note = f"{winner} and {loser} tied at {first} ms at T=6; receipt uses {winner}"
        kernel["sota"] = {
            "id": f"sota-g001-{kid}", "kind": "sota_per_op", "kernel": kid,
            "metric": receipt["metric"], "unit": receipt["unit"], "direction": receipt["direction"],
            "boundary": receipt["boundary"], "hardware": GPU, "software": winner,
            "status": "verified", "numerics": "pass", "runs": receipt["runs"],
            "job": os.environ.get("FLAGMEGA_JOB_ID") or job.name,
            "runs_document": f"runs_{kid}.json",
            "note": note,
        }
    plan["findings"][FINDING].update(
        disposition="fix",
        rationale="The 17 ttg.convert_layout shuffles occur inside the persistent SIMT IQ4_XS "
                  "projection and SwiGLU loops in flagmega_main. The g001 plan replaces those "
                  "loops with ordinary single-owner launches that share Q8_1 preparation and "
                  "use uniform warp-striped layouts for IQ4_XS dot products across the verify rows.",
    )
    return plan


def finish(job, details, n_runs):
    notes = ["| Kernel | llama.cpp median (ms) | Strata median (ms) | Winner |",
             "| --- | ---: | ---: | --- |"]
    receipts = {}
    for kid, entry in details["kernels"].items():
        if details["op"] not in ("all", kid):
            continue
        llama, strata, *variants = entry["paths"]
        for path in entry["paths"]:
            runs = path["runs"]
            if len(runs) != n_runs or any(not math.isfinite(ms) or ms <= 0 for ms in runs):
                raise RuntimeError(f"Expected {n_runs} positive finite samples for {kid}, {path['path']}")
            if not path.get("cuda_graph_kernel_counts"):
                raise RuntimeError(f"Missing CUDA Graph kernel counts for {kid}, {path['path']}")
            path["median_ms"] = statistics.median(runs)
        fastest_strata = min([strata, *variants], key=lambda path: path["median_ms"])
        entry["stacks"] = {LLAMA_SOFTWARE: llama, STRATA_SOFTWARE: fastest_strata}
        if variants:
            entry["strata_sub_comparison"] = {
                "selected_path": fastest_strata["path"],
                "paths": {path["path"]: path for path in (strata, *variants)},
            }
        a, b = llama["median_ms"], fastest_strata["median_ms"]
        winner = LLAMA_SOFTWARE if a <= b else STRATA_SOFTWARE
        entry["winner_software"] = winner
        entry["median_tie"] = a == b
        notes.append(f"| {kid} | {a} | {b} | {'Tie' if a == b else winner} |")
        receipts[kid] = {
            "command": details["command"], "kernel": kid, "winner_software": winner,
            "boundary": entry["boundary"], "metric": "latency_ms", "unit": "ms",
            "direction": "lower", "runs": entry["stacks"][winner]["runs"],
            "environment": details["environment"],
        }
    plan = None
    if details["rows"] == 6 and details["op"] == "all":
        plan = make_pinned_plan(job, receipts, details["kernels"])
    for kid, receipt in receipts.items():
        write_json(job / f"runs_{kid}.json", receipt)
    write_json(job / "runs.json", next(iter(receipts.values())))
    if plan is not None:
        write_json(job / "pinned_plan.json", plan)
    wins = sum(receipt["winner_software"] == LLAMA_SOFTWARE and not details["kernels"][kid]["median_tie"]
               for kid, receipt in receipts.items())
    return {
        "status": "succeeded",
        "summary": f"Added the T={details['rows']} SM120 operator benchmark. llama.cpp won {wins} of "
                   f"{len(receipts)} units by paired median.",
        "numerics": "pass", "runs_file": "runs.json", "artifact": None,
        "files": [Path(__file__).name], "notes": "\n".join(notes),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--runs", type=int, choices=[3], default=3)
    parser.add_argument("--op", choices=("all", *WORKLOAD), default="all",
                        help="operator to time after validating all seven")
    parser.add_argument("--job-dir", type=Path, required=True)
    args = parser.parse_args()
    job = args.job_dir.resolve()
    if os.environ.get("FLAGMEGA_JOB_DIR") and job != Path(os.environ["FLAGMEGA_JOB_DIR"]).resolve():
        parser.error("--job-dir must match FLAGMEGA_JOB_DIR")
    job.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix="per-op-mtp-attempt-", dir=job))
    details = {
        "command": shlex.join([sys.executable, *sys.argv]),
        "attempt": attempt.name, "rows": args.rows, "op": args.op,
        "revisions": {}, "numerics": "not_run",
        "kernels": {},
    }
    for kid, boundary in WORKLOAD.items():
        paths = [LLAMA_SOFTWARE, STRATA_PATHS[0] if kid in LINEAR or kid == "gdn_layer_core_m6" else STRATA_SOFTWARE]
        if kid in LINEAR and args.rows > 1:
            paths.append(STRATA_PATHS[1])
        details["kernels"][kid] = {
            "boundary": boundary.format(t=args.rows, last=95 + args.rows),
            "paths": [{"path": path, "runs": []} for path in paths],
        }
    result = {"status": "failed", "runs_file": None, "artifact": None, "files": [Path(__file__).name]}
    try:
        repo_root = read_command("git", "-C", ROOT, "rev-parse", "--show-toplevel")
        pythonpath = [str(Path(repo_root) / "src"), *os.environ.get("PYTHONPATH", "").split(os.pathsep)]
        os.environ["PYTHONPATH"] = os.pathsep.join(p for p in pythonpath if p)
        for checkout, stack in SOFTWARE.items():
            rev = read_command("git", "-C", checkout, "rev-parse", "HEAD")
            expected = read_command("git", "-C", checkout, "rev-parse", stack.split("@")[1])
            if rev != expected or read_command("git", "-C", checkout, "status", "--porcelain"):
                raise RuntimeError(f"Expected the clean pinned checkout for {stack}")
            details["revisions"][stack] = rev
        details["environment"] = environment()
        gpu, driver = read_command(
            "nvidia-smi", "-i", details["environment"]["cuda_visible_devices"],
            "--query-gpu=name,driver_version", "--format=csv,noheader",
        ).split(", ")
        if gpu != GPU:
            raise RuntimeError(f"Unexpected nvidia-smi GPU {gpu}")
        details["environment"].update(gpu=gpu, driver=driver)
        details["environment"]["nvcc"] = read_command("nvcc", "--version").splitlines()[-2]
        helper = build(attempt)
        # Use an explicit graph capture with a single stream for every path.
        env = {key: value for key, value in os.environ.items()
               if not key.startswith(("GGML_CUDA_", "STRATA_MMVQ_", "STRATA_B6_"))}
        env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
        status = recorded_command(attempt, "bench", [helper, args.rows, args.runs, args.op], env)
        parse_output((attempt / "bench.stdout").read_text(), details)
        gates = [path.get("numerics", {}).get("pass")
                 for unit in details["kernels"].values() for path in unit["paths"][1:]]
        if False in gates:
            details["numerics"] = "fail"
        elif all(gate is True for gate in gates):
            details["numerics"] = "pass"
        if status:
            stderr = (attempt / "bench.stderr").read_text().splitlines()
            raise RuntimeError(f"CUDA helper exited {status}: {stderr[-1] if stderr else 'see bench logs'}")
        if details["numerics"] != "pass":
            raise RuntimeError("All seven operator gates must pass before timing")
        result = finish(job, details, args.runs)
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as err:
        print(err, file=sys.stderr)
        result.update(summary=str(err), numerics=details["numerics"], notes=f"Logs: {attempt}")
    finally:
        write_json(attempt / "comparison.json", details)
        write_json(job / "sota_per_op_comparison.json", details)
        write_json(job / "result.json", result)
    return 0 if result["status"] == "succeeded" else 1


CUDA_SOURCE = r"""
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/quantize.cuh"

#include "strata/kernels/native_mmvq.hpp"
#include "q36_attn.cuh"
#include "q36_kernels.cuh"

#include <algorithm>
#include <array>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace sk = strata::kernels;
using Tensor = ggml_tensor;
constexpr int KModel = 5120, Mlp = 17408, Vocab = 248320;
constexpr int Layers = 64, GdnLayers = 48, GqaLayers = 16;
constexpr int GdnD = 128, GdnK = 16, GdnV = 48, ConvC = GdnD * (2 * GdnK + GdnV);
constexpr int GdnOut = GdnD * GdnV, State = GdnD * GdnD * GdnV;
constexpr int D = 256, H = 24, HKV = 4, Seq = 96, PaddedSeq = 256, Rot = 64;
constexpr float Eps = 1e-6f, RopeBase = 1e7f;
constexpr size_t FlushBytes = 64'000'000;
constexpr double MinCosine = 0.999;
constexpr double MaxRelErr = 0.01;

void check(cudaError_t status, const char* call) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(status));
    }
}
#define CUDA(call) check((call), #call)

template<class T> T* data(Tensor* t) { return static_cast<T*>(t->data); }

template<class T> void put(T* dst, const T* src, size_t n, cudaMemcpyKind kind, cudaStream_t stream) {
    CUDA(cudaMemcpyAsync(dst, src, n * sizeof(T), kind, stream));
}

__device__ uint32_t mix(uint32_t x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}

__device__ float noise(uint32_t index, uint32_t seed) {
    return float(mix(index ^ seed) >> 8) * (2.0f / 16777216.0f) - 1.0f;
}

__global__ void fill_f32(float* dst, int n, uint32_t seed, float scale, float offset) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = offset + noise(i, seed) * scale;
}

__global__ void fill_iq4(block_iq4_xs* dst, int n, uint32_t seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // Generate valid IQ4_XS blocks directly: FP16 super-block scale, eight
    // signed 6-bit sub-block scales, and 256 nonlinear nibble indices.
    block_iq4_xs& block = dst[i];
    const uint32_t bits = mix(i ^ seed);
    block.d = __float2half_rn((1.5f + 0.5f * noise(i, seed)) * 1e-5f);
    block.scales_h = bits >> 16;
    uint32_t* codes = reinterpret_cast<uint32_t*>(block.qs);
    for (int j = 0; j < 4; ++j) block.scales_l[j] = bits >> (j * 8);
    for (int j = 0; j < 32; ++j) codes[j] = mix(bits + j * 0x9e3779b9u);
}

__global__ void fill_state(float* a, float* b, uint32_t seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= State) return;
    const int v = i % GdnD, k = (i / GdnD) % GdnD, h = i / (GdnD * GdnD);
    const float value = noise(i, seed) * .05f;
    a[(h * GdnD + v) * GdnD + k] = value;
    b[(k * GdnV + h) * GdnD + v] = value;
}

__global__ void fill_kv(__half* a, __half* b, uint32_t seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Seq * D * HKV) return;
    int d = i % D, h = (i / D) % HKV, p = i / (D * HKV);
    const __half value = __float2half_rn(.5f * noise(i, seed));
    a[i] = value;
    b[(h * PaddedSeq + p) * D + d] = value;
}

__global__ void flush_l2(uint4* buffer, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const uint4 v = buffer[i];
        buffer[i] = make_uint4(v.x + 1, v.y + v.x, v.z + v.y, v.w + v.z);
    }
}

/* STRATA_ENGINE */

struct Captured {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    std::map<std::string, int> kernels;

    ~Captured() {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
    }

    void capture(cudaStream_t stream, const std::function<void()>& launch) {
        // Prime backend pools and initialize any lazy dispatch state first.
        launch();
        CUDA(cudaStreamSynchronize(stream));
        CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        launch();
        CUDA(cudaStreamEndCapture(stream, &graph));
        CUDA(cudaGraphInstantiate(&exec, graph, 0));
        size_t n = 0;
        CUDA(cudaGraphGetNodes(graph, nullptr, &n));
        std::vector<cudaGraphNode_t> nodes(n);
        CUDA(cudaGraphGetNodes(graph, nodes.data(), &n));
        for (auto node : nodes) {
            cudaGraphNodeType type;
            CUDA(cudaGraphNodeGetType(node, &type));
            if (type != cudaGraphNodeTypeKernel) continue;
            cudaKernelNodeParams params{};
            CUDA(cudaGraphKernelNodeGetParams(node, &params));
            const char* name = nullptr;
            CUDA(cudaFuncGetName(&name, params.func));
            ++kernels[name];
        }
    }

    void replay(cudaStream_t stream) const { CUDA(cudaGraphLaunch(exec, stream)); }
    int count(const char* pattern) const {
        int total = 0;
        for (const auto& [name, n] : kernels) {
            if (name.find(pattern) != std::string::npos) total += n;
        }
        return total;
    }
};


enum class Format { f32, f16, q8_values, q8_scale, q8_sum };

struct Comparison {
    const void *a, *b;
    size_t na, nb, width;
    int groups;
    std::function<size_t(size_t)> from_a, from_b;
    Format format;
};

struct Suite {
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    ggml_backend_cuda_context& cuda = *static_cast<ggml_backend_cuda_context*>(backend->context);
    cudaStream_t stream = cuda.stream();
    ~Suite() { ggml_backend_free(backend); }
};

struct Unit {
    Suite& suite;
    cudaStream_t st;
    std::string id;
    int rows, sides;
    ggml_context* inputs = ggml_init({2u << 20, nullptr, true});
    ggml_context* ops = ggml_init({8u << 20, nullptr, true});
    ggml_cgraph* graph = ggml_new_graph_custom(ops, 4096, false);
    ggml_gallocr_t allocator = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    std::vector<void*> allocations;
    std::vector<std::function<void()>> initialize, reset, llama_direct, register_outputs;
    std::vector<std::function<void(bool)>> strata;
    std::vector<Comparison> comparisons;
    std::array<std::unique_ptr<Captured>, 3> captures;
    size_t footprint = 0;
    int interleaved_projections = 0;
    uint32_t seed = 0xa36758d7u;
    uint4* eviction = nullptr;
    bool separate_graphs = false;

    Unit(Suite& suite, const char* id, int rows, bool compare_interleaved = false)
        : suite(suite), st(suite.stream), id(id), rows(rows), sides(compare_interleaved && rows > 1 ? 3 : 2) {}
    Unit(const Unit&) = delete;
    Unit& operator=(const Unit&) = delete;

    ~Unit() {
        for (auto& capture : captures) capture.reset();
        for (void* ptr : allocations) cudaFree(ptr);
        ggml_gallocr_free(allocator);
        ggml_backend_buffer_free(buffer);
        ggml_free(ops);
        ggml_free(inputs);
    }

    template<class T> T* device(size_t n) {
        T* ptr = nullptr;
        CUDA(cudaMalloc(&ptr, n * sizeof(T)));
        allocations.push_back(ptr);
        return ptr;
    }

    Tensor* random(int width, float scale = .5f, float offset = 0.f, int n1 = 1, int n2 = 1) {
        auto* t = ggml_new_tensor_3d(inputs, GGML_TYPE_F32, width, n1, n2);
        const uint32_t key = seed += 0x9e3779b9u;
        initialize.push_back([=] {
            const int size = width * n1 * n2;
            fill_f32<<<(size + 255) / 256, 256, 0, st>>>(data<float>(t), size, key, scale, offset);
        });
        return t;
    }

    Tensor* activation(int width) { return random(width, .5f, 0.f, rows); }

    Tensor* weight(int k, int n) {
        auto* t = ggml_new_tensor_2d(inputs, GGML_TYPE_IQ4_XS, k, n);
        const uint32_t key = seed += 0x9e3779b9u;
        footprint += ggml_nbytes(t);
        initialize.push_back([=] {
            const int blocks = k / QK_K * n;
            fill_iq4<<<(blocks + 255) / 256, 256, 0, st>>>(data<block_iq4_xs>(t), blocks, key);
        });
        return t;
    }

    std::vector<Tensor*> rotation(int k, int n, int count) {
        std::vector<Tensor*> result;
        for (int i = 0; i < count; ++i) result.push_back(weight(k, n));
        return result;
    }

    void impose_initial_state() {
        for (const auto& r : reset) r();
    }

    void compute(ggml_cgraph* g) const {
        if (ggml_backend_graph_compute_async(suite.backend, g) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("ggml graph launch failed for " + id);
    }

    void prepare() {
        buffer = ggml_backend_alloc_ctx_tensors(inputs, suite.backend);
        if (!buffer) throw std::runtime_error("ggml input allocation failed for " + id);
        ggml_backend_buffer_clear(buffer, 0);
        allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(suite.backend));
        if (!ggml_gallocr_alloc_graph(allocator, graph))
            throw std::runtime_error("ggml graph allocation failed for " + id);
        for (const auto& init : initialize) init();
        for (const auto& add : register_outputs) add();
        CUDA(cudaStreamSynchronize(st));
        std::cout << "bytes\t" << id << '\t' << footprint << '\n';
        for (int side = 0; side < sides; ++side) {
            impose_initial_state();
            captures[side] = std::make_unique<Captured>();
            captures[side]->capture(st, [&] {
                if (!side) {
                    if (!separate_graphs) compute(graph);
                    for (const auto& launch : llama_direct) launch();
                } else {
                    for (const auto& launch : strata) launch(side == 2);
                }
            });
            std::cout << "kernels\t" << id << '\t' << side;
            for (const auto& [name, n] : captures[side]->kernels) std::cout << '\t' << n << ':' << name;
            std::cout << std::endl;
        }
        verify_dispatch();
    }

    void verify_dispatch() const {
        const auto& a = *captures[0];
        const bool linear = id.find("iq4_q8_") == 0;
        if (linear && rows == 6 && !a.count("mul_mat_q_few"))
            throw std::runtime_error(id + ": missing llama.cpp few-row MMQ at T=6");
        if (linear && rows < 6 && !a.count("mul_mat_vec_q"))
            throw std::runtime_error(id + ": missing llama.cpp MMVQ at T<6");
        if (sides == 3 && captures[2]->count("native_mmvq_il_kernel") != interleaved_projections)
            throw std::runtime_error(id + ": Strata interleaved dispatch disagrees with its pinned table");
        if (id == "iq4_q8_attn_proj_m6" &&
            (a.count("quantize_") != 2 * Layers || captures[1]->count("quantize_q8_1") != 2 * Layers))
            throw std::runtime_error(id + ": expected one quantization per activation group");
        if (id == "gqa_decode_attn_m6" &&
            ((rows == 6 && a.count("flash_attn_ext_f16") != GqaLayers) ||
             captures[1]->count("k_attn_prep") != GqaLayers))
            throw std::runtime_error(id + ": unexpected flash attention or GQA preparation dispatch");
    }

    void record(Tensor* a, float* b) {
        ggml_set_output(a);
        ggml_build_forward_expand(graph, a);
        register_outputs.push_back([=] {
            const size_t n = ggml_nelements(a);
            comparisons.push_back({a->data, b, n, n, n / rows, rows, {}, {}, Format::f32});
        });
    }

    static std::vector<float> read(const void* p, size_t n, Format format) {
        std::vector<float> out(n);
        if (format == Format::f32) {
            CUDA(cudaMemcpy(out.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost));
        } else if (format == Format::f16) {
            std::vector<__half> tmp(n);
            CUDA(cudaMemcpy(tmp.data(), p, n * sizeof(__half), cudaMemcpyDeviceToHost));
            std::transform(tmp.begin(), tmp.end(), out.begin(), [](__half f) { return __half2float(f); });
        } else {
            const bool values = format == Format::q8_values;
            std::vector<block_q8_1> blocks(values ? n / QK8_1 : n);
            CUDA(cudaMemcpy(blocks.data(), p, blocks.size() * sizeof(block_q8_1), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n; ++i) {
                const auto& block = blocks[values ? i / QK8_1 : i];
                const float scale = __low2float(block.ds);
                out[i] = values ? scale * block.qs[i % QK8_1]
                            : format == Format::q8_scale ? scale : __high2float(block.ds);
            }
        }
        return out;
    }

    bool validate(int side) {
        impose_initial_state();
        captures[0]->replay(st);
        captures[side]->replay(st);
        CUDA(cudaStreamSynchronize(st));
        double min_cos = 1, max_rel = 0;
        bool pass = !comparisons.empty();
        int checks = 0, failures = 0;
        for (size_t ix = 0; ix < comparisons.size(); ++ix) {
            const auto& c = comparisons[ix];
            const auto a = read(c.a, c.na, c.format);
            const auto b = read(c.b, c.nb, c.format);
            for (int row = 0; row < c.groups; ++row) {
                ++checks;
                double aa = 0, bb = 0, ab = 0, error = 0, peak = 0;
                bool finite = true;
                for (size_t j = 0; j < c.width; ++j) {
                    const size_t i = row * c.width + j;
                    const double x = a[c.from_a ? c.from_a(i) : i];
                    const double y = b[c.from_b ? c.from_b(i) : i];
                    finite &= std::isfinite(x) && std::isfinite(y);
                    aa += x * x;
                    bb += y * y;
                    ab += x * y;
                    peak = std::max({peak, std::abs(x), std::abs(y)});
                    error = std::max(error, std::abs(x - y));
                }
                const bool valid = finite && aa > 0 && bb > 0;
                const double cosine = valid ? std::clamp(ab / std::sqrt(aa * bb), -1.0, 1.0) : -1.0;
                const double rel = valid ? error / peak : -1.0;
                if (!valid || cosine < MinCosine || rel > MaxRelErr) {
                    if (++failures <= 12)
                        std::cerr << id << " path " << side << " tensor " << ix << " group " << row
                                  << " finite/nonzero=" << valid << " cosine=" << cosine
                                  << " max_rel_err=" << rel << '\n';
                    pass = false;
                }
                min_cos = std::min(min_cos, cosine);
                max_rel = std::max(max_rel, rel);
            }
        }
        std::cout << "gate\t" << id << '\t' << side << '\t' << pass << '\t' << checks
                  << '\t' << min_cos << '\t' << max_rel << std::endl;
        return pass;
    }

    void time(int runs) {
        cudaEvent_t start, stop;
        CUDA(cudaEventCreate(&start));
        CUDA(cudaEventCreate(&stop));
        for (int r = 0; r < runs; ++r) {
            // Alternate stack order, and rotate the two Strata variants within it.
            for (int offset = 0; offset < sides; ++offset) {
                const int side = r % 2 ? (offset + 1) % sides
                                        : offset && sides == 3 && r == 2 ? 3 - offset : offset;
                const auto& capture = *captures[side];
                for (int w = 0; w < 3; ++w) {
                    impose_initial_state();
                    capture.replay(st);
                }
                impose_initial_state();
                if (eviction) {
                    const int n = FlushBytes / sizeof(uint4);
                    flush_l2<<<(n + 255) / 256, 256, 0, st>>>(eviction, n);
                }
                CUDA(cudaEventRecord(start, st));
                capture.replay(st);
                CUDA(cudaEventRecord(stop, st));
                CUDA(cudaEventSynchronize(stop));
                float ms = 0;
                CUDA(cudaEventElapsedTime(&ms, start, stop));
                std::cout << "time\t" << id << '\t' << side << '\t' << r + 1 << '\t' << ms << std::endl;
            }
        }
        CUDA(cudaEventDestroy(stop));
        CUDA(cudaEventDestroy(start));
    }
};

struct Quant {
    char* plain;
    char* il;
    int rows;
    cudaStream_t stream;

    Quant(Unit& u, int max_k) : plain(u.device<char>(sk::native_q8_1_bytes(max_k, u.rows))),
        il(u.sides == 3 ? u.device<char>(sk::native_q8_1_il_bytes(max_k, u.rows)) : nullptr),
        rows(u.rows), stream(u.st) {}

    void prepare(Tensor* x, bool interleaved) const {
        const int k = x->ne[0];
        if (interleaved && rows <= 4) {
            sk::native_quantize_q8_1_il(data<float>(x), plain, il, k, rows, stream);
        } else {
            sk::native_quantize_q8_1(data<float>(x), plain, k, rows, stream);
            if (interleaved) sk::native_q8_1_interleave(plain, il, k, rows, stream);
        }
    }

    void project(const void* weights, int k, int n, float* out, bool interleaved) const {
        if (interleaved)
            sk::native_mmvq_il(GGML_TYPE_IQ4_XS, weights, plain, il, out, k, n, rows, stream);
        else
            sk::native_iq4_xs_mmvq(weights, plain, out, k, n, rows, stream);
    }

    void project(Tensor* w, float* out, bool interleaved) const {
        project(w->data, w->ne[0], w->ne[1], out, interleaved);
    }
};

void linear(Unit& u, int k, int n, int layers, int slots, bool glu, bool residual) {
    const int rows = u.rows, size = n * rows;
    auto a = u.rotation(k, n, slots);
    auto b = glu ? u.rotation(k, n, slots) : std::vector<Tensor*>{};
    const Quant q(u, k);
    if (u.sides == 3 && sk::native_mmvq_il_supported(GGML_TYPE_IQ4_XS, rows, n))
        u.interleaved_projections = layers * (glu ? 2 : 1);
    auto* g = glu ? u.device<float>(size) : nullptr;
    auto* up = glu ? u.device<float>(size) : nullptr;
    for (int layer = 0; layer < layers; ++layer) {
        auto* x = u.activation(k);
        auto* wa = a[layer % slots];
        auto* wb = glu ? b[layer % slots] : nullptr;
        auto* res = residual ? u.activation(n) : nullptr;
        auto* out = u.device<float>(size);
        auto* mm = ggml_mul_mat(u.ops, wa, x);
        Tensor* y = mm;
        if (glu) y = ggml_swiglu_split(u.ops, mm, ggml_mul_mat(u.ops, wb, x));
        if (residual) y = ggml_add(u.ops, mm, res);
        u.record(y, out);
        u.strata.push_back([=, st = u.st](bool il) {
            q.prepare(x, il);
            q.project(wa, glu ? g : out, il);
            if (glu) {
                q.project(wb, up, il);
                k_swiglu<<<(size + 255) / 256, 256, 0, st>>>(g, up, out, size);
            }
            if (residual) k_add<<<(size + 255) / 256, 256, 0, st>>>(out, data<float>(res), size);
        });
    }
    if (u.footprint < 128'000'000) throw std::runtime_error(u.id + ": weight rotation too small");
}

void projections(Unit& u) {
    const int rows = u.rows;
    constexpr int slots = 4;
    const Quant q(u, D * H);
    auto gdn = u.rotation(KModel, ConvC + GdnOut, slots);
    auto gqa = u.rotation(KModel, 2 * D * H + 2 * D * HKV, slots);
    auto out = u.rotation(D * H, KModel, slots);

    // ggml's few-row dispatcher launches preparation per matmul. Pack siblings
    // along the output axis once and expose the same projection slices as views.
    auto group = [&](Tensor* w, const std::vector<int>& widths) {
        const int k = w->ne[0], total = w->ne[1];
        auto* x = u.activation(k);
        auto* y = ggml_mul_mat(u.ops, w, x);
        ggml_set_output(y);
        ggml_build_forward_expand(u.graph, y);
        u.strata.push_back([=](bool il) { q.prepare(x, il); });
        int offset = 0;
        for (int n : widths) {
            if (u.sides == 3 && sk::native_mmvq_il_supported(GGML_TYPE_IQ4_XS, rows, n))
                ++u.interleaved_projections;
            const int first = offset;
            auto* view = ggml_view_2d(u.ops, y, n, rows, y->nb[1], first * sizeof(float));
            auto* b = u.device<float>(n * rows);
            ggml_build_forward_expand(u.graph, view);
            u.strata.push_back([=](bool il) {
                q.project(data<char>(w) + first * w->nb[1], k, n, b, il);
            });
            u.register_outputs.push_back([=, &u] {
                u.comparisons.push_back({y->data, b, size_t(total * rows), size_t(n * rows),
                    size_t(n), rows, [=](size_t i) { return (i / n) * total + first + i % n; },
                    {}, Format::f32});
            });
            offset += n;
        }
        if (offset != total) throw std::runtime_error("Incorrect packed sibling widths");
    };

    for (int layer = 0; layer < Layers; ++layer) {
        if (layer % 4 == 3) group(gqa[(layer / 4) % slots], {2 * D * H, D * HKV, D * HKV});
        else group(gdn[(layer - layer / 4) % slots], {ConvC, GdnOut});
        group(out[layer % slots], {KModel});
    }
    if (u.footprint < 128'000'000) throw std::runtime_error(u.id + ": weight rotation too small");
}

void gdn(Unit& u) {
    auto* c = u.ops;
    const int rows = u.rows;
    const Quant q8(u, KModel);
    auto* conv = u.device<float>(ConvC * rows);
    auto* alpha = u.device<float>(GdnV * rows);
    auto* beta = u.device<float>(GdnV * rows);
    for (int layer = 0; layer < GdnLayers; ++layer) {
        auto* x = u.activation(KModel);
        auto* wa = u.weight(KModel, GdnV);
        auto* wb = u.weight(KModel, GdnV);
        auto* dt = u.random(GdnV, .3f);
        auto* decay = u.random(GdnV, .3f, -1.0f);
        auto* current = u.activation(ConvC);
        auto* z = u.random(GdnD, .5f, 0.f, GdnV, rows);
        auto* gamma = u.random(GdnD, .2f, 1.f);
        auto* cw = u.random(4, .5f, 0.f, ConvC);
        auto* history = ggml_new_tensor_2d(u.inputs, GGML_TYPE_F32, 3, ConvC);
        auto* state = ggml_new_tensor_3d(u.inputs, GGML_TYPE_F32, GdnD, GdnD, GdnV);
        auto* history_b = u.device<float>(3 * ConvC);
        auto* state_b = u.device<float>(State);
        auto* output_b = u.device<float>(GdnOut * rows);
        u.footprint += ggml_nbytes(history) + ggml_nbytes(state);
        const uint32_t key = u.seed += 0x9e3779b9u;
        u.reset.push_back([=, st = u.st] {
            fill_f32<<<(3 * ConvC + 255) / 256, 256, 0, st>>>(data<float>(history), 3 * ConvC, key, .5f, 0.f);
            put(history_b, data<float>(history), 3 * ConvC, cudaMemcpyDeviceToDevice, st);
            fill_state<<<(State + 255) / 256, 256, 0, st>>>(data<float>(state), state_b, key + 1);
        });

        auto* a = ggml_mul_mat(c, wa, x);
        auto* b = ggml_mul_mat(c, wb, x);
        auto* gate = ggml_mul(c, ggml_softplus(c, ggml_add(c, a, dt)), decay);
        auto* rate = ggml_sigmoid(c, b);
        auto* window = ggml_concat(c, history, ggml_transpose(c, current), 0);
        auto* new_hist = ggml_view_2d(c, window, 3, ConvC, window->nb[1], rows * sizeof(float));
        ggml_build_forward_expand(u.graph, ggml_cpy(c, new_hist, history));
        auto* mixed = ggml_silu(c, ggml_ssm_conv(c, window, cw));
        auto channel_view = [&](int heads, size_t offset) {
            return ggml_view_4d(c, mixed, GdnD, heads, rows, 1, GdnD * sizeof(float),
                               ConvC * sizeof(float), ConvC * rows * sizeof(float), offset * sizeof(float));
        };
        auto l2 = [&](Tensor* t) {
            return ggml_scale(c, ggml_rms_norm(c, t, Eps / GdnD), 1.0f / std::sqrt(float(GdnD)));
        };
        auto* q = l2(channel_view(GdnK, 0));
        auto* k = l2(channel_view(GdnK, GdnK * GdnD));
        auto* v = channel_view(GdnV, 2 * GdnK * GdnD);
        auto* delta = ggml_gated_delta_net_ext(c, q, k, v, ggml_reshape_3d(c, gate, 1, GdnV, rows),
            ggml_reshape_3d(c, rate, 1, GdnV, rows), state, nullptr, nullptr, nullptr, nullptr, false);
        auto* out = ggml_view_3d(c, delta, GdnD, GdnV, rows, GdnD * sizeof(float), GdnOut * sizeof(float), 0);
        auto* new_state = ggml_view_1d(c, delta, State, GdnOut * rows * sizeof(float));
        ggml_build_forward_expand(u.graph, ggml_cpy(c, new_state, ggml_reshape_1d(c, state, State)));
        auto* norm = ggml_mul(c, ggml_rms_norm(c, out, Eps), gamma);
        u.record(ggml_mul(c, norm, ggml_silu(c, z)), output_b);
        u.register_outputs.push_back([=, &u] {
            u.comparisons.push_back({history->data, history_b, 3 * ConvC, 3 * ConvC, 3 * ConvC,
                                     1, {}, {}, Format::f32});
            u.comparisons.push_back({state->data, state_b, State, State, GdnD * GdnD, GdnV, {}, [](size_t i) {
                const size_t k = i % GdnD, v = (i / GdnD) % GdnD, h = i / (GdnD * GdnD);
                return (k * GdnV + h) * GdnD + v;
            }, Format::f32});
        });
        u.strata.push_back([=, st = u.st](bool) {
            q8.prepare(x, false);
            q8.project(wa, alpha, false);
            q8.project(wb, beta, false);
            k_gdn_gb<<<(GdnV * rows + 255) / 256, 256, 0, st>>>(alpha, data<float>(dt), data<float>(decay), beta, GdnV, rows);
            k_conv_seq<<<ConvC / 128, 128, 0, st>>>(history_b, data<float>(current), data<float>(cw),
                                                   conv, ConvC, 2 * GdnK, Eps, rows, true);
            k_gdn_seq<<<GdnV, dim3(128, 4), 0, st>>>(state_b, conv, ConvC, alpha, beta,
                data<float>(z), data<float>(gamma), Eps, output_b, GdnK, GdnV, rows, true);
        });
    }
}

void gqa(Unit& u) {
    auto* c = u.ops;
    const int rows = u.rows;
    auto* pos = ggml_new_tensor_1d(u.inputs, GGML_TYPE_I32, rows);
    auto* mask = ggml_new_tensor_2d(u.inputs, GGML_TYPE_F16, PaddedSeq, rows);
    u.initialize.push_back([=] {
        std::vector<int32_t> positions(rows);
        std::vector<__half> values(PaddedSeq * rows, __float2half(-INFINITY));
        for (int t = 0; t < rows; ++t) {
            positions[t] = Seq + t;
            std::fill_n(values.begin() + t * PaddedSeq, Seq + t + 1, __float2half(0.f));
        }
        CUDA(cudaMemcpy(pos->data, positions.data(), ggml_nbytes(pos), cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(mask->data, values.data(), ggml_nbytes(mask), cudaMemcpyHostToDevice));
    });
    auto* q_b = u.device<float>(D * H * rows);
    auto* gate_b = u.device<float>(D * H * rows);
    auto* pacc = u.device<float>(D * H * rows);
    auto* pm = u.device<float>(H * rows);
    auto* pl = u.device<float>(H * rows);
    u.footprint = size_t(GqaLayers) * 2 * D * HKV * PaddedSeq * sizeof(__half);
    for (int layer = 0; layer < GqaLayers; ++layer) {
        auto* qg = u.random(2 * D, .5f, 0.f, H, rows);
        auto* raw_k = u.random(D, .5f, 0.f, HKV, rows);
        auto* raw_v = u.random(D, .5f, 0.f, HKV, rows);
        auto* qw = u.random(D, .2f, 1.f);
        auto* kw = u.random(D, .2f, 1.f);
        auto* kc = ggml_new_tensor_2d(u.inputs, GGML_TYPE_F16, D * HKV, PaddedSeq);
        auto* vc = ggml_new_tensor_2d(u.inputs, GGML_TYPE_F16, D * HKV, PaddedSeq);
        auto* kc_b = u.device<__half>(D * HKV * PaddedSeq);
        auto* vc_b = u.device<__half>(D * HKV * PaddedSeq);
        auto* out_b = u.device<float>(D * H * rows);
        const uint32_t seed = u.seed += 0x9e3779b9u;
        u.initialize.push_back([=, st = u.st] {
            constexpr int n = D * HKV * Seq;
            fill_kv<<<n / 256, 256, 0, st>>>(data<__half>(kc), kc_b, seed);
            fill_kv<<<n / 256, 256, 0, st>>>(data<__half>(vc), vc_b, seed + 1);
        });

        auto norm_rope = [&](Tensor* x, Tensor* w) {
            auto* norm = ggml_mul(c, ggml_rms_norm(c, x, Eps), w);
            return ggml_rope_ext(c, norm, pos, nullptr, Rot, GGML_ROPE_TYPE_NEOX,
                                 0, RopeBase, 1.f, 0.f, 1.f, 0.f, 0.f);
        };
        auto qg_view = [&](size_t offset) {
            return ggml_view_3d(c, qg, D, H, rows, qg->nb[1], qg->nb[2], offset);
        };
        auto* q = norm_rope(qg_view(0), qw);
        auto* k = norm_rope(raw_k, kw);
        auto* gate = ggml_cont(c, qg_view(D * sizeof(float)));
        auto* kwrite = ggml_set_rows(c, kc, ggml_reshape_2d(c, k, D * HKV, rows), pos);
        auto* vwrite = ggml_set_rows(c, vc, ggml_reshape_2d(c, raw_v, D * HKV, rows), pos);
        auto kv_view = [&](Tensor* cache) {
            return ggml_view_3d(c, cache, D, PaddedSeq, HKV, D * HKV * sizeof(__half), D * sizeof(__half), 0);
        };
        auto* att = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), kv_view(kwrite),
            kv_view(vwrite), mask, 1.f / 16.f, 0.f, 0.f);
        u.record(ggml_mul(c, ggml_reshape_3d(c, att, D, H, rows), ggml_sigmoid(c, gate)), out_b);
        u.register_outputs.push_back([=, &u] {
            auto a_index = [](size_t i) { return Seq * D * HKV + i; };
            auto b_index = [](size_t i) {
                return (i / D % HKV * PaddedSeq + Seq + i / (D * HKV)) * D + i % D;
            };
            constexpr size_t n = PaddedSeq * D * HKV;
            u.comparisons.push_back({kc->data, kc_b, n, n, D * HKV, rows, a_index, b_index, Format::f16});
            u.comparisons.push_back({vc->data, vc_b, n, n, D * HKV, rows, a_index, b_index, Format::f16});
        });
        u.strata.push_back([=, st = u.st](bool) {
            const auto* p = data<int32_t>(pos);
            k_attn_prep<__half, false, false><<<dim3(H + HKV, rows), 256, 0, st>>>(data<float>(qg),
                data<float>(raw_k), data<float>(raw_v), data<float>(qw), data<float>(kw), q_b, gate_b,
                kc_b, vc_b, H, HKV, D, Rot, p, PaddedSeq, RopeBase, Eps, nullptr, nullptr, RowSel{});
            q36attn::part<<<dim3(1, rows * HKV), 256, 0, st>>>(q_b, kc_b, vc_b, p, 0, H, HKV, PaddedSeq,
                1.f / 16.f, 1, pacc, pm, pl, RowSel{});
            q36attn::merge<<<dim3(rows * H, 8), 256, 0, st>>>(pacc, pm, pl, gate_b, p, 0, H, 1, out_b, RowSel{});
        });
    }
}

void norms(Unit& u) {
    auto* c = u.ops;
    const int rows = u.rows;
    const int size = KModel * rows;
    u.separate_graphs = true;
    for (int i = 0; i <= 2 * Layers; ++i) {
        auto* x = u.activation(KModel);
        auto* res = i < 2 * Layers ? u.activation(KModel) : nullptr;
        auto* w = u.random(KModel, .2f, 1.f);
        auto* residual_b = res ? u.device<float>(size) : nullptr;
        auto* out = u.device<float>(size);
        auto* q_a = u.device<block_q8_1>(size / QK8_1);
        auto* q_b = u.device<block_q8_1>(size / QK8_1);

        auto* input = res ? ggml_add(c, x, res) : x;
        auto* norm = ggml_mul(c, ggml_rms_norm(c, input, Eps), w);
        u.record(norm, out);
        // Run each norm graph followed by the pinned backend's Q8_1 launch.
        // The standalone quantizer has no public ggml operator.
        auto* subgraph = ggml_new_graph_custom(c, 16, false);
        ggml_build_forward_expand(subgraph, norm);
        u.llama_direct.push_back([=, &u] {
            u.compute(subgraph);
            quantize_row_q8_1_cuda(norm->data, norm->type, q_a, KModel, KModel, size, size,
                                   KModel, rows, 1, 1, u.st);
        });
        if (res) u.reset.push_back([=, st = u.st] {
            put(residual_b, data<float>(x), size, cudaMemcpyDeviceToDevice, st);
        });
        u.strata.push_back([=, st = u.st](bool) {
            if (res) k_add<<<size / 256, 256, 0, st>>>(residual_b, data<float>(res), size);
            k_rms<<<rows, 256, 0, st>>>(res ? residual_b : data<float>(x), data<float>(w), out, KModel, Eps);
            sk::native_quantize_q8_1(out, q_b, KModel, rows, st);
        });
        u.comparisons.push_back({q_a, q_b, size_t(size), size_t(size), KModel,
                                 rows, {}, {}, Format::q8_values});
        for (auto format : {Format::q8_scale, Format::q8_sum}) {
            u.comparisons.push_back({q_a, q_b, size_t(size / QK8_1), size_t(size / QK8_1),
                                     KModel / QK8_1, rows, {}, {}, format});
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4) throw std::runtime_error("Expected rows, run count and operator");
        const int rows = std::stoi(argv[1]), runs = std::stoi(argv[2]);
        const std::string op = argv[3];
        if (rows < 1 || rows > 6 || runs != 3) throw std::runtime_error("Expected 1–6 rows and exactly three runs");
        std::cout << std::setprecision(17);
        std::cerr << std::setprecision(17);
        cudaDeviceProp device;
        CUDA(cudaGetDeviceProperties(&device, 0));
        int runtime = 0, driver = 0;
        CUDA(cudaRuntimeGetVersion(&runtime));
        CUDA(cudaDriverGetVersion(&driver));
        std::cout << "device\t" << device.name << '\t' << device.major << '.' << device.minor << '\t'
                  << device.l2CacheSize << '\t' << runtime << '\t' << driver << std::endl;
        std::cout << "method\tpaired single-step CUDA graph replays on one stream"
                  << "\t3 warmups before each sample; paired order alternates; default GPU clocks"
                  << "\tdeterministic synthetic IQ4_XS weights; FP32 activations and outputs; FP16 KV"
                  << "\tper token row or state head: finite, positive norms, cosine >= " << MinCosine
                  << ", max_abs_diff / joint_max_abs_value <= " << MaxRelErr
                  << "\t64 MB L2 flush before LM-head events"
                  << "\tllama.cpp projection siblings share one preparation via packed weight rows and output views"
                  << "\tStrata uses its pinned dispatch table with native MMVQ fallback for unsupported shapes; "
                     "interleaved T=5–6 separately quantizes and interleaves"
                  << std::endl;

        Suite suite;
        Unit glu(suite, "iq4_q8_mlp_glu_m6", rows, true);
        Unit down(suite, "iq4_q8_mlp_down_m6", rows, true);
        Unit proj(suite, "iq4_q8_attn_proj_m6", rows, true);
        Unit lm(suite, "iq4_q8_lm_head_m6", rows, true);
        Unit recur(suite, "gdn_layer_core_m6", rows);
        Unit attn(suite, "gqa_decode_attn_m6", rows);
        Unit norm(suite, "fused_norm_q8_m6", rows);
        linear(glu, KModel, Mlp, Layers, 3, true, false);
        linear(down, Mlp, KModel, Layers, 4, false, true);
        projections(proj);
        linear(lm, KModel, Vocab, 1, 1, false, false);
        lm.eviction = lm.device<uint4>(FlushBytes / sizeof(uint4));
        CUDA(cudaMemset(lm.eviction, 0, FlushBytes));
        gdn(recur);
        gqa(attn);
        norms(norm);
        std::array<Unit*, 7> units{&glu, &down, &proj, &lm, &recur, &attn, &norm};
        bool passed = true;
        for (Unit* unit : units) {
            std::cerr << "Preparing " << unit->id << std::endl;
            unit->prepare();
            for (int side = 1; side < unit->sides; ++side) passed &= unit->validate(side);
        }
        if (!passed) throw std::runtime_error("Numerical gate failed before timing");
        for (Unit* unit : units) {
            if (op == "all" || op == unit->id) unit->time(runs);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
"""


if __name__ == "__main__":
    sys.exit(main())
