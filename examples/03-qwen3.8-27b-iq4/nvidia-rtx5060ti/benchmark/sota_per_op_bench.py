#!/usr/bin/env python3
"""Paired, numerically gated SM120 operator benchmarks for the g001 workload."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLAMA = Path("/tmp/llama-latest")
STRATA = Path("/mnt/home-nas/work/repo/strata-q36-r2")
FLAGTREE = Path("/mnt/home-nas/work/repo/flagtree")
SOFTWARE = {LLAMA: "llama.cpp@aa631e0", STRATA: "strata@379f0950"}
GPU = "NVIDIA GeForce RTX 5060 Ti"
WORKLOAD = {
    "iq4_q8_mlp_glu": (
        "64-layer batch-1 MLP SwiGLU total GPU kernel time per decode step (64x [Q8_1 prepare K=5120 + IQ4_XS gate+up 17408x5120 + SiLU*mul -> bf16/f32], >=128MB cold-DRAM rotating weights, CUDA events)"
    ),
    "iq4_q8_mlp_down": (
        "64-layer batch-1 MLP down total GPU kernel time per decode step (64x [Q8_1 prepare K=17408 + IQ4_XS GEMV 5120x17408 + residual add -> bf16/f32], >=128MB cold-DRAM rotating weights, CUDA events)"
    ),
    "iq4_q8_attn_proj": (
        "64-layer batch-1 GDN+GQA IQ4_XS projection suite total GPU kernel time per decode step (shared Q8_1 prepare + 48x[10240,5120] + 48x[6144,5120] + 64x[5120,6144] + 16x[12288,5120] + 32x[1024,5120], >=128MB cold-DRAM rotating weights, CUDA events)"
    ),
    "iq4_q8_lm_head": (
        "batch-1 vocab LM-head IQ4_XS GEMV GPU kernel time per decode step (1x [Q8_1 prepare K=5120 + IQ4_XS GEMV 248320x5120 -> fp32], cold-DRAM 675.4MB weight buffer, CUDA events)"
    ),
    "gdn_layer_core": (
        "48-layer batch-1 GDN core total GPU kernel time per decode step (48x [causal Conv1d+SiLU C=10240,K=4 + IQ4_XS a/b 48x5120 + Q/K L2-norm + fp32 state [48,128,128] delta-rule update + SiLU(z)-gated RMSNorm], 48 independent layer states, CUDA events)"
    ),
    "gqa_decode_attn": (
        "16-layer batch-1 GQA decode attention block total GPU kernel time per decode step at seq_len=96 (16x [per-head Q/K RMSNorm + partial RoPE 64/256 + KV cache store + GQA decode attention H_q=24,H_kv=4,D=256 + sigmoid gate mul], 16 independent layer KV caches, CUDA events)"
    ),
}


def write_json(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(path)


def read_command(*argv):
    return subprocess.check_output(argv, text=True).strip()


def recorded_command(attempt, name, argv, env=None):
    argv = [str(arg) for arg in argv]
    with (attempt / f"{name}.stdout").open("w") as stdout, (
        attempt / f"{name}.stderr"
    ).open("w") as stderr:
        print(shlex.join(argv), file=sys.stderr, flush=True)
        status = subprocess.run(argv, env=env, stdout=stdout, stderr=stderr).returncode
    write_json(attempt / f"{name}.json", {"argv": argv, "exit_code": status})
    return status


def strata_prep():
    # Instantiate the pinned engine's real FP16 prep with the brief's geometry.
    # These definitions have no dependency on the model loader or engine state.
    source = (STRATA / "src/qwen35/q36_engine.cu").read_text()
    sections = [
        ("constexpr int kThreads =", "\n"),
        ("__device__ float block_sum(", "\n}"),
        ("struct RowSel {", "\n};"),
        ("__host__ __device__ constexpr inline size_t kv_cell_bytes(", "\n"),
        ("__device__ __forceinline__ void kv8_store(", "\n}"),
        ("template<class KV, bool KV8, bool V4>\n__global__ void k_attn_prep(", "\n}"),
    ]
    snippets = []
    for start, end in sections:
        offset = source.index(start)
        stop = source.index(end, offset)
        snippets.append(source[offset:stop + len(end)])
    return "\n".join(snippets)


def build(attempt):
    libs = LLAMA / "build/bin"
    binaries = [
        *(libs / f"libggml{suffix}.so" for suffix in ("-cuda", "", "-base")),
        STRATA / "build/libstrata_kernels.a",
    ]
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError("nvcc is required")
    version = read_command(nvcc, "--version")
    prep = strata_prep()
    digest = hashlib.sha256(Path(__file__).read_bytes() + prep.encode() + version.encode())
    for binary in binaries:
        with binary.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
    cache = ROOT / ".local/cache/sota-per-op" / digest.hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    helper = cache / "bench"
    if helper.is_file():
        write_json(attempt / "build.json", {"cache_hit": str(helper), "nvcc": version})
        return helper
    # Atomic publication lets a concurrent build share the finished cache entry.
    with tempfile.TemporaryDirectory(dir=cache) as build_dir:
        build_dir = Path(build_dir)
        source = build_dir / "bench.cu"
        source.write_text(CUDA_SOURCE.replace("/* STRATA_PREP */", prep))
        output = build_dir / "bench"
        command = [
            nvcc, "-O3", "-std=c++17", "-arch=sm_120", "--cudart=shared",
            "-DGGML_CUDA_USE_GRAPHS", "-I", LLAMA / "ggml/include", "-I", LLAMA / "ggml/src",
            "-I", STRATA / "include", "-I", STRATA / "src/qwen35",
            source, *binaries, "-lcublas", "-lcuda", "-Xlinker", f"-rpath={libs}",
            "-o", output,
        ]
        if recorded_command(attempt, "build", command):
            raise RuntimeError((attempt / "build.stderr").read_text().strip())
        source.replace(cache / "bench.cu")
        output.replace(helper)
    return helper


def environment():
    import torch

    lease = os.environ["CUDA_VISIBLE_DEVICES"]
    if not lease or "," in lease:
        raise RuntimeError("Expected a lease for exactly one GPU")
    name = torch.cuda.get_device_name(0)
    if name != GPU or torch.cuda.get_device_capability(0) != (12, 0):
        raise RuntimeError(f"Unexpected leased CUDA device {name}")
    driver = read_command("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader")
    return {
        "gpu": name,
        "driver": driver.splitlines()[0],
        "torch": str(torch.__version__),
        "flagtree": read_command("git", "-C", FLAGTREE, "rev-parse", "HEAD"),
        "cuda_visible_devices": lease,
    }


def parse_output(output, details):
    stacks = list(SOFTWARE.values())
    units = details["kernels"]
    for line in output.splitlines():
        fields = line.split("\t")
        kind = fields[0]
        if kind in {"device", "method"}:
            details[kind] = fields[1:]
            continue
        if kind not in {"gate", "kernels", "bytes", "time"}:
            continue
        kid = fields[1]
        entry = units[kid]
        if kind == "gate":
            _, _, passed, checks, cosine, rel = fields
            entry["numerics"] = {
                "pass": passed == "1", "compared_tensors": int(checks),
                "min_cosine": float(cosine), "max_rel_err": float(rel),
            }
        elif kind == "bytes":
            entry["logical_bytes_per_step"] = int(fields[2])
            entry["rotated_weight_or_state_bytes"] = int(fields[3])
        elif kind == "kernels":
            stack = stacks[int(fields[2])]
            counts = Counter()
            for launch in fields[3:]:
                count, name = launch.split(":", 1)
                counts[name] = int(count)
            entry["stacks"][stack]["cuda_graph_kernel_counts"] = dict(counts)
        elif kind == "time":
            stack = stacks[int(fields[2])]
            runs = entry["stacks"][stack]["runs"]
            if int(fields[3]) != len(runs) + 1:
                raise RuntimeError(f"Out-of-order samples for {kid}, {stack}")
            runs.append(float(fields[4]))


def finish(job, details, n_runs):
    stacks = list(SOFTWARE.values())
    notes = ["| Kernel | llama.cpp median (ms) | Strata median (ms) | Winner |",
             "| --- | ---: | ---: | --- |"]
    winners = {}
    receipts = {}
    for kid, entry in details["kernels"].items():
        for stack in entry["stacks"].values():
            runs = stack["runs"]
            if len(runs) != n_runs or any(not 0 < ms < float("inf") for ms in runs):
                raise RuntimeError(f"Expected {n_runs} positive finite samples for {kid}")
            stack["median_ms"] = statistics.median(runs)
            # Decimal GB/s of the logical payload. This is not a DRAM counter.
            payload = entry["logical_bytes_per_step"]
            stack["effective_GB_s_runs"] = [payload / ms / 1e6 for ms in runs]
            stack["effective_GB_s"] = payload / stack["median_ms"] / 1e6
        a, b = (entry["stacks"][stack]["median_ms"] for stack in stacks)
        if a == b:
            raise RuntimeError(f"Exact median tie for {kid}, no unique faster stack")
        winner = stacks[0] if a < b else stacks[1]
        entry["winner_software"] = winner
        winners[kid] = min(a, b)
        notes.append(f"| {kid} | {a} | {b} | {winner} |")
        receipts[kid] = {
            "command": details["command"], "kernel": kid, "winner_software": winner,
            "boundary": entry["boundary"], "metric": "latency_ms", "unit": "ms",
            "direction": "lower", "runs": entry["stacks"][winner]["runs"],
            "environment": details["environment"],
        }

    for kid, receipt in receipts.items():
        write_json(job / f"runs_{kid}.json", receipt)
    write_json(job / "runs.json", receipts["iq4_q8_mlp_glu"])
    return {
        "status": "succeeded",
        "summary": "Winning medians in ms: " + ", ".join(f"{kid}={ms}" for kid, ms in winners.items())
        + f". Sum of medians={sum(winners.values())} ms.",
        "numerics": "pass", "runs_file": "runs.json", "artifact": None,
        "files": [Path(__file__).name], "notes": "\n".join(notes),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--job-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.runs != 3:
        parser.error("The frozen benchmark requires exactly three runs")
    job = args.job_dir.resolve()
    if os.environ.get("FLAGMEGA_JOB_DIR") and job != Path(os.environ["FLAGMEGA_JOB_DIR"]).resolve():
        parser.error("--job-dir must match FLAGMEGA_JOB_DIR")
    job.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix="per-op-attempt-", dir=job))
    details = {
        "command": shlex.join([sys.executable, *sys.argv]),
        "attempt": attempt.name,
        "revisions": {},
        "numerics": "not_run",
        "kernels": {
            kid: {"boundary": boundary, "stacks": {stack: {"runs": []} for stack in SOFTWARE.values()}}
            for kid, boundary in WORKLOAD.items()
        },
    }
    result = {"status": "failed", "runs_file": None, "artifact": None, "files": [Path(__file__).name]}
    try:
        for checkout, stack in SOFTWARE.items():
            rev = read_command("git", "-C", checkout, "rev-parse", "HEAD")
            expected = read_command("git", "-C", checkout, "rev-parse", stack.split("@")[1])
            if rev != expected or read_command("git", "-C", checkout, "status", "--porcelain", "-uno"):
                raise RuntimeError(f"Expected the clean pinned checkout for {stack}")
            details["revisions"][stack] = rev
        details["environment"] = environment()
        helper = build(attempt)
        # Both sides use the same explicit CUDA graph capture and replay.
        env = dict(os.environ, GGML_CUDA_DISABLE_GRAPHS="1")
        status = recorded_command(attempt, "bench", [helper, args.runs], env)
        parse_output((attempt / "bench.stdout").read_text(), details)
        gates = [unit["numerics"]["pass"] for unit in details["kernels"].values() if "numerics" in unit]
        if len(gates) == len(WORKLOAD):
            details["numerics"] = "pass" if all(gates) else "fail"
        if status:
            error = (attempt / "bench.stderr").read_text().strip()
            raise RuntimeError(f"CUDA helper exited {status}. {error}")
        if details["numerics"] != "pass":
            raise RuntimeError("All six numerical gates must pass")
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
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/quantize.cuh"

#include "strata/kernels/fused_gdn.hpp"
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
    b[(h * Seq + p) * D + d] = value;
}

__global__ void swiglu(const float* gate, const float* up, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < Mlp) out[i] = gate[i] / (1.0f + expf(-gate[i])) * up[i];
}

__global__ void residual_add(float* out, const float* residual) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < KModel) out[i] += residual[i];
}

__global__ void gdn_gates(float* a, float* b, const float* dt, const float* decay) {
    int h = threadIdx.x;
    const float x = a[h] + dt[h];
    a[h] = (x > 20.0f ? x : log1pf(expf(x))) * decay[h];
    b[h] = 1.0f / (1.0f + expf(-b[h]));
}

__global__ void flush_l2(uint4* buffer, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const uint4 v = buffer[i];
        buffer[i] = make_uint4(v.x + 1, v.y + v.x, v.z + v.y, v.w + v.z);
    }
}

/* STRATA_PREP */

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

struct Comparison {
    const void *a, *b;
    size_t na, nb, n;
    std::function<size_t(size_t)> from_a, from_b;
    bool fp16;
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
    ggml_context* inputs = ggml_init({2u << 20, nullptr, true});
    ggml_context* ops = ggml_init({4u << 20, nullptr, true});
    ggml_cgraph* graph = ggml_new_graph_custom(ops, 4096, false);
    ggml_gallocr_t allocator = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    std::vector<void*> allocations;
    std::vector<std::function<void()>> initialize, reset, strata, llama_direct, register_outputs;
    std::vector<Comparison> comparisons;
    Captured captures[2];
    size_t payload = 0, footprint = 0;
    uint32_t seed = 0xa36758d7u;
    uint4* eviction = nullptr;

    Unit(Suite& suite, const char* id) : suite(suite), st(suite.stream), id(id) {}
    Unit(const Unit&) = delete;
    Unit& operator=(const Unit&) = delete;

    ~Unit() {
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

    Tensor* random(int n, float scale = .5f, float offset = 0.f, int rows = 1, int heads = 1) {
        auto* t = ggml_new_tensor_3d(inputs, GGML_TYPE_F32, n, rows, heads);
        const uint32_t key = seed += 0x9e3779b9u;
        initialize.push_back([=] {
            const int size = n * rows * heads;
            fill_f32<<<(size + 255) / 256, 256, 0, st>>>(data<float>(t), size, key, scale, offset);
        });
        return t;
    }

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

    void store_i32(Tensor* t, const std::array<int32_t, 4>& values) {
        initialize.push_back([=] {
            CUDA(cudaMemcpy(data<int32_t>(t), values.data(), ggml_nbytes(t), cudaMemcpyHostToDevice));
        });
    }

    void materialize() {
        buffer = ggml_backend_alloc_ctx_tensors(inputs, suite.backend);
        if (!buffer) throw std::runtime_error("ggml input allocation failed for " + id);
        ggml_backend_buffer_clear(buffer, 0);
    }

    bool has_graph() const { return !ggml_graph_n_nodes(graph) ? false : true; }

    void prepare() {
        materialize();
        if (has_graph()) {
            allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(suite.backend));
            if (!ggml_gallocr_alloc_graph(allocator, graph)) {
                throw std::runtime_error("ggml graph allocation failed for " + id);
            }
        }
        for (const auto& init : initialize) init();
        for (const auto& add : register_outputs) add();
        CUDA(cudaStreamSynchronize(st));
        impose_initial_state();
        captures[0].capture(st, [&] {
            if (has_graph() && ggml_backend_graph_compute_async(suite.backend, graph) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("ggml graph launch failed for " + id);
            }
            for (const auto& launch : llama_direct) launch();
        });
        captures[1].capture(st, [&] {
            for (const auto& launch : strata) launch();
        });
        std::cout << "bytes\t" << id << '\t' << payload << '\t' << footprint << '\n';
        for (int side = 0; side < 2; ++side) {
            std::cout << "kernels\t" << id << '\t' << side;
            for (const auto& [name, n] : captures[side].kernels) std::cout << '\t' << n << ':' << name;
            std::cout << std::endl;
        }
        verify_dispatch();
    }

    void verify_dispatch() const {
        const auto& a = captures[0];
        if (id == "iq4_q8_mlp_glu" &&
            (a.count("quantize_q8_1") != Layers || a.count("mul_mat_vec_q") != Layers ||
             a.count("swiglu") != 0)) {
            throw std::runtime_error("llama.cpp SwiGLU did not fuse into one Q8_1 prepare and one IQ4_XS MMVQ per call");
        }
        if (id == "iq4_q8_attn_proj" &&
            (a.count("quantize_q8_1") != 2 * Layers || a.count("mul_mat_vec_q") != 208 ||
             captures[1].count("quantize_q8_1") != 2 * Layers)) {
            throw std::runtime_error("Projection suite did not capture shared preparation and all 208 GEMVs");
        }
        if (id == "gqa_decode_attn" && a.count("flash_attn_ext_f16") < GqaLayers) {
            throw std::runtime_error("llama.cpp did not capture one flash attention kernel per GQA layer");
        }
    }

    void impose_initial_state() {
        for (const auto& r : reset) r();
    }

    void record(Tensor* a, float* b) {
        ggml_set_output(a);
        ggml_build_forward_expand(graph, a);
        register_outputs.push_back([=] {
            const size_t n = ggml_nelements(a);
            comparisons.push_back({a->data, b, n, n, n, {}, {}, false});
        });
    }

    static std::vector<float> read(const void* p, size_t n, bool fp16) {
        std::vector<float> out(n);
        if (fp16) {
            std::vector<__half> tmp(n);
            CUDA(cudaMemcpy(tmp.data(), p, n * sizeof(__half), cudaMemcpyDeviceToHost));
            std::transform(tmp.begin(), tmp.end(), out.begin(), [](__half f) { return __half2float(f); });
        } else {
            CUDA(cudaMemcpy(out.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost));
        }
        return out;
    }

    bool validate() {
        impose_initial_state();
        captures[0].replay(st);
        captures[1].replay(st);
        CUDA(cudaStreamSynchronize(st));
        double min_cos = 1, max_rel = 0;
        bool pass = !comparisons.empty();
        for (size_t ix = 0; ix < comparisons.size(); ++ix) {
            const auto& c = comparisons[ix];
            const auto a = read(c.a, c.na, c.fp16);
            const auto b = read(c.b, c.nb, c.fp16);
            double aa = 0, bb = 0, ab = 0, error = 0, peak = 0;
            bool finite = true;
            for (size_t i = 0; i < c.n; ++i) {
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
            if (!valid || cosine <= MinCosine || rel > MaxRelErr) {
                std::cerr << id << " tensor " << ix << " (" << c.n << " values) finite/nonzero="
                          << valid << " cosine=" << cosine << " max_rel_err=" << rel << '\n';
                pass = false;
            }
            min_cos = std::min(min_cos, cosine);
            max_rel = std::max(max_rel, rel);
        }
        std::cout << "gate\t" << id << '\t' << pass << '\t' << comparisons.size()
                  << '\t' << min_cos << '\t' << max_rel << std::endl;
        return pass;
    }

    void time(int runs) {
        cudaEvent_t start, stop;
        CUDA(cudaEventCreate(&start));
        CUDA(cudaEventCreate(&stop));
        for (int r = 1; r <= runs; ++r) {
            // Alternate pair order to reduce systematic temperature and clock bias.
            for (int offset = 0; offset < 2; ++offset) {
                int side = ((r - 1) + offset) % 2;
                const auto& capture = captures[side];
                for (int w = 0; w < 3; ++w) {
                    impose_initial_state();
                    capture.replay(st);
                }
                impose_initial_state();
                if (eviction) {
                    int n = FlushBytes / sizeof(uint4);
                    flush_l2<<<(n + 255) / 256, 256, 0, st>>>(eviction, n);
                }
                CUDA(cudaEventRecord(start, st));
                capture.replay(st);
                CUDA(cudaEventRecord(stop, st));
                CUDA(cudaEventSynchronize(stop));
                float ms = 0;
                CUDA(cudaEventElapsedTime(&ms, start, stop));
                std::cout << "time\t" << id << '\t' << side << '\t' << r << '\t' << ms << std::endl;
            }
        }
        CUDA(cudaEventDestroy(stop));
        CUDA(cudaEventDestroy(start));
    }
};

void quant(Tensor* x, void* q8, cudaStream_t st) {
    sk::native_quantize_q8_1(data<float>(x), q8, x->ne[0], 1, st);
}

void gemv(Tensor* w, const void* q8, float* out, cudaStream_t st) {
    sk::native_iq4_xs_mmvq(w->data, q8, out, w->ne[0], w->ne[1], 1, st);
}

void linear(Unit& u, int k, int n, int layers, int slots, bool glu, bool residual) {
    Tensor* x[Layers];
    auto a = u.rotation(k, n, slots);
    auto b = glu ? u.rotation(k, n, slots) : std::vector<Tensor*>{};
    auto* q8 = u.device<char>(k / 32 * 36);
    auto* g = glu ? u.device<float>(n) : nullptr;
    auto* up = glu ? u.device<float>(n) : nullptr;
    u.payload = size_t(layers) * ggml_nbytes(a.front()) * (glu ? 2 : 1);
    for (int layer = 0; layer < layers; ++layer) {
        const int slot = layer % slots;
        x[layer] = u.random(k);
        auto* act = x[layer];
        auto* wa = a[slot];
        auto* wb = glu ? b[slot] : nullptr;
        auto* res = residual ? u.random(n) : nullptr;
        auto* out = u.device<float>(n);
        auto* a_mm = ggml_mul_mat(u.ops, wa, act);
        Tensor* y = a_mm;
        if (glu) y = ggml_swiglu_split(u.ops, a_mm, ggml_mul_mat(u.ops, wb, act));
        if (residual) y = ggml_add(u.ops, a_mm, res);
        u.record(y, out);
        u.strata.push_back([=, st = u.st] {
            quant(act, q8, st);
            gemv(wa, q8, glu ? g : out, st);
            if (glu) {
                gemv(wb, q8, up, st);
                swiglu<<<(Mlp + 255) / 256, 256, 0, st>>>(g, up, out);
            }
            if (residual) residual_add<<<KModel / 256, 256, 0, st>>>(out, data<float>(res));
        });
    }
}

void projections(Unit& u) {
    auto gdn_qkv = u.rotation(KModel, ConvC, 4);
    auto gdn_z = u.rotation(KModel, GdnOut, 4);
    auto gqa_qg = u.rotation(KModel, 2 * D * H, 4);
    auto gqa_k = u.rotation(KModel, D * HKV, 4);
    auto gqa_v = u.rotation(KModel, D * HKV, 4);
    auto out = u.rotation(D * H, KModel, 4);
    auto* qa = u.device<char>(D * H / 32 * 36);
    auto* qb = u.device<char>(D * H / 32 * 36);
    auto* ctx = &u.suite.cuda;
    for (int layer = 0; layer < Layers; ++layer) {
        const int slot = layer % 4;
        const bool gdn = layer % 4 != 3;
        // Index by layer within each family so even every fourth GQA layer rotates.
        const int family_slot = gdn ? (layer - layer / 4) % 4 : (layer / 4) % 4;
        auto group = [&](int k, const std::vector<Tensor*>& weights) {
            auto* act = u.random(k);
            u.llama_direct.push_back([=, st = u.st] {
                quantize_row_q8_1_cuda(act->data, act->type, qa, k, k, k, k, k, 1, 1, 1, st);
            });
            u.strata.push_back([=, st = u.st] { quant(act, qb, st); });
            for (auto* w : weights) {
                const int n = w->ne[1];
                auto* a = u.device<float>(n);
                auto* b = u.device<float>(n);
                auto* dst = ggml_new_tensor_1d(u.ops, GGML_TYPE_F32, n);
                u.payload += ggml_nbytes(w);
                u.llama_direct.push_back([=, st = u.st] {
                    ggml_cuda_op_mul_mat_vec_q(*ctx, w, act, dst, data<char>(w),
                        data<float>(act), qa, a, 0, n, 1, k, st);
                });
                u.strata.push_back([=, st = u.st] { gemv(w, qb, b, st); });
                u.comparisons.push_back({a, b, size_t(n), size_t(n), size_t(n), {}, {}, false});
            }
        };
        if (gdn) group(KModel, {gdn_qkv[family_slot], gdn_z[family_slot]});
        else group(KModel, {gqa_qg[family_slot], gqa_k[family_slot], gqa_v[family_slot]});
        group(D * H, {out[slot]});
    }
    if (u.footprint < 192'000'000) throw std::runtime_error("Projection weight rotation is too small");
}

void gdn(Unit& u) {
    auto* c = u.ops;
    auto* q8 = u.device<char>(KModel / 32 * 36);
    auto* conv = u.device<float>(ConvC);
    auto* alpha = u.device<float>(GdnV);
    auto* beta = u.device<float>(GdnV);
    for (int layer = 0; layer < GdnLayers; ++layer) {
        auto* x = u.random(KModel);
        auto* wa = u.weight(KModel, GdnV);
        auto* wb = u.weight(KModel, GdnV);
        auto* dt = u.random(GdnV, .3f);
        auto* decay = u.random(GdnV, .3f, -1.0f);
        auto* current = u.random(ConvC);
        auto* z = u.random(GdnD, .5f, 0.f, GdnV);
        auto* gamma = u.random(GdnD, .2f, 1.f);
        auto* cw = u.random(4, .5f, 0.f, ConvC);
        auto* history = ggml_new_tensor_2d(u.inputs, GGML_TYPE_F32, 3, ConvC);
        auto* state = ggml_new_tensor_3d(u.inputs, GGML_TYPE_F32, GdnD, GdnD, GdnV);
        auto* history_b = u.device<float>(3 * ConvC);
        auto* state_b = u.device<float>(State);
        auto* output_b = u.device<float>(GdnOut);
        u.footprint += ggml_nbytes(history) + ggml_nbytes(state);
        // Logical payload counts one read and write of each state, plus the
        // packed a/b weights and the depthwise convolution weights.
        u.payload += ggml_nbytes(wa) + ggml_nbytes(wb) + ggml_nbytes(cw)
                   + 2 * (ggml_nbytes(history) + ggml_nbytes(state));

        const uint32_t key = u.seed += 0x9e3779b9u;
        u.reset.push_back([=, st = u.st] {
            fill_f32<<<(3 * ConvC + 255) / 256, 256, 0, st>>>(data<float>(history), 3 * ConvC, key, .5f, 0.f);
            put(history_b, data<float>(history), 3 * ConvC, cudaMemcpyDeviceToDevice, st);
            fill_state<<<(State + 255) / 256, 256, 0, st>>>(data<float>(state), state_b, key + 1);
        });
        auto* gate = ggml_mul(c, ggml_softplus(c, ggml_add(c, ggml_mul_mat(c, wa, x), dt)), decay);
        auto* rate = ggml_sigmoid(c, ggml_mul_mat(c, wb, x));
        auto* hist_4 = ggml_concat(c, history, ggml_transpose(c, current), 0);
        auto* new_hist = ggml_view_2d(c, hist_4, 3, ConvC, hist_4->nb[1], sizeof(float));
        ggml_build_forward_expand(u.graph, ggml_cpy(c, new_hist, history));
        auto* mixed = ggml_silu(c, ggml_ssm_conv(c, hist_4, cw));
        auto channel_view = [&](int heads, size_t offset) {
            return ggml_view_4d(c, mixed, GdnD, heads, 1, 1, GdnD * sizeof(float),
                               ConvC * sizeof(float), ConvC * sizeof(float), offset * sizeof(float));
        };
        auto l2 = [&](Tensor* t) {
            return ggml_scale(c, ggml_rms_norm(c, t, Eps / GdnD), 1.0f / std::sqrt(float(GdnD)));
        };
        auto* q = l2(channel_view(GdnK, 0));
        auto* k = l2(channel_view(GdnK, GdnK * GdnD));
        auto* v = channel_view(GdnV, 2 * GdnK * GdnD);
        auto* delta = ggml_gated_delta_net_ext(c, q, k, v, ggml_reshape_2d(c, gate, 1, GdnV),
            ggml_reshape_2d(c, rate, 1, GdnV), state, nullptr, nullptr, nullptr, nullptr, false);
        auto* out = ggml_view_2d(c, delta, GdnD, GdnV, GdnD * sizeof(float), 0);
        auto* new_state = ggml_view_1d(c, delta, State, GdnOut * sizeof(float));
        ggml_build_forward_expand(u.graph, ggml_cpy(c, new_state, ggml_reshape_1d(c, state, State)));
        auto* norm = ggml_mul(c, ggml_rms_norm(c, out, Eps), gamma);
        u.record(ggml_mul(c, norm, ggml_silu(c, z)), output_b);
        u.register_outputs.push_back([=, &u] {
            u.comparisons.push_back({history->data, history_b, 3 * ConvC, 3 * ConvC, 3 * ConvC, {}, {}, false});
            u.comparisons.push_back({state->data, state_b, State, State, State, {}, [](size_t i) {
                const size_t k = i % GdnD, v = (i / GdnD) % GdnD, h = i / (GdnD * GdnD);
                return (k * GdnV + h) * GdnD + v;
            }, false});
        });
        u.strata.push_back([=, st = u.st] {
            quant(x, q8, st);
            gemv(wa, q8, alpha, st);
            gemv(wb, q8, beta, st);
            gdn_gates<<<1, GdnV, 0, st>>>(alpha, beta, data<float>(dt), data<float>(decay));
            sk::fused_gdn_conv_l2(history_b, data<float>(current), data<float>(cw), conv, ConvC, 2 * GdnK, Eps, st);
            sk::fused_gdn_step_norm_silu(state_b, conv, conv + GdnK * GdnD, conv + 2 * GdnK * GdnD,
                                        alpha, beta, data<float>(z), data<float>(gamma), Eps, output_b, GdnK, GdnV, st);
        });
    }
}

void gqa(Unit& u) {
    auto* c = u.ops;
    auto* pos = ggml_new_tensor_1d(u.inputs, GGML_TYPE_I32, 1);
    u.store_i32(pos, {Seq - 1, 0, 0, 0});
    auto* mask = ggml_new_tensor_2d(u.inputs, GGML_TYPE_F16, PaddedSeq, 1);
    u.initialize.push_back([=] {
        std::vector<__half> values(PaddedSeq, __float2half(-INFINITY));
        std::fill_n(values.begin(), Seq, __float2half(0.f));
        CUDA(cudaMemcpy(mask->data, values.data(), ggml_nbytes(mask), cudaMemcpyHostToDevice));
    });
    auto* q_b = u.device<float>(D * H);
    auto* gate_b = u.device<float>(D * H);
    auto* pacc = u.device<float>(D * H);
    auto* pm = u.device<float>(H);
    auto* pl = u.device<float>(H);
    // Logical cache payload counts reading 96 positions and writing one pair of rows.
    u.payload = size_t(GqaLayers) * 2 * D * HKV * (Seq + 1) * sizeof(__half);
    u.footprint = size_t(GqaLayers) * 2 * D * HKV * Seq * sizeof(__half);
    for (int layer = 0; layer < GqaLayers; ++layer) {
        auto* qg = u.random(2 * D, .5f, 0.f, H);
        auto* raw_k = u.random(D, .5f, 0.f, HKV);
        auto* raw_v = u.random(D, .5f, 0.f, HKV);
        auto* qw = u.random(D, .2f, 1.f);
        auto* kw = u.random(D, .2f, 1.f);
        auto* kc = ggml_new_tensor_2d(u.inputs, GGML_TYPE_F16, D * HKV, PaddedSeq);
        auto* vc = ggml_new_tensor_2d(u.inputs, GGML_TYPE_F16, D * HKV, PaddedSeq);
        auto* kc_b = u.device<__half>(D * HKV * Seq);
        auto* vc_b = u.device<__half>(D * HKV * Seq);
        auto* out_b = u.device<float>(D * H);
        const uint32_t seed = u.seed += 0x9e3779b9u;
        u.initialize.push_back([=, st = u.st] {
            constexpr int n = D * HKV * Seq;
            fill_kv<<<n / 256, 256, 0, st>>>(data<__half>(kc), kc_b, seed);
            fill_kv<<<n / 256, 256, 0, st>>>(data<__half>(vc), vc_b, seed + 1);
        });

        auto norm_rope = [&](Tensor* x, Tensor* w) {
            auto* norm = ggml_mul(c, ggml_rms_norm(c, x, Eps), w);
            // All three MRoPE streams use the same position on text tokens.
            // NEOX gives the same noninterleaved rotations in this case.
            return ggml_rope_ext(c, norm, pos, nullptr, Rot, GGML_ROPE_TYPE_NEOX,
                                 0, RopeBase, 1.f, 0.f, 1.f, 0.f, 0.f);
        };
        auto* q = norm_rope(ggml_view_2d(c, qg, D, H, qg->nb[1], 0), qw);
        auto* k = norm_rope(raw_k, kw);
        auto* gate = ggml_cont(c, ggml_view_2d(c, qg, D, H, qg->nb[1], D * sizeof(float)));
        auto* kwrite = ggml_set_rows(c, kc, ggml_reshape_1d(c, k, D * HKV), pos);
        auto* vwrite = ggml_set_rows(c, vc, ggml_reshape_1d(c, raw_v, D * HKV), pos);
        auto kv_view = [&](Tensor* cache) {
            return ggml_view_3d(c, cache, D, PaddedSeq, HKV, D * HKV * sizeof(__half), D * sizeof(__half), 0);
        };
        auto* att = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), kv_view(kwrite),
            kv_view(vwrite), mask, 1.f / 16.f, 0.f, 0.f);
        u.record(ggml_mul(c, ggml_reshape_2d(c, att, D, H), ggml_sigmoid(c, gate)), out_b);
        u.register_outputs.push_back([=, &u] {
            auto a_index = [](size_t i) { return (Seq - 1) * D * HKV + i; };
            auto b_index = [](size_t i) { return (i / D * Seq + Seq - 1) * D + i % D; };
            u.comparisons.push_back({kc->data, kc_b, PaddedSeq * D * HKV, Seq * D * HKV, D * HKV, a_index, b_index, true});
            u.comparisons.push_back({vc->data, vc_b, PaddedSeq * D * HKV, Seq * D * HKV, D * HKV, a_index, b_index, true});
        });
        u.strata.push_back([=, st = u.st] {
            const auto* p = data<int32_t>(pos);
            k_attn_prep<__half, false, false><<<H + HKV, kThreads, 0, st>>>(data<float>(qg),
                data<float>(raw_k), data<float>(raw_v), data<float>(qw), data<float>(kw), q_b, gate_b,
                kc_b, vc_b, H, HKV, D, Rot, p, Seq, RopeBase, Eps, nullptr, nullptr, RowSel{});
            q36attn::part<<<dim3(1, HKV), 256, 0, st>>>(q_b, kc_b, vc_b, p, 0, H, HKV, Seq,
                1.f / 16.f, 1, pacc, pm, pl, RowSel{});
            q36attn::merge<<<dim3(H, 8), 256, 0, st>>>(pacc, pm, pl, gate_b, p, 0, H, 1, out_b, RowSel{});
        });
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2 || std::stoi(argv[1]) != 3) throw std::runtime_error("Expected exactly three runs");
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
                  << "\tGPU deterministic packed IQ4_XS weights; FP32 inputs and outputs; FP16 KV"
                  << "\tgate per tensor: positive norms, finite, cosine > " << MinCosine
                  << ", max_abs_diff / max_abs_value <= " << MaxRelErr
                  << "\t64 MB L2 touch before each LM-head sample; 256-row masked ggml KV allocation with 96 valid rows"
                  << std::endl;

        Suite suite;
        Unit glu(suite, "iq4_q8_mlp_glu");
        Unit down(suite, "iq4_q8_mlp_down");
        Unit proj(suite, "iq4_q8_attn_proj");
        Unit lm(suite, "iq4_q8_lm_head");
        Unit recur(suite, "gdn_layer_core");
        Unit attn(suite, "gqa_decode_attn");
        linear(glu, KModel, Mlp, Layers, 3, true, false);
        linear(down, Mlp, KModel, Layers, 4, false, true);
        linear(lm, KModel, Vocab, 1, 1, false, false);
        lm.eviction = lm.device<uint4>(FlushBytes / sizeof(uint4));
        CUDA(cudaMemset(lm.eviction, 0, FlushBytes));
        projections(proj);
        gdn(recur);
        gqa(attn);
        std::array<Unit*, 6> units{&glu, &down, &proj, &lm, &recur, &attn};
        bool passed = true;
        for (Unit* unit : units) {
            std::cerr << "Preparing " << unit->id << std::endl;
            unit->prepare();
            passed &= unit->validate();
        }
        if (!passed) throw std::runtime_error("Numerical gate failed before timing");
        for (Unit* unit : units) unit->time(std::stoi(argv[1]));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
"""


if __name__ == "__main__":
    sys.exit(main())
