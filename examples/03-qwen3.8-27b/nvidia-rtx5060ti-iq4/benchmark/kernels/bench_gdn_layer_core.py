# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure a single decode step across 48 independent GDN layers on SM120."""

import argparse
import ctypes
from dataclasses import asdict, dataclass
from itertools import product
import json
import os
from pathlib import Path
import shlex
from statistics import median
import subprocess
import sys
import traceback

import numpy as np
import torch
import triton
from triton.errors import TritonError

from flagmega.runtime.backends.triton.kernels.nvidia.sm120.gdn_q8 import _gdn_ab_gates_kernel, _gdn_conv_l2_kernel, _gdn_prep_fused_kernel, _gdn_rms_silu_out_kernel, _gdn_state_core_kernel
from flagmega.ir.formats.quantized import decode_native_rows
from flagmega.runtime.states.gdn import GatedDeltaNetState
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
from flagmega.ir.ops.nn.recurrent.gdn_convolution import gated_delta_net_convolution
from flagmega.ir.ops.nn.recurrent.gdn_recurrent_core import gated_delta_net_recurrent_core

LAYERS, CHANNELS, HIDDEN = 48, 10240, 5120
HEADS, KEY_HEADS, DIM = 48, 16, 128
EPS, PAYLOAD, SOTA_MS = 1e-6, 334184448, 1.1182080507278442
BOUNDARY = "One batch-1 GDN decode step across 48 independent layers, timed with CUDA graph events"
SEED_STEP = 0x9E3779B9
CHANGED_FILES = (
    "examples/03-qwen3.8-27b/nvidia-rtx5060ti-iq4/benchmark/kernels/bench_gdn_layer_core.py",
    "src/flagmega/codegen/triton/candidates/recurrent/platforms/nvidia/sm120/gdn.py",
    "src/flagmega/codegen/triton/candidates/recurrent/gdn.py",
    "src/flagmega/targets/core/execution_programs.py",
    "src/flagmega/runtime/backends/triton/kernels/nvidia/sm120/gdn_q8.py",
    "src/flagmega/codegen/triton/kernel_call_renderers.py",
    "src/flagmega/codegen/triton/kernels/recurrent/gdn_convolution/platforms/nvidia/sm120/conv_l2.py.jinja",
    "src/flagmega/codegen/triton/kernels/recurrent/gdn_recurrent/platforms/nvidia/sm120/v4_split.py.jinja",
    "src/flagmega/codegen/triton/programs/structured_programs.py",
    "src/flagmega/codegen/triton/catalogs/recurrent/gdn.py",
    "src/flagmega/targets/nvidia/workspaces.py",
    "src/flagmega/targets/nvidia/sm120/target.py",
    "tests/codegen/triton/candidates/test_gdn_sm120_v4_split.py",
)


def mix(x):
    x = (x ^ (x >> 16)) * np.uint32(0x7FEB352D)
    x = (x ^ (x >> 15)) * np.uint32(0x846CA68B)
    return x ^ (x >> 16)


def noise(bits):
    return (bits >> 8).astype(np.float32) * np.float32(2.0 / 16777216.0) - 1.0


class SotaInputs:
    def __init__(self):
        self.seed = 0xA36758D7

    def next_seed(self):
        self.seed = (self.seed + SEED_STEP) & 0xFFFFFFFF
        return self.seed

    @staticmethod
    def fill(shape, seed, scale, offset):
        bits = mix(np.arange(np.prod(shape), dtype=np.uint32) ^ np.uint32(seed))
        # CUDA contracts offset + noise * scale to an FMA.
        values = (noise(bits).astype(np.float64) * float(np.float32(scale))
                  + float(np.float32(offset))).astype(np.float32)
        return torch.from_numpy(values.reshape(shape)).cuda()

    def random(self, shape, scale=0.5, offset=0.0):
        return self.fill(shape, self.next_seed(), scale, offset)

    def weight(self):
        bits = mix(np.arange(HEADS * (HIDDEN // 256), dtype=np.uint32) ^ np.uint32(self.next_seed()))
        packed = np.empty((bits.size, 136), dtype=np.uint8)
        scale = ((1.5 + 0.5 * noise(bits)) * np.float32(1e-5)).astype("<f2")
        packed[:, :2] = scale.view(np.uint8).reshape(-1, 2)
        packed[:, 2:4] = (bits >> 16).astype("<u2").view(np.uint8).reshape(-1, 2)
        packed[:, 4:8] = bits.astype("<u4", copy=False).view(np.uint8).reshape(-1, 4)
        codes = mix(bits[:, None] + np.arange(32, dtype=np.uint32) * np.uint32(SEED_STEP))
        packed[:, 8:] = codes.astype("<u4", copy=False).view(np.uint8)
        return torch.from_numpy(packed.reshape(HEADS, -1)).cuda()


@dataclass(frozen=True)
class Configuration:
    tile_v: int = 16
    num_warps: int = 4
    maxnreg: int = 64
    fused_epilogue: bool = True
    fused_prep: bool = True
    q8: bool = False

    @property
    def launches(self):
        return LAYERS * (2 + int(not self.fused_prep) + int(not self.fused_epilogue))


class Layer:
    def __init__(self, inputs, bf16=False):
        self.x = inputs.random((HIDDEN,))
        self.wa, self.wb = inputs.weight(), inputs.weight()
        self.dt = inputs.random((HEADS,), 0.3)
        self.decay = inputs.random((HEADS,), 0.3, -1.0)
        self.current = inputs.random((CHANNELS,))
        self.z = inputs.random((HEADS, DIM))
        self.gamma = inputs.random((DIM,), 0.2, 1.0)
        self.weight = inputs.random((CHANNELS, 4))
        key = inputs.next_seed()
        self.initial_history = inputs.fill((CHANNELS, 3), key, 0.5, 0.0)
        self.initial_state = inputs.fill((HEADS, DIM, DIM), (key + 1) & 0xFFFFFFFF, 0.05, 0.0)
        self.initial_state = self.initial_state.transpose(1, 2).contiguous()
        self.bf16 = bf16
        if bf16:
            for attr in ("x", "dt", "current", "z", "gamma", "weight"):
                setattr(self, attr, getattr(self, attr).bfloat16())
            self.initial_history = self.initial_history.reshape(-1, 8, 3).transpose(1, 2).contiguous().bfloat16()
        self.history = torch.empty_like(self.initial_history)
        self.state = torch.empty_like(self.initial_state)
        self.output = torch.empty_like(self.z)
        self.reset()

    def reset(self):
        self.history.copy_(self.initial_history)
        self.state.copy_(self.initial_state)

    def launch(self, config, conv, beta, gate, core, done):
        rounded = self.bf16
        conv_args = (self.history, self.current, self.weight, conv)
        conv_opts = (int(rounded), rounded, rounded, rounded, not rounded,
                     1e-12 if rounded else EPS, True)
        gates_args = (self.x, self.wa, self.wb, self.dt, self.decay, beta, gate)
        gates_opts = (config.q8, rounded, rounded, rounded)
        if config.fused_prep:
            prep = _gdn_prep_fused_kernel[(128,)](
                *conv_args, *gates_args, *conv_opts, *gates_opts, num_warps=4, maxnreg=64)
            kernels = [prep]
        else:
            kernels = [
                _gdn_conv_l2_kernel[(80,)](*conv_args, *conv_opts, num_warps=4, maxnreg=64),
                _gdn_ab_gates_kernel[(48,)](*gates_args, *gates_opts, num_warps=4, maxnreg=64),
            ]
        state_kernel = _gdn_state_core_kernel[(HEADS, DIM // config.tile_v)](
            conv, beta, gate, self.state, core, done, self.z, self.gamma, self.output,
            config.tile_v, config.num_warps, config.fused_epilogue, True, EPS,
            num_warps=config.num_warps, maxnreg=config.maxnreg)
        kernels.append(state_kernel)
        if not config.fused_epilogue:
            kernels.append(_gdn_rms_silu_out_kernel[(HEADS,)](
                core, self.z, self.gamma, self.output, EPS, num_warps=1))
        return kernels

    def outputs(self):
        return self.output, self.history, self.state

    def reference(self):
        history = torch.cat((self.initial_history, self.current[:, None]), dim=1)
        conv = torch.nn.functional.silu((history * self.weight).sum(dim=1))
        q, k, v = conv.reshape(-1, DIM).split((KEY_HEADS, KEY_HEADS, HEADS))
        q = (q * torch.rsqrt(q.square().sum(-1, keepdim=True) + EPS)).repeat(3, 1) * DIM**-0.5
        k = (k * torch.rsqrt(k.square().sum(-1, keepdim=True) + EPS)).repeat(3, 1)
        a, b = (decode_native_rows(w, "IQ4_XS") @ self.x for w in (self.wa, self.wb))
        beta = b.sigmoid()[:, None]
        gate = (torch.nn.functional.softplus(a + self.dt) * self.decay).exp()[:, None, None]
        decayed = self.initial_state * gate
        delta = (v - (decayed * k[:, None, :]).sum(-1)) * beta
        updated = decayed + delta[:, :, None] * k[:, None, :]
        core = (updated * q[:, None, :]).sum(-1)
        out = core * torch.rsqrt(core.square().mean(-1, keepdim=True) + EPS)
        return out * self.gamma * torch.nn.functional.silu(self.z), history[:, 1:], updated

    def ir_reference(self):
        config = GatedDeltaNetStateConfig(1, KEY_HEADS, HEADS, DIM, DIM, 4, HIDDEN)
        state = GatedDeltaNetState(self.initial_history[None].clone(),
                                   self.initial_state.reshape(1, HEADS, DIM, DIM // 4, 4).clone(), config)
        conv, _ = gated_delta_net_convolution(
            qkv=self.current[None], state=state, conv_weight=self.weight, conv_kernel_size=4)
        out, _ = gated_delta_net_recurrent_core(
            state=state, qkv=conv, z=self.z.reshape(1, -1), projection_input=self.x[None],
            b_weight=self.wb, a_weight=self.wa, a_log=self.decay, dt_bias=self.dt, norm_weight=self.gamma,
            attrs=dict(num_key_heads=KEY_HEADS, num_value_heads=HEADS, key_head_dim=DIM,
                       value_head_dim=DIM, epsilon=EPS, value_head_order="tiled", qk_norm_mode="clamp",
                       qk_norm_epsilon=1e-12, round_beta=True, b_weight_encoding="IQ4_XS",
                       a_weight_encoding="IQ4_XS"))
        return out.reshape_as(self.output), state.convolution[0], state.recurrent.reshape_as(self.state)


def graph_kernel_count(graph):
    driver = ctypes.CDLL("libcuda.so.1")
    get_nodes = driver.cuGraphGetNodes
    get_nodes.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t))
    node_type = driver.cuGraphNodeGetType
    node_type.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_int))
    handle = graph.raw_cuda_graph()
    count = ctypes.c_size_t()

    def check(status):
        if status:
            raise RuntimeError(f"CUDA graph query failed with status {status}")

    check(get_nodes(handle, None, ctypes.byref(count)))
    nodes = (ctypes.c_void_p * count.value)()
    check(get_nodes(handle, nodes, ctypes.byref(count)))
    kernels = 0
    for node in nodes:
        kind = ctypes.c_int()
        check(node_type(node, ctypes.byref(kind)))
        kernels += kind.value == 0  # CU_GRAPH_NODE_TYPE_KERNEL
    return kernels


class Workload:
    def __init__(self, layers):
        self.layers = layers
        # The SOTA harness also reuses the intermediate buffers across layers.
        self.buffers = (
            torch.empty(CHANNELS, device="cuda"), torch.empty(HEADS, device="cuda"),
            torch.empty(HEADS, device="cuda"), torch.empty((HEADS, DIM), device="cuda"),
            torch.zeros(HEADS, device="cuda", dtype=torch.int32),
        )

    def reset(self):
        for layer in self.layers:
            layer.reset()

    def capture(self, config):
        self.reset()
        kernels = self.layers[0].launch(config, *self.buffers)
        audit = {kernel.name: audit_ptx(kernel) for kernel in kernels}
        if any(info["spills"] or info["local_instructions"] for info in audit.values()):
            raise RuntimeError(f"Register spill gate failed: {audit}")
        state = audit["_gdn_state_core_kernel"]
        expected = config.tile_v // config.num_warps
        if state["state_v4_loads"] != expected or state["state_v4_stores"] != expected:
            raise RuntimeError(f"Vectorized state memory gate failed: {state}")
        if config.fused_epilogue and state["arrival_atomics"] != 1:
            raise RuntimeError(f"GPU-scope acquire-release arrival gate failed: {state}")
        if not config.fused_epilogue and (state["shared_bytes"] or state["cta_barriers"]):
            raise RuntimeError(f"Core loop is not warp-local: {state}")
        self.reset()
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        # The caller uses the same side stream for capture, reset and timing.
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for layer in self.layers:
                layer.launch(config, *self.buffers)
        count = graph_kernel_count(graph)
        expected = config.launches // LAYERS * len(self.layers)
        if count != expected:
            raise RuntimeError(f"Captured {count} CUDA kernels, expected {expected}")
        graph.instantiate()
        return graph, audit, count

    def check(self, graph, references, cosine, rel, repeat=False):
        self.reset()
        graph.replay()
        expected = [tensor for group in references for tensor in group]
        actual = [tensor for layer in self.layers for tensor in layer.outputs()]
        stats = numerical_gate(actual, expected, cosine, rel)
        if self.buffers[-1].count_nonzero().item():
            raise ValueError("Arrival counters were not reset")
        if repeat:
            first = [tensor.clone() for tensor in actual]
            self.reset()
            graph.replay()
            if not all(torch.equal(a, b) for a, b in zip(first, actual, strict=True)):
                raise ValueError("Two reset graph replays produced different results")
            if self.buffers[-1].count_nonzero().item():
                raise ValueError("Arrival counters were not reset after the second replay")
        return stats

    def time(self, graph):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        for _ in range(3):
            self.reset()
            graph.replay()
        self.reset()
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        return start.elapsed_time(stop)


def audit_ptx(kernel):
    ptx = kernel.asm["ptx"]
    instructions = ptx.splitlines()

    def count(*parts):
        return sum(all(part in line for part in parts) for line in instructions)

    return {
        "registers": kernel.n_regs, "spills": kernel.n_spills,
        "shared_bytes": kernel.metadata.shared,
        "loads_v4_f32": count("ld.global", ".v4.f32"),
        "stores_v4_f32": count("st.global", ".v4.f32"),
        "loads_v4_b32": count("ld.global", ".v4.b32"),
        "stores_v4_b32": count("st.global", ".v4.b32"),
        # The state streams use evict_first, unlike Q/K and epilogue loads.
        "state_v4_loads": count("ld.global", ".v4.", "::evict_first"),
        "state_v4_stores": count("st.global", ".v4.", "::evict_first"),
        "local_instructions": ptx.count("ld.local") + ptx.count("st.local"),
        "cta_barriers": ptx.count("bar.sync"),
        "arrival_atomics": count("atom.", ".global.", ".gpu.", ".acq_rel."),
    }


def numerical_gate(actual, expected, min_cos, max_rel):
    checks = []
    for a, b in zip(actual, expected, strict=True):
        a, b = a.double().flatten(), b.double().flatten()
        aa, bb = a.square().sum(), b.square().sum()
        cosine = (a @ b) / (aa * bb).sqrt()
        error = (a - b).abs().max() / torch.maximum(a.abs().max(), b.abs().max())
        valid = a.isfinite().all() & b.isfinite().all() & (aa > 0) & (bb > 0)
        checks.append(torch.stack((cosine.clamp(-1., 1.), error, valid)))
    checks = torch.stack(checks).tolist()
    failed = [(i, c, e, bool(v)) for i, (c, e, v) in enumerate(checks)
              if not (v and c > min_cos and e <= max_rel)]
    stats = {"tensors": len(checks), "min_cosine": min(c for c, _, _ in checks),
             "max_rel_err": max(e for _, e, _ in checks)}
    if failed:
        raise ValueError(f"Numerical gate failed: {stats}, per-tensor failures (index, cosine, error, valid): {failed}")
    return stats


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def command_output(*args):
    return subprocess.check_output(args, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--job-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must be at least 2")
    args.job_dir.mkdir(parents=True, exist_ok=True)
    job = args.job_dir
    result = {
        "status": "failed", "numerics": "fail", "runs_file": "runs.json", "artifact": None,
        "summary": "SM120 GDN benchmark did not complete.", "files": CHANGED_FILES, "notes": "",
    }
    runs = {"command": shlex.join([sys.executable, *sys.argv]), "runs": [], "unit": "ms",
            "boundary": BOUNDARY, "environment": {}, "sweep": []}
    write_json(job / "runs.json", runs)
    try:
        benchmark(job, args.runs, runs, result)
    except Exception:
        result["notes"] = traceback.format_exc()
        raise
    finally:
        write_json(job / "result.json", result)


def benchmark(job, samples, runs, result):
    gpu = torch.cuda.get_device_properties(0)
    assert gpu.name == "NVIDIA GeForce RTX 5060 Ti" and (gpu.major, gpu.minor) == (12, 0), gpu
    flagtree = Path(triton.__file__).resolve().parents[2]
    uuid = str(gpu.uuid)
    if not uuid.startswith("GPU-"):
        uuid = "GPU-" + uuid
    name, driver = command_output(
        "nvidia-smi", "-i", uuid, "--query-gpu=name,driver_version", "--format=csv,noheader"
    ).split(", ")
    runs["environment"] = {
        "gpu": name, "driver": driver, "torch": str(torch.__version__),
        "flagtree": command_output("git", "-C", str(flagtree), "rev-parse", "HEAD"),
        "flagtree_dirty": bool(command_output("git", "-C", str(flagtree), "status", "--porcelain")),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_uuid": uuid, "flagmega": command_output("git", "rev-parse", "HEAD"),
    }
    write_json(job / "runs.json", runs)
    print(json.dumps(runs["environment"]), flush=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), torch.cuda.stream(stream):
        inputs = SotaInputs()
        workload = Workload([Layer(inputs) for _ in range(LAYERS)])
        references = [layer.reference() for layer in workload.layers]
        ir_layer = Layer(SotaInputs(), bf16=True)
        ir_workload = Workload([ir_layer])
        ir_graph, _, _ = ir_workload.capture(Configuration())
        ir_stats = ir_workload.check(ir_graph, [ir_layer.ir_reference()], 0.9999, 0.005, True)
        print(f"BF16/vec8 gate {ir_stats}", flush=True)

        fastest = None
        for tile, warps, regs, fused_end, fused_start, q8 in product(
            (16, 8, 32), (4, 2, 8), (64, 48, 80), (True, False), (True, False), (False, True)
        ):
            config = Configuration(tile, warps, regs, fused_end, fused_start, q8)
            trial = {"configuration": asdict(config)}
            try:
                graph, trial["ptx"], trial["cuda_graph_kernels"] = workload.capture(config)
                trial["numerics"] = workload.check(graph, references, 0.999, 0.01, True)
            except (TritonError, ValueError, RuntimeError) as error:
                trial["error"] = str(error)
                # Compilation and synchronous gate failures can leave nonzero counters.
                workload.buffers[-1].zero_()
            else:
                trial["ms"] = workload.time(graph)
                if fastest is None or trial["ms"] < fastest[0]:
                    fastest = trial["ms"], config, graph, trial
            print(json.dumps(trial), flush=True)
            runs["sweep"].append(trial)
            write_json(job / "runs.json", runs)

        if fastest is None:
            raise RuntimeError("No configuration passed the numerical and PTX gates")
        _, config, graph, winner = fastest
        runs["selected"] = winner
        for _ in range(samples):
            ms = workload.time(graph)
            runs["runs"].append(ms)
            print(f"Official run {len(runs['runs'])} {ms!r} ms", flush=True)
            write_json(job / "runs.json", runs)
    middle = median(runs["runs"])
    bandwidth = PAYLOAD / middle / 1e6
    result.update({
        "status": "succeeded", "numerics": "pass",
        "summary": f"SM120 split-V Triton GDN ran 48 layers at {runs['runs']} ms.",
        "notes": (
            f"Median {middle!r} ms, effective {bandwidth!r} GB/s, "
            f"{(middle / SOTA_MS - 1) * 100!r}% latency change versus Strata 379f0950 at "
            f"{SOTA_MS} ms (1.1182 ms displayed). "
            f"{config.launches} CUDA graph kernels, audited v4 state loads/stores and zero spills."
        ),
        "numerical_gates": {"fp32": winner["numerics"], "bf16_vec8": ir_stats, "repeatability": "pass"},
        "ptx": winner["ptx"],
    })


if __name__ == "__main__":
    main()
