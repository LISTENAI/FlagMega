# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Sweep and measure two-launch SM120 GDN over independent layer states."""

import argparse
from dataclasses import asdict, dataclass
from itertools import product
from types import SimpleNamespace
import os
from pathlib import Path
import shlex
from statistics import median
import sys

import torch
import triton
import triton.language as tl
from triton.errors import TritonError

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_gdn_fused_2launch_q8 import (
    CONV_OPTIONS, DIRTY, GATE_OPTIONS, Workload as DecodeWorkload,
    _g001_prep, audit, check_audits, check_ir, check_outputs, empty,
)
from bench_gdn_layer_core import (
    CHANNELS, DIM, EPS, HEADS, HIDDEN, KEY_HEADS, LAYERS, SotaInputs,
    command_output, decode_native_rows, graph_kernel_count, numerical_gate, write_json,
)
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.gdn_q8 import _gdn_conv_l2_kernel, _gdn_prep_fused_kernel, _gdn_prep_fused_q8_kernel, _gdn_state_core_kernel, _gdn_state_core_q8_kernel, _rms_silu_rows, _state_update_rows
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.glu_wpr import q8_prepare_w8
from flagmega.runtime.states.gdn import GatedDeltaNetState
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
from flagmega.ir.ops.nn.recurrent.gdn_convolution import gated_delta_net_convolution
from flagmega.ir.ops.nn.recurrent.gdn_recurrent_core import gated_delta_net_recurrent_core

BOUNDARY = (
    "48-layer multi-row T=6 GDN core total GPU kernel time per verify step (48x "
    "[causal Conv1d+SiLU C=10240, K=4, T=6 + IQ4_XS a/b 48x5120, T=6 + Q/K L2-norm "
    "+ fp32 state [48,128,128] 6-token delta-rule update + SiLU(z)-gated RMSNorm], "
    "48 independent layer states reset outside timed window, CUDA events)"
)
STRATA_MS = 2.0326
REJECTIONS = (AssertionError, RuntimeError, TritonError, ValueError)
FILES = (
    "examples/03-qwen3.8-27b/nvidia-rtx5060ti-iq4/benchmark/kernels/bench_gdn_layer_core_m6.py",
    "src/flagmega/runtime/backends/triton/kernels/nvidia/sm120/gdn_q8.py",
    "src/flagmega/codegen/triton/candidates/recurrent/gdn_fused_q8.py",
    "src/flagmega/codegen/triton/kernel_call_renderers.py",
    "src/flagmega/codegen/triton/kernels/recurrent/gdn_fused_q8/platforms/nvidia/sm120/two_launch_q8.py.jinja",
    "src/flagmega/codegen/triton/programs/structured_programs.py",
    "src/flagmega/dialects/quantized/iq4_xs_q8_1/ops/gdn_fused_q8.py",
    "src/flagmega/targets/nvidia/sm120/passes/fuse_gdn_q8.py",
    "src/flagmega/targets/nvidia/workspaces.py",
    "src/flagmega/targets/nvidia/sm120/target.py",
    "tests/codegen/triton/candidates/test_gdn_fused_2launch_q8.py",
)


@dataclass(frozen=True)
class Configuration:
    tile_v: int
    num_warps: int
    maxnreg: int | None
    unroll_m: bool
    head_contiguous: bool

    @property
    def geometry(self):
        return self.tile_v, self.num_warps, self.maxnreg


@triton.jit
def _unfused_state(conv, beta, gate, state, scratch, TILE_V: tl.constexpr, NW: tl.constexpr):
    _state_update_rows(conv, beta, gate, state, scratch, tl.program_id(0), tl.program_id(1),
                       tl.bfloat16, TILE_V, NW, False, True, False, 1, False)


@triton.jit
def _unfused_output(scratch, z, gamma, out, NW: tl.constexpr):
    _rms_silu_rows(scratch, z, gamma, out, tl.program_id(0), 1e-6, NW, False, 1, False)


class Layer:
    def __init__(self, inputs, rows, quantized_output):
        self.rows = rows
        self.quantized_output = quantized_output
        dtype = torch.bfloat16 if quantized_output else torch.float32
        self.x = inputs.random((rows, HIDDEN)).to(dtype)
        self.wa, self.wb = inputs.weight(), inputs.weight()
        self.dt = inputs.random((HEADS,), 0.3)
        self.decay = inputs.random((HEADS,), 0.3, -1.0)
        self.qkv = inputs.random((rows, CHANNELS)).to(dtype)
        self.z = inputs.random((rows, HEADS * DIM)).to(dtype)
        self.gamma = inputs.random((DIM,), 0.2, 1.0)
        self.weight = inputs.random((CHANNELS, 1, 4))
        key = inputs.next_seed()
        self.initial_history = inputs.fill((CHANNELS, 3), key, 0.5, 0.0)
        self.initial_state = inputs.fill((HEADS, DIM, DIM), (key + 1) & 0xFFFFFFFF, 0.05, 0.0)
        self.initial_state = self.initial_state.transpose(1, 2).contiguous()
        if quantized_output:
            self.initial_history = self.initial_history.reshape(-1, 8, 3).transpose(1, 2).contiguous().to(dtype)
            self.initial_state = self.initial_state.view(HEADS, DIM, DIM // 4, 4)
        self.history = torch.empty_like(self.initial_history)
        self.state = torch.empty_like(self.initial_state)
        self.output = empty((rows, 192, 36), torch.uint8) if quantized_output else torch.empty_like(self.z)

    def reset(self):
        self.history.copy_(self.initial_history)
        self.state.copy_(self.initial_state)

    def outputs(self):
        return self.history, self.state, self.output

    def reference(self):
        history, state = self.initial_history, self.initial_state
        wa, wb = (decode_native_rows(w, "IQ4_XS") for w in (self.wa, self.wb))
        outputs = []
        for current, x, z in zip(self.qkv, self.x, self.z, strict=True):
            taps = torch.cat((history, current[:, None]), dim=1)
            history = taps[:, 1:]
            conv = torch.nn.functional.silu((taps * self.weight[:, 0]).sum(dim=1))
            q, k, v = conv.view(-1, DIM).split((KEY_HEADS, KEY_HEADS, HEADS))
            q = (q * torch.rsqrt(q.square().sum(-1, keepdim=True) + EPS)).repeat(3, 1) * DIM**-0.5
            k = (k * torch.rsqrt(k.square().sum(-1, keepdim=True) + EPS)).repeat(3, 1)
            beta = (wb @ x).sigmoid()[:, None]
            gate = (torch.nn.functional.softplus(wa @ x + self.dt) * self.decay).exp()[:, None, None]
            state = state * gate
            delta = (v - (state * k[:, None, :]).sum(-1)) * beta
            state = state + delta[:, :, None] * k[:, None, :]
            core = (state * q[:, None, :]).sum(-1)
            out = core * torch.rsqrt(core.square().mean(-1, keepdim=True) + EPS)
            outputs.append((out * self.gamma * torch.nn.functional.silu(z.view(HEADS, DIM))).flatten())
        return history, state, torch.stack(outputs)

    def ir_reference(self):
        config = GatedDeltaNetStateConfig(1, KEY_HEADS, HEADS, DIM, DIM, 4, HIDDEN)
        state = GatedDeltaNetState(self.initial_history[None].clone(), self.initial_state[None].clone(), config)
        conv, state = gated_delta_net_convolution(
            qkv=self.qkv, state=state, conv_weight=self.weight, conv_kernel_size=4)
        output, state = gated_delta_net_recurrent_core(
            state=state, qkv=conv, z=self.z, projection_input=self.x, b_weight=self.wb, a_weight=self.wa,
            a_log=self.decay, dt_bias=self.dt, norm_weight=self.gamma,
            attrs={"num_key_heads": KEY_HEADS, "num_value_heads": HEADS, "key_head_dim": DIM,
                   "value_head_dim": DIM, "epsilon": EPS, "value_head_order": "tiled",
                   "a_weight_encoding": "IQ4_XS", "b_weight_encoding": "IQ4_XS"},
        )
        q8 = torch.empty_like(self.output)
        q8_prepare_w8[(24 * self.rows,)](output, q8, 6144, self.rows,
                                        num_warps=8, maxnreg=80, enable_fp_fusion=False)
        return state.convolution[0], state.recurrent[0], q8

    def legacy_reference(self):
        # Run the existing five-launch decode path one token at a time.
        layer = SimpleNamespace(history=self.initial_history.clone(), state=self.initial_state.clone(),
                                weight=self.weight, wa=self.wa, wb=self.wb, dt=self.dt,
                                decay=self.decay, gamma=self.gamma)
        q8 = torch.empty_like(self.output)
        work = DecodeWorkload([layer])
        for m in range(self.rows):
            layer.qkv, layer.x, layer.z = self.qkv[m], self.x[m], self.z[m]
            layer.q8 = q8[m]
            work.launch(layer)
        return layer.history, layer.state, q8


    def unfused_reference(self, warps):
        if self.rows == 1:
            return self.legacy_reference()
        # Materialize each stage and recurrent state after every token. Match
        # the multi-row decay-first arithmetic and RMS reduction order.
        history, state = self.initial_history.clone(), self.initial_state.clone()
        conv, normalized = empty(CHANNELS, torch.bfloat16), empty(CHANNELS)
        beta, gate = empty(HEADS), empty(HEADS)
        scratch, gated = empty((HEADS, DIM)), empty(HEADS * DIM, torch.bfloat16)
        q8 = torch.empty_like(self.output)
        for m in range(self.rows):
            _gdn_conv_l2_kernel[(80,)](
                history, self.qkv[m], self.weight, conv, *CONV_OPTIONS, False,
                NORMALIZE=False, num_warps=4, maxnreg=64)
            _g001_prep[(128,)](conv, normalized, self.x[m], self.wa, self.wb, self.dt, self.decay,
                              beta, gate, num_warps=4, maxnreg=64)
            _unfused_state[(HEADS, DIM // 8)](normalized, beta, gate, state, scratch, 8, warps,
                                            num_warps=warps, maxnreg=80)
            _unfused_output[(HEADS,)](scratch, self.z[m], self.gamma, gated, warps, num_warps=warps)
            q8_prepare_w8[(24,)](gated, q8[m], 6144, num_warps=8, maxnreg=80, enable_fp_fusion=False)
        return history, state, q8


class Workload(DecodeWorkload):
    def __init__(self, layers):
        self.layers = layers
        self.rows = layers[0].rows
        self.q8 = layers[0].quantized_output
        self.normalized = empty((self.rows, CHANNELS))
        self.beta, self.gate = (empty((self.rows, HEADS)) for _ in range(2))
        self.scratch = empty((self.rows, HEADS, DIM))
        self.done = empty(HEADS, torch.int32)

    def prep(self, layer, cap):
        args = (layer.history, layer.qkv, layer.weight, self.normalized,
                layer.x, layer.wa, layer.wb, layer.dt, layer.decay, self.beta, self.gate)
        if self.q8:
            return _gdn_prep_fused_q8_kernel[(128,)](
                *args, self.done, *CONV_OPTIONS, True, *GATE_OPTIONS,
                ROWS=self.rows, num_warps=4, maxnreg=cap)
        return _gdn_prep_fused_kernel[(128,)](
            *args, 0, False, False, False, True, EPS, True, False, False, False, False,
            ROWS=self.rows, num_warps=4, maxnreg=cap)

    def launch(self, layer, config):
        geometry, prep_cap = config
        tile, warps, cap = geometry.geometry
        args = (self.normalized, self.beta, self.gate, layer.state, self.scratch,
                self.done, layer.z, layer.gamma, layer.output, tile, warps)
        opts = dict(ROWS=self.rows, UNROLL_M=geometry.unroll_m, HEAD_CONTIGUOUS=geometry.head_contiguous,
                    num_warps=warps, maxnreg=cap)
        prep = self.prep(layer, prep_cap)
        grid = (HEADS, DIM // tile)
        if self.q8:
            core = _gdn_state_core_q8_kernel[grid](*args, True, EPS, **opts)
        else:
            core = _gdn_state_core_kernel[grid](*args, True, True, EPS, **opts)
        return prep, core

    def audit_recurrence(self, config):
        # The last-arrival epilogue synchronizes its warps. Audit the recurrence
        # separately to check that the state and its reductions stay warp-local.
        layer = self.layers[0]
        self.reset()
        tile, warps, cap = config.geometry
        kernel = _gdn_state_core_kernel[(HEADS, DIM // tile)](
            self.normalized, self.beta, self.gate, layer.state, self.scratch, self.done,
            layer.z, layer.gamma, self.scratch, tile, warps, False, True, EPS,
            ROWS=self.rows, UNROLL_M=config.unroll_m, HEAD_CONTIGUOUS=config.head_contiguous,
            num_warps=warps, maxnreg=cap)
        report = audit(kernel)
        assert report["shared_bytes"] == report["cta_barriers"] == report["ttg_convert_layout"] == 0, report
        assert report["state_v4_loads"] == report["state_v4_stores"] == tile // warps, report
        return report

    def reset(self):
        for layer in self.layers:
            layer.reset()
        self.done.fill_(DIRTY if self.q8 else 0)

    def references(self):
        if self.q8:
            unfused = {w: [layer.unfused_reference(w) for layer in self.layers] for w in (2, 4)}
            return unfused, [layer.ir_reference() for layer in self.layers]
        fp32 = [layer.reference() for layer in self.layers]
        return {2: fp32, 4: fp32}, None

    def check(self, graph, reference, ir):
        first = None
        for _ in range(2):
            self.reset()
            graph.replay()
            assert self.done.count_nonzero().item() == 0, "Nonzero GDN arrival counters after replay"
            current = [layer.outputs() for layer in self.layers]
            if first is None:
                if self.q8:
                    gates = check_outputs(current, reference)
                    stats = [check_ir(actual, expected) for actual, expected in zip(current, ir, strict=True)]
                    gates["python_ir"] = {"layers": len(stats), "min_cosine": min(s["min_cosine"] for s in stats),
                                          "max_rel_err": max(s["max_rel_err"] for s in stats)}
                else:
                    gates = numerical_gate(
                        (t for layer in current for t in layer), (t for layer in reference for t in layer),
                        0.9999, 1e-3)
                first = self.snapshot()
            else:
                assert all(torch.equal(a, b) for x, y in zip(first, current, strict=True)
                           for a, b in zip(x, y, strict=True)), "Reset graph replay differs"
        return {**gates, "bit_exact_repeat": True, "replays": 2,
                "dirty_counter": DIRTY if self.q8 else 0, "done_nonzero": 0}

    def capture(self, config, evidence):
        self.reset()
        kernels = self.launch(self.layers[0], config)
        evidence["ptx"] = [audit(k) for k in kernels]
        check_audits(evidence["ptx"], config[0].geometry)
        self.reset()
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for layer in self.layers:
                self.launch(layer, config)
        evidence["launches"] = graph_kernel_count(graph)
        assert evidence["launches"] == 2 * len(self.layers), evidence["launches"]
        graph.instantiate()
        return graph


def make_work(rows, q8, layers):
    inputs = SotaInputs()
    return Workload([Layer(inputs, rows, q8) for _ in range(layers)])


def prep_caps(q8, records):
    # A single cap must pass the prep audit for all supported row counts.
    for cap in (64, 80, 96):
        checks = []
        records[str(cap)] = checks
        for rows in range(1, 7):
            work = make_work(rows, q8, 1)
            work.reset()
            report = audit(work.prep(work.layers[0], cap))
            checks.append({"rows": rows, **report})
        if all(r["spills"] == r["local_instructions"] == r["ttg_convert_layout"] == 0 for r in checks):
            return cap
    raise RuntimeError(f"No spill-free preparation cap for q8={q8}")


def sweep(rows, q8, runs, check_only, records, save):
    prep_cap = prep_caps(q8, records.setdefault("prep_caps", {}))
    records["prep_maxnreg"] = prep_cap
    work = make_work(rows, q8, LAYERS)
    reference = work.references()
    passing = []
    samples = records.setdefault("sweep", [])
    generalization = {m: make_work(m, q8, 1) for m in range(1, 7) if m != rows}
    row_references = {m: case.references() for m, case in generalization.items()}
    for point in product((8, 16), (4, 2), (64, 80, 96, 128, None), (False, True), (False, True)):
        config = Configuration(*point)
        candidate = {"configuration": asdict(config), "runs": []}
        samples.append(candidate)
        try:
            graph = work.capture((config, prep_cap), candidate)
            refs, ir = reference
            candidate["numerics"] = work.check(graph, refs[config.num_warps], ir)
            candidate["generalization"] = {}
            for m, case in generalization.items():
                evidence = candidate["generalization"][str(m)] = {}
                case_graph = case.capture((config, prep_cap), evidence)
                refs, ir = row_references[m]
                evidence["numerics"] = case.check(case_graph, refs[config.num_warps], ir)
            if not check_only:
                for _ in range(runs):
                    candidate["runs"].append(work.time(graph))
                candidate["median_ms"] = median(candidate["runs"])
            passing.append((candidate, graph))
        except REJECTIONS as error:
            candidate["error"] = str(error)
        print(f"q8_output={q8} {config} {candidate.get('error', candidate['runs'])}", flush=True)
        save()
    if not passing:
        raise RuntimeError(f"All sweep points rejected for q8={q8}. See the sweep records.")
    winner, graph = min(passing, key=lambda pair: pair[0].get("median_ms", 0))
    records.update(configuration=winner["configuration"], ptx=winner["ptx"], launches=winner["launches"],
                   numerical_gates=winner["numerics"], generalization=winner["generalization"])
    records["recurrence_ptx"] = work.audit_recurrence(Configuration(**winner["configuration"]))
    return work, graph


def environment():
    repo = Path(__file__).resolve().parents[5]
    tree = Path(triton.__file__).resolve().parents[2]
    gpu, driver, uuid, graphics, memory = command_output(
        "nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        "--query-gpu=name,driver_version,uuid,clocks.current.graphics,clocks.current.memory",
        "--format=csv,noheader").split(", ")
    return {
        "gpu": gpu, "driver": driver, "gpu_uuid": uuid, "torch": torch.__version__,
        "flagtree": command_output("git", "-C", str(tree), "rev-parse", "HEAD"),
        "flagtree_dirty": bool(command_output("git", "-C", str(tree), "status", "--porcelain")),
        "flagmega": command_output("git", "-C", str(repo), "rev-parse", "HEAD"),
        "clock_policy": "default GPU clocks",
        "initial_graphics_clock": graphics, "initial_memory_clock": memory,
        "triton_module": triton.__file__,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=6, choices=range(1, 7))
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs requires at least two samples")

    job = args.job_dir
    job.mkdir(parents=True, exist_ok=True)
    output = "checks.json" if args.check_only else "runs.json"
    boundary = BOUNDARY if args.rows == 6 else BOUNDARY.replace("T=6", f"T={args.rows}").replace(
        "6-token", f"{args.rows}-token")
    records = {"command": shlex.join([f"PYTHONPATH={os.environ.get('PYTHONPATH', '')}", sys.executable, *sys.argv]),
               "runs": [], "unit": "ms", "boundary": boundary, "target": "nvidia-sm120",
               "rows": args.rows, "bf16_q8_1": {"runs": [],
                   "baseline": "Sequential unfused five-launch Triton, decay-first with matching RMS warp order"}}
    result = {"status": "failed", "summary": "", "numerics": "fail", "runs_file": output,
              "artifact": None, "files": FILES, "notes": ""}

    def save():
        write_json(job / output, records)

    try:
        assert torch.cuda.get_device_capability() == (12, 0), "Expected an SM120 CUDA device"
        records["environment"] = environment()
        assert records["environment"]["gpu"] == "NVIDIA GeForce RTX 5060 Ti", records["environment"]
        with torch.cuda.stream(torch.cuda.Stream()):
            modes = (records, records["bf16_q8_1"])
            winners = [sweep(args.rows, q8, args.runs, args.check_only, mode, save)
                       for q8, mode in zip((False, True), modes, strict=True)]
            if not args.check_only:
                for _ in range(args.runs):
                    for (work, graph), mode in zip(winners, modes, strict=True):
                        mode["runs"].append(work.time(graph))
                        save()
                for mode in modes:
                    mode["median_ms"] = median(mode["runs"])
        result.update(status="succeeded", numerics="pass",
                      summary=f"Verified two-launch FP32 GDN and BF16 GDN+Q8_1 for {args.rows} rows.")
        if not args.check_only:
            elapsed = records["median_ms"]
            q8 = records["bf16_q8_1"]
            if args.rows == 6:
                records["strata"] = {"median_ms": STRATA_MS, "revision": "379f0950",
                                     "relative_change_pct": 100 * (elapsed / STRATA_MS - 1)}
                records["effective_gb_s"] = 366077952 / (elapsed * 1e6)
            result["summary"] += f" FP32 median {elapsed} ms, BF16+Q8_1 median {q8['median_ms']} ms."
            result["notes"] = (f"FP32 {records['configuration']} audit {records['ptx']}. "
                               f"BF16+Q8_1 {q8['configuration']} audit {q8['ptx']}. "
                               "All sweep points, rejections, and timing samples are in runs.json.")
    except Exception as error:
        result["summary"] = str(error)
        raise
    finally:
        save()
        if not args.check_only:
            write_json(job / "result.json", result)


if __name__ == "__main__":
    main()
