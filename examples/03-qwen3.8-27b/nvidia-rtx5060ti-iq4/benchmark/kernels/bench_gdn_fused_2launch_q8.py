# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare the SM120 GDN+Q8_1 CUDA Graphs over 48 independent decode layers."""

import argparse
import os
from pathlib import Path
import shlex
from statistics import median
import sys
import traceback

import torch
import triton
import triton.language as tl
from triton.errors import TritonError

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_gdn_layer_core import (
    BOUNDARY, CHANNELS, DIM, EPS, HEADS, LAYERS,
    SotaInputs, audit_ptx, command_output, graph_kernel_count, numerical_gate, write_json,
)
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.gdn_q8 import _ab_gates, _gdn_conv_l2_kernel, _gdn_prep_fused_q8_kernel, _gdn_rms_silu_out_kernel, _gdn_state_core_kernel, _gdn_state_core_q8_kernel, _normalize_qk
from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.glu_wpr import q8_prepare_w8
from flagmega.runtime.states.gdn import GatedDeltaNetState
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
from flagmega.ir.ops.nn.recurrent.gdn_convolution import gated_delta_net_convolution
from flagmega.ir.ops.nn.recurrent.gdn_recurrent_core import gated_delta_net_recurrent_core

DEFAULT = (16, 2, 80)
CONFIGURATIONS = (DEFAULT, (16, 2, 64), (16, 4, 64), (16, 4, 80), (8, 2, 80), (8, 2, 64), (8, 4, 64))
DIRTY = 0x12345678
CONV_OPTIONS = (1, True, True, True, False, 1e-12)
GATE_OPTIONS = (False, True, True, True)
FILES = (
    "examples/03-qwen3.8-27b/nvidia-rtx5060ti-iq4/benchmark/kernels/bench_gdn_layer_core.py",
    "examples/03-qwen3.8-27b/nvidia-rtx5060ti-iq4/benchmark/kernels/bench_gdn_fused_2launch_q8.py",
    "src/flagmega/targets/core/execution_programs.py",
    "src/flagmega/runtime/backends/triton/kernels/nvidia/sm120/gdn_q8.py",
    "src/flagmega/codegen/triton/candidates/recurrent/gdn_fused_q8.py",
    "src/flagmega/codegen/triton/kernel_call_renderers.py",
    "src/flagmega/codegen/triton/kernels/recurrent/gdn_fused_q8/platforms/nvidia/sm120/two_launch_q8.py.jinja",
    "src/flagmega/codegen/triton/programs/structured_programs.py",
    "src/flagmega/ir/functional.py",
    "src/flagmega/ir/ops/nn/__init__.py",
    "src/flagmega/dialects/quantized/iq4_xs_q8_1/ops/gdn_fused_q8.py",
    "src/flagmega/targets/nvidia/sm120/passes/fuse_gdn_q8.py",
    "src/flagmega/passes/graph/quantized/insert_iq4_xs_q8_1_preparation.py",
    "src/flagmega/targets/nvidia/workspaces.py",
    "src/flagmega/targets/nvidia/sm120/target.py",
    "tests/codegen/triton/candidates/test_gdn_fused_2launch_q8.py",
)


@triton.jit
def _g001_prep(conv, normalized, x, wa, wb, dt, decay, beta, gate):
    pid = tl.program_id(0)
    if pid < 80:
        _normalize_qk(conv, normalized, pid, False, 1e-12, False)
    else:
        _ab_gates(x, wa, wb, dt, decay, beta, gate, pid - 80, False, True, True, True)


class Layer:
    def __init__(self, inputs):
        self.x = inputs.random((1, 5120)).bfloat16()
        self.wa, self.wb = inputs.weight(), inputs.weight()
        self.dt = inputs.random((HEADS,), 0.3)
        self.decay = inputs.random((HEADS,), 0.3, -1.0)
        self.qkv = inputs.random((1, CHANNELS)).bfloat16()
        self.z = inputs.random((1, HEADS * DIM)).bfloat16()
        self.gamma = inputs.random((DIM,), 0.2, 1.0)
        self.weight = inputs.random((CHANNELS, 1, 4))
        self.initial_history = inputs.random((1280, 3, 8)).bfloat16()
        self.initial_state = inputs.random((HEADS, DIM, DIM // 4, 4), 0.05)
        self.history = torch.empty_like(self.initial_history)
        self.state = torch.empty_like(self.initial_state)
        self.q8 = torch.empty((1, 192, 36), device="cuda", dtype=torch.uint8)

    def reset(self):
        self.history.copy_(self.initial_history)
        self.state.copy_(self.initial_state)

    def outputs(self):
        return self.history, self.state, self.q8

    def ir_reference(self):
        config = GatedDeltaNetStateConfig(1, 16, HEADS, DIM, DIM, 4, 5120)
        state = GatedDeltaNetState(self.initial_history[None].clone(), self.initial_state[None].clone(), config)
        conv, state = gated_delta_net_convolution(
            qkv=self.qkv, state=state, conv_weight=self.weight, conv_kernel_size=4)
        output, state = gated_delta_net_recurrent_core(
            state=state, qkv=conv, z=self.z, projection_input=self.x, b_weight=self.wb, a_weight=self.wa,
            a_log=self.decay, dt_bias=self.dt, norm_weight=self.gamma,
            attrs={"num_key_heads": 16, "num_value_heads": HEADS, "key_head_dim": DIM,
                   "value_head_dim": DIM, "epsilon": EPS, "value_head_order": "tiled",
                   "a_weight_encoding": "IQ4_XS", "b_weight_encoding": "IQ4_XS"},
        )
        q8 = torch.empty_like(self.q8)
        q8_prepare_w8[(24,)](output, q8, 6144, num_warps=8, maxnreg=80, enable_fp_fusion=False)
        return state.convolution[0], state.recurrent[0], q8


def empty(shape, dtype=torch.float32):
    return torch.empty(shape, device="cuda", dtype=dtype)


def q8_views(q8):
    header = q8[..., :4].contiguous().view(torch.float16).float()
    payload = q8[..., 4:].view(torch.int8).float()
    return header[..., :1] * payload, header


def check_outputs(actual, expected):
    assert all(torch.equal(a[0], b[0]) for a, b in zip(actual, expected, strict=True)), "Conv history mismatch"
    state = numerical_gate([a[1] for a in actual], [b[1] for b in expected], 0.999999, 1e-5)
    values, headers = zip(*(q8_views(a[2]) for a in actual), strict=True)
    ref_values, ref_headers = zip(*(q8_views(b[2]) for b in expected), strict=True)
    quantized = numerical_gate(values, ref_values, 0.99999, 1e-4)
    header = numerical_gate(headers, ref_headers, 0.0, 1e-3)
    matches = sum((a[2] == b[2]).count_nonzero().item() for a, b in zip(actual, expected, strict=True))
    total = sum(a[2].numel() for a in actual)
    return {"conv_history_bit_exact": True, "recurrent": state, "dequantized_q8": quantized,
            "header": header, "byte_matches": matches, "total_bytes": total,
            "byte_match_percent": 100 * matches / total}


def check_ir(actual, expected):
    assert torch.equal(actual[0], expected[0]), "Conv history differs from Python IR"
    return numerical_gate((actual[1], q8_views(actual[2])[0]),
                          (expected[1], q8_views(expected[2])[0]), 0.9999, 5e-3)


def audit(kernel):
    return {**audit_ptx(kernel), "ttg_convert_layout": kernel.asm["ttgir"].count("ttg.convert_layout")}


def check_audits(audits, config):
    for report in audits:
        assert report["spills"] == report["local_instructions"] == report["ttg_convert_layout"] == 0, audits
    tile, warps, _ = config
    core = audits[1]
    assert core["state_v4_loads"] == core["state_v4_stores"] == tile // warps, core
    assert core["arrival_atomics"] == 1, core


class Workload:
    def __init__(self, layers):
        self.layers = layers
        self.normalized = empty(CHANNELS)
        self.beta, self.gate = empty(HEADS), empty(HEADS)
        self.scratch = empty((HEADS, DIM))
        self.done = empty(HEADS, torch.int32)
        self.conv = empty(CHANNELS, torch.bfloat16)
        self.gated = empty((1, 6144), torch.bfloat16)

    def launch(self, layer, config=None):
        conv_args = (layer.history, layer.qkv, layer.weight)
        gates = (layer.x, layer.wa, layer.wb, layer.dt, layer.decay, self.beta, self.gate)
        core = (self.normalized, self.beta, self.gate, layer.state, self.scratch, self.done, layer.z, layer.gamma)
        if config is None:
            return (
                _gdn_conv_l2_kernel[(80,)](
                    *conv_args, self.conv, *CONV_OPTIONS, False, NORMALIZE=False, num_warps=4, maxnreg=64),
                _g001_prep[(128,)](self.conv, self.normalized, *gates, num_warps=4, maxnreg=64),
                _gdn_state_core_kernel[(HEADS, 8)](
                    *core, self.gated, 16, 2, False, False, EPS, num_warps=2, maxnreg=80),
                _gdn_rms_silu_out_kernel[(HEADS,)](
                    self.scratch, layer.z, layer.gamma, self.gated, EPS, num_warps=1, maxnreg=64),
                q8_prepare_w8[(24,)](self.gated, layer.q8, 6144, num_warps=8, maxnreg=80, num_stages=1,
                                    enable_fp_fusion=False, ptx_options="--minnctapersm=1"),
            )
        tile, warps, cap = config
        return (
            _gdn_prep_fused_q8_kernel[(128,)](
                *conv_args, self.normalized, *gates, self.done, *CONV_OPTIONS, True, *GATE_OPTIONS,
                num_warps=4, maxnreg=64),
            _gdn_state_core_q8_kernel[(HEADS, DIM // tile)](
                *core, layer.q8, tile, warps, True, EPS, num_warps=warps, maxnreg=cap),
        )

    def reset(self):
        for layer in self.layers:
            layer.reset()
        self.done.fill_(DIRTY)

    def snapshot(self):
        return [tuple(tensor.clone() for tensor in layer.outputs()) for layer in self.layers]

    def capture(self, config=None):
        self.reset()
        kernels = self.launch(self.layers[0], config)
        self.reset()
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for layer in self.layers:
                self.launch(layer, config)
        count = graph_kernel_count(graph)
        assert count == len(kernels) * len(self.layers), count
        graph.instantiate()
        return graph, [audit(kernel) for kernel in kernels], count

    def check(self, graph, reference, ir):
        for replay in range(2):
            self.reset()
            graph.replay()
            assert self.done.count_nonzero().item() == 0, "Dirty arrival counters survived"
            current = [layer.outputs() for layer in self.layers]
            if replay == 0:
                first = self.snapshot()
                gates = check_outputs(first, reference)
                gates["python_ir_layer_0"] = check_ir(first[0], ir)
            else:
                assert all(torch.equal(a, b) for x, y in zip(first, current, strict=True)
                           for a, b in zip(x, y, strict=True)), "Reset graph replay differs"
        return {**gates, "dirty_counter_replays": 2, "done_nonzero": 0, "bit_exact_repeat": True}

    def time(self, graph):
        for _ in range(3):
            self.reset()
            graph.replay()
        self.reset()
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        return start.elapsed_time(stop)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs requires at least two samples")
    job = args.job_dir
    job.mkdir(parents=True, exist_ok=True)
    records = {"command": shlex.join([sys.executable, *sys.argv]), "runs": [], "unit": "ms",
               "boundary": BOUNDARY + " including Q8_1 preparation", "target": "nvidia-sm120", "sweep": []}
    report = {"status": "failed", "summary": "", "numerics": "fail",
              "runs_file": "runs.json", "artifact": None, "files": FILES, "notes": ""}
    output = job / ("checks.json" if args.check_only else "runs.json")

    def save():
        write_json(output, records)

    def time_runs(graph, target):
        for _ in range(args.runs):
            target.append(work.time(graph))
            save()

    try:
        assert torch.cuda.get_device_capability() == (12, 0), "Expected SM120 CUDA"
        repo = Path(__file__).resolve().parents[5]
        tree = Path(triton.__file__).resolve().parents[2]
        gpu, driver = command_output(
            "nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
            "--query-gpu=name,driver_version", "--format=csv,noheader").split(", ")
        records["environment"] = {
            "gpu": gpu, "driver": driver, "torch": torch.__version__,
            "flagtree": command_output("git", "-C", str(tree), "rev-parse", "HEAD"),
            "flagmega": command_output("git", "-C", str(repo), "rev-parse", "HEAD"),
            "flagtree_dirty": bool(command_output("git", "-C", str(tree), "status", "--porcelain")),
            "pythonpath": os.environ["PYTHONPATH"],
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        }
        with torch.cuda.stream(torch.cuda.Stream()):
            inputs = SotaInputs()
            work = Workload([Layer(inputs) for _ in range(LAYERS)])
            baseline, baseline_audit, count = work.capture()
            assert count == 240
            work.reset()
            baseline.replay()
            reference = work.snapshot()
            ir = work.layers[0].ir_reference()
            records["unfused_g001_5launch"] = {"launches": count, "ptx": baseline_audit, "runs": []}
            passing = []
            for config in CONFIGURATIONS:
                row = {"configuration": config, "runs": []}
                records["sweep"].append(row)
                try:
                    graph, audits, count = work.capture(config)
                    row.update(ptx=audits, launches=count)
                    assert count == 96
                    row["numerical_gates"] = work.check(graph, reference, ir)
                    check_audits(audits, config)
                    passing.append((row, graph))
                except (AssertionError, RuntimeError, TritonError, ValueError) as error:
                    row["error"] = str(error)
                    print(f"{config}: {error}", flush=True)
                save()
            if not passing:
                raise RuntimeError("All fused configurations failed a pre-timing gate.")
            report["numerics"] = "pass"
            if args.check_only:
                return
            old = records["unfused_g001_5launch"]
            # Interleave baseline and candidate samples to limit clock and thermal drift.
            for _ in range(args.runs):
                for row, graph in [(old, baseline), *passing]:
                    row["runs"].append(work.time(graph))
                    save()
            for row, _ in [(old, baseline), *passing]:
                row["median_ms"] = median(row["runs"])
            selected, graph = min(passing, key=lambda item: item[0]["median_ms"])
            default = next((item for item in passing if item[0]["configuration"] == DEFAULT), None)
            if default and selected["median_ms"] >= default[0]["median_ms"] * 0.99:
                selected, graph = default
            records.update(configuration=selected["configuration"], launches=96, ptx=selected["ptx"],
                           ttgir_convert_layout_counts=[a["ttg_convert_layout"] for a in selected["ptx"]],
                           numerical_gates=selected["numerical_gates"])
            time_runs(graph, records["runs"])
            elapsed, baseline_ms = median(records["runs"]), old["median_ms"]
            records["median_ms"] = elapsed
            regs = [a["registers"] for a in selected["ptx"]]
            report.update(status="succeeded", summary=f"Fused GDN and Q8_1 in two launches. "
                          f"48-layer median {elapsed} ms vs unfused g001 {baseline_ms} ms.",
                          notes=f"Configuration {selected['configuration']}, 240->96 launches, "
                          f"n_regs={regs}, n_spills=0, convert_layout=0. All sweep results in runs.json.")
    except Exception as error:
        report["summary"] = str(error)
        traceback.print_exc()
        raise
    finally:
        save()
        if not args.check_only:
            write_json(job / "result.json", report)


if __name__ == "__main__":
    main()
