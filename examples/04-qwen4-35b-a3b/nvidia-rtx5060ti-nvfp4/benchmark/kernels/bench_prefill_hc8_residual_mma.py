#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify and time generated SM120 HC8, residual, router and PLE kernels."""

import argparse
import json
import shlex
import subprocess
import sys
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from flagmega import ir

TARGET = "nvidia-sm120"
ROUTER_WIDTHS = (1, 64, 256, 640, 2048)
PARITY_TOKENS = (2, 3, 17, 32, 128, 1024, 2048)
TIMING_TOKENS = (32, 128, 1024, 2048)
OCCURRENCES = {
    "hc8": 80, "hc8_up": 1, "residual": 80, "router_1": 40, "router_64": 30, "router_256": 40,
    "router_640": 10, "router_2048": 2, "ple": 1,
}


def build_suite(family, tokens):
    class Suite(ir.Module):
        def forward(self):
            f = ir.F
            inputs = []

            def tensor(name, shape, dtype="float32"):
                value = self.input(name, ir.tensor_type(dtype, shape), id=name)
                inputs.append(value)
                return value

            def hc8(x, n, k, name):
                codes = tensor(f"{name}_codes", (n, k), "uint8")
                scales = tensor(f"{name}_scales", (n, k // 32), "float16")
                return f.math.block_scaled_matmul(x, codes, scales, weight_block_n=1, weight_block_k=32,
                                                 activation_quantization="none", name=name)

            if family in ("hc8", "hc8_up"):
                outputs = []
                if family == "hc8":
                    outputs.append(hc8(tensor("down_source", (tokens, 8192)), 260, 8192, "hc_down"))
                outputs.append(hc8(tensor("up_source", (tokens, 256)), 8192, 256, "hc_up"))
            elif family == "residual":
                streams = tensor("streams", (tokens, 4, 2048))
                norm = f.nn.hc_pre_norm(streams, None, tensor("affine", (4, 2048)), hc_count=4, epsilon=1e-6)
                down = f.nn.hc_pre_down_gate(tensor("down", (tokens, 260)), up_rank=256)
                head, injection = f.tensors.get_items(down, 0, 1)
                mixed = f.nn.hc_pre_collapse(norm, tensor("up", (tokens, 8192)), hc_count=4, stream_scale=.5)
                flat = f.tensors.reshape(streams, (tokens, 8192))
                outputs = [norm, head, injection, mixed, f.nn.hyper_inject(flat, mixed, injection)]
            elif family == "router" or family.startswith("router_"):
                widths = ROUTER_WIDTHS if family == "router" else (int(family.split("_")[1]),)
                source = tensor("activation", (tokens, 2048))
                outputs = [f.nn.fp32_router_logits(source, tensor(f"weight_{n}", (n, 2048), "bfloat16"),
                                                   name=f"router_{n}") for n in widths]
                if tokens == 1:
                    outputs = [f.math.add(logits, logits) for logits in outputs]
            elif family in ("ple_decode", "ple_decode_dilated"):
                value = tensor("value", (1, 8192))
                history = tensor("history", (9, 8192))
                dilated = family == "ple_decode_dilated"
                weight = tensor("conv_weight", (8192, 1, 4 if dilated else 10))
                conv = f.nn.ple_short_conv(value, history, weight, dilation=3 if dilated else 1)
                outputs = list(f.tensors.get_items(conv, 0, 1))
            else:
                value = tensor("value", (tokens, 8192))
                history = tensor("history", (9, 8192))
                weight = tensor("conv_weight", (8192, 1, 4) if family == "ple_dilated" else (9, 8192))
                conv = f.nn.ple_short_conv(value, history, weight, dilation=3 if family == "ple_dilated" else 1)
                result, updated = f.tensors.get_items(conv, 0, 1)
                gate = f.nn.ple_gate(tensor("gate_input", (tokens, 4)))
                grouped = f.nn.ple_grouped_gate(
                    tensor("key", (tokens, 4, 2048)), tensor("query", (tokens, 4, 2048)),
                    tensor("key_scale", (1, 4, 2048)), tensor("query_scale", (tokens, 4, 2048)),
                    key_epsilon=1e-6, query_epsilon=1e-6, dot_scale=2048**-.5,
                )
                outputs = [result, updated, gate, grouped]
            self.function("main", inputs, outputs)

    return Suite(dialect="high_level", stage="imported", entry="main",
                 metadata={"execution_mesh": 1, "kernel_program_kind": "ordinary",
                           "sm120_int8_reuse_rows": True}).build()


def compile_suite(work, family, tokens):
    def flagmega(*args):
        command = [sys.executable, "-m", "flagmega", *map(str, args), "--json"]
        result = subprocess.run(command, text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError(f"{shlex.join(command)}\n{result.stdout}{result.stderr}")
        return json.loads(result.stdout)

    work.mkdir(parents=True, exist_ok=True)
    module = build_suite(family, tokens)
    source = ir.emit_module(module, work / "source.py")
    artifact = work / "artifact"
    flagmega("verify", source, "--expect-stage", "imported", "--expect-dialect", "high_level")
    flagmega("compile", "--input", source, "--target", TARGET, "--codegen-backend", "triton",
             "--emit-executable", "--output", artifact)
    flagmega("verify", artifact / "ir/final.py", "--expect-stage", "bufferized_tir", "--expect-dialect",
             "bufferized_tir")
    return module, artifact, flagmega("artifact", "verify", artifact)["artifact"]


def make_inputs(module, tokens, device):
    import torch

    generator = torch.Generator(device=device).manual_seed(435)
    inputs = {}
    for name in module.functions[0].parameters:
        parameter = module.node_map[name]
        shape = tuple(axis.fixed_value if axis.is_fixed else tokens for axis in parameter.type.shape)
        dtype = getattr(torch, parameter.type.dtype.value)
        if dtype == torch.uint8:
            value = torch.randint(-127, 128, shape, device=device, generator=generator, dtype=torch.int8)
            value = value.view(torch.uint8)
        else:
            value = torch.randn(shape, device=device, generator=generator)
            if name.endswith("_scales"):
                value = (value.abs() + .25) / (64 * (shape[1] * 32)**.5)
            elif name.startswith("weight_"):
                value = value / shape[1]**.5
            elif name == "conv_weight":
                value = value / 4
            elif name == "affine" or name.endswith("_scale"):
                value = value * .1 + 1
            value = value.to(dtype)
        inputs[name] = value
    return inputs


def conv_reference(value, history, weights, dilation):
    import torch

    joined = torch.cat((history, value))
    coefficients = weights if weights.ndim == 2 else weights[:, 0].T
    taps = coefficients.shape[0]
    first = history.shape[0] - (taps - 1) * dilation
    result = torch.zeros_like(value)
    for tap, coefficient in enumerate(coefficients):
        start = first + tap * dilation
        result = torch.addcmul(result, joined[start:start + len(value)], coefficient)
    return torch.nn.functional.silu(result), joined[-len(history):]


def reference(family, inputs, *, round_mma=False):
    import torch

    def mma_operands(x, w):
        return (x.bfloat16().float(), w.bfloat16().float()) if round_mma else (x, w)

    if family.startswith("hc8"):
        results = []
        for name in ("down", "up") if family == "hc8" else ("up",):
            x, codes, scales = (inputs[key] for key in (f"{name}_source", f"hc_{name}_codes", f"hc_{name}_scales"))
            w = (codes.view(torch.int8).reshape(*scales.shape, 32).float() * scales.float()[..., None])
            a, b = mma_operands(x, w.reshape_as(codes))
            results.append(a @ b.T)
        return tuple(results)
    if family.startswith("router"):
        x = inputs["activation"]
        results = []
        for name, w in inputs.items():
            if name.startswith("weight_"):
                a, b = mma_operands(x, w.float()) if w.shape[0] >= 16 else (x, w.float())
                results.append(a @ b.T)
        return tuple(results)
    if family == "residual":
        streams = inputs["streams"]
        norm = (streams * (streams.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt()) * inputs["affine"]
        down = inputs["down"]
        head = torch.nn.functional.silu(down[:, :256] * .25)
        injection = (down[:, 256:] * .25).sigmoid() * 2
        mixed = (norm * inputs["up"].reshape_as(norm).sigmoid()).sum(dim=1) * .5
        updated = streams + mixed[:, None, :] * injection[..., None]
        return norm.flatten(1), head, injection, mixed, updated.flatten(1)

    conv, updated = conv_reference(inputs["value"], inputs["history"], inputs["conv_weight"],
                                  3 if family == "ple_dilated" else 1)

    def signed_gate(x):
        return (x.sign() * x.abs().clamp_min(1e-6).sqrt()).sigmoid()

    def norm(name):
        x = inputs[name]
        return (x * (x.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt()) * inputs[f"{name}_scale"]

    dot = (norm("key") * norm("query")).sum(dim=-1) * 2048**-.5
    return conv, updated, signed_gate(inputs["gate_input"]), signed_gate(dot)


def check_sequential(runtime, inputs, batched):
    import torch

    value, history, weights = (inputs[key] for key in ("value", "history", "conv_weight"))
    if weights.ndim == 2:
        # Decode uses a channel-major filter with one coefficient per history row and current row.
        # The nine-tap prefill filter skips the oldest history row.
        weights = torch.nn.functional.pad(weights.T, (1, 0)).unsqueeze(1).contiguous()
    rows = []
    for current in value.split(1):
        output, next_history = torch.empty_like(current), torch.empty_like(history)
        args = (current, history, weights, output, next_history)
        if not runtime.prepared:
            runtime.prepare(*args)
        runtime.run_into(*args)
        rows.append(output)
        history = next_history
    torch.testing.assert_close(torch.cat(rows), batched[0], rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(history, batched[1], rtol=0, atol=0)


def check_parity(runtime, module, family, tokens, device, decode=None):
    import torch

    inputs = make_inputs(module, tokens, device)
    expected = reference(family, inputs)
    rounded = reference(family, inputs, round_mma=True) if family.startswith(("hc8", "router")) else expected
    outputs = tuple(torch.empty_like(value) for value in expected)
    # The single-tensor adapter takes the destination first. Multi-result
    # suites use the physical ABI with parameters followed by results.
    arguments = (*outputs, *inputs.values()) if len(outputs) == 1 else (*inputs.values(), *outputs)
    runtime.run_into(*arguments)
    errors = []
    for index, (output, ref, mma_ref) in enumerate(zip(outputs, expected, rounded, strict=True)):
        context = f"{family}, T={tokens}, output {index}"
        mma = family.startswith("hc8") or (family == "router" and ROUTER_WIDTHS[index] >= 16)
        mma |= family.startswith("router_") and int(family.split("_")[1]) >= 16
        if mma:
            # Check the MMA accumulation separately from the intentional BF16 operand rounding.
            torch.testing.assert_close(output, mma_ref, atol=5e-5, rtol=5e-4,
                                       msg=lambda msg, label=context: f"{label}: {msg}")
            relative_l2 = ((output - ref).norm() / ref.norm()).item()
            if relative_l2 > .005:
                raise AssertionError(f"{context}: relative L2 error against FP32 is {relative_l2:.6g}")
        else:
            history = family.startswith("ple") and index == 1
            atol, rtol = (0., 0.) if history else (5e-6, 5e-5)
            torch.testing.assert_close(output, ref, atol=atol, rtol=rtol, msg=lambda msg, label=context: f"{label}: {msg}")
        errors.append(float((output - ref).abs().max().item()))
    if decode is not None:
        check_sequential(decode, inputs, outputs)
    return arguments, errors


def run_benchmark(work, device, runs, check_only):
    import torch
    from triton.testing import do_bench_cudagraph

    from flagmega.runtime import load

    torch.set_float32_matmul_precision("highest")
    tokens = ir.DimVar("tokens", 2, 2048)
    parity, timings = {}, {}
    with ExitStack() as stack:
        decoders = {}
        for family in ("ple_decode", "ple_decode_dilated"):
            _, path, _ = compile_suite(work / family, family, 1)
            decoders[family] = stack.enter_context(load(path, device=device))
        suites = {}
        try:
            for family in (*OCCURRENCES, "ple_dilated"):
                module, path, _ = compile_suite(work / family, family, tokens)
                suites[family] = module, path
                parity[family] = {}
                with load(path, device=device) as runtime:
                    for t in PARITY_TOKENS:
                        decode = decoders.get("ple_decode" if family == "ple" else "ple_decode_dilated")
                        _, errors = check_parity(runtime, module, family, t, device,
                                                 decode if family.startswith("ple") and t in (3, 32) else None)
                        parity[family][t] = errors
                    print(json.dumps({"family": family, "max_abs_error_by_tokens": parity[family]}), flush=True)
            if not check_only:
                for family in OCCURRENCES:
                    module, path = suites[family]
                    with load(path, device=device) as runtime:
                        timings[family] = {}
                        for t in TIMING_TOKENS:
                            data, _ = check_parity(runtime, module, family, t, device)
                            launch = partial(runtime.run_into, *data)
                            timings[family][t] = [do_bench_cudagraph(launch, rep=40) for _ in range(runs)]
        finally:
            torch.cuda.synchronize()
    totals = {
        t: [sum(OCCURRENCES[family] * timings[family][t][i] for family in OCCURRENCES) for i in range(runs)]
        for t in TIMING_TOKENS
    } if timings else {}
    return {
        "parity_max_abs": parity, "times_ms": timings, "occurrences": OCCURRENCES,
        "runs": totals.get(1024, []), "weighted_40_layer_ms": totals, "target_at_1024_ms": 30,
        "meets_target_at_1024": all(ms <= 30 for ms in totals[1024]) if totals else None,
    }


def main():
    import torch
    import triton

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--runs-json", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs requires at least two measurements")
    device = "cuda:0"
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(device) != (12, 0):
        parser.error("requires CUDA with compute capability 12.0")
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid)
    gpu_id = uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", gpu_id], text=True,
    ).strip()
    flagtree = subprocess.check_output(
        ["git", "-C", str(Path(triton.__file__).resolve().parents[2]), "rev-parse", "HEAD"], text=True,
    ).strip()
    revision = subprocess.check_output(
        ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"], text=True,
    ).strip()
    with TemporaryDirectory(prefix="flagmega-sm120-prefill-") as directory:
        result = run_benchmark(Path(directory), device, args.runs, args.check_only)
    result.update({
        "command": shlex.join([sys.executable, *sys.argv]), "target": TARGET,
        "unit": "ms", "prompt_len": 1024, "numerics": "pass",
        "boundary": "Sum of per-suite CUDA graph replay latencies times Qwen4 invocation counts",
        "reference": "Unrounded FP32 operator math and FP32 accumulation of rounded BF16 MMA operands",
        "mma_relative_l2_limit_vs_fp32": .005,
        "timing_baseline": None, "flagtree": flagtree, "flagmega": revision, "driver": driver,
        "gpu": props.name, "torch": str(torch.__version__), "triton": triton.__version__,
    })
    if args.runs_json:
        args.runs_json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
