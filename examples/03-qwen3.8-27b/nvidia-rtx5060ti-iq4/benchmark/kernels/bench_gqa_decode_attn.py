# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate and time one CUDA graph replay of the SM120 GQA decode layers."""

import argparse
from dataclasses import asdict
from itertools import product
import json
import math
from pathlib import Path
import re
import shlex
from statistics import median
import subprocess
import sys
from types import SimpleNamespace

import torch
import triton
from triton.runtime.errors import OutOfResources

from flagmega.runtime.backends.triton.kernels.nvidia.sm120.gqa_decode import DEFAULT_CONFIG, DecodeConfig, launch_decode_layer
from flagmega.ir import tensor_type
from flagmega.ir.ops.nn.norm.norm_common import norm_apply_value, norm_stats_value
from flagmega.runtime.states.paged_attention import PagedAttentionState
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from flagmega.ir.ops.nn.attention.paged_attention import paged_attention_scalar_value
from flagmega.ir.ops.nn.attention.rope import RoPE


class Workload:
    def __init__(self, seq_len, layers, dtype):
        self.pos = seq_len - 1
        self.layers = layers
        self.dtype = dtype
        self.head_dim = 256
        self.block_size = 256
        self.pages = 16
        self.active_pages = (seq_len + self.block_size - 1) // self.block_size
        # Scramble physical order, including the second logical page at seq_len=300.
        self.physical_pages = (3, 1, 0, 2, *range(4, self.pages))
        self.table = torch.tensor([self.physical_pages], device="cuda", dtype=torch.int32)
        self.seq_lens = torch.full((1,), self.pos, device="cuda", dtype=torch.int32)
        self.slot_mapping = torch.full((1,), -1, device="cuda", dtype=torch.int64)
        rng = torch.Generator(device="cuda").manual_seed(104729)

        def rand(shape, std=0.5, mean=0.0, dtype=dtype):
            values = torch.randn(shape, device="cuda", dtype=torch.float32, generator=rng)
            return (values * std + mean).to(dtype)

        self.cache = torch.empty((self.pages, 16, 2, self.block_size, 4, self.head_dim),
                                 device="cuda", dtype=dtype)
        for page in self.physical_pages[:self.active_pages]:
            self.cache[page] = rand(self.cache.shape[1:])
        freqs = 10000000.0 ** (-torch.arange(32, device="cuda", dtype=torch.float32) / 32)
        angles = (self.pos * freqs).repeat(2)
        self.cosine = angles.cos()
        self.sine = angles.sin()

        self.q = rand((layers, 1, 24, self.head_dim))
        self.gate = rand(self.q.shape)
        self.k = rand((layers, 1, 4, self.head_dim))
        self.v = rand(self.k.shape)
        self.q_weight = rand((layers, self.head_dim), 0.2, 1.0, torch.float32)
        self.k_weight = rand(self.q_weight.shape, 0.2, 1.0, torch.float32)
        self.out = torch.empty_like(self.q)
        self.q_workspace = torch.empty_like(self.q)

    def reset(self):
        self.seq_lens.fill_(self.pos)

    def launch(self, config):
        kernels = []
        for i in range(self.layers):
            kernels.extend(launch_decode_layer(
                self.q[i], self.gate[i], self.k[i], self.v[i], self.q_weight[i],
                self.k_weight[i], self.cosine, self.sine, self.cache, self.seq_lens,
                self.slot_mapping, self.table, self.out[i], i,
                round_intermediates=self.dtype == torch.bfloat16,
                advance_sequence=i == self.layers - 1, config=config, q_workspace=self.q_workspace[i],
            ))
        return kernels

    def cache_rows(self):
        logical_page, offset = divmod(self.pos, self.block_size)
        return self.cache[self.physical_pages[logical_page], :self.layers, :, offset]


def reference(work):
    """Use FlagMega's BF16 IR evaluator and an FP32 dense PyTorch reference."""
    bf16 = work.dtype == torch.bfloat16
    bias = torch.zeros((), device="cuda", dtype=torch.float32)
    rows = []
    outputs = []
    if bf16:
        config = PagedAttentionStateConfig(
            work.cache.shape[1], 4, work.head_dim, block_size=work.block_size, num_blocks=work.pages,
        )
        packed = torch.empty(config.storage_shape, device="cuda", dtype=work.dtype)
        for page in work.physical_pages[:work.active_pages]:
            packed[page].copy_(work.cache[page].reshape_as(packed[page]))
        state = PagedAttentionState(
            packed, torch.tensor([0, 1], device="cuda", dtype=torch.int32), work.seq_lens.clone(),
            work.slot_mapping.clone(), work.table, config,
        )
        query_type = tensor_type("bfloat16", (1, 24, work.head_dim))
        context = SimpleNamespace(torch=torch)
    else:
        head_to_kv = torch.arange(24, device="cuda") // 6

    def norm_rope(value, weight):
        stats = norm_stats_value(value, axis=-1, use_mean=False)
        norm = norm_apply_value(value, stats, weight, bias, axis=-1, epsilon=1e-6, use_mean=False)
        return RoPE.apply_rotary(norm, work.cosine, work.sine, 64, torch)

    for i in range(work.layers):
        q = norm_rope(work.q[i], work.q_weight[i])
        key = norm_rope(work.k[i], work.k_weight[i])
        value = work.v[i]
        if bf16:
            state.append(key, value, layer_id=i, advance_sequence=i == work.layers - 1)
            attn = paged_attention_scalar_value(
                q, query_type, state, i, scale=0.0625, layout=("seq", "head", "dim"), context=context,
            )
        else:
            pages = work.cache[list(work.physical_pages[:work.active_pages]), i]
            past = pages.transpose(1, 0).reshape(2, -1, 4, work.head_dim)[:, :work.pos]
            keys = torch.cat((past[0], key))[:, head_to_kv]
            values = torch.cat((past[1], value))[:, head_to_kv]
            scores = (q * keys).sum(-1) * 0.0625
            attn = (scores.softmax(0)[..., None] * values).sum(0, keepdim=True)
        sigmoid = work.gate[i].float().sigmoid().to(work.dtype)
        outputs.append((attn.float() * sigmoid.float()).to(work.dtype))
        rows.append(torch.cat((key, value)))
    return torch.stack(outputs), torch.stack(rows)


def compare(work, expected):
    if (work.seq_lens.item(), work.slot_mapping.item()) != (work.pos + 1, work.pos):
        raise ValueError(f"wrong seq_lens/slot_mapping at seq_len={work.pos + 1}")

    def metrics(actual, wanted, label):
        actual = actual.double().flatten(1)
        wanted = wanted.double().flatten(1)
        abs_err = (actual - wanted).abs().amax(dim=1)
        peak = torch.maximum(actual.abs().amax(dim=1), wanted.abs().amax(dim=1))
        norms = actual.norm(dim=1) * wanted.norm(dim=1)
        cosine = ((actual * wanted).sum(dim=1) / norms).clamp(-1.0, 1.0)
        relative = abs_err / peak
        finite = actual.isfinite().all(dim=1) & wanted.isfinite().all(dim=1)
        valid = finite & (norms > 0)
        if work.dtype == torch.float32:
            passes = valid & (cosine > 0.999999) & (abs_err <= 1e-5)
        else:
            # Same peak-relative definition as the llama.cpp operator suite.
            passes = valid & (cosine > 0.9999) & (relative <= 1e-2)
        if not passes.all().item():
            i = int((~passes).nonzero()[0].item())
            raise ValueError(
                f"seq_len={work.pos + 1} {work.dtype} {label} layer {i}: finite={finite[i].item()}, "
                f"cosine={cosine[i].item()}, abs_err={abs_err[i].item()}, rel_err={relative[i].item()}"
            )
        return {"cosine": cosine.min().item(),
                "max_abs_diff": abs_err.max().item(),
                "max_rel_err": relative.max().item()}

    outputs, cache_rows = expected
    actual_rows = work.cache_rows()
    return {
        "output": metrics(work.out, outputs, "output"),
        "k": metrics(actual_rows[:, 0], cache_rows[:, 0], "K"),
        "v": metrics(actual_rows[:, 1], cache_rows[:, 1], "V"),
    }


def loop_barriers(ptx):
    labels = {m[1]: m.start() for m in re.finditer(r"(?m)^\s*(\$\w+):", ptx)}
    back_edges = [
        (labels[m[1]], m.start()) for m in re.finditer(r"\bbra(?:\.uni)?\s+(\$\w+);", ptx)
        if labels[m[1]] < m.start()
    ]
    return sum(
        any(start <= m.start() < end for start, end in back_edges)
        for m in re.finditer(r"\b(?:bar|barrier)\.sync\b", ptx)
    )


def audit_kernels(kernels):
    audited = {}
    seen = set()
    for kernel in kernels:
        name = kernel.name
        if kernel in seen:
            continue
        seen.add(kernel)
        if not name.startswith("flagmega_main_"):
            raise ValueError(f"unexpected kernel symbol {name}")
        ptx = kernel.asm["ptx"]
        ttgir = kernel.asm["ttgir"]
        # Match MLIR loop bodies by indentation. A loop's opening line holds
        # both its iter_args and its region delimiter.
        bodies = re.findall(
            r"(?ms)^( +)(?:%[^\n=]+ = )?scf\.(?:for|while)\b[^\n]*\{\n(.*?)^\1\}",
            ttgir,
        )
        if "attn" in name and not bodies:
            raise ValueError(f"could not locate the KV loop in {name}")
        converts = sum(body.count("ttg.convert_layout") for _, body in bodies)
        lmem_declarations = len(re.findall(r"(?m)^\s*\.local\s", ptx))
        data = {
            "n_regs": kernel.n_regs,
            "n_spills": kernel.n_spills,
            # FlagTree's CUDA loader reports local memory in 4-byte words.
            "lmem_bytes": kernel.n_spills * 4,
            "shared_bytes": kernel.metadata.shared,
            "local_memory_declarations": lmem_declarations,
            "hot_loop_convert_layout": converts,
            "hot_loop_cta_barriers": loop_barriers(ptx),
        }
        previous = audited.setdefault(name, data)
        if previous != data:
            raise ValueError(f"unexpected per-layer resource variation in {name}: {previous}, {data}")
        if kernel.n_spills != 0 or lmem_declarations or converts or data["hot_loop_cta_barriers"]:
            raise ValueError(f"{name} resource gate: {data}")
    return audited


def validate(config, work, expected, *, report=False):
    work.reset()
    work.slot_mapping.fill_(-1)
    work.out.fill_(float("nan"))
    work.cache_rows().fill_(float("nan"))
    kernels = work.launch(config)
    measurements = compare(work, expected)
    audit = audit_kernels(kernels)
    if report:
        print(f"gate {config.variant} {work.dtype} seq_len={work.pos + 1} tensors={work.layers * 3} "
              f"slot_mapping={work.pos} seq_lens={work.pos + 1}: {json.dumps(measurements)}", flush=True)
    return audit


def gate_workloads(layers):
    yield "fp32", Workload(96, layers, torch.float32)
    yield "bf16", Workload(96, layers, torch.bfloat16)
    for seq_len in (1, 32, 160, 300):
        yield f"seq_len_{seq_len}", Workload(seq_len, 2, torch.bfloat16)


def numerical_gates(config, layers=16):
    return {
        name: validate(config, work, reference(work), report=True)
        for name, work in gate_workloads(layers)
    }


def capture(work, config, stream):
    graph = torch.cuda.CUDAGraph()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        work.reset()
        work.launch(config)
    stream.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        work.launch(config)
    return graph


def time_replays(work, graph, stream, runs):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(stream):
        for _ in range(runs):
            for _ in range(3):
                work.reset()
                graph.replay()
            work.reset()
            begin.record()
            graph.replay()
            end.record()
            end.synchronize()
            yield begin.elapsed_time(end)


def sweep(work, stream, path):
    validation = [(name, gate, reference(gate)) for name, gate in gate_workloads(work.layers)]
    # The BF16 specialization is the one being timed. Reject it first if
    # the geometry fails the numerical or resource gate.
    validation[0], validation[1] = validation[1], validation[0]
    if work.pos != 95:
        validation.append(("benchmark", work, reference(work)))
    configs = product(("1launch", "2launch"), (4, 8, 16), (4, 8), (1, 2, 3),
                      (False, True), (None, 64, 96, 128))
    qualified = []
    with path.open("w") as log:
        for variant, tile, warps, stages, early_v, maxnreg in configs:
            config = DecodeConfig(tile, warps, stages, early_v, maxnreg, variant=variant)
            entry = {"config": asdict(config), "runs": []}
            try:
                entry["audit"] = {}
                for name, gate_work, expected in validation:
                    entry["audit"][name] = validate(config, gate_work, expected)
                graph = capture(work, config, stream)
                for ms in time_replays(work, graph, stream, 3):
                    entry["runs"].append(ms)
                qualified.append((median(entry["runs"]), entry))
            except (ValueError, OutOfResources, triton.CompilationError) as exc:
                entry["error"] = str(exc)
            log.write(json.dumps(entry) + "\n")
            log.flush()
    for variant in ("1launch", "2launch"):
        winner = min((x for x in qualified if x[1]["config"]["variant"] == variant),
                     key=lambda x: x[0], default=None)
        print(f"sweep winner {variant}: {json.dumps(winner)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--layers", type=int, default=16)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--runs-json", type=Path)
    parser.add_argument("--sweep", type=Path, metavar="SWEEP_JSONL")
    args = parser.parse_args()
    if args.runs < 2 or not 1 <= args.seq_len <= 4096 or not 1 <= args.layers <= 16:
        parser.error("expected at least two runs, seq_len in [1, 4096], and layers in [1, 16]")
    if (args.runs_json is None) == (args.sweep is None):
        parser.error("provide exactly one of --sweep or --runs-json")
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("the benchmark requires the leased SM120 GPU")

    work = Workload(args.seq_len, args.layers, torch.bfloat16)
    stream = torch.cuda.Stream()
    if args.sweep:
        sweep(work, stream, args.sweep)
        return
    print(f"default config: {json.dumps(asdict(DEFAULT_CONFIG))}", flush=True)
    audits = numerical_gates(DEFAULT_CONFIG, args.layers)
    print(f"kernel audits: {json.dumps(audits)}", flush=True)
    graph = capture(work, DEFAULT_CONFIG, stream)
    props = torch.cuda.get_device_properties(0)
    gpu, driver = subprocess.check_output(
        ["nvidia-smi", "-i", f"GPU-{props.uuid}", "--query-gpu=name,driver_version",
         "--format=csv,noheader"], text=True,
    ).strip().split(", ")
    flagtree = subprocess.check_output(
        ["git", "-C", str(Path(triton.__file__).resolve().parents[2]), "rev-parse", "HEAD"], text=True,
    ).strip()
    result = {
        "command": shlex.join([sys.executable, *sys.argv]),
        "runs": [],
        "unit": "ms",
        "environment": {"gpu": gpu, "driver": driver, "torch": torch.__version__, "flagtree": flagtree},
    }
    for i, ms in enumerate(time_replays(work, graph, stream, args.runs), 1):
        print(f"run {i}: {ms} ms", flush=True)
        result["runs"].append(ms)
        args.runs_json.write_text(json.dumps(result, indent=2) + "\n")
        if not math.isfinite(ms) or ms <= 0:
            raise ValueError(f"invalid CUDA event duration {ms}")


if __name__ == "__main__":
    main()
