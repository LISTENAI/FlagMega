# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile and profile a single Ascend QSA block with the decode artifact ABI."""

import argparse
import ast
from collections import defaultdict
from contextlib import ExitStack, closing
import csv
from decimal import Decimal
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import shlex
from statistics import median
import subprocess
import sys


TARGET = "ascend-910"
LAYOUT = ("seq", "head", "dim")
HEADS = 16
KV_HEADS = 2
DIM = 256
INDEX_HEADS = 4
INDEX_DIM = 128
ROTARY_DIM = 64
RATIO = 4
BUDGET = 2048
EPSILON = 1e-6
THETA = 1e7


def build_graph(blocks=16, *, cache_dtype="bfloat16"):
    from flagmega import ir
    from flagmega.evaluator import PagedAttentionStateConfig

    paged = PagedAttentionStateConfig(1, KV_HEADS, DIM, block_size=256, num_blocks=blocks,
                                      cache_dtype=ir.DType(cache_dtype))
    index = PagedAttentionStateConfig(1, 1, INDEX_DIM, block_size=256, num_blocks=blocks,
                                     cache_dtype=ir.DType.BFLOAT16)

    class Graph(ir.Module):
        def forward(self):
            def operand(name, shape, dtype="float32"):
                return self.input(name, ir.tensor_type(dtype, shape), id=name)

            qg = operand("qg", (1, HEADS, 2, DIM))
            k = operand("key", (1, KV_HEADS, DIM))
            v = operand("value", (1, KV_HEADS, DIM))
            iq = operand("index_query", (1, INDEX_HEADS, INDEX_DIM))
            ik = operand("index_key", (1, 1, INDEX_DIM))
            qw = operand("query_weight", (DIM,))
            kw = operand("key_weight", (DIM,))
            iw = operand("index_weight", (INDEX_DIM,))
            inorm = operand("index_key_norm", (INDEX_DIM,), "bfloat16")
            qb = operand("query_bias", (DIM,))
            kb = operand("key_bias", (DIM,))
            ib = operand("index_bias", (INDEX_DIM,))
            cos = operand("cos", (1, 1, ROTARY_DIM))
            sin = operand("sin", (1, 1, ROTARY_DIM))
            cache_input = self.input("cache", paged.ref_type, id="cache")
            cache = cache_input
            index_cache = self.input("index_cache", index.ref_type, id="index_cache")
            layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), 0)
            advance = ir.F.builtin.scalar_const(ir.tensor_type("bool", ()), True)
            stay = ir.F.builtin.scalar_const(ir.tensor_type("bool", ()), False)

            def norm_rope(x, weight, bias, name):
                stat = ir.F.nn.norm_stats(x, axis=-1, use_mean=False, name=f"{name}_stats")
                norm = ir.F.nn.norm_apply(x, stat, weight, bias, axis=-1, epsilon=EPSILON,
                                          use_mean=False, name=f"{name}_norm")
                return ir.F.nn.rope(norm, cos, sin, rotary_dim=ROTARY_DIM, name=f"{name}_rope")

            q, gate = (
                ir.F.tensors.reshape(ir.F.tensors.slice(qg, starts=(i,), ends=(i + 1,), axes=(2,)),
                                     (1, HEADS, DIM))
                for i in range(2)
            )
            q = ir.F.tensors.pack(norm_rope(q, qw, qb, "query"), 8, axis=-1)
            k_rot = norm_rope(k, kw, kb, "key")
            iq_rot = ir.F.tensors.cast(norm_rope(iq, iw, ib, "index"), "bfloat16")
            def update(x, ref, kind, flag, name, dtype):
                packed = ir.F.tensors.pack(ir.F.tensors.cast(x, dtype), 8, axis=-1)
                return ir.F.nn.update_paged_attention_kv_cache(
                    packed, ref, layer, flag, cache_kind=kind, layout=LAYOUT, name=name)

            index_updated = update(ik, index_cache, "key", advance, "index_update", "bfloat16")
            cache = update(k_rot, cache, "key", stay, "key_update", cache_dtype)
            cache = update(v, cache, "value", advance, "value_update", cache_dtype)
            indices = ir.F.nn.qsa_indexer(iq_rot, index_updated, layer, inorm, compress_ratio=RATIO,
                                         token_budget=BUDGET, rotary_dim=ROTARY_DIM,
                                         theta=THETA, epsilon=EPSILON, name="indices")
            attended = ir.F.nn.dsa_paged_attention(
                q, indices, cache, layer, scale=DIM**-0.5, layout=LAYOUT,
                hidden_size=HEADS * DIM, name="attended")
            result = ir.F.math.mul(ir.F.tensors.unpack(attended, axis=-1), ir.F.math.sigmoid(gate), name="gated")
            self.function("main", (qg, k, v, iq, ik, qw, kw, iw, inorm, qb, kb, ib, cos, sin,
                                   cache_input, index_cache), (result, indices))

    return Graph(dialect="high_level", stage="imported", entry="main").build(), paged, index


def command(log, *args):
    args = [str(arg) for arg in args]
    log.with_suffix(".command").write_text(shlex.join(args) + "\n")
    with log.open("w") as output, log.with_suffix(".stderr").open("w") as errors:
        completed = subprocess.run(args, stdout=output, stderr=errors)
    if completed.returncode == 30:
        raise SystemExit(30)
    if completed.returncode:
        raise RuntimeError(f"{shlex.join(args)} exited {completed.returncode}:\n"
                           f"{log.read_text()}\n{log.with_suffix('.stderr').read_text()}")


def build_artifact(directory, blocks=16, *, graph=None):
    from flagmega import ir

    directory.mkdir(parents=True, exist_ok=True)
    imported = directory / "imported.py"
    ir.emit_module(build_graph(blocks)[0] if graph is None else graph, imported)
    command(directory / "verify-imported.json", sys.executable, "-m", "flagmega", "verify", imported,
            "--expect-stage", "imported", "--expect-dialect", "high_level", "--json")
    artifact = directory / "artifact"
    command(directory / "compile.json", sys.executable, "-m", "flagmega", "resume", "--input", imported, "--output", artifact,
            "--target", TARGET, "--emit-executable", "--dump-stages", "none", "--json")
    command(directory / "verify-bufferized.json", sys.executable, "-m", "flagmega", "verify", artifact / "ir/final.py",
            "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir", "--json")
    command(directory / "verify-artifact.json", sys.executable, "-m", "flagmega", "artifact", "verify", artifact, "--json")
    return artifact


def fixture(position, *, blocks=16, seed=731, cache_dtype="bfloat16"):
    import torch
    from flagmega.evaluator import create_paged_attention_state

    graph, paged, index = build_graph(blocks, cache_dtype=cache_dtype)
    generator = torch.Generator().manual_seed(seed)

    def random(shape, scale=1.0):
        return torch.randn(shape, generator=generator) * scale

    def state(config):
        value = create_paged_attention_state(config)
        value.kv_caches.copy_(random(value.kv_caches.shape))
        value.block_table[0].copy_(torch.randperm(blocks, generator=generator))
        value.seq_lens.fill_(position)
        value.slot_mapping.fill_(-1)
        return value

    freq = (THETA ** (-torch.arange(0, ROTARY_DIM, 2, dtype=torch.float64) / ROTARY_DIM)).float()
    phase = (position * freq).repeat(2).view(1, 1, -1)
    values = {
        "qg": random((1, HEADS, 2, DIM)), "key": random((1, KV_HEADS, DIM)),
        "value": random((1, KV_HEADS, DIM)), "index_query": random((1, INDEX_HEADS, INDEX_DIM)),
        "index_key": random((1, 1, INDEX_DIM)), "query_weight": 1 + random((DIM,), 0.1),
        "key_weight": 1 + random((DIM,), 0.1), "index_weight": 1 + random((INDEX_DIM,), 0.1),
        "index_key_norm": random((INDEX_DIM,), 0.1).bfloat16(), "query_bias": random((DIM,), 0.05),
        "key_bias": random((DIM,), 0.05), "index_bias": random((INDEX_DIM,), 0.05),
        "cos": phase.cos(), "sin": phase.sin(), "cache": state(paged), "index_cache": state(index),
    }
    return graph, values


def reference(graph, values):
    from types import SimpleNamespace

    import torch
    from flagmega.ir.ops.nn.attention.qsa_indexer import QsaIndexer

    def norm_rope(x, weight, bias):
        norm = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPSILON)) * weight + bias
        a, b = norm[..., :ROTARY_DIM].chunk(2, dim=-1)
        rotated = norm[..., :ROTARY_DIM] * values["cos"] + torch.cat((-b, a), -1) * values["sin"]
        return torch.cat((rotated, norm[..., ROTARY_DIM:]), -1)

    q = norm_rope(values["qg"][:, :, 0], values["query_weight"], values["query_bias"])
    k = norm_rope(values["key"], values["key_weight"], values["key_bias"])
    iq = norm_rope(values["index_query"], values["index_weight"], values["index_bias"]).bfloat16()
    cache, index = values["cache"], values["index_cache"]
    position = cache.sequence_length
    dtype = cache.kv_caches.dtype
    cache.update(k.to(dtype), layer_id=0, cache_kind="key")
    cache.update(values["value"].to(dtype), layer_id=0, cache_kind="value", advance_sequence=True)
    index.update(values["index_key"].bfloat16(), layer_id=0, cache_kind="key", advance_sequence=True)
    indices = QsaIndexer.evaluate(graph.node_map["indices"], (iq, index, 0, values["index_key_norm"]),
                                 SimpleNamespace(torch=torch))
    selected = indices[0, (indices[0] >= 0) & (indices[0] <= position)].long()
    keys, vals = cache.gather(layer_id=0, length=position + 1)
    keys, vals = (item[selected].float().repeat_interleave(HEADS // KV_HEADS, 1) for item in (keys, vals))
    scores = torch.einsum("hd,thd->ht", q[0], keys) * DIM**-0.5
    result = torch.einsum("ht,thd->hd", scores.softmax(1), vals)[None]
    return result * values["qg"][:, :, 1].sigmoid(), indices


def prepare(artifact, values):
    import torch
    from flagmega.runtime import load

    runtime = load(artifact, device="npu:0")
    operands = {}
    for name, value in values.items():
        if name in ("cache", "index_cache"):
            for field in ("kv_caches", "query_start_loc", "seq_lens", "slot_mapping", "block_table"):
                operands[f"{name}.{field}"] = getattr(value, field).to("npu:0")
        else:
            operands[name] = value.to("npu:0")
    result = torch.empty((1, HEADS, DIM), device="npu:0")
    indices = torch.empty((1, BUDGET + RATIO - 1), dtype=torch.int32, device="npu:0")
    outputs = iter((result, indices))
    args = tuple(next(outputs) if item["role"] == "result" else operands[item["buffer"]]
                 for item in runtime.prepare_arguments)
    runtime.prepare(*args)
    return runtime, args, operands, (result, indices)


def capture(runtime, args, operands, position, *, index_position=None):
    import torch

    index_position = position if index_position is None else index_position

    def step():
        operands["cache.seq_lens"].fill_(position)
        operands["index_cache.seq_lens"].fill_(index_position)
        runtime.run_into(*args)

    step()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        step()
    return graph


def check_numerics(artifact, positions, *, blocks=16, seed=731, ties=False, index_position=None,
                   cache_dtype="bfloat16"):
    import torch
    import torch_npu  # noqa: F401

    records = []
    for position in positions:
        model, values = fixture(position, blocks=blocks, seed=seed, cache_dtype=cache_dtype)
        index_pos = position if index_position is None else index_position
        values["index_cache"].seq_lens.fill_(index_pos)
        if ties:
            values["index_weight"].zero_()
            values["index_bias"].zero_()
        runtime, args, operands, outputs = prepare(artifact, values)
        with closing(runtime):
            graph = capture(runtime, args, operands, position, index_position=index_pos)
            graph.replay()
            torch.npu.synchronize()
            expected, indices = reference(model, values)
            actual, actual_indices = (item.cpu() for item in outputs)
            error = (actual - expected).abs().max().item()
            exact = torch.equal(actual_indices, indices)
            same_set = torch.equal(actual_indices.sort().values, indices.sort().values)
            print(f"position={position} max_abs_err={error} topk_exact={exact} topk_same_set={same_set}",
                  flush=True)
            if index_pos < BUDGET or ties:
                torch.testing.assert_close(actual_indices, indices, rtol=0, atol=0)
            else:
                torch.testing.assert_close(actual_indices.sort().values, indices.sort().values, rtol=0, atol=0)
            torch.testing.assert_close(actual, expected, rtol=0, atol=5e-4)
            records.append({"pos": position, "max_abs_err": error, "topk_exact": exact,
                            "topk_same_set": same_set, "ties": ties})
    return records


BOUNDARY = "sum of FlagMega device kernel task times per single-layer decode NPUGraph, batch one"
CASES = (("candidate_p128", 160, 12), ("candidate_p2048", 2047, 13), ("baseline_p128", 160, 12))


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def profile_worker(candidate, baseline):
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    with ExitStack() as contexts:
        graphs = []
        for name, position, iterations in CASES:
            _, values = fixture(position)
            runtime, args, operands, outputs = prepare(baseline if name.startswith("baseline") else candidate, values)
            contexts.enter_context(closing(runtime))
            graph = capture(runtime, args, operands, position)
            # Keep the captured tensors and graph handles live until all replays finish.
            graphs.append((graph, args, operands, outputs, iterations))
        for graph, _, _, _, iterations in graphs:
            for _ in range(iterations + 1):
                graph.replay()
            torch.npu.synchronize()

def entry_symbols(artifact):
    codegen = json.loads((artifact / "artifact.json").read_text())["codegen"]
    return [kernel.get("entry_symbol", kernel["symbol"]) for kernel in codegen["kernels"]]


def read_profile(directory, candidate, baseline):
    profiles = list(directory.glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv"))
    if len(profiles) != 1:
        raise RuntimeError(f"Expected one device task CSV in {directory}, got {profiles}.")
    schedules = {
        name: (entry_symbols(baseline if name.startswith("baseline") else candidate), iterations)
        for name, _, iterations in CASES
    }
    known = {symbol for symbols, _ in schedules.values() for symbol in symbols}
    graphs = defaultdict(list)
    with profiles[0].open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["Model ID"] != "4294967295" and row["Op Name"] in known:
                graphs[row["Device_id"], row["Model ID"]].append(row)
    if len(graphs) != len(schedules) or len({device for device, _ in graphs}) != 1:
        raise RuntimeError(f"Unexpected graph coverage in {profiles[0]}: {list(graphs)}")
    results, kernels = {}, {}
    for rows in graphs.values():
        rows.sort(key=lambda row: Decimal(row["Task Start Time(us)"]))
        names = [row["Op Name"] for row in rows]
        matches = [name for name, (symbols, iterations) in schedules.items() if names == symbols * (iterations + 1)]
        if len(matches) != 1:
            raise RuntimeError(f"Unexpected FlagMega task sequence in {profiles[0]}: {names[:len(known)]}")
        name, = matches
        symbols, iterations = schedules[name]
        measured_rows = rows[len(symbols):]
        durations = [float(row["Task Duration(us)"]) for row in measured_rows]
        if not all(math.isfinite(value) and value > 0 for value in durations):
            raise RuntimeError(f"Invalid task duration in {profiles[0]}.")
        results[name] = math.fsum(durations) / (iterations * 1000)
        kernels[name] = {
            symbol: {
                "mean_us": math.fsum(durations[i::len(symbols)]) / iterations,
                "task_types": sorted({row["Task Type"] for row in measured_rows[i::len(symbols)]}),
            }
            for i, symbol in enumerate(symbols)
        }
    if results.keys() != schedules.keys():
        raise RuntimeError(f"Missing profile cases in {profiles[0]}.")
    return results, kernels, profiles[0], int(next(iter(graphs))[0])


def environment():
    import torch
    import torch_npu

    driver = subprocess.check_output(["npu-smi", "info"], text=True)
    build = version("flagtree")
    return {
        "gpu": torch.npu.get_device_name(0),
        "device": "npu:0",
        "ascend_rt_visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "driver": next(line.strip() for line in driver.splitlines() if "npu-smi" in line),
        "architecture": "c220",
        "cann": "9.0.1",
        "pytorch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "flagtree": build,
        "flagtree_revision": build.partition(".git")[2],
        "flagtree_build": "installed Ascend CANN 9.0.1 wheel",
        "flagmega_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }


def benchmark(evidence, output, baseline, *, probe=None):
    candidate = build_artifact(evidence / "candidate")
    command(evidence / "verify-baseline.json", sys.executable, "-m", "flagmega", "artifact", "verify", baseline, "--json")
    numerics = {
        "candidate": check_numerics(candidate, (160, 2047, 3072)),
        "baseline_p128": check_numerics(baseline, (160,)),
    }
    write_json(evidence / "numerics.json", numerics)
    env = environment()
    if env["gpu"] != "Ascend910_9382":
        raise RuntimeError(f"Expected Ascend910_9382, found {env['gpu']}.")

    codegen = json.loads((candidate / "artifact.json").read_text())["codegen"]
    cache_calls = {call["call"] for call in codegen["runtime_binding"]["call_abi"]["kernel_calls"]
                   if call["family"] == "update_paged_attention_kv_cache"}
    cache_entries = {entry["entry_symbol"] for entry in codegen["kernels"] if cache_calls.intersection(entry["calls"])}
    partial, = (symbol for symbol in entry_symbols(candidate) if symbol.endswith("_gqa_split_kv_0_partial"))
    if len(cache_entries) != 3:
        raise RuntimeError(f"Expected three cache update entries, found {len(cache_entries)}.")

    timings = {name: [] for name, _, _ in CASES}
    records = []
    for run in range(1, 4):
        directory = evidence / f"run-{run}"
        directory.mkdir(exist_ok=True)
        command(directory / "msprof.log", "msprof", f"--output={directory}", "--task-time=on", "--ai-core=on",
                sys.executable, Path(__file__).resolve(), "--worker", candidate, baseline)
        measurements, kernels, profile, device = read_profile(directory, candidate, baseline)
        if env.setdefault("profiler_device_id", device) != device:
            raise RuntimeError("Device changed between profiler runs.")
        for case in ("candidate_p128", "candidate_p2048"):
            if kernels[case][partial]["task_types"] != ["MIX_AIC"]:
                raise RuntimeError(f"{case} did not launch MIX_AIC in {profile}.")
            for symbol in sorted(cache_entries):
                if kernels[case][symbol]["mean_us"] >= 5:
                    raise RuntimeError(f"{case} {symbol} exceeded the cache update budget in {profile}.")
        records.append({"op_summary": str(profile), "command": (directory / "msprof.command").read_text().strip(),
                        "measurements_ms": measurements, "kernels": kernels})
        for name, value in measurements.items():
            timings[name].append(value)

    runs = timings["candidate_p128"]
    probe_records = [] if probe is None else [
        ast.literal_eval(line) for line in probe.read_text().splitlines() if line.startswith("{'block_s':")
    ]
    write_json(output / "runs.json", {
        "runs": runs, "runs_ms": runs, "unit": "ms", "environment": env, "target": TARGET,
        "boundary": BOUNDARY, "positions": {name: pos for name, pos, _ in CASES},
        "p2048_runs_ms": timings["candidate_p2048"], "baseline_p128_runs_ms": timings["baseline_p128"],
        "profiles": records, "numerics": numerics, "standalone_attention_probe": probe_records,
        "profile_entries": {"attention_partial": partial, "cache_updates": sorted(cache_entries)},
    })
    result = {
        "status": "succeeded", "numerics": "pass", "runs_file": "runs.json", "median_ms": median(runs),
        "p2048_median_ms": median(timings["candidate_p2048"]),
        "baseline_p128_ms": median(timings["baseline_p128"]),
        "target": TARGET, "boundary": BOUNDARY, "artifact": str(candidate), "baseline_artifact": str(baseline),
        "notes": {"p128_position": 160, "p2048_position": 2047, "indexer_large_position": 3072,
                  "attention_schedule": "MIX_AIC split-KV with 64-token prefix tiles and 32-token sparse tiles",
                  "probe": str(probe) if probe else None,
                  "qsa_parity": "exact selected membership above budget; exact order in the short pass-through",
                  "baseline": "unfused standalone block compiled before changes"},
        "files": [
            "docs/reference/stages.md",
            "src/flagmega/passes/graph/attention/form_dsa_attention.py",
            "src/flagmega/targets/ascend/c220/target.py",
            "src/flagmega/targets/ascend/machine.py",
            "src/flagmega/codegen/triton/catalogs/attention/dsa_paged_attention.py",
            "src/flagmega/ir/ops/nn/attention/head_window.py",
            "src/flagmega/ir/ops/nn/attention/rms_norm_rope.py",
            "src/flagmega/ir/ops/nn/attention/dsa_paged_attention.py",
            "src/flagmega/ir/ops/nn/attention/dsa_paged_attention_gated.py",
            "src/flagmega/ir/ops/nn/attention/qsa_indexer.py",
            "src/flagmega/codegen/triton/implementation.py",
            "src/flagmega/codegen/triton/programs/execution_programs.py",
            "src/flagmega/codegen/triton/programs/kernel_programs.py",
            "src/flagmega/codegen/triton/kernel_call_renderers.py",
            "src/flagmega/codegen/triton/kernels/attention/rms_norm_rope/_function.py.jinja",
            "src/flagmega/codegen/triton/kernels/attention/rms_norm_rope/platforms/ascend/c220/decode.py.jinja",
            "src/flagmega/codegen/triton/kernels/attention/dsa_paged_attention/platforms/ascend/c220/gqa_split_kv.py.jinja",
            "src/flagmega/codegen/triton/kernels/attention/qsa_indexer/decode.py.jinja",
            "src/flagmega/codegen/triton/kernels/attention/qsa_indexer/platforms/ascend/c220/decode_phased.py.jinja",
            "src/flagmega/codegen/triton/kernels/attention/update_paged_attention_kv_cache/_function.py.jinja",
            "tests/codegen/triton/kernels/test_ascend_qsa_attention.py",
            str(Path(__file__).resolve().relative_to(Path.cwd())),
        ],
    }
    write_json(output / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, help="Directory for artifacts and profiler evidence.")
    parser.add_argument("--output", type=Path, help="Directory for result.json and runs.json.")
    parser.add_argument("--baseline", type=Path, help="Verified unfused build of the same block.")
    parser.add_argument("--probe-log", type=Path)
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--worker", type=Path, nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        profile_worker(*args.worker)
        return
    if args.evidence is None:
        parser.error("--evidence is required.")
    if args.build_only:
        print(build_artifact(args.evidence.resolve()))
        return
    if args.output is None or args.baseline is None:
        parser.error("--output and --baseline are required for paired profiling.")
    print(json.dumps(benchmark(args.evidence.resolve(), args.output.resolve(), args.baseline.resolve(),
                               probe=args.probe_log), indent=2))


if __name__ == "__main__":
    main()
