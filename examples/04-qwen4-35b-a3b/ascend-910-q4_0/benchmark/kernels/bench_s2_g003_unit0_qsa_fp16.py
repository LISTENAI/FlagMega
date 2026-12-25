# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify and profile C220 QSA selection and gated sparse decode attention."""

import argparse
from collections import defaultdict
from contextlib import ExitStack, closing
import csv
from decimal import Decimal
from importlib.metadata import version
import json
from math import fsum
import os
from pathlib import Path
import shlex
from statistics import median
import subprocess
import sys
from types import SimpleNamespace


TARGET = "ascend-910"
DEVICE = "npu:0"
POSITION_CASES = (160, 2080, 4096)
HEADS = 16
KV_HEADS = 2
DIM = 256
INDEX_HEADS = 4
INDEX_DIM = 128
RATIO = 4
BUDGET = 2048
# Leave one extra page beyond the model's 16 pages for the pos=4096 probe.
PAGES = 17
LAYER = 3
BOUNDARY = "sum of QSA and gated attention device task times per batch-one NPUGraph replay"
LIMITS_MS = {160: 0.15, 2080: 0.40}
QSA_LIMIT_MS = 0.04


def build_graph(cache_dtype):
    from flagmega import ir
    from flagmega.evaluator import PagedAttentionStateConfig
    from flagmega.ir.ops.nn.attention.dsa_paged_attention_gated import DsaPagedAttentionGated
    from flagmega.ir.ops.nn.attention.qsa_indexer import QsaIndexer

    cache = PagedAttentionStateConfig(10, KV_HEADS, DIM, block_size=256, num_blocks=PAGES,
                                     cache_dtype=ir.DType(cache_dtype))
    index = PagedAttentionStateConfig(10, 1, INDEX_DIM, block_size=256, num_blocks=PAGES,
                                     cache_dtype=ir.DType.BFLOAT16)

    class Decode(ir.Module):
        def forward(self):
            def tensor(name, dtype, shape):
                return self.input(name, ir.tensor_type(dtype, shape), id=name)

            query = tensor("query", "float32", (1, HEADS, DIM))
            gate = tensor("gate", "float32", (1, HEADS, DIM))
            index_query = tensor("index_query", "bfloat16", (1, INDEX_HEADS, INDEX_DIM))
            norm = tensor("norm", "bfloat16", (INDEX_DIM,))
            kv = self.input("kv", cache.ref_type, id="kv")
            index_kv = self.input("index_kv", index.ref_type, id="index_kv")
            layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), LAYER)
            indices = QsaIndexer.construct(
                index_query, index_kv, layer, norm, compress_ratio=RATIO, token_budget=BUDGET,
                rotary_dim=64, theta=1e7, epsilon=1e-6, selection_order="index", name="indices",
            )
            attended = DsaPagedAttentionGated.construct(
                query, indices, kv, layer, gate, layout=("seq", "head", "dim"), scale=DIM**-0.5,
                hidden_size=HEADS * DIM, prefix_topk=True, name="attended",
            )
            self.function("main", (query, gate, index_query, norm, kv, index_kv), (attended, indices))

    graph = Decode(dialect="high_level", stage="imported", entry="main").build()
    return graph, cache, index


def command(log, *args):
    args = [str(arg) for arg in args]
    log.with_suffix(".command").write_text(shlex.join(args) + "\n")
    with log.open("w") as output, log.with_suffix(".stderr").open("w") as errors:
        completed = subprocess.run(args, stdout=output, stderr=errors)
    if completed.returncode == 30:
        raise SystemExit(30)
    if completed.returncode:
        raise RuntimeError(f"{shlex.join(args)} exited {completed.returncode}\n"
                           f"{log.read_text()}\n{log.with_suffix('.stderr').read_text()}")


def build_artifact(directory, cache_dtype):
    directory.mkdir(parents=True, exist_ok=True)
    imported = directory / "imported.py"
    artifact = directory / "artifact"
    # These lowered semantic attributes are available on the op builders.
    imported.write_text(
        "from runpy import run_path\n"
        "FLAGMEGA_IR_VERSION = 1\nDIALECT = 'high_level'\nSTAGE = 'imported'\n"
        f"MODULE = run_path({str(Path(__file__).resolve())!r})['build_graph']({cache_dtype!r})[0]\n"
    )
    cli = (sys.executable, "-m", "flagmega")
    command(directory / "verify-imported.json", *cli, "verify", imported,
            "--expect-stage", "imported", "--expect-dialect", "high_level", "--json")
    command(directory / "compile.json", *cli, "resume", "--input", imported, "--output", artifact,
            "--target", TARGET, "--emit-executable", "--dump-stages", "none", "--json")
    command(directory / "verify-bufferized.json", *cli, "verify", artifact / "ir/final.py",
            "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir", "--json")
    command(directory / "verify-artifact.json", *cli, "artifact", "verify", artifact, "--json")
    return artifact


def fixture(position, cache_dtype, *, ties=False, seed=731):
    import torch
    from flagmega.evaluator import create_paged_attention_state

    graph, cache_config, index_config = build_graph(cache_dtype)
    generator = torch.Generator().manual_seed(seed)

    def random(shape):
        return torch.randn(shape, generator=generator)

    def state(config):
        value = create_paged_attention_state(config)
        layer = value.kv_caches[:, LAYER]
        layer.copy_(random(layer.shape))
        value.block_table[0].copy_(torch.randperm(PAGES, generator=generator))
        value.seq_lens.fill_(position + 1)
        value.slot_mapping.fill_(position)
        return value

    index_query = random((1, INDEX_HEADS, INDEX_DIM)).bfloat16()
    if ties:
        index_query.zero_()
    return graph, {
        "query": random((1, HEADS, DIM)), "gate": random((1, HEADS, DIM)),
        "index_query": index_query, "norm": (random((INDEX_DIM,)) * 0.1).bfloat16(),
        "kv": state(cache_config), "index_kv": state(index_config),
    }


def reference(graph, values):
    import torch
    from flagmega.ir.ops.nn.attention.qsa_indexer import QsaIndexer

    index = values["index_kv"]
    node = next(node for node in graph.nodes if node.op == "nn.qsa_indexer")
    indices = QsaIndexer.evaluate(node, (values["index_query"], index, LAYER, values["norm"]),
                                  SimpleNamespace(torch=torch))
    cache = values["kv"]
    tokens = indices[0, indices[0] >= 0].long()
    keys, vals = cache.gather(layer_id=LAYER, length=cache.sequence_length)
    keys, vals = (item[tokens].float().repeat_interleave(HEADS // KV_HEADS, 1) for item in (keys, vals))
    logits = torch.einsum("hd,thd->ht", values["query"][0], keys) * DIM**-0.5
    result = torch.einsum("ht,thd->hd", logits.softmax(1), vals)[None]
    return result * values["gate"].sigmoid(), indices


def capture(runtime, values):
    import torch

    operands = {}
    for name, value in values.items():
        if name in ("kv", "index_kv"):
            for field in ("kv_caches", "query_start_loc", "seq_lens", "slot_mapping", "block_table"):
                operands[f"{name}.{field}"] = getattr(value, field).to(DEVICE)
        else:
            operands[name] = value.to(DEVICE)
    result = torch.empty((1, HEADS, DIM), device=DEVICE)
    indices = torch.empty((1, BUDGET + RATIO - 1), dtype=torch.int32, device=DEVICE)
    outputs = iter((result, indices))
    args = tuple(next(outputs) if item["role"] == "result" else operands[item["buffer"]]
                 for item in runtime.prepare_arguments)
    runtime.prepare(*args)
    runtime.run_into(*args)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        runtime.run_into(*args)
    return graph, args, result, indices


def check_numerics(artifact, cache_dtype, positions, *, ties=False, seed=731):
    import torch
    import torch_npu  # noqa: F401
    from flagmega.runtime import load

    records = []
    with closing(load(artifact, device=DEVICE)) as runtime:
        for position in positions:
            model, values = fixture(position, cache_dtype, ties=ties, seed=seed)
            expected, expected_indices = reference(model, values)
            graph, args, result, indices = capture(runtime, values)
            graph.replay()
            torch.npu.synchronize()
            actual = result.cpu()
            torch.testing.assert_close(indices.cpu(), expected_indices, rtol=0, atol=0)
            torch.testing.assert_close(actual, expected, rtol=0, atol=5e-4)
            record = {"position": position, "cache_dtype": cache_dtype, "ties": ties, "seed": seed,
                      "max_abs_err": (actual - expected).abs().max().item(), "indices_exact": True}
            records.append(record)
            print(json.dumps(record), flush=True)
    return records


def entry_symbols(artifact):
    kernels = json.loads((artifact / "artifact.json").read_text())["codegen"]["kernels"]
    return [kernel["entry_symbol"] for kernel in kernels]


def profile_cases(candidate, baseline):
    for label, artifact in (("baseline", baseline), ("candidate", candidate)):
        if artifact is not None:
            for i, position in enumerate(POSITION_CASES):
                yield label, artifact, position, 12 + i + 3 * (label == "candidate")


def profile_worker(candidate, baseline):
    import torch
    import torch_npu  # noqa: F401
    from flagmega.runtime import load

    torch.set_num_threads(1)
    torch.npu.set_device(DEVICE)
    # Keep all captured device tensors and workspace owners alive through profiling.
    with ExitStack() as contexts:
        captures = []
        for _, artifact, position, replays in profile_cases(candidate, baseline):
            runtime = contexts.enter_context(closing(load(artifact, device=DEVICE)))
            _, values = fixture(position, "float16")
            captures.append((replays, capture(runtime, values)))
        for replays, (graph, _, _, _) in captures:
            for _ in range(replays + 1):
                graph.replay()
            torch.npu.synchronize()


def read_profile(directory, candidate, baseline):
    profile, = directory.glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv")
    task_time, = directory.glob("PROF_*/mindstudio_profiler_output/task_time_*.csv")
    schedules = {(label, pos): (entry_symbols(artifact), replays)
                 for label, artifact, pos, replays in profile_cases(candidate, baseline)}
    entries = {name for symbols, _ in schedules.values() for name in symbols}
    graphs = defaultdict(list)
    with profile.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["Model ID"] != "4294967295" and row["Op Name"] in entries:
                graphs[row["Device_id"], row["Model ID"]].append(row)
    device, = {device for device, _ in graphs}
    records = {}
    for rows in graphs.values():
        rows.sort(key=lambda row: Decimal(row["Task Start Time(us)"]))
        names = [row["Op Name"] for row in rows]
        case, = [case for case, (symbols, replays) in schedules.items() if names == symbols * (replays + 1)]
        symbols, replays = schedules[case]
        measured = rows[len(symbols):]
        phases = {}
        for i, name in enumerate(symbols):
            tasks = measured[i::len(symbols)]
            durations = [float(row["Task Duration(us)"]) for row in tasks]
            assert all(0 < duration < float("inf") for duration in durations), tasks
            phases[name] = {
                "mean_us": fsum(durations) / replays,
                "task_types": sorted({row["Task Type"] for row in tasks}),
                "task_us": durations,
                "blocks": sorted({int(row["Block Num"]) for row in tasks}),
            }
            if phases[name]["task_types"] == ["MIX_AIC"]:
                fixpipe = [float(row["aic_fixpipe_time(us)"]) for row in tasks]
                phases[name]["mean_fixpipe_us"] = fsum(fixpipe) / replays
        label, pos = case
        partial, = (phase for name, phase in phases.items() if name.endswith("_gqa_split_kv_0_partial"))
        score, = (phase for name, phase in phases.items() if name.endswith("_qsa_0_score"))
        select, = (phase for name, phase in phases.items() if name.endswith("_qsa_0"))
        if label == "candidate":
            assert partial["task_types"] == ["MIX_AIC"], partial
            assert partial["blocks"] == [24] and partial["mean_fixpipe_us"] > 0, partial
        records[f"{label}_{pos}"] = {
            "position": pos, "ms": fsum(phase["mean_us"] for phase in phases.values()) / 1000,
            "qsa_score_ms": score["mean_us"] / 1000, "qsa_select_ms": select["mean_us"] / 1000,
            "qsa_total_ms": (score["mean_us"] + select["mean_us"]) / 1000, "phases": phases,
        }
    assert len(records) == len(graphs) == len(schedules), (records.keys(), schedules.keys())
    return {
        "op_summary": str(profile), "task_time_csv": str(task_time),
        "device_id": int(device), "profiles": records,
    }


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def environment():
    import torch
    import torch_npu

    build = version("flagtree")
    driver = subprocess.check_output(["npu-smi", "info"], text=True).splitlines()
    return {
        "gpu": torch.npu.get_device_name(0), "device": DEVICE, "cann": "9.0.1",
        "ascend_rt_visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "pytorch": torch.__version__, "torch_npu": torch_npu.__version__,
        "flagtree": build, "flagtree_revision": build.partition(".git")[2],
        "flagtree_build": "installed Ascend CANN 9.0.1 wheel",
        "driver": next(line.strip(" |") for line in driver if "npu-smi" in line),
        "flagmega_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }


def benchmark(evidence, candidate, baseline, runs):
    from tempfile import mkdtemp

    evidence.mkdir(parents=True, exist_ok=True)
    for label, artifact in (("baseline", baseline), ("candidate", candidate)):
        if artifact is not None:
            command(evidence / f"verify-{label}.json", sys.executable, "-m", "flagmega",
                    "artifact", "verify", artifact, "--json")
    env = environment()
    assert env["gpu"] == "Ascend910_9382", env
    profiles = []
    for run in range(1, runs + 1):
        directory = Path(mkdtemp(prefix=f"run-{run}-", dir=evidence))
        worker = [sys.executable, Path(__file__).resolve(), "--worker"]
        if candidate is not None:
            worker += ["--candidate", candidate]
        if baseline is not None:
            worker += ["--baseline", baseline]
        command(directory / "msprof.log", "msprof", f"--output={directory}", "--task-time=on", "--ai-core=on",
                *worker)
        record = read_profile(directory, candidate, baseline)
        assert env.setdefault("profiler_device_id", record["device_id"]) == record["device_id"]
        record["command"] = (directory / "msprof.command").read_text().strip()
        for mapping in ("candidate", "baseline"):
            for name, position in (("p128", 160), ("p2080", 2080)):
                case = record["profiles"].get(f"{mapping}_{position}")
                if case is not None:
                    record[f"{mapping}_{name}_ms"] = case["ms"]
                    if mapping == "candidate":
                        record[f"{name}_ms"] = case["ms"]
        profiles.append(record)
        print(json.dumps({key: value for key, value in record.items() if key.endswith("_ms")}), flush=True)
    timings = [record["p2080_ms"] for record in profiles if "p2080_ms" in record]
    receipt = {
        "runs": timings, "runs_ms": timings, "unit": "ms", "target": TARGET, "boundary": BOUNDARY,
        "environment": env, "kv_cache_dtype": "float16", "index_cache_dtype": "bfloat16",
        "position_limits_ms": LIMITS_MS, "qsa_limit_at_2080_ms": QSA_LIMIT_MS, "profiles": profiles,
        "medians_ms": {
            f"{label}_{position}": median(record["profiles"][f"{label}_{position}"]["ms"] for record in profiles)
            for label, _, position, _ in profile_cases(candidate, baseline)
        },
    }
    write_json(evidence / "runs.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--cache-dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--runs", type=int, default=3, help="Number of paired msprof runs.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive.")

    if args.build is not None:
        print(build_artifact(args.build, args.cache_dtype))
    elif args.worker:
        profile_worker(args.candidate, args.baseline)
    elif args.evidence is not None and (args.candidate is not None or args.baseline is not None):
        benchmark(args.evidence, args.candidate, args.baseline, args.runs)
    else:
        parser.error("Provide --build or --evidence with at least one artifact.")


if __name__ == "__main__":
    main()
