# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile every launch of a verified VAE executable with an offline SM120 target."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys

from flagmega.runtime.hal.nvidia.launch import compilation_options
from flagmega.runtime.core.prepared import ResourceContract
from offline_probe import compile_case, passes

BF16_MMA = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
DTYPES = {"float32": "fp32", "bfloat16": "bf16", "uint8": "u8"}


def audit(artifact, jobs):
    subprocess.run([sys.executable, "-m", "flagmega", "artifact", "verify", str(artifact), "--json"],
                   check=True, stdout=subprocess.DEVNULL)
    manifest_bytes = (artifact / "artifact.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if (manifest["target"], manifest["codegen_backend"], manifest["status"]) != (
        "nvidia-sm120", "triton", "executable"
    ):
        raise ValueError("Expected an executable SM120 Triton artifact")
    codegen = manifest["codegen"]
    layout = codegen["runtime_binding"]
    buffers = {item["id"]: item for item in manifest["metadata"]["buffer_plan"]["buffers"]}
    dtypes = {}
    for arg in layout["arguments"]:
        dtype = buffers[arg["buffer"]]["dtype"]
        if isinstance(dtype, dict):
            dtype = dtype["elem_type"]
        dtypes[arg["name"]] = "*" + DTYPES[dtype]
    dtypes.update({pool["name"]: "*u8" for pool in layout["pools"]})
    families = {event["call"]: event["family"] for event in codegen["entry_events"]
                if event["kind"] == "tir.kernel_call"}
    namespace = runpy.run_path(str(artifact / codegen["source"]))
    specs = codegen["kernels"]
    if not specs or any(spec["requires_grid_wide_sync"] for spec in specs):
        raise ValueError("Expected independent VAE launches")
    if namespace["FLAGMEGA_KERNEL_PROGRAMS"] != specs:
        raise ValueError("Generated source and manifest launch metadata disagree")

    def inspect(spec):
        symbol = spec["symbol"]
        function = namespace[symbol]
        warps = spec["num_warps"]
        options = compilation_options(
            ResourceContract(compute_num_warps=warps, resident_blocks_per_sm=1), manifest["target"],
            floating_point_contract=manifest["metadata"].get("floating_point_contract"),
        )
        options.pop("num_warps")
        result = compile_case(function, {name: dtypes[name] for name in function.arg_names},
                              {}, warps, 3, symbol, options=options)
        required_mma = any(families[call] in {"causal_conv_frame", "sequence_attention"}
                           for call in spec["calls"])
        # Every launch in this executable is tiled, which also rules out
        # a one-CTA launch reading or writing a large tensor.
        ok = passes(result) and (not required_mma or BF16_MMA in result["mma"]) and spec["grid"] != [1, 1, 1]
        return dict(result, grid=spec["grid"], calls=spec["calls"], ok=ok)

    with ThreadPoolExecutor(max_workers=jobs) as executor:
        results = list(executor.map(inspect, specs))
    return {"artifact": str(artifact), "artifact_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "target": ["cuda", 120, 64], "programs": results, "ok": all(item["ok"] for item in results)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    report = audit(args.artifact.resolve(), args.jobs)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not report["ok"]:
        raise SystemExit("Offline SM120 gate failed. See " + str(args.output))
