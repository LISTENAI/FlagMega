# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile and audit a FlagMega projection artifact through its executable ABI."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

from nvfp4_sweep import DENSE_MMA, GEMM_MMA, QUANT_PTX

INSTRUCTIONS = {
    "nvfp4_amax_partials": (),
    "nvfp4_quantize_activation": (*QUANT_PTX, "ld.global.v4"),
    "nvfp4_dot_scaled_matmul": (GEMM_MMA,),
    "dense_projection": (DENSE_MMA,),
}


def flagmega(*args):
    subprocess.run([sys.executable, "-m", "flagmega", *map(str, args), "--json"], check=True)


def compile_artifact(graph, checkpoint, artifact, target="nvidia-sm120"):
    flagmega("verify", graph, "--expect-stage", "imported", "--expect-dialect", "high_level")
    flagmega("compile", "--input", graph, "--checkpoint", checkpoint, "--target", target,
             "--codegen-backend", "triton", "--emit-executable", "--output", artifact, "--dump-stages", "none")
    flagmega("verify", artifact / "ir/final.py", "--expect-stage", "bufferized_tir",
             "--expect-dialect", "bufferized_tir")
    flagmega("artifact", "verify", artifact)


def import_generated(path):
    spec = importlib.util.spec_from_file_location("flagmega_projection_artifact", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class ProjectionArtifact:
    def __init__(self, path):
        self.path = Path(path)
        self.manifest = json.loads((self.path / "artifact.json").read_text())
        self.codegen = self.manifest["codegen"]
        self.source = import_generated(self.path / self.codegen["source"])
        abi = self.manifest["abi"]["functions"][0]
        self.bindings = self.codegen["runtime_binding"]["arguments"]
        self.types = {x["node"]: x["type"].get("tensor", x["type"])
                      for x in abi["parameters"] + abi["outputs"]}
        self.calls = {item["call"]: item for item in
                      self.codegen["runtime_binding"]["call_abi"]["kernel_calls"]}
        self.entries = self.codegen["kernels"]

    def readonly_image(self):
        import torch

        from flagmega import ir
        from flagmega.artifacts.rdata import read_rdata_index
        from flagmega.runtime.memory.source_rdata import load_source_rdata

        assets = self.path / "assets"
        index = read_rdata_index(assets)
        assert index["chip_count"] == 1
        if index["digest_kind"] == "sha256-source-layout/v1":
            module = ir.load_module(self.path / self.manifest["final_ir"])
            return load_source_rdata(assets, index, module, chip=0, device="cpu")
        return torch.from_file(str(assets / index["image"]), size=index["nbytes"], dtype=torch.uint8)

    def entry_args(self, values):
        roots = {arg["name"]: values[arg["value"]] for arg in self.bindings}
        roots.update(rdata=values["rdata"], workspace=values["workspace"])
        return tuple(roots[name] for name in self.codegen["signature_arguments"])

    def signature(self):
        types = {"bfloat16": "*bf16", "uint8": "*u8", "float32": "*fp32"}
        names = {arg["name"]: types[self.types[arg["value"]]["dtype"]] for arg in self.bindings}
        names.update(rdata="*u8", workspace="*u8")
        return {name: names[name] for name in self.codegen["signature_arguments"]}

    def launch(self, entry, args):
        kernel = getattr(self.source, entry["symbol"])
        return kernel[tuple(entry["grid"])](*args, num_warps=entry["num_warps"])

    def audit_offline(self):
        from offline_probe import compile_case, passes

        records = []
        for entry in self.entries:
            calls = [self.calls[name] for name in entry["calls"]]
            instructions = {inst for call in calls for inst in INSTRUCTIONS[call["family"]]}
            fn = getattr(self.source, entry["symbol"])
            # Match the NVIDIA runtime default compile depth. GEMM sets its K
            # pipeline depth explicitly via tl.range.
            row = compile_case(fn, self.signature(), {}, entry["num_warps"], 3,
                               f"{self.path.parent.name}-{self.path.name}-{entry['symbol']}")
            emitted = row["mma"] + row["quant"] + (["ld.global.v4"] if row["vector_load"] else [])
            assert passes(row) and instructions.issubset(emitted), row
            records.append(row)
        return records
