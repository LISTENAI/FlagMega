# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build a DreamWaQ FP32 artifact from a seeded checkpoint."""

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

from flagmega import ir
from flagmega.codegen.cpp.platforms.espressif.esp32p4.build import FPU_ISA

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / ".local"
CHECKPOINT = LOCAL / "checkpoint"
ARTIFACT = LOCAL / "artifact"
LAYERS = (
    ("enc_fc1", 225, 128, True),
    ("enc_fc2", 128, 64, True),
    ("enc_head", 64, 19, False),
    ("act_fc1", 64, 512, True),
    ("act_fc2", 512, 256, True),
    ("act_fc3", 256, 128, True),
    ("act_out", 128, 12, False),
)


def generate_checkpoint():
    CHECKPOINT.mkdir(parents=True, exist_ok=True)
    seed = 2023
    random = torch.Generator().manual_seed(seed)
    weights = {}
    for name, inputs, outputs, _ in LAYERS:
        weight = torch.empty(outputs, inputs, dtype=torch.float32)
        torch.nn.init.xavier_uniform_(weight, gain=0.75, generator=random)
        bias = torch.empty(1, outputs, dtype=torch.float32).uniform_(-0.02, 0.02, generator=random)
        weights[f"{name}.weight"] = weight
        weights[f"{name}.bias"] = bias
    save_file(weights, CHECKPOINT / "model.safetensors")
    config = {"model_type": "dreamwaq", "seed": seed, "dtype": "float32", "layers": LAYERS}
    (CHECKPOINT / "config.json").write_text(json.dumps(config, indent=2) + "\n")


def build_ir(path):
    builder = ir.IRBuilder(dialect="high_level", stage="imported")

    def tensor(*shape):
        return ir.tensor_type("float32", shape)

    def call(op, operands, result, *, id, attrs=None):
        normalized = ir.get_definition(op).normalize_attrs(attrs or {})
        return builder.call(op, operands, result, id=id, attrs=normalized)

    history = builder.var("obs_history", tensor(1, 225), id="obs_history")
    obs = builder.var("obs", tensor(1, 45), id="obs")
    value = history
    for name, inputs, outputs, activation in LAYERS:
        if name == "act_fc1":
            value = call("tensors.concat", (value, obs), tensor(1, 64), attrs={"axis": -1}, id="actor_in")
        result_type = tensor(1, outputs)
        weight = builder.weight(f"{name}.weight", tensor(outputs, inputs), source="safetensors",
                                key=f"{name}.weight", id=f"{name}.weight")
        bias = builder.weight(f"{name}.bias", result_type, source="safetensors",
                              key=f"{name}.bias", id=f"{name}.bias")
        value = call("math.matmul", (value, weight), result_type, attrs={"transpose_b": True},
                             id=f"{name}.matmul")
        value = call("math.add", (value, bias), result_type, id=f"{name}.add")
        if activation:
            value = call("nn.elu", (value,), result_type, id=f"{name}.elu")
    builder.function("main", (history, obs), (value,))
    ir.emit_module(builder.build(entry="main"), path)


def cli(*args, env=None):
    command = (sys.executable, "-m", "flagmega", *map(str, args))
    print(shlex.join(command), flush=True)
    subprocess.run(command, check=True, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isa", default=FPU_ISA, help=f"ESP32-P4 ISA (default: {FPU_ISA})")
    parser.add_argument("--output", type=Path, default=ARTIFACT, help="Destination artifact directory")
    args = parser.parse_args()
    torch.set_num_threads(1)
    generate_checkpoint()
    imported = LOCAL / "imported.py"
    build_ir(imported)
    cli("verify", imported, "--expect-stage", "imported", "--expect-dialect", "high_level")
    cli("compile", "--input", imported, "--checkpoint", CHECKPOINT, "--target", "espressif-esp32p4",
        "--codegen-backend", "cpp", "--emit-executable", "--output", args.output,
        env={**os.environ, "ESP32P4_ISA": args.isa})
    cli("verify", args.output / "ir" / "final.py", "--expect-stage", "bufferized_tir",
        "--expect-dialect", "bufferized_tir")
    cli("artifact", "verify", args.output)


if __name__ == "__main__":
    main()
