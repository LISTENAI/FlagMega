# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Benchmark a pinned Espressif ESP-DSP dot product on the same FP32 policy."""

import argparse
import hashlib
import shutil
import statistics
import subprocess
from pathlib import Path

from safetensors.torch import load

from flagmega.codegen.cpp.platforms.espressif.esp32p4.build import FPU_ISA, build_runner, toolchain_paths

from benchmark import timing, timing_options
from board import artifact_pin, write_json
from compile import CHECKPOINT, LAYERS, LOCAL
from numerics import gate, verified_policy
from profile_capture import observations_from_spans

UPSTREAM = "https://github.com/espressif/esp-dsp"
COMMIT = "84c1e1abdc8cac1e72d788c7a21c4cb5817b04c4"


def checkout():
    source = LOCAL / "sota" / "esp-dsp"
    if not (source / ".git").is_dir():
        source.mkdir(parents=True, exist_ok=True)
        subprocess.run(("git", "init", str(source)), check=True)
        subprocess.run(("git", "-C", str(source), "fetch", "--depth", "1", UPSTREAM, COMMIT), check=True)
        subprocess.run(("git", "-C", str(source), "checkout", "--detach", COMMIT), check=True)
    head = subprocess.check_output(("git", "-C", str(source), "rev-parse", "HEAD"), text=True).strip()
    if head != COMMIT:
        raise RuntimeError(f"{source} is at {head}. Expected ESP-DSP {COMMIT}.")
    subprocess.run(("git", "-C", str(source), "diff", "--exit-code", "HEAD", "--"), check=True)
    return source


def model_layout(work, weights):
    blob = bytearray()
    names = []
    dimensions = []
    for name, inputs, outputs, activation in LAYERS:
        if name == "act_fc1":
            names.append("actor_in")
        names.extend((f"{name}.matmul", f"{name}.add"))
        if activation:
            names.append(f"{name}.elu")
        dimensions.append(f"{{{inputs}, {outputs}, {int(activation)}}}")
        for field in ("weight", "bias"):
            blob.extend(weights[f"{name}.{field}"].numpy().astype("<f4", copy=False).tobytes())
    (work / "layout.h").write_text(
        f"constexpr unsigned DIMENSIONS[][3] = {{ {', '.join(dimensions)} }};\n"
        f"constexpr unsigned MAX_WIDTH = {max(max(layer[1:3]) for layer in LAYERS)};\n"
        f"constexpr unsigned PARAMS = {len(blob) // 4};\n"
        f"constexpr unsigned OPERATOR_COUNT = {len(names)};\n"
        f"constexpr unsigned HISTORY_WIDTH = {LAYERS[0][1]}, OUTPUT_WIDTH = {LAYERS[-1][2]};\n"
        f"constexpr unsigned ENCODER_LAYERS = 3, CODE_WIDTH = {LAYERS[2][2]}, "
        f"OBS_WIDTH = {LAYERS[3][1] - LAYERS[2][2]};\n"
    )
    return bytes(blob), names


def build(checkpoint):
    source = checkout()
    work = LOCAL / "sota" / "ansi"
    work.mkdir(parents=True, exist_ok=True)
    (work / "sdkconfig.h").write_text("#define CONFIG_IDF_TARGET_ESP32P4 1\n#define CONFIG_DSP_OPTIMIZED 1\n")
    (work / "esp_log.h").write_text("#pragma once\n")
    (work / "esp_err.h").write_text("#pragma once\ntypedef int esp_err_t;\n#define ESP_OK 0\n")
    modules = source / "modules"
    upstream = modules / "dotprod" / "float" / "dsps_dotprod_f32_ansi.c"
    kernel = work / "esp_dsp.o"
    cxx, _ = toolchain_paths()
    command = (cxx, "-x", "c", "-O3", f"-march={FPU_ISA}", "-mabi=ilp32", "-fPIC",
               f"-I{work}", f"-I{modules / 'dotprod/include'}", f"-I{modules / 'common/include'}",
               "-c", upstream, "-o", kernel)
    subprocess.run(command, check=True)
    blob, names = model_layout(work, checkpoint)
    adapter = work / "driver.cpp"
    shutil.copyfile(Path(__file__).with_name("kernels") / "esp_dsp.cpp", adapter)
    binary = work / "esp_dsp.bflt"
    provenance = {"esp_dsp": {"commit": COMMIT, "source": str(upstream.relative_to(source)),
                              "argv": list(map(str, command))}}
    build_runner(adapter, binary, work, provenance, isa=FPU_ISA, objects=(kernel,))
    return binary, blob, names, provenance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    timing_options(parser)
    parser.add_argument("--per-op", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    checkpoint_bytes = (CHECKPOINT / "model.safetensors").read_bytes()
    checkpoint = load(checkpoint_bytes)
    path, _, _, _ = verified_policy(args.artifact, checkpoint)
    binary, weights, operators, provenance = build(checkpoint)
    parity = gate(binary, weights, checkpoint)
    result, _ = timing(binary, weights, args)
    if args.per_op:
        profiled, rows = timing(binary, weights, args, profile=True)
        result["profiled"] = profiled
        result["operators"] = observations_from_spans(rows, operators)
        per_run = [
            {op["name"]: op["device_ms"] / op["calls"] for op in observations_from_spans([row], operators)}
            for row in rows
        ]
        for row in result["operators"]:
            row["runs_ms"] = [run[row["name"]] for run in per_run]
            row["median_ms"] = statistics.median(row["runs_ms"])
            print(f"{row['name']} {row['median_ms']} ms/call")
    output = args.output or binary.parent / "runs.json"
    write_json(output, {
        **result, "numerics": parity, "matched_flagmega_artifact": artifact_pin(path),
        "checkpoint_sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
        "build": provenance,
    })
