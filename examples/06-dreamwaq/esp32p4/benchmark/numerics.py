# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gate the ESP32-P4 policy against independent PyTorch FP32 inference."""

import argparse
import json
import re
import struct
from pathlib import Path

import torch
from safetensors.torch import load_file

from board import ARTIFACT, artifact_payload, execute, observations, verified_artifact
from compile import CHECKPOINT, LAYERS


def verified_policy(path, checkpoint):
    path, manifest = verified_artifact(path)
    if manifest["rdata"] is None:
        raise ValueError("Artifact has no readonly weights to match model.safetensors.")
    binary, packed, operators = artifact_payload(path, manifest)
    index = json.loads((path / manifest["rdata"]["index"]).read_text())
    verify_checkpoint_weights(index["entries"], packed, checkpoint)
    return path, binary, packed, operators


def verify_checkpoint_weights(entries, packed, checkpoint):
    expected_shapes = {}
    for name, inputs, outputs, _ in LAYERS:
        expected_shapes[f"{name}.weight"] = (outputs, inputs)
        expected_shapes[f"{name}.bias"] = (1, outputs)
    reason = "Artifact readonly weights do not match model.safetensors"
    seen = set()
    for entry in entries:
        # Single-chip distribution adds a numbered sharded-view suffix to the original key.
        key = re.sub(r"\.reshard[0-9]+$", "", entry["key"])
        shape = expected_shapes.get(key)
        if key in seen or shape is None:
            raise ValueError(f"{reason}: unexpected or repeated rdata tensor {entry['key']!r}.")
        tensor = checkpoint.get(key)
        if tensor is None or tensor.dtype != torch.float32 or tuple(tensor.shape) != shape:
            raise ValueError(f"{reason}: expected checkpoint tensor {key!r} with FP32 shape {shape}.")
        expected = tensor.numpy().astype("<f4", copy=False).tobytes()
        start, size = entry["offset"], entry["nbytes"]
        if (entry["dtype"] != "float32" or tuple(entry["shape"]) != shape or size != len(expected)
                or packed[start:start + size] != expected):
            raise ValueError(f"{reason}: rdata tensor {key!r} differs from the checkpoint.")
        seen.add(key)
    if missing := expected_shapes.keys() - seen:
        raise ValueError(f"{reason}: missing rdata tensors {sorted(missing)}.")


@torch.inference_mode()
def reference(values, weights):
    history, obs = values.split((225, 45), dim=1)
    value = history
    for name, _, _, activation in LAYERS:
        if name == "act_fc1":
            value = torch.cat((value, obs), dim=1)
        value = torch.nn.functional.linear(value, weights[f"{name}.weight"], weights[f"{name}.bias"][0])
        if activation:
            value = torch.nn.functional.elu(value)
    return value


def gate(binary, weights, checkpoint):
    torch.set_num_threads(1)
    values = observations()
    _, rows = execute(binary, weights, warmup=0, steps=1, runs=len(values))
    bits = [bits for row in rows for bits in row["output_bits"][0]]
    actual = torch.frombuffer(bytearray(struct.pack(f"<{len(bits)}I", *bits)), dtype=torch.float32)
    actual = actual.reshape(len(rows), -1)
    expected = reference(values, checkpoint)
    if actual.shape != expected.shape:
        raise RuntimeError(f"Expected output of shape {expected.shape}, got {actual.shape}.")
    finite = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
    max_abs = float((actual - expected).abs().max())
    cosine = float(torch.nn.functional.cosine_similarity(actual.double(), expected.double(), dim=1).min())
    result = {"observations": len(values), "all_finite": finite, "max_abs": max_abs, "min_cos": cosine}
    print(json.dumps(result), flush=True)
    if not finite or max_abs > 1e-4 or cosine < 0.999999:
        raise RuntimeError("ESP32-P4 DreamWaQ FP32 parity failed.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=ARTIFACT)
    args = parser.parse_args()
    checkpoint = load_file(CHECKPOINT / "model.safetensors")
    _, binary, weights, _ = verified_policy(args.artifact, checkpoint)
    gate(binary, weights, checkpoint)
