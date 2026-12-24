# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Score a fixed greedy-reference continuation using the original, unsampled logits."""

import hashlib
import json
import math
import os
import shlex
import subprocess
from pathlib import Path
from statistics import fmean

import numpy as np

from board import MODEL, REMOTE_ROOT, SSH, wait_idle, write_json

CHECKOUT = os.environ.get("FLAGMEGA_K3_LLAMA_CHECKOUT", "/mnt/nvme/mtmd-a6d4a241")
SHARD = "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
SOURCE = Path(__file__).with_name("llama_score.c")


def tokens(ids):
    return ",".join(map(str, ids))


def remote(argv, **kwargs):
    return subprocess.run([*SSH, shlex.join(argv)], check=True, **kwargs)


def cosine(left, right):
    a, b = (np.frombuffer(raw, dtype="<f4").astype(np.float64) for raw in (left, right))
    if a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Logits must have matching vocabularies and finite FP32 values.")
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator <= 0:
        raise ValueError("Cosine requires nonzero logits.")
    return float(np.clip(np.dot(a, b) / denominator, -1, 1))


def collect(argv, output, label, logits):
    wait_idle()
    command = [*SSH, shlex.join(argv)]
    print(shlex.join(command), flush=True)
    with (output / f"{label}.log").open("wb") as log:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=log, check=True)
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    raw = remote(["cat", logits], capture_output=True).stdout
    (output / f"{label}-first-logits.f32").write_bytes(raw)
    write_json(output / f"{label}.json", {"command": command, "rows": rows})
    return rows, raw


def llama_scores(prompt, targets, revision, output):
    current = remote(["git", "-C", CHECKOUT, "rev-parse", "HEAD"], capture_output=True, text=True)
    if current.stdout.strip() != revision:
        raise ValueError("llama.cpp checkout does not match the greedy reference revision.")
    source = SOURCE.read_bytes()
    digest = hashlib.sha256(source).hexdigest()[:16]
    root = f"{REMOTE_ROOT}/llama-score-{digest}"
    remote(["mkdir", "-p", root])
    subprocess.run([*SSH, f"cat > {shlex.quote(root + '/llama_score.c')}"], input=source, check=True)
    library = f"{CHECKOUT}/build/bin"
    binary = f"{root}/llama_score"
    remote([
        "nice", "-n", "19", "g++", "-std=c++20", "-O2", "-Wno-deprecated-declarations",
        "-I", f"{CHECKOUT}/include", "-I", f"{CHECKOUT}/ggml/include", "-x", "c++",
        f"{root}/llama_score.c", "-L", library, f"-Wl,-rpath,{library}", "-lllama", "-lggml",
        "-lggml-base", "-o", binary,
    ])
    logits = f"{root}/first-logits.f32"
    return collect([
        "env", "-u", "GGML_BACKEND_PATH", "GGML_SPACEMIT_BACKEND=1", binary,
        library, f"{MODEL}/{SHARD}", tokens(prompt), tokens(targets), logits,
    ], output, "llama-teacher", logits)


def native_scores(destination, runner, prompt, targets, output):
    data = runner.read_bytes()
    digest = hashlib.sha256(data).hexdigest()[:16]
    binary = f"{destination}/k3-score-{digest}"
    path = shlex.quote(binary)
    subprocess.run([*SSH, f"cat > {path} && chmod 755 {path}"], input=data, check=True)
    logits = f"{destination}/teacher-first-logits.f32"
    return collect([
        "env", "FLAGMEGA_K3_THREADS=8", binary, destination, tokens(prompt),
        "--teacher-force", tokens(targets), "--logits", logits,
    ], output, "k3-teacher", logits)


def perplexity(rows, targets):
    if [row["target"] for row in rows] != targets:
        raise ValueError("Teacher-forced targets did not match the pinned continuation.")
    losses = [row["nll"] for row in rows]
    if not all(math.isfinite(loss) and loss >= 0 for loss in losses):
        raise ValueError("Teacher forcing returned an invalid next-token cross-entropy.")
    mean = fmean(losses)
    return {"tokens": len(targets), "cross_entropy": mean, "perplexity": math.exp(mean)}
