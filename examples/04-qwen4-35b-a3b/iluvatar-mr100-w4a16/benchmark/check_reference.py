#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare separate MR100 artifact launches on the recorded 34-token prompt.

Run once per artifact with one CoreX device visible:
    python benchmark/check_reference.py --artifact real16 --tokenizer /model --save /work/r16ref
    python benchmark/check_reference.py --artifact real19 --tokenizer /model --reference /work/r16ref

Each launch opens one artifact. The reference directory is created exclusively.
Exit status 1 indicates a failed check. Exact tensor differences are diagnostic.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile
from unittest.mock import patch

from bench_phases import verify_artifact

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diagnose import (
    ATOL,
    PROMPT_IDS,
    RTOL,
    artifact_contract,
    check_metadata,
    difference,
    emit,
    first_invalid_step,
    layer_contract,
    layers_for,
    observe,
    require,
    serial,
    snapshot,
)

SCHEMA = "flagmega.mr100-cross-version-parity/v1"
TOLERANCE = {"rtol": RTOL, "atol": ATOL}
STATE_COUNT = 101
STATE_FILE = "reference.safetensors"
RECEIPT_FILE = "receipt.json"
SCHEDULE_FIELDS = {"query_start_loc", "slot_mapping"}


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_views(state):
    views = {f"state.{layer:02d}.{name}": value for (layer, name), value in state[1].items()}
    require("active state tensor count", len(views), STATE_COUNT)
    return views


def serial_observation(torch, backend, layers, empty_context, report):
    decode = backend.model.bucket_runtime("decode")
    require("decode graph available", bool(decode._can_use_cuda_graph()), True)
    original_replay = decode._replay_step
    replayed_steps = []

    def trace_replay(input_ids, state, logits, next_token, staging):
        step = state.length + 1
        replayed = original_replay(input_ids, state, logits, next_token, staging)
        if replayed:
            replayed_steps.append(step)
        return replayed

    backend.reset()
    torch.cuda.synchronize(backend.device)
    with patch.object(decode, "_replay_step", trace_replay):
        rows, logits, state = serial(torch, backend, layers, graph=True)

    steps = list(range(1, len(PROMPT_IDS) + 1))
    report.update(
        observations=rows,
        graph_replay_steps=replayed_steps,
        non_replay_steps=sorted(set(steps) - set(replayed_steps)),
        state_metadata=state[0],
    )
    require("forced prompt", [row["input_id"] for row in rows], list(PROMPT_IDS))
    report["first_invalid_step"] = first_invalid_step(rows)
    report["graph_replay_input_parities"] = sorted({(step - 1) % 2 for step in replayed_steps})
    report["metadata_valid"] = check_metadata("serial_metadata", state[0], PROMPT_IDS, 1, empty_context)
    report["passed"] = (
        report["first_invalid_step"] is None
        and report["graph_replay_input_parities"] == [0, 1]
        and report["metadata_valid"]
    )
    values = {f"logits.{step:02d}": tensor for step, tensor in zip(steps, logits, strict=True)}
    values.update(tensor_views(state))
    return values


def prefill_observation(torch, backend, layers, empty_context, report):
    backend.reset()
    torch.cuda.synchronize(backend.device)
    backend.prefill(PROMPT_IDS)
    row, logits = observe(torch, backend)
    state = snapshot(torch, backend, layers)
    report.update(observation=row, state_metadata=state[0], bucket=backend.model.last_bucket_id)
    report["metadata_valid"] = check_metadata(
        "prefill_metadata", state[0], PROMPT_IDS, len(PROMPT_IDS), empty_context, backend.length
    )
    report["passed"] = (
        report["bucket"] == "prefill"
        and row["finite"]
        and row["device_id"] == row["argmax_id"]
        and report["metadata_valid"]
    )
    return {f"logits.{len(PROMPT_IDS):02d}": logits, **tensor_views(state)}


def compare(torch, actual, reference, actual_meta, reference_meta, *, prefill=False):
    expected = set(reference)
    if prefill:
        expected = {key for key in expected if key.startswith("state.")} | {f"logits.{len(PROMPT_IDS):02d}"}
    require("comparison tensor keys", sorted(actual), sorted(expected))
    require("state metadata keys", sorted(actual_meta), sorted(reference_meta))
    metadata = {}
    for key, value in actual_meta.items():
        if value != reference_meta[key]:
            metadata[key] = {
                "actual": value,
                "reference": reference_meta[key],
                "schedule_specific": prefill and key.rsplit(".", 1)[-1] in SCHEDULE_FIELDS,
            }

    tensors = {}
    for key, value in sorted(actual.items()):
        baseline = reference[key]
        row = {
            "exact": difference(torch, value, baseline, exact=True),
            "tolerance": difference(torch, value, baseline),
            "elements": value.numel(),
        }
        if key.startswith("logits."):
            row["greedy"] = {"actual": int(value.argmax()), "reference": int(baseline.argmax())}
        tensors[key] = row
    mismatches = [
        key
        for key, row in tensors.items()
        if row["tolerance"] is not None or ("greedy" in row and row["greedy"]["actual"] != row["greedy"]["reference"])
    ]
    return {
        "passed": not mismatches and all(row["schedule_specific"] for row in metadata.values()),
        "metadata_differences": metadata,
        "tensors": tensors,
        "mismatching_tensors": mismatches,
    }


def read_reference(path, report, load_file):
    with (path / RECEIPT_FILE).open(encoding="utf-8") as handle:
        receipt = json.load(handle)
    for field, expected in (
        ("schema", SCHEMA),
        ("mode", "save"),
        ("status", "passed"),
        ("prompt_ids", list(PROMPT_IDS)),
        ("tolerances", TOLERANCE),
        ("target", report["target"]),
        ("layer_layout", report["layer_layout"]),
        ("eos_ids", report["eos_ids"]),
        ("vocab_size", report["vocab_size"]),
    ):
        require(f"reference {field}", receipt[field], expected)
    require("reference artifact verified", receipt["artifact_verification"]["ok"], True)
    if receipt["manifest_sha256"] == report["manifest_sha256"]:
        raise ValueError("Reference and candidate must be separate artifact versions")
    require("reference safetensors SHA-256", file_hash(path / STATE_FILE), receipt["snapshot_sha256"])
    tensors = load_file(path / STATE_FILE, device="cpu")
    report["reference_artifact"] = {"path": receipt["artifact"], "manifest_sha256": receipt["manifest_sha256"]}
    return tensors, receipt["serial"]["state_metadata"]


def run(args, report):
    verify_artifact(args.artifact, report)
    manifest_path = args.artifact / "artifact.json"
    manifest = json.loads(manifest_path.read_bytes())
    buckets, _ = artifact_contract(manifest)
    for bucket in buckets.values():
        layer_contract(bucket["metadata"])
    report.update(
        target=manifest["target"], artifact_status=manifest["status"], manifest_sha256=file_hash(manifest_path)
    )

    import torch
    import triton
    from safetensors.torch import load_file, save_file

    from flagmega.serving.backend import ArtifactBackend
    from flagmega.serving.chat import load_tokenizer

    if not (getattr(torch, "corex", False) and torch.cuda.is_available() and torch.cuda.device_count() == 1):
        raise RuntimeError("Expose exactly one CoreX MR100 through CUDA_VISIBLE_DEVICES")
    device = "cuda:0"
    gpu = torch.cuda.get_device_name(device)
    if not re.search(r"\bMR[- ]?V?100\b", gpu, re.IGNORECASE):
        raise RuntimeError(f"Expected a CoreX MR100, got {gpu}")
    report["environment"] = {
        "device": device,
        "gpu": gpu,
        "torch": str(torch.__version__),
        "triton": triton.__version__,
        "flagtree_revision": os.environ.get("FLAGTREE_REVISION") or getattr(triton, "__git_version__", None),
    }
    torch.set_num_threads(1)
    with torch.inference_mode():
        backend = ArtifactBackend.load(args.artifact, device=device, cuda_graph=True)
        try:
            layers, empty_context = layers_for(backend)
            tokenizer, eos = load_tokenizer(args.tokenizer, backend)
            report.update(
                vocab_size=backend.vocab_size,
                eos_ids=list(eos),
                layer_layout=[list(group) for group in layers],
                prompt_text=tokenizer.decode(PROMPT_IDS, skip_special_tokens=False),
            )
            require("prompt token count", len(PROMPT_IDS), 34)
            if args.reference:
                reference, reference_meta = read_reference(args.reference, report, load_file)
            serial_report = report["serial"] = {}
            actual = serial_observation(torch, backend, layers, empty_context, serial_report)
            actual_meta = serial_report["state_metadata"]
            if args.reference:
                report["serial_comparison"] = compare(torch, actual, reference, actual_meta, reference_meta)
            else:
                reference, reference_meta = actual, actual_meta
            prefill_report = report["prefill"] = {}
            prefill = prefill_observation(torch, backend, layers, empty_context, prefill_report)
            report["prefill_comparison"] = compare(
                torch, prefill, reference, prefill_report["state_metadata"], reference_meta, prefill=True
            )
        finally:
            backend.close()

    checks = ["serial", "prefill", "prefill_comparison"]
    if args.reference:
        checks.append("serial_comparison")
    if not all(report[check]["passed"] for check in checks):
        return 1
    if args.save:
        # State views can share backing storage or be strided. Serialize an independent
        # contiguous CPU copy of each logical view, without cache padding or inactive rows.
        snapshot_path = args.save / STATE_FILE
        save_file({key: value.contiguous().clone() for key, value in reference.items()}, snapshot_path)
        report["snapshot_sha256"] = file_hash(snapshot_path)
        report["status"] = "passed"
        with (args.save / RECEIPT_FILE).open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--save", type=Path, help="Create a new private reference directory")
    mode.add_argument("--reference", type=Path, help="Compare against an existing reference directory")
    job = os.environ.get("FLAGMEGA_JOB_DIR")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(job) / "result.json" if job else None,
        help="Write a JSON result in addition to stdout",
    )
    args = parser.parse_args()
    inputs = [args.artifact.resolve(), args.tokenizer.resolve()]
    if args.reference:
        inputs.append(args.reference.resolve())
    for path in (args.save, args.output):
        if path is not None and any(path.resolve().is_relative_to(root) for root in inputs):
            parser.error("Write reports and snapshots outside the artifact, tokenizer and reference directories")
    if args.save and args.output and args.output.resolve().is_relative_to(args.save.resolve()):
        parser.error("--output must be outside --save")

    report = {
        "schema": SCHEMA,
        "mode": "save" if args.save else "compare",
        "status": "running",
        "command": [sys.executable, *sys.argv],
        "artifact": str(args.artifact.resolve()),
        "tokenizer": str(args.tokenizer.resolve()),
        "prompt_ids": list(PROMPT_IDS),
        "tolerances": TOLERANCE,
        "snapshot_directory": str((args.save or args.reference).resolve()),
    }
    try:
        if args.save:
            args.save.mkdir(mode=0o700, exist_ok=False)
        code = run(args, report)
        report["status"] = "passed" if code == 0 else "failed"
    except Exception as error:
        report.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        code = error.returncode if isinstance(error, subprocess.CalledProcessError) else 1
        if type(error).__name__ == "ReviewRequired":
            code = 30
    if args.output:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
                handle.write("\n")
                handle.flush()
                temporary.replace(args.output)
            finally:
                temporary.unlink(missing_ok=True)
    emit("cross_version_parity", **report)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
