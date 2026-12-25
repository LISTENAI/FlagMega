#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
r"""Compare full MR100 artifacts after exactly two eager 2048-token prefills.

Run this same script in each process with that artifact's FlagMega source on PYTHONPATH.
For example, save with real22's source and compare real14 or real16 with its own source:

    PYTHONPATH=/work/opt22/src .venv/bin/python benchmark/compare_chunks.py \
        --artifact real22 --ids-file 4096-1.ids --save /work/front22
    PYTHONPATH=/work/opt16/src .venv/bin/python benchmark/compare_chunks.py \
        --artifact real16 --ids-file 4096-1.ids --reference /work/front22

Use opt14/src for real14 and opt21/src for the real21 control. Exact drift is
diagnostic. Nonfinite values, tolerance failures or a changed greedy ID fail
the check. Cache positions and layer indices are zero-based.
"""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from itertools import chain
from pathlib import Path
from tempfile import NamedTemporaryFile

from bench_phases import verify_artifact

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diagnose import ATOL, RTOL, artifact_contract, difference, emit, layer_contract, layers_for, require
from long_check import CACHE_NAMES, CHUNK, PAGE_SIZE, PROMPT_LENGTH, cache_metadata, read_ids

SCHEMA = "flagmega.mr100-prefill-chunks/v1"
TOLERANCE = {"rtol": RTOL, "atol": ATOL}
LENGTHS = (CHUNK, PROMPT_LENGTH)
STATE_ORDER = {"ple.history": 0, "gdn.convolution": 1, "gdn.recurrent": 2}


def write_json(path, report):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(report, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def state_blocks(backend, layers, length):
    """Use long_check's blocks, restricting caches to populated pages."""
    state = backend.state
    gdn, attention, ple = layers
    for name in ("convolution", "recurrent"):
        for layer, value in zip(gdn, getattr(state.gdn, name), strict=True):
            yield (layer, f"gdn.{name}"), value.cpu()
    for layer, value in zip(ple, state.history, strict=True):
        yield (layer, "ple.history"), value.cpu()
    for name in CACHE_NAMES:
        for page in range(length // PAGE_SIZE):
            rows = getattr(state, name).kv_caches[page].cpu()
            for index, layer in enumerate(attention):
                for plane, kind in enumerate(("key", "value")):
                    yield (layer, f"{name}.{kind}", page), rows[index, plane]


def number(value):
    value = float(value)
    return value if math.isfinite(value) else str(value)


def logits_summary(torch, logits):
    values = logits.flatten().float()
    argmax = int(values.argmax())
    top = torch.argsort(values, descending=True, stable=True)[:5].tolist()
    scores = [number(values[token]) for token in top]
    return {
        "argmax": argmax, "top_ids": top, "top_scores": scores,
        "top_two_margin": number(values[top[0]] - values[top[1]]),
        "scores": {str(token): number(values[token]) for token in (62, 276)},
        "finite": bool(torch.isfinite(values).all()),
    }


def location(key, coordinate):
    row = {"layer": key[0], "tensor": key[1], "first_coordinate": list(coordinate)}
    if len(key) == 3:
        page = key[2]
        offset = row["first_coordinate"][0]
        slot = page * PAGE_SIZE + offset
        row.update(page=page, page_offset=offset, position=slot, cache_slot=slot)
    return row


def earlier_layer(row):
    return (row["layer"], STATE_ORDER.get(row["tensor"], 3), row.get("position", -1), row["tensor"])


def earlier_slot(row):
    return (row["position"], row["layer"], row["tensor"])


def record_change(summary, row):
    summary["blocks"] += 1
    first = summary["earliest_layer"]
    if first is None or earlier_layer(row) < earlier_layer(first):
        summary["earliest_layer"] = row
    if "position" in row:
        first = summary["earliest_cache_slot"]
        if first is None or earlier_slot(row) < earlier_slot(first):
            summary["earliest_cache_slot"] = row


def compare_block(torch, value, actual_bytes, stored, key):
    if actual_bytes == stored:
        return None, None
    baseline = torch.frombuffer(bytearray(stored), dtype=value.dtype).reshape(value.shape)
    width = value.element_size()
    failed = (value.view(torch.uint8).reshape(-1, width) != baseline.view(torch.uint8).reshape(-1, width))
    failed = failed.any(dim=1).reshape(value.shape)
    exact = {"mismatched": int(failed.count_nonzero()), "elements": value.numel()}
    tolerance = difference(torch, value, baseline)
    if tolerance is not None:
        tolerance["max_abs"] = number(tolerance["max_abs"])
    first = int(failed.flatten().to(torch.uint8).argmax())
    if key is None:
        exact["first_token_id"] = first
    else:
        coordinate = torch.unravel_index(torch.tensor(first), value.shape)
        exact.update(location(key, map(int, coordinate)))
        if tolerance is not None:
            tolerance.update(location(key, tolerance["first_coordinate"]))
    return exact, tolerance


def compare_chunk(torch, stream, blocks, reference, summary):
    records = []
    state = summary["state"] = {"blocks": 0, "nonfinite_blocks": 0}
    for kind in ("exact", "tolerance"):
        state[kind] = {"blocks": 0, "earliest_layer": None, "earliest_cache_slot": None}
    saved = iter(reference["blocks"]) if reference is not None else None
    for key, tensor in blocks:
        value = tensor.detach().contiguous()
        raw = memoryview(value.view(torch.uint8).numpy()).cast("B")
        layout = {"key": list(key) if key else None, "shape": list(value.shape),
                  "dtype": str(value.dtype), "bytes": raw.nbytes}
        if saved is None:
            stream.write(raw)
            records.append({**layout, "sha256": hashlib.sha256(raw).hexdigest()})
            exact = tolerance = None
        else:
            expected = next(saved, None)
            if expected is None:
                raise ValueError(f"Missing reference block {key}")
            for field, observed in layout.items():
                require(f"reference block {key} {field}", expected[field], observed)
            stored = stream.read(raw.nbytes)
            require(f"reference block {key} SHA-256", hashlib.sha256(stored).hexdigest(), expected["sha256"])
            exact, tolerance = compare_block(torch, value, raw, stored, key)
        if key is None:
            summary["logits"].update(exact=exact, tolerance=tolerance)
        else:
            state["blocks"] += 1
            state["nonfinite_blocks"] += int(not bool(torch.isfinite(value).all()))
            if exact is not None:
                record_change(state["exact"], exact)
            if tolerance is not None:
                record_change(state["tolerance"], tolerance)
    if saved is not None and (next(saved, None) is not None or stream.read(1)):
        raise ValueError("Unexpected trailing reference data")
    return records


def observe(torch, backend, ids, length, empty_context):
    torch.cuda.synchronize(backend.device)
    require("backend length", backend.length, length)
    require("state length", backend.state.length, length)
    require("bucket", backend.model.last_bucket_id, "prefill")
    context = (empty_context + list(ids[:length]))[-len(empty_context):] if empty_context else []
    require("host n-gram context", backend.state.context, context)
    for name, metadata in cache_metadata(backend, length).items():
        require(f"{name} seq_lens", metadata["seq_lens"], [length])
        require(f"{name} query bounds", metadata["query_start_loc"], [0, CHUNK])
        require(f"{name} slot base", metadata["slot_mapping"], [length - CHUNK])


def run_chunks(torch, backend, args, ids, report):
    layers, empty_context = layers_for(backend)
    gdn, attention, ple = layers
    require("GDN / attention / PLE layer counts", (len(gdn), len(attention), len(ple)), (30, 10, 1))
    require("max prefill tokens", backend.model.max_prefill_tokens, CHUNK)
    require("prompt IDs in vocabulary", max(ids) < backend.vocab_size, True)
    require("prefill_into available", callable(getattr(backend.model, "prefill_into", None)), True)
    require("empty backend", backend.length, 0)
    contract = {
        "schema": SCHEMA, "ids_sha256": report["ids_sha256"], "target": report["target"],
        "weights_digest": report["weights_digest"],
        "vocab_size": backend.vocab_size, "layer_layout": [list(group) for group in layers],
        "tolerances": TOLERANCE, "chunk_lengths": list(LENGTHS),
    }
    directory = args.save or args.reference
    receipt_path = directory / "receipt.json"
    report["contract"] = contract
    reference = None
    if args.reference:
        reference = json.loads(receipt_path.read_text(encoding="utf-8"))
        require("reference contract", reference["contract"], contract)
        require("reference artifact verified", reference["artifact_verification"]["ok"], True)
        report["reference_artifact"] = reference["artifact"]
        report["reference_manifest_sha256"] = reference["manifest_sha256"]
        report["reference_source"] = reference["source"]
    receipt = {}
    for length in LENGTHS:
        backend.prefill(ids[length - CHUNK:length])
        observe(torch, backend, ids, length, empty_context)
        logits = backend.logits.detach().cpu()
        stats = logits_summary(torch, logits)
        summary = {"length": length, "logits": stats, "device_id": int(backend.token.item())}
        prior = reference["chunks"][str(length)] if reference else None
        path = directory / f"{length}.bin"
        blocks = chain(((None, logits),), state_blocks(backend, layers, length))
        with path.open("rb" if reference else "xb") as stream:
            records = compare_chunk(torch, stream, blocks, prior, summary)
        state = summary["state"]
        require("active state blocks", state["blocks"], 2 * len(gdn) + len(ple) + 4 * len(attention) * length // PAGE_SIZE)
        summary["passed"] = stats["finite"] and summary["device_id"] == stats["argmax"] and not state["nonfinite_blocks"]
        if prior is not None:
            summary["reference_logits"] = prior["logits"]
            summary["passed"] &= (stats["argmax"] == prior["logits"]["argmax"]
                                  and stats["tolerance"] is None and not state["tolerance"]["blocks"])
        else:
            receipt[str(length)] = {"logits": stats, "blocks": records}
        report["chunks"].append(summary)
        emit("chunk_summary", **summary)
    if not all(chunk["passed"] for chunk in report["chunks"]):
        return 1
    if args.save:
        notes = {key: report[key] for key in ("artifact", "manifest_sha256", "contract", "source")}
        write_json(receipt_path, {**notes, "artifact_verification": {"ok": True}, "chunks": receipt})
    return 0


def run(args, report):
    ids, report["ids_sha256"] = read_ids(args.ids_file)
    verify_artifact(args.artifact, report)
    manifest_bytes = (args.artifact / "artifact.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    buckets, _ = artifact_contract(manifest)
    for bucket in buckets.values():
        layer_contract(bucket["metadata"])
    weights = manifest["shared_readonly"]
    report.update(target=manifest["target"], manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                  weights_digest={key: weights[key] for key in ("digest_kind", "sha256")})

    import flagmega
    import torch
    import triton
    from flagmega.serving.backend import ArtifactBackend

    if not (getattr(torch, "corex", False) and torch.cuda.is_available() and torch.cuda.device_count() == 1):
        raise RuntimeError("Expose exactly one CoreX MR100 through CUDA_VISIBLE_DEVICES")
    gpu = torch.cuda.get_device_name(0)
    if not re.search(r"\bMR[- ]?V?100\b", gpu, re.IGNORECASE):
        raise RuntimeError(f"Expected a CoreX MR100, got {gpu}")
    report.update(
        source=str(Path(flagmega.__file__).resolve()), gpu=gpu, torch=str(torch.__version__), triton=triton.__version__,
        flagtree_revision=os.environ.get("FLAGTREE_REVISION") or getattr(triton, "__git_version__", None),
    )
    if args.save:
        args.save.mkdir(mode=0o700, exist_ok=False)
    torch.set_num_threads(1)
    with torch.inference_mode():
        backend = ArtifactBackend.load(args.artifact, device="cuda:0", cuda_graph=False, warmups=0)
        try:
            return run_chunks(torch, backend, args, ids, report)
        finally:
            backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--ids-file", type=Path, required=True, help="4096 whitespace-separated input IDs")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--save", type=Path, help="Create a new private reference directory")
    mode.add_argument("--reference", type=Path, help="Read a completed reference directory")
    args = parser.parse_args()
    job = os.environ.get("FLAGMEGA_JOB_DIR")
    output = Path(job) / "result.json" if job else None
    artifact = args.artifact.resolve()
    if args.save and args.save.resolve().is_relative_to(artifact):
        parser.error("--save must be outside the artifact")
    if output and any(output.resolve().is_relative_to(root) for root in
                      (artifact, (args.save or args.reference).resolve())):
        parser.error("FLAGMEGA_JOB_DIR must be outside the artifact and snapshot directories")
    report = {
        "schema": SCHEMA, "command": [sys.executable, *sys.argv], "artifact": str(artifact),
        "mode": "save" if args.save else "compare", "directory": str((args.save or args.reference).resolve()),
        "chunks": [],
    }
    try:
        code = run(args, report)
    except Exception as error:
        report["error"] = {"type": type(error).__name__, "message": str(error)}
        code = error.returncode if isinstance(error, subprocess.CalledProcessError) else 1
        if type(error).__name__ == "ReviewRequired":
            code = 30
    report.update(status="passed" if code == 0 else "failed", exit_code=code)
    if output:
        write_json(output, report)
    emit("summary", status=report["status"], verification_exit=report.get("artifact_verification", {}).get("exit_code"),
         lengths=[chunk["length"] for chunk in report["chunks"]], error=report.get("error"),
         result=str(output) if output else None)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
