#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build the built-in NextN draft and fixed-width SM120 verification artifacts."""

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from flagmega.artifacts.rdata import _aliases_rdata_owner
from flagmega.artifacts.readonly_layout import relocate_readonly
from flagmega.evaluator.backends.numpy_backend import iter_numpy_materialized_constant_assets
from flagmega.importer import GGUFCheckpoint
from flagmega.importer.models.qwen3_5.dense import Qwen35DenseImporter
from flagmega.importer.models.qwen3_5.mtp import Qwen35MTPImporter
from flagmega.ir import emit_module, load_module, verify_buffer_plan

MTP_DIR = Path(__file__).resolve().parent
HERE = MTP_DIR.parent
for _path in (MTP_DIR, HERE / "benchmark"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
CACHE = HERE / ".local/cache"
ARTIFACTS = HERE / ".local/optimize/artifacts"
BASELINE_SUITE = ARTIFACTS / "baseline_mtp_suite"
BASELINE_T6 = ARTIFACTS / "baseline_verify_t6"
PROFILE_INPUT = CACHE / "profile_input_t6.pt"
CHECKPOINT = Path("/home/sunnycase/.cache/flagtree-gguf-validation/qwen3.8-27b-IQ4_XS-pure.gguf")
TARGET = "nvidia-sm120"
ARTIFACT_NAMES = ("draft_mtp1", *(f"verify_t{rows}" for rows in range(1, 7)))
DRAFT_KV_NAMES = tuple(f"draft_kv_t{rows}" for rows in range(1, 7))


def flagmega(*args):
    command = [sys.executable, "-m", "flagmega", *map(str, args), "--json"]
    print(f"$ {shlex.join(command)}", flush=True)
    result = subprocess.run(command, capture_output=True, text=True)
    print(result.stdout, end="", flush=True)
    print(result.stderr, end="", file=sys.stderr, flush=True)
    result.check_returncode()
    payload = json.loads(result.stdout)
    if payload.get("ok") is not True:
        raise RuntimeError(f"FlagMega did not return success for {args}")
    return payload


def seed_triton_cache():
    job_dir = os.environ.get("FLAGMEGA_JOB_DIR")
    cache_dir = os.environ.get("TRITON_CACHE_DIR")
    destinations = set()
    if job_dir:
        job_cache = Path(job_dir) / "triton-cache"
        destinations.add(job_cache.resolve())
        cache_dir = cache_dir or str(job_cache)
    if cache_dir:
        destinations.add(Path(cache_dir).resolve())
        os.environ["TRITON_CACHE_DIR"] = cache_dir
    source = CACHE / "triton-seed"
    for destination in destinations - {source.resolve()}:
        for root, _, files in os.walk(source):
            target = destination / Path(root).relative_to(source)
            target.mkdir(parents=True, exist_ok=True)
            for name in files:
                path = target / name
                if not path.exists():
                    shutil.copy2(Path(root) / name, path)


def save_triton_cache():
    cache_dir = os.environ.get("TRITON_CACHE_DIR")
    destination = CACHE / "triton-seed"
    if cache_dir and Path(cache_dir).resolve() != destination.resolve():
        for binary in Path(cache_dir).glob("*/*.cubin"):
            target = destination / binary.parent.name
            if not (target / binary.name).exists():
                shutil.copytree(binary.parent, target, dirs_exist_ok=True)


def compile_phase(module, ir_dir, name, placement):
    source = emit_module(module, ir_dir / f"{name}.py")
    flagmega("verify", source, "--expect-stage", "imported", "--expect-dialect", "high_level")
    # compile emits an artifact directory even when the suffix is .py.
    boundary = ir_dir / f"{name}.allocated.py"
    placement_args = () if placement is None else ("--placement", placement)
    flagmega("compile", "--input", source, "--target", TARGET, "--codegen-backend", "triton",
             *placement_args, "--stop-after", "bufferize", "--output", boundary)
    allocated = boundary / "ir/final.py"
    flagmega("verify", allocated, "--expect-stage", "allocated_tir", "--expect-dialect", "bufferized_tir")
    # This revision has scheduling and synchronization stages after Bufferize.
    finished = ir_dir / f"{name}.bufferized.py"
    flagmega("resume", "--input", allocated, "--target", TARGET, "--codegen-backend", "triton",
             *placement_args, "--output", finished)
    final = finished / "ir/final.py"
    flagmega("verify", final, "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir")
    return load_module(final)


def readonly_owners(plan):
    return [buffer for buffer in plan.buffers
            if buffer.storage == "rdata" and not _aliases_rdata_owner(buffer)]


def constant_identities(module, checkpoint):
    owners = readonly_owners(verify_buffer_plan(module))
    fingerprints = {output: recipe.fingerprint for recipe in module.constant_recipes for output in recipe.outputs}
    # Small computed constants can have different recipe graphs after
    # pruning or vectorization. Match the actual packed bytes.
    small_keys = [b.weight_key for b in owners if b.nbytes <= 1 << 20]
    for key, value in iter_numpy_materialized_constant_assets(module, checkpoint, outputs=small_keys):
        if hasattr(value, "numpy"):
            value = value.numpy()
        fingerprints[key] = hashlib.sha256(value.tobytes()).hexdigest()
    return {b.id: (fingerprints.get(b.weight_key, b.weight_key), b.dtype, b.shape, b.strides,
                   b.nbytes, b.component_stride_bytes, b.distributed_storage_kind)
            for b in owners}


def target_offsets(module, checkpoint, canonical_plan, canonical_identities):
    """Match fixed-width readonly owners to the canonical single-row artifact."""
    canonical = {b.id: b for b in readonly_owners(canonical_plan)}
    by_identity = defaultdict(list)
    for identity, signature in canonical_identities.items():
        by_identity[signature].append(canonical[identity])

    signatures = constant_identities(module, checkpoint)
    offsets, claimed = {}, set()
    for buffer in sorted(readonly_owners(verify_buffer_plan(module)), key=lambda b: b.offset):
        signature = signatures[buffer.id]
        match = min((b for b in by_identity[signature] if b.id not in claimed),
                    key=lambda b: (b.id != buffer.id, abs(b.offset - buffer.offset)), default=None)
        if match is None:
            raise ValueError(f"No canonical readonly span for {buffer.id} ({buffer.nbytes} bytes)")
        offsets[buffer.id] = match.offset
        claimed.add(match.id)
    return offsets


def draft_layout(target_plan, draft_plan):
    def tied_weight(buffer):
        key = buffer.weight_key.split(".")[0]
        return key if key.endswith("_embed_tokens_weight") or key == "w_lm_head_weight" else None

    target_by_key = {tied_weight(b): b for b in readonly_owners(target_plan) if tied_weight(b)}
    physical = {p.id: p for p in draft_plan.physical_buffers}
    groups = {}
    for buffer in readonly_owners(draft_plan):
        groups.setdefault(buffer.physical_id, []).append(buffer)

    offsets, aliases = {}, []
    cursor = target_plan.rdata_bytes
    for physical_id, buffers in sorted(groups.items(), key=lambda item: physical[item[0]].offset):
        allocation = physical[physical_id]
        alignment = max(draft_plan.alignment, *(b.alignment for b in buffers))
        buffer = buffers[0]
        match = target_by_key.get(tied_weight(buffer))
        if match is not None:
            if (len(buffers) != 1 or buffer.nbytes != match.nbytes
                    or allocation.nbytes != buffer.nbytes):
                raise ValueError(f"Unexpected common draft readonly owner {buffer.weight_key}")
            start = match.offset - buffer.mem_span.start.fixed_value
            aliases.append({"draft": buffer.id, "target": match.id, "offset": match.offset,
                            "nbytes": match.nbytes})
        else:
            start = (cursor + alignment - 1) // alignment * alignment
            cursor = start + allocation.nbytes
        for buffer in buffers:
            offsets[buffer.id] = start + buffer.mem_span.start.fixed_value
    if len(aliases) != 2:
        raise ValueError(f"Expected shared embedding and LM head owners, found {aliases}")
    alignment = max(target_plan.alignment, draft_plan.alignment)
    return offsets, (cursor + alignment - 1) // alignment * alignment, aliases


def emit_phase(module, offsets, shared_nbytes, path, checkpoint_path, ir_dir):
    module = relocate_readonly(module, offsets, nbytes=shared_nbytes)
    relocated = emit_module(module, ir_dir / f"{path.name}.relocated.py")
    flagmega("verify", relocated, "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir")
    flagmega("resume", "--input", relocated, "--stop-after", "bufferized_tir", "--target", TARGET,
             "--checkpoint", checkpoint_path, "--codegen-backend", "triton", "--emit-executable",
             "--rdata-cache-dir", CACHE / "rdata-cache", "--output", path)
    flagmega("artifact", "verify", path)


def verify_suite_artifact(path, config):
    artifact = flagmega("artifact", "verify", path)["artifact"]
    name = path.name
    if (artifact["target"], artifact["codegen_backend"], artifact["status"]) != (TARGET, "triton", "executable"):
        raise ValueError(f"{name} is not a {TARGET} Triton executable")
    if artifact["rdata"]["nbytes"] != config["shared_nbytes"]:
        raise ValueError(f"{name} does not use the suite's readonly extent")
    codegen = artifact["codegen"]
    default_mesh = {"hierarchy": [4, 8], "hierarchy_levels": "bb", "name": "yx"}
    if config["placement"] is None and (not codegen["use_tle"] or codegen["grid_mesh"] != default_mesh):
        raise ValueError(f"{name} does not use the default yx=4x8/bb Triton-TLE mesh")
    is_kv_sync = name in DRAFT_KV_NAMES
    if config["placement"] == "x=1/b" and (codegen["mesh_hierarchy"], codegen["mesh_levels"],
                                         codegen["mesh_axis_names"]) != ([1], ["b"], ["block_x"]):
        raise ValueError(f"{name} does not use the x=1/b placement")
    rows = 1 if name == "draft_mtp1" else int(name.rsplit("t", 1)[1])
    metadata = artifact["metadata"]
    if metadata["tokens_per_call"] != rows:
        raise ValueError(f"{name} does not verify {rows} rows")
    if (name == "draft_mtp1" or is_kv_sync) and metadata["imported_layer_indices"] != [64]:
        raise ValueError(f"{name} does not use the checkpoint's built-in layer 64")
    if is_kv_sync and metadata["mode"] != "mtp-kv-sync":
        raise ValueError(f"{name} does not expose headless draft KV synchronization")
    if config.get("transactional_commit") and name.startswith("verify_t") and rows > 1:
        if metadata.get("gdn_trace") != "qkv-projection-input":
            raise ValueError(f"{name} does not export its GDN trace")


def extend_suite(suite, checkpoint_path, placement):
    config = json.loads((suite / "suite.json").read_text())
    if (config["checkpoint"], config["target"], config["codegen_backend"], config["placement"]) != (
            str(checkpoint_path), TARGET, "triton", placement):
        raise ValueError("The existing suite uses a different checkpoint, target, backend, or placement")
    if config.get("transactional_commit"):
        raise ValueError("Use a full build for a transactional suite")
    reused = ARTIFACT_NAMES[:-1]
    for name in reused:
        verify_suite_artifact(suite / name, config)

    canonical = suite / "verify_t1/ir/final.py"
    flagmega("verify", canonical, "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir")
    canonical_module = load_module(canonical)
    canonical_plan = verify_buffer_plan(canonical_module)
    size = config["shared_nbytes"]
    if canonical_plan.rdata_bytes != size:
        raise ValueError("The verified T1 readonly plan does not match the suite's shared extent")
    checkpoint = GGUFCheckpoint(checkpoint_path)
    identities = constant_identities(canonical_module, checkpoint)
    name = "verify_t6"
    ir_dir = suite / "ir"
    ir_dir.mkdir(exist_ok=True)
    try:
        imported = Qwen35DenseImporter(checkpoint, _fixed_tokens=6, _expose_hidden=True).import_module()
        target = compile_phase(imported, ir_dir, name, placement)
        offsets = target_offsets(target, checkpoint, canonical_plan, identities)
        emit_phase(target, offsets, size, suite / name, checkpoint_path, ir_dir)
    except Exception as error:
        write_suite_receipt(suite, checkpoint_path, placement, config["target_rdata_bytes"], size,
                            config["aliases"], verified=reused, failure={"artifact": name, "error": str(error)})
        raise
    write_suite_receipt(suite, checkpoint_path, placement, config["target_rdata_bytes"], size, config["aliases"])


def build_suite(suite, checkpoint_path, placement):
    ir_dir = suite / "ir"
    ir_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = GGUFCheckpoint(checkpoint_path)
    draft = compile_phase(Qwen35MTPImporter(checkpoint).import_module(), ir_dir,
                          "draft_mtp1", placement)
    target = compile_phase(Qwen35DenseImporter(checkpoint, _fixed_tokens=1, _expose_hidden=True).import_module(),
                           ir_dir, "verify_t1", placement)
    target_plan = verify_buffer_plan(target)
    draft_plan = verify_buffer_plan(draft)
    draft_offsets, size, aliases = draft_layout(target_plan, draft_plan)
    transactional = placement == "x=1/b"
    draft_identities = constant_identities(draft, checkpoint) if transactional else None
    original_offsets = {b.id: b.offset for b in readonly_owners(target_plan)}
    identities = constant_identities(target, checkpoint)
    verified = []
    try:
        name = "verify_t1"
        emit_phase(target, original_offsets, size, suite / name, checkpoint_path, ir_dir)
        verified.append(name)
        name = "draft_mtp1"
        emit_phase(draft, draft_offsets, size, suite / name, checkpoint_path, ir_dir)
        verified.append(name)
        del target, draft
        if transactional:
            for rows, name in enumerate(DRAFT_KV_NAMES, 1):
                imported = Qwen35MTPImporter(checkpoint, num_tokens=rows, kv_sync=True).import_module()
                kv = compile_phase(imported, ir_dir, name, placement)
                canonical = target_offsets(kv, checkpoint, draft_plan, draft_identities)
                relocated_offsets = {b.offset: draft_offsets[b.id] for b in readonly_owners(draft_plan)}
                offsets = {key: relocated_offsets[offset] for key, offset in canonical.items()}
                emit_phase(kv, offsets, size, suite / name, checkpoint_path, ir_dir)
                verified.append(name)
        for rows in range(2, 7):
            name = f"verify_t{rows}"
            imported = Qwen35DenseImporter(checkpoint, _fixed_tokens=rows, _expose_hidden=True,
                                           _expose_gdn_trace=transactional, _gdn_out_of_place=transactional).import_module()
            target = compile_phase(imported, ir_dir, name, placement)
            offsets = target_offsets(target, checkpoint, target_plan, identities)
            emit_phase(target, offsets, size, suite / name, checkpoint_path, ir_dir)
            verified.append(name)
    except Exception as error:
        write_suite_receipt(suite, checkpoint_path, placement, target_plan.rdata_bytes, size, aliases,
                            verified=verified, failure={"artifact": name, "error": str(error)})
        raise
    write_suite_receipt(suite, checkpoint_path, placement, target_plan.rdata_bytes, size, aliases,
                        verified=verified)


def write_suite_receipt(suite, checkpoint_path, placement, target_size, size, aliases,
                        *, verified=None, failure=None):
    transactional = placement == "x=1/b"
    names = (*ARTIFACT_NAMES, *DRAFT_KV_NAMES) if transactional else ARTIFACT_NAMES
    receipt = {"target": TARGET, "codegen_backend": "triton", "placement": placement,
               "checkpoint": str(checkpoint_path), "artifacts": list(names),
               "verified_artifacts": list(names if verified is None else verified),
               "build_status": "failed" if failure else "succeeded",
               "target_rdata_bytes": target_size, "target_layout": "verify_t1 original offsets",
               "shared_nbytes": size, "aliases": aliases}
    if transactional:
        receipt["transactional_commit"] = True
        receipt["draft_kv_extra_readonly_bytes"] = 0
    if failure:
        receipt["build_failure"] = failure
    (suite / "suite.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


def publish_profile(suite, profile_artifact, profile_input):
    if profile_artifact:
        profile_artifact.parent.mkdir(parents=True, exist_ok=True)
        if not profile_artifact.exists():
            profile_artifact.symlink_to(suite / "verify_t6", target_is_directory=True)
        if profile_artifact.resolve() != suite / "verify_t6":
            raise ValueError(f"{profile_artifact} already names another artifact")
        flagmega("artifact", "verify", profile_artifact)
    if profile_input:
        from numerics_mtp import save_profile_input

        save_profile_input(suite / "verify_t6", profile_input)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=BASELINE_SUITE)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--placement", help="Override the compiler's default placement for a candidate.")
    parser.add_argument("--reuse-existing", action="store_true",
                        help="Verify the existing draft and T1–T5 artifacts and build only T6.")
    parser.add_argument("--profile-artifact", type=Path)
    parser.add_argument("--profile-input", type=Path)
    args = parser.parse_args()
    suite = args.suite.resolve()
    baseline = suite == BASELINE_SUITE and args.placement is None
    profile_artifact = args.profile_artifact or (BASELINE_T6 if baseline else None)
    profile_input = args.profile_input or (PROFILE_INPUT if baseline else None)
    seed_triton_cache()
    build = extend_suite if args.reuse_existing else build_suite
    try:
        build(suite, args.checkpoint.resolve(), args.placement)
        publish_profile(suite, profile_artifact, profile_input)
    finally:
        save_triton_cache()


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from error
