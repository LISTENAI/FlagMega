# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile a Q4_K_M model into one Hexagon v81 library for ggml-flagos and sign it (see README.md).

Run with the x64 Python of the README after `. .\\env.ps1`:  & $PY build.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
sys.path[:0] = [str(HERE)]

from flagmega.hosting.hexagon_build import ModelSpec, build, library_build_inputs
from sign import package_and_sign

_STAGE_STAMP_FILE = "build_inputs.json"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _expected_stage_stamp(spec: ModelSpec, gguf_path: Path, skel_path: Path, *, context: int) -> dict:
    return {
        "schema": "flagmega.hexagon-stage-build-inputs/v1",
        "build": library_build_inputs(spec, gguf_path, target="hexagon-v81", context=context),
        "skel_sha256": _file_sha256(skel_path) if skel_path.is_file() else None,
    }


def _stage_is_current(stage: Path, model_out: Path, spec: ModelSpec, skel_name: str, expected: dict) -> bool:
    stamp_path = stage / _STAGE_STAMP_FILE
    staged_lib = stage / spec.library
    staged_skel = stage / skel_name
    staged_cat = stage / "flagmega.cat"
    if not (
        stamp_path.is_file()
        and staged_lib.is_file()
        and staged_skel.is_file()
        and staged_cat.is_file()
        and (model_out / "parts.txt").is_file()
    ):
        return False
    if not all(
        all((model_out / f"decode-s{i}" / "assets" / "ggml" / fn).is_file() for fn in ("manifest.txt", "derived.bin", "init.bin"))
        for i in range(len(spec.parts))
    ):
        return False
    try:
        recorded = json.loads(stamp_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(recorded, dict) or recorded.get("build") != expected["build"]:
        return False
    if recorded.get("skel_sha256") != expected["skel_sha256"] or _file_sha256(staged_skel) != expected["skel_sha256"]:
        return False
    if recorded.get("catalog_sha256") != _file_sha256(staged_cat):
        return False
    return recorded.get("library_sha256") == _file_sha256(staged_lib)


def main() -> None:
    out = Path(os.environ.get("FLAGMEGA_WORK_DIR", Path.home() / "fm" / "out"))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="qwen4-35b-a3b", help="MODEL of models/MODEL-q4_k_m.json")
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--ctx", type=int, help="KV capacity in tokens, a multiple of 256 (default: the model file's)")
    parser.add_argument("--force", action="store_true", help="render every program again")
    args = parser.parse_args()
    if not args.gguf.is_file():
        parser.error(f"no such file: {args.gguf}")
    start = time.perf_counter()
    spec = ModelSpec.load(MODELS / f"{args.model}-q4_k_m.json")
    context = args.ctx or spec.context
    spec.check_context(context)
    model_out = out / spec.name
    stage = model_out / "stage"
    skel = out / "libhexagon_buffer_runner_skel.so"
    expected_stamp = _expected_stage_stamp(spec, args.gguf, skel, context=context)
    if not args.force and _stage_is_current(stage, model_out, spec, skel.name, expected_stamp):
        print(f"already built for these inputs: {stage / spec.library} (--force compiles it again)", flush=True)
        return
    library = build(spec, args.gguf, model_out, target="hexagon-v81", context=context, force=args.force)
    print("Signing", flush=True)
    package_and_sign(stage, [skel, library])
    expected_stamp["library_sha256"] = _file_sha256(stage / spec.library)
    expected_stamp["catalog_sha256"] = _file_sha256(stage / "flagmega.cat")
    (stage / _STAGE_STAMP_FILE).write_text(json.dumps(expected_stamp, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Done in {(time.perf_counter() - start) / 60:.0f} min: {stage / spec.library}", flush=True)


if __name__ == "__main__":
    main()
