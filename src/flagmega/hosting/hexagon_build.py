# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile a GGUF model into one Hexagon library that the ggml-flagos provider loads.

    flagmega artifact build-hexagon --model models/qwen4-35b-a3b-q4_k_m.json --target hexagon-v81 \\
        --gguf MODEL.gguf --out OUT
    python -m flagmega.hosting.hexagon_build --model models/qwen4-35b-a3b-q4_k_m.json --target hexagon-v81 \\
        --gguf MODEL.gguf --out OUT

The model file describes how a model is split (see ModelSpec and docs/guides/hexagon.md); no code is model-specific.

1. Every part (a range of decoder layers) is compiled to C++ as one decode program and one program per prefill size.
2. Each part's weights are split into chunks that ggml allocates, and C++ codegen emits chunked sources natively.
3. All programs are compiled and linked into OUT/<library>.
4. OUT/decode-s<i>/assets/ggml/ gets each part's manifest, and OUT/parts.txt lists the parts for the provider.

llama.cpp owns the weights and the KV cache at run time: the library holds code only. An interrupted build continues
with the programs that are missing; --force renders all of them again.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flagmega.io.file_integrity import hash_file, write_json_atomic

IMPORTERS = ("ggml_decoder", "qwen4_exp")
_BUILD_INPUTS_FILE = "build_inputs.json"
_PROVIDER_FILES = ("manifest.txt", "derived.bin", "init.bin")
_GGUF_DIGEST_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


def gguf_fingerprint(gguf_path: Path) -> dict[str, Any]:
    resolved = gguf_path.expanduser().resolve()
    stat = resolved.stat()
    key = (str(resolved), stat.st_size, stat.st_mtime_ns)
    cached = _GGUF_DIGEST_CACHE.get(key)
    if cached is None:
        cached = {"file": resolved.name, "nbytes": stat.st_size, "sha256": hash_file(resolved)}
        _GGUF_DIGEST_CACHE[key] = cached
    return dict(cached)


def _program_build_inputs(
    spec: ModelSpec,
    gguf_fp: dict[str, Any],
    index: int,
    *,
    target: str,
    context: int,
    phase: str,
    tokens: int,
) -> dict[str, Any]:
    return {
        "schema": "flagmega.hexagon-program-build-inputs/v1",
        "target": target,
        "context": context,
        "phase": phase,
        "tokens": tokens,
        "part_index": index,
        "layers": list(spec.parts[index]),
        "role": spec.role(index),
        "importer": spec.importer,
        "host_embedding": spec.host_embedding,
        "host_output": spec.host_output,
        "numerics": spec.numerics[phase],
        "gguf": gguf_fp,
    }


def _part_build_inputs(
    spec: ModelSpec,
    gguf_fp: dict[str, Any],
    index: int,
    *,
    target: str,
    context: int,
    prefill: list[int],
) -> dict[str, Any]:
    return {
        "schema": "flagmega.hexagon-part-build-inputs/v1",
        "name": spec.name,
        "library": spec.library,
        "target": target,
        "context": context,
        "prefill_sizes": list(prefill),
        "part_index": index,
        "layers": list(spec.parts[index]),
        "role": spec.role(index),
        "importer": spec.importer,
        "host_embedding": spec.host_embedding,
        "host_output": spec.host_output,
        "cpu_tensors": list(spec.cpu_tensors),
        "numerics": dict(spec.numerics),
        "max_chunk_mib": spec.max_chunk_mib,
        "gguf": gguf_fp,
    }


def library_build_inputs(
    spec: ModelSpec,
    gguf_path: Path,
    *,
    target: str,
    context: int,
    prefill: list[int] | None = None,
) -> dict[str, Any]:
    return {
        "schema": "flagmega.hexagon-library-build-inputs/v1",
        "name": spec.name,
        "library": spec.library,
        "target": target,
        "context": context,
        "prefill_sizes": list(spec.prefill_sizes if prefill is None else prefill),
        "parts": [list(part) for part in spec.parts],
        "importer": spec.importer,
        "host_embedding": spec.host_embedding,
        "host_output": spec.host_output,
        "cpu_tensors": list(spec.cpu_tensors),
        "numerics": dict(spec.numerics),
        "max_chunk_mib": spec.max_chunk_mib,
        "gguf": gguf_fingerprint(gguf_path),
    }


def _read_stamp(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _provider_digests(directory: Path) -> dict[str, str]:
    return {name: hash_file(directory / name) for name in _PROVIDER_FILES}


def _cached_provider_digests(directory: Path, inputs: dict[str, Any]) -> dict[str, str] | None:
    stamp = _read_stamp(directory / _BUILD_INPUTS_FILE)
    if stamp is None or stamp.get("inputs") != inputs:
        return None
    try:
        digests = _provider_digests(directory)
    except OSError:
        return None
    return digests if digests == stamp.get("sha256") else None


@dataclass(frozen=True)
class ModelSpec:
    """One model file of models/. Unknown and missing fields are errors."""

    name: str
    library: str
    importer: str  # flagmega.importer module: ggml_decoder or qwen4_exp
    layers: int
    parts: tuple[tuple[int, ...], ...]  # "first-last" in the file; together they cover every layer once, in order
    host_embedding: bool  # the token embedding stays on the CPU
    host_output: bool  # the final norm and the LM head stay on the CPU
    cpu_tensors: tuple[str, ...]  # llama.cpp --override-tensor patterns (=CPU) that match the two fields above
    context: int  # KV cells; llama.cpp must run with the same -c
    prefill_sizes: tuple[int, ...]  # tokens per prefill call, largest first
    numerics: dict[str, str]  # flagmega.importer.numerics.dense_decode profile per phase
    max_chunk_mib: int  # largest weight chunk; below 1024, so that a chunk needs 1 GiB of address alignment

    @classmethod
    def load(cls, path: Path) -> ModelSpec:
        return cls.parse(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def parse(cls, data: dict) -> ModelSpec:
        fields = set(cls.__dataclass_fields__)
        if set(data) != fields:
            raise ValueError(f"model file: missing {sorted(fields - set(data))}, unknown {sorted(set(data) - fields)}")
        parts = []
        for text in data["parts"]:
            first, _, last = str(text).partition("-")
            parts.append(tuple(range(int(first), int(last or first) + 1)))
        spec = cls(**{**data, "parts": tuple(parts), "cpu_tensors": tuple(data["cpu_tensors"]),
                      "prefill_sizes": tuple(data["prefill_sizes"])})
        if [i for part in spec.parts for i in part] != list(range(spec.layers)):
            raise ValueError(f"model file: parts must cover layers 0-{spec.layers - 1} once, in order")
        if spec.importer not in IMPORTERS:
            raise ValueError(f"model file: importer must be one of {IMPORTERS}")
        if set(spec.numerics) != {"decode", "prefill"}:
            raise ValueError("model file: numerics needs decode and prefill")
        if list(spec.prefill_sizes) != sorted(set(spec.prefill_sizes), reverse=True):
            raise ValueError("model file: prefill_sizes must be distinct, largest first")
        spec.check_context(spec.context)
        return spec

    @staticmethod
    def check_context(context: int) -> None:
        if context <= 0 or context % 256:
            raise ValueError("the context must be a positive multiple of 256")

    def role(self, index: int) -> str | None:
        """The importer's ``part``. With the output on the CPU no part computes logits."""
        last = index == len(self.parts) - 1 and not self.host_output
        if last:
            return None if index == 0 else "suffix"
        return "prefix" if index == 0 else "middle"


def import_part(spec: ModelSpec, checkpoint, index: int, *, phase: str, tokens: int, context: int):
    from flagmega.importer import GgmlDecoderImporter, Qwen4ExpImporter

    importer = {"ggml_decoder": GgmlDecoderImporter, "qwen4_exp": Qwen4ExpImporter}[spec.importer]
    role = spec.role(index)
    return importer(
        checkpoint, layers=spec.parts[index], part=role, num_blocks=1, block_size=context, execution_phase=phase,
        num_tokens=tokens, numerics=spec.numerics[phase], host_embedding=spec.host_embedding and index == 0,
        last_logits=phase == "prefill" and role in (None, "suffix"),
    ).import_module()


def _artifact_is_valid(program_dir: Path, *, cpp_backend) -> bool:
    """Return True when ``program_dir`` passes FlagMega's artifact verification."""
    from flagmega.artifacts import load_artifact
    from flagmega.errors import FlagMegaError

    try:
        load_artifact(program_dir, backend=cpp_backend, verify_rdata_payload=True)
    except (FlagMegaError, OSError, ValueError):
        return False
    return True


def _relink_prefill_weights(decode_weights: Path, weights: Path) -> bool:
    """Hardlink ``weights`` to ``decode_weights`` before verifying a cached prefill artifact."""
    try:
        if weights.is_file() and not weights.is_symlink() and os.path.samefile(weights, decode_weights):
            return True
        if not weights.parent.is_dir() or weights.parent.is_symlink():
            return False
        if weights.is_dir() and not weights.is_symlink():
            return False
        weights.unlink(missing_ok=True)
        os.link(decode_weights, weights)
    except OSError:
        return False
    return True


def render(spec: ModelSpec, checkpoint, out: Path, *, target: str, context: int, prefill: list[int],
           force: bool, parts: list[int] | None = None) -> None:
    from flagmega.artifacts import load_artifact, write_artifact
    from flagmega.compiler import Compiler
    from flagmega.hosting.compiler_host import default_compiler_host
    from flagmega.options import CompileOptions

    options = CompileOptions(target=target, bufferize_opt_level="optimized")
    cpp_backend = default_compiler_host().codegen_backends.get("cpp")
    gguf_fp = gguf_fingerprint(Path(checkpoint.path))
    for index in range(len(spec.parts)) if parts is None else parts:
        layers = spec.parts[index]
        decode_weights = out / f"decode-s{index}" / "assets" / "rdata.bin"
        for name, phase, tokens in [("decode", "decode", 1), *((f"prefill{n}", "prefill", n) for n in prefill)]:
            directory = out / f"{name}-s{index}"
            weights = directory / "assets" / "rdata.bin"
            stamp_path = directory / _BUILD_INPUTS_FILE
            expected_inputs = _program_build_inputs(
                spec, gguf_fp, index, target=target, context=context, phase=phase, tokens=tokens,
            )
            reusable = (
                not force
                and (directory / "artifact.json").is_file()
                and _read_stamp(stamp_path) == expected_inputs
                and (phase != "prefill" or _relink_prefill_weights(decode_weights, weights))
                and _artifact_is_valid(directory, cpp_backend=cpp_backend)
            )
            if reusable:
                print(f"  reusing {directory.name}", flush=True)
                continue
            start = time.perf_counter()
            shutil.rmtree(directory, ignore_errors=True)
            module = import_part(spec, checkpoint, index, phase=phase, tokens=tokens, context=context)
            compiled = Compiler(options).compile(module).module
            write_artifact(compiled, directory, target=target, checkpoint=checkpoint, emit_executable=True,
                           codegen_backend="cpp", cpp_build_library=False)
            if phase == "prefill":  # the part's decode weights: one copy on disk
                weights.unlink(missing_ok=True)
                os.link(decode_weights, weights)
            load_artifact(directory, backend=cpp_backend, verify_rdata_payload=True)
            write_json_atomic(stamp_path, expected_inputs)
            del module, compiled
            gc.collect()
            print(f"  {directory.name}: layers {layers[0]}-{layers[-1]}, {time.perf_counter() - start:.0f} s",
                  flush=True)


def load_program_ir_module(program_dir: Path):
    """Load and verify the compiled bufferized IR module of a Hexagon part artifact (without requiring rdata.bin)."""
    from flagmega.artifacts.manifest import resolve_artifact_path
    from flagmega.io.file_integrity import hash_file
    from flagmega.ir import load_module

    manifest = json.loads((program_dir / "artifact.json").read_text(encoding="utf-8"))
    sections = manifest.get("sections") or ()
    ir_section = next((sec for sec in sections if sec.get("name") == "ir.python"), None)
    if ir_section is None:
        raise ValueError(f"{program_dir}: artifact.json is missing its 'ir.python' section.")
    ir_path = resolve_artifact_path(program_dir, str(ir_section["path"]))
    if not ir_path.is_file() or ir_path.stat().st_size != int(ir_section["nbytes"]):
        raise ValueError(f"{program_dir}: missing or truncated IR section {ir_section['path']!r}.")
    if hash_file(ir_path) != str(ir_section["sha256"]):
        raise ValueError(f"{program_dir}: IR section SHA-256 mismatch for {ir_section['path']!r}.")
    return load_module(ir_path)


def split_weights(spec: ModelSpec, gguf, out: Path, prefill: list[int],
                  parts: list[int] | None = None) -> tuple[list[Path], list[Path]]:
    """``(chunked C++ sources in program order, chunk list of each part)``."""
    from flagmega.codegen.cpp.hexagon_chunks import chunks_of
    from flagmega.codegen.cpp.renderer import render_hexagon_chunked_source
    from flagmega.hosting.hexagon_provider import coalesce_declared, declared_names, rdata_entries

    work = out / ".ggml"
    sources, chunk_files = [], []
    for index in range(len(spec.parts)) if parts is None else parts:
        decode = out / f"decode-s{index}"
        entries, _, table = rdata_entries(decode)
        named = coalesce_declared(gguf, entries, declared_names(gguf, table, decode))
        chunks, _ = chunks_of(named, max_chunk_bytes=spec.max_chunk_mib << 20)
        for name in ["decode", *(f"prefill{n}" for n in prefill)]:
            module = load_program_ir_module(out / f"{name}-s{index}")
            sources.append(work / f"ck-s{index}" / name / "generated_kernels.cpp")
            sources[-1].parent.mkdir(parents=True, exist_ok=True)
            # One library holds every part, so it cannot carry one part's chunk table.
            chunked_source = render_hexagon_chunked_source(
                module, chunks, emit_table=False, report_chunks=(name == "decode"),
            )
            sources[-1].write_text(chunked_source, encoding="utf-8", newline="\n")
        chunk_files.append(work / f"chunks-s{index}.txt")
        chunk_files[-1].write_text("".join(f"{lo} {hi}\n" for lo, hi in chunks), encoding="utf-8")
    return sources, chunk_files


def build(spec: ModelSpec, gguf_path: Path, out: Path, *, target: str, context: int | None = None,
          force: bool = False, keep_weights: bool = False) -> Path:
    """Build ``out/<library>`` and the manifests beside it; returns the library."""
    from flagmega.codegen.cpp.build import build_hexagon_program_library
    from flagmega.hosting.compiler_host import default_compiler_host
    from flagmega.hosting.hexagon_provider import GgufFile, export_part, record_library
    from flagmega.importer import InPlaceGGUFCheckpoint

    context = context or spec.context
    spec.check_context(context)
    prefill = list(spec.prefill_sizes)
    out.mkdir(parents=True, exist_ok=True)
    library = out / spec.library
    cpp_backend = default_compiler_host().codegen_backends.get("cpp")
    gguf, checkpoint = GgufFile(str(gguf_path)), InPlaceGGUFCheckpoint(gguf_path)
    gguf_fp = gguf_fingerprint(gguf_path)
    sources, provider_parts = [], []
    print(f"[1/2] Compiling {len(spec.parts)} parts x {1 + len(prefill)} programs to C++", flush=True)
    for index in range(len(spec.parts)):
        program_specs = [("decode", "decode", 1), *((f"prefill{n}", "prefill", n) for n in prefill)]
        programs = [out / f"{name}-s{index}" for name, _, _ in program_specs]
        ggml_dir = programs[0] / "assets" / "ggml"
        expected_part_inputs = _part_build_inputs(
            spec, gguf_fp, index, target=target, context=context, prefill=prefill,
        )
        provider_digests = None if force else _cached_provider_digests(ggml_dir, expected_part_inputs)
        done = (
            provider_digests is not None
            and all(
                (out / f"{name}-s{index}" / "artifact.json").is_file()
                and (out / f"{name}-s{index}" / "generated_kernels.cpp").is_file()
                and _read_stamp(out / f"{name}-s{index}" / _BUILD_INPUTS_FILE)
                == _program_build_inputs(
                    spec, gguf_fp, index, target=target, context=context, phase=phase, tokens=tokens,
                )
                for name, phase, tokens in program_specs
            )
            and (
                not keep_weights
                or all(_artifact_is_valid(program, cpp_backend=cpp_backend) for program in programs)
            )
        )
        if done:
            print(f"  reusing part {index}", flush=True)
        else:
            render(spec, checkpoint, out, target=target, context=context, prefill=prefill, force=force, parts=[index])
        part_sources, (chunks,) = split_weights(spec, gguf, out, prefill, parts=[index])
        sources += part_sources
        if not done:
            export_part(gguf, out, out, index, prefill, "llama", library_path=library, chunks_path=chunks)
            provider_digests = _provider_digests(ggml_dir)
        provider_parts.append((ggml_dir, expected_part_inputs, provider_digests))
        if not keep_weights:  # a copy of the part's GGUF tensors: delete it before the next part writes its own
            for program in programs:
                (program / "assets" / "rdata.bin").unlink(missing_ok=True)
    print(f"[2/2] Building {spec.library} from {len(sources)} programs", flush=True)
    shutil.rmtree(f"{library}.objects", ignore_errors=True)  # the kernel headers may have changed
    build_hexagon_program_library(sources, library, target=target)
    for ggml_dir, inputs, digests in provider_parts:
        manifest = ggml_dir / "manifest.txt"
        record_library(manifest, library)
        digests["manifest.txt"] = hash_file(manifest)
        write_json_atomic(ggml_dir / _BUILD_INPUTS_FILE, {"inputs": inputs, "sha256": digests})
    (out / "parts.txt").write_text(
        "".join(f"{(out / f'decode-s{index}').resolve()}\n" for index in range(len(spec.parts))), encoding="utf-8")
    write_json_atomic(
        out / _BUILD_INPUTS_FILE,
        {
            **library_build_inputs(spec, gguf_path, target=target, context=context, prefill=prefill),
            "library_sha256": hash_file(library),
        },
    )
    return library


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="model recipe JSON file")
    parser.add_argument("--target", required=True, help="hexagon-v73 or hexagon-v81")
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--context", type=int, help="KV cells (default: the model file's)")
    parser.add_argument("--force", action="store_true", help="render every program again")
    parser.add_argument("--keep-weights", action="store_true", help="keep the weight images after the build")
    args = parser.parse_args(argv)
    if not args.gguf.is_file():
        parser.error(f"no such file: {args.gguf}")
    os.environ.setdefault("FLAGMEGA_HEXAGON_REQUIRE_KERNELS", "1")  # no call may fall back to scalar loops unnoticed
    start = time.perf_counter()
    library = build(ModelSpec.load(args.model), args.gguf, args.out, target=args.target, context=args.context,
                    force=args.force, keep_weights=args.keep_weights)
    print(f"{library}: {(time.perf_counter() - start) / 60:.0f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
