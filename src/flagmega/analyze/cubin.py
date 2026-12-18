# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Collect static program facts from NVIDIA Triton cache entries."""

from __future__ import annotations

import json
import re
import subprocess
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any

from flagmega.analyze.facts import collect_artifact_facts
from flagmega.analyze.model import digest
from flagmega.errors import ArtifactError
from flagmega.io.file_integrity import hash_file, write_json_atomic

CUBIN_SCHEMA = "flagmega.cubin-evidence/v1"

_SUFFIXES = frozenset({".json", ".ptx", ".sass", ".cubin"})
_SM_LIMITS = {"nvidia-sm89": (48, 100 << 10), "nvidia-sm90": (64, 228 << 10), "nvidia-sm120": (48, 100 << 10)}
_COMMENTS = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)
_ENTRY = re.compile(r"\.entry\s+([\w.$]+)")
_OP = re.compile(r"^\s*(?:[\w.$]+:\s*)*(?:@!?[%\w.]+\s+)?([a-z]\w*(?:\.[\w:]+)*)(?=\s|$)", re.I)
_PTX_BODY = re.compile(r"(?:\.(?:visible|weak)\s+)?\.(?:entry|func)\b[^;{}]*\{")
_SM = re.compile(r"(?:sm[_-]?|cuda:)(\d+)", re.I)
_PTX_TARGET = re.compile(r"(?m)^\s*\.target\s+(sm_\d+)", re.I)
_SASS_TARGET = re.compile(r"(?im)^\s*(?:arch\s*=|code for)\s*(sm_\d+)")
_RESOURCE = re.compile(r"\b(REG|STACK|SMEM|SHARED)\s*:\s*(\d+)", re.I)


@dataclass(frozen=True)
class CubinProgramFacts:
    """Resource use and instruction counts for one cache specialization."""

    symbol: str
    sha256: str
    target: str
    source_files: Mapping[str, str] = field(default_factory=dict)
    registers: int | None = None
    stack_frame_bytes: int = 0
    local_loads: int = 0
    local_stores: int = 0
    shared_memory_bytes: int = 0
    num_warps: int | None = None
    threads_per_cta: int | None = None
    theoretical_occupancy_waves: int | None = None
    occupancy_limiter: str | None = None
    instruction_source: str = "metadata"
    instruction_count: int = 0
    ld_global_128: int = 0
    ld_global_64: int = 0
    ld_global_32_or_less: int = 0
    tma_bulk_loads: int = 0
    bar_sync_count: int = 0
    mbarrier_count: int = 0
    pdl_wait_count: int = 0
    pdl_launch_dependents_count: int = 0
    pdl_release_position: str = "none"

    def to_data(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CubinFacts:
    """Normalized evidence from one scan, optionally bound to an artifact."""

    cache_dir: str
    programs: tuple[CubinProgramFacts, ...] = ()
    target: str | None = None
    artifact: str | None = None
    manifest_sha256: str | None = None

    def to_data(self) -> dict[str, Any]:
        return {
            "schema": CUBIN_SCHEMA,
            "cache_dir": self.cache_dir,
            "target": self.target,
            "artifact": self.artifact,
            "manifest_sha256": self.manifest_sha256,
            "programs": [program.to_data() for program in self.programs],
        }


def _number(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _first(*values: int | None) -> int | None:
    return next((value for value in values if value is not None), None)


def _target(value: Any) -> str:
    if isinstance(value, Mapping):
        value = f"cuda:{value.get('arch')}" if value.get("backend") == "cuda" else ""
    text = str(value or "").strip().lower()
    if match := _SM.search(text):
        return f"nvidia-sm{match[1]}"
    if text.isdigit():
        return f"nvidia-sm{text}"
    return text


def estimate_occupancy(
    target: str, registers: int | None, shared_memory_bytes: int, num_warps: int | None,
) -> tuple[int | None, str | None]:
    """Estimate resident CTAs per SM under the warp, register and shared-memory limits."""

    limits = _SM_LIMITS.get(_target(target))
    if limits is None or not num_warps or registers is None:
        return None, None
    warps, shared = limits
    resources = {"warps": warps // num_warps}
    if registers:
        regs_per_warp = ((registers * 32 + 255) // 256) * 256
        resources["registers"] = 65536 // (regs_per_warp * num_warps)
    if shared_memory_bytes:
        resources["shared_memory"] = shared // shared_memory_bytes
    limiter = min(resources, key=resources.__getitem__)
    return resources[limiter], limiter


def _ptx_opcodes(text: str) -> list[str]:
    # The first opcode after each statement boundary can follow directives,
    # labels or nested scopes. Match the opcode at the start of its line.
    text = _PTX_BODY.sub("{", text)
    opcodes = []
    for statement in text.split(";")[:-1]:
        for line in statement.splitlines():
            candidate = line.strip()
            while candidate.startswith(("{", "}")):
                candidate = candidate[1:].lstrip()
            match = _OP.match(candidate)
            if match:
                opcodes.append(match[1].lower())
                break
    return opcodes


def _sass_opcodes(text: str) -> list[str]:
    return [
        match[1].lower()
        for line in _COMMENTS.sub("", text).splitlines()
        if ";" in line and (match := _OP.match(line.split(";", 1)[0]))
    ]


def _load_width(op: str) -> int:
    parts = op.split(".")
    if op.startswith("ldg."):
        return 128 if "128" in parts else 64 if "64" in parts else 32
    bits = re.fullmatch(r"[busf](\d+)", parts[-1])
    vector = next((int(part[1:]) for part in parts if part in ("v2", "v4", "v8")), 1)
    return (int(bits[1]) if bits else 32) * vector


def _instruction_counts(ops: Sequence[str]) -> dict[str, int | str]:
    counts: Counter[str] = Counter()
    release = None
    for index, op in enumerate(ops):
        if op.startswith(("ld.global", "ldg.e")):
            width = _load_width(op)
            key = "ld_global_128" if width >= 128 else "ld_global_64" if width == 64 else "ld_global_32_or_less"
        elif op.startswith(("griddepcontrol.launch_dependents", "griddepcontrol.launchdependents", "preexit")):
            key = "pdl_launch_dependents_count"
            if release is None:
                release = index / len(ops)
        else:
            key = next((name for prefixes, name in _OP_COUNTS if op.startswith(prefixes)), "")
        if key:
            counts[key] += 1
    position = "none"
    if release is not None:
        position = "prologue" if release < 0.25 else "epilogue" if release > 0.75 else "mid"
    return dict(counts, instruction_count=len(ops), pdl_release_position=position)


_OP_COUNTS = (
    (("ld.local", "ldl"), "local_loads"),
    (("st.local", "stl"), "local_stores"),
    (("cp.async.bulk", "utmaldg"), "tma_bulk_loads"),
    (("bar.sync", "barrier.sync"), "bar_sync_count"),
    (("mbarrier",), "mbarrier_count"),
    (("griddepcontrol.wait", "acqbulk"), "pdl_wait_count"),
)


def _declared_bytes(ptx: str, space: str) -> int:
    pattern = rf"\.{space}\b[^;]*?\.[busf](\d+)\s+[%\w$]+(?:\[(\d+)\])?\s*;"
    return sum((int(bits) + 7) // 8 * int(count or 1) for bits, count in re.findall(pattern, ptx))


def _ptx_threads(ptx: str) -> int | None:
    shape = re.search(r"\.(?:reqntid|maxntid)\s+(\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?", ptx)
    return int(shape[1]) * int(shape[2] or 1) * int(shape[3] or 1) if shape else None


def _ptx_function(text: str, symbol: str) -> str:
    header = re.search(
        rf"\.(?:entry|func)\s+{re.escape(symbol)}(?=\s|\()[^;{{]*\{{",
        text,
    )
    if header is None:
        return text
    depth = 1
    for index in range(header.end(), len(text)):
        depth += (text[index] == "{") - (text[index] == "}")
        if depth == 0:
            return text[header.start():index + 1]
    return text[header.start():]


def _read_metadata(raw: bytes) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except (ValueError, UnicodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _disassemble(path: Path, runner: Callable | None) -> str:
    argv = ["cuobjdump", "--dump-resource-usage", "--dump-sass", str(path)]
    try:
        result = (runner(argv) if runner else
                  subprocess.run(argv, capture_output=True, text=True, check=False, errors="replace"))
    except (OSError, subprocess.SubprocessError):
        return ""
    if isinstance(result, (str, bytes)):
        return result.decode(errors="replace") if isinstance(result, bytes) else result
    if getattr(result, "returncode", 0) != 0:
        return ""
    output = getattr(result, "stdout", "") or ""
    return output.decode(errors="replace") if isinstance(output, bytes) else output


def _sass_sections(sass: str, symbol: str) -> str:
    sections = re.split(r"(?im)^\s*Function\s*:?\s+([^\s:]+)\s*:?\s*$", sass)
    matches = [body for name, body in zip(sections[1::2], sections[2::2], strict=True) if name == symbol]
    if not matches and len(set(sections[1::2])) == 1:
        matches = sections[2::2]
    return "\n".join(matches) if len(sections) > 1 else sass


def _program(
    symbol: str, target: str, paths: Mapping[str, Path], contents: Mapping[str, bytes],
    meta: Mapping[str, Any], ptx: str, sass: str, root: Path, fallback_warps: int | None,
) -> CubinProgramFacts:
    sass = _sass_sections(sass, symbol)
    resources = {key.upper(): int(value) for key, value in _RESOURCE.findall(_COMMENTS.sub("", sass))}
    sass_ops = _sass_opcodes(sass)
    ptx_ops = _ptx_opcodes(ptx) if not sass_ops else []
    source = "sass" if sass_ops else "ptx" if ptx else "metadata"
    registers = _first(resources.get("REG"), _number(meta.get("num_regs")), _number(meta.get("n_regs")))
    shared = _first(
        _number(meta.get("shared")), resources.get("SMEM"), resources.get("SHARED"), _declared_bytes(ptx, "shared"),
    ) or 0
    stack = _first(resources.get("STACK"), _number(meta.get("ptxas_stack_frame_bytes")), _declared_bytes(ptx, "local"))
    threads = _number(meta.get("threads_per_cta")) or _ptx_threads(ptx)
    warps = _number(meta.get("num_warps")) or ((threads + 31) // 32 if threads else fallback_warps)
    waves, limiter = estimate_occupancy(target, registers, shared, warps)
    counts = _instruction_counts(sass_ops or ptx_ops)
    if not counts.get("local_loads") and _number(meta.get("ptxas_spill_load_bytes")):
        counts["local_loads"] = 1
    if not counts.get("local_stores") and _number(meta.get("ptxas_spill_store_bytes")):
        counts["local_stores"] = 1
    hashes = {suffix: sha256(raw).hexdigest() for suffix, raw in contents.items()}
    if ".cubin" in paths:
        hashes[".cubin"] = hash_file(paths[".cubin"])
    if sass and ".sass" not in contents:
        hashes["cuobjdump"] = sha256(sass.encode()).hexdigest()
    return CubinProgramFacts(
        symbol=symbol,
        sha256=digest(hashes),
        target=target,
        source_files={suffix: path.relative_to(root).as_posix() for suffix, path in sorted(paths.items())},
        registers=registers,
        stack_frame_bytes=stack or 0,
        shared_memory_bytes=shared,
        num_warps=warps,
        threads_per_cta=threads or (warps * 32 if warps else None),
        theoretical_occupancy_waves=waves,
        occupancy_limiter=limiter,
        instruction_source=source,
        **counts,
    )


def _match_entries(symbol: str, entries: Mapping[str, int | None]) -> list[str]:
    if symbol in entries:
        return [symbol]
    return sorted(name for name in entries if name.startswith(symbol) or symbol.startswith(name))


def _scan_entry(
    root: Path, stem: str, paths: Mapping[str, Path], target: str,
    entries: Mapping[str, int | None] | None, disassemble: bool, runner: Callable | None,
) -> CubinProgramFacts | None:
    contents = {suffix: path.read_bytes() for suffix, path in paths.items() if suffix != ".cubin"}
    meta = _read_metadata(contents.get(".json", b""))
    if not meta and not (paths.keys() - {".json"}):
        return None
    if paths.keys() == {".json"} and not {"name", "target", "num_warps", "num_regs", "n_regs", "shared"} & meta.keys():
        return None
    ptx = _COMMENTS.sub("", contents.get(".ptx", b"").decode(errors="replace"))
    sass = contents.get(".sass", b"").decode(errors="replace")
    entry = _ENTRY.search(ptx)
    symbol = entry[1] if entry else str(meta.get("name") or stem)
    program_ptx = _ptx_function(ptx, symbol)
    matches = _match_entries(symbol, entries) if entries is not None else []
    if entries is not None and len(matches) != 1:
        return None
    hint = _target(meta.get("target")) or _target(meta.get("arch"))
    if not hint and (match := _PTX_TARGET.search(ptx) or _SASS_TARGET.search(sass)):
        hint = _target(match[1])
    if target and hint and hint != target:
        return None
    if disassemble and ".cubin" in paths and not sass:
        sass = _disassemble(paths[".cubin"], runner)
        if not hint and (match := _SASS_TARGET.search(sass)):
            hint = _target(match[1])
    if target and hint and hint != target:
        return None
    warps = entries[matches[0]] if entries is not None else None
    return _program(symbol, hint or target, paths, contents, meta, program_ptx, sass, root, warps)


def collect_cubin_facts(
    cache_dir: str | Path, *, artifact: str | Path | None = None, target: str | None = None,
    disassemble: bool = False, runner: Callable | None = None, verify_rdata_payload: bool = True,
) -> CubinFacts:
    """Scan cache specializations deterministically, with optional SASS disassembly."""

    root = Path(cache_dir).resolve()
    if not root.is_dir():
        raise ArtifactError(f"Triton cache directory does not exist: {root}")
    artifact_facts = collect_artifact_facts(artifact, verify_rdata_payload=verify_rdata_payload) if artifact else None
    selected = _target(target or (artifact_facts.target if artifact_facts else None))
    if target and artifact_facts and selected != _target(artifact_facts.target):
        raise ArtifactError(f"Requested target {target!r} differs from artifact target {artifact_facts.target!r}.")
    entries = (
        {kernel.entry_symbol: kernel.num_warps for kernel in artifact_facts.kernels} if artifact_facts else None
    )
    groups: dict[tuple[Path, str], dict[str, Path]] = defaultdict(dict)
    for path in sorted(root.rglob("*")):
        if path.suffix in _SUFFIXES and not path.name.startswith("__grp__") and path.is_file():
            groups[path.parent, path.stem][path.suffix] = path
    programs = [
        program for (_, stem), paths in groups.items()
        if (program := _scan_entry(root, stem, paths, selected, entries, disassemble, runner)) is not None
    ]
    targets = {program.target for program in programs}
    return CubinFacts(
        cache_dir=str(root),
        programs=tuple(sorted(programs, key=lambda program: (program.symbol, tuple(program.source_files.values())))),
        target=selected or (next(iter(targets)) or None if len(targets) == 1 else None),
        artifact=artifact_facts.artifact if artifact_facts else None,
        manifest_sha256=artifact_facts.manifest_sha256 if artifact_facts else None,
    )


def _evidence_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.suffix == ".json" and not path.is_dir() else path / "manifest.json"


def write_cubin_evidence(facts: CubinFacts, output: str | Path) -> dict[str, Any]:
    """Write a self-contained snapshot of the normalized evidence and its digest."""

    path = _evidence_path(output)
    data = facts.to_data()
    manifest = {**data, "evidence_sha256": digest(data)}
    write_json_atomic(path, manifest)
    return manifest


def load_cubin_evidence(path: str | Path) -> CubinFacts:
    """Load a pinned evidence snapshot without accessing the original cache."""

    source = _evidence_path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("schema") != CUBIN_SCHEMA:
            raise ValueError(f"expected schema {CUBIN_SCHEMA}")
        if data.pop("evidence_sha256", None) != digest(data):
            raise ValueError("evidence sha256 mismatch")
        data.pop("schema")
        programs = tuple(CubinProgramFacts(**program) for program in data.pop("programs"))
        return CubinFacts(programs=programs, **data)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ArtifactError(f"Cannot read cubin evidence {source}: {error}.") from error
