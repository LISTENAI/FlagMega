# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Collect and pin Triton TTGIR dumps for every program of an artifact.

``ttg.convert_layout`` is a property of the compiler's own IR, not of the
Python source an agent can read.  A dump only counts as evidence when the
tool collected it from a real Triton compilation, matched every program
entry to an artifact kernel, and pinned the bytes it will analyze.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any

from flagmega.errors import ArtifactError

TTGIR_SCHEMA = "flagmega.ttgir-evidence/v1"

_TARGET_RE = re.compile(r'"?ttg\.target"?\s*=\s*"([^"]+)"')
_WARPS_RE = re.compile(r'"ttg\.num-warps"\s*=\s*(\d+)')


def triton_target(target: str) -> str | None:
    """Map an artifact target name onto the Triton backend target string."""

    family, _, arch = target.partition("-")
    if family == "nvidia" and arch.startswith("sm") and arch[2:].isdigit():
        return f"cuda:{arch[2:]}"
    if family == "amd" and arch.startswith("gfx"):
        return f"hip:{arch}"
    if family == "ascend":
        return "npu"
    return None


def supports_ttgir(target: str) -> bool:
    """Whether this target uses Triton GPU IR for its compiled kernels."""
    return triton_target(target) != "npu"


# ---------------------------------------------------------------------------
# ttg.convert_layout: parsing and structural facts


@dataclass(frozen=True)
class ConvertLayoutOp:
    """One ``ttg.convert_layout`` operation in a pinned TTGIR dump."""

    in_layout: str
    out_layout: str
    line: int

    def to_data(self) -> dict[str, Any]:
        return {"from": self.in_layout, "to": self.out_layout, "line": self.line}


def _balanced(text: str, start: int, opener: str, closer: str) -> int:
    """Return the index just past the closer matching ``text[start]``."""

    depth = 0
    index = start
    while index < len(text):
        char = text[index]
        if char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return index + 1
        index += 1
    raise ArtifactError(
        f"TTGIR contains an unbalanced {opener!r} at offset {start}; the dump is truncated.")


def _tensor_layout(type_text: str) -> str:
    """Return the layout suffix of a ``tensor<shape x dtype, layout>`` type."""

    inner = type_text[len("tensor<"):-1]
    depth = 0
    last_comma = -1
    for index, char in enumerate(inner):
        if char in "<{([":
            depth += 1
        elif char in ">})]":
            depth -= 1
        elif char == "," and depth == 0:
            last_comma = index
    layout = inner[last_comma + 1:] if last_comma >= 0 else ""
    return " ".join(layout.split())


def parse_convert_layouts(text: str) -> tuple[ConvertLayoutOp, ...]:
    """Parse every ``ttg.convert_layout`` of one TTGIR module, in source order.

    Layout attributes nest angle brackets and may span lines, so the types are
    read with balanced-bracket scanning instead of a regular expression.
    """

    ops: list[ConvertLayoutOp] = []
    position = 0
    marker = "ttg.convert_layout"
    while True:
        index = text.find(marker, position)
        if index < 0:
            return tuple(ops)
        position = index + len(marker)
        cursor = position
        while cursor < len(text) and text[cursor] in " \t\r\n":
            cursor += 1
        if cursor >= len(text) or text[cursor] != "%":
            continue
        while cursor < len(text) and text[cursor] not in " :\r\n":
            cursor += 1
        while cursor < len(text) and text[cursor] in " \t\r\n":
            cursor += 1
        if cursor < len(text) and text[cursor] == "{":
            cursor = _balanced(text, cursor, "{", "}")
            while cursor < len(text) and text[cursor] in " \t\r\n":
                cursor += 1
        if cursor >= len(text) or text[cursor] != ":":
            continue
        cursor += 1
        while cursor < len(text) and text[cursor] in " \t\r\n":
            cursor += 1
        if not text.startswith("tensor<", cursor):
            continue
        source_end = _balanced(text, cursor, "<", ">")
        source_layout = _tensor_layout(text[cursor:source_end])
        cursor = source_end
        while cursor < len(text) and text[cursor] in " \t\r\n":
            cursor += 1
        if not text.startswith("->", cursor):
            continue
        cursor += 2
        while cursor < len(text) and text[cursor] in " \t\r\n":
            cursor += 1
        if not text.startswith("tensor<", cursor):
            continue
        target_end = _balanced(text, cursor, "<", ">")
        target_layout = _tensor_layout(text[cursor:target_end])
        ops.append(
            ConvertLayoutOp(
                in_layout=source_layout,
                out_layout=target_layout,
                line=text.count("\n", 0, index) + 1,
            )
        )
        position = target_end


@dataclass(frozen=True)
class TtgirProgramFacts:
    """One artifact program with the layout changes its TTGIR performs."""

    symbol: str
    sha256: str
    target: str
    num_warps: int | None
    specializations: int
    convert_layouts: tuple[ConvertLayoutOp, ...]

    @property
    def convert_layout_count(self) -> int:
        return len(self.convert_layouts)

    @property
    def transitions(self) -> tuple[dict[str, Any], ...]:
        counts: dict[tuple[str, str], int] = {}
        for op in self.convert_layouts:
            key = (op.in_layout, op.out_layout)
            counts[key] = counts.get(key, 0) + 1
        return tuple(
            {"from": source, "to": target, "count": counts[source, target]}
            for source, target in sorted(counts)
        )

    def to_data(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "sha256": self.sha256,
            "target": self.target,
            "num_warps": self.num_warps,
            "specializations": self.specializations,
            "convert_layout_count": self.convert_layout_count,
            "transitions": [dict(item) for item in self.transitions],
            "convert_layouts": [op.to_data() for op in self.convert_layouts],
        }


@dataclass(frozen=True)
class TtgirFacts:
    """The parsed primary dump of every program in one pinned evidence set."""

    evidence: str
    artifact: str
    manifest_sha256: str
    target: str
    triton_target: str | None
    programs: tuple[TtgirProgramFacts, ...]

    def to_data(self) -> dict[str, Any]:
        return {
            "schema": TTGIR_SCHEMA,
            "evidence": self.evidence,
            "artifact": self.artifact,
            "manifest_sha256": self.manifest_sha256,
            "target": self.target,
            "triton_target": self.triton_target,
            "programs": [program.to_data() for program in self.programs],
        }


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _nonempty(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ArtifactError(f"{name} must be a non-empty string in the TTGIR evidence manifest.")
    return value


@dataclass(frozen=True)
class _PinnedEntry:
    symbol: str
    path: Path
    sha256: str
    target: str
    num_warps: int | None
    primary: bool


def _pinned_entries(root: Path, manifest: Mapping[str, Any]) -> dict[str, list[_PinnedEntry]]:
    records = manifest.get("entries")
    if not isinstance(records, list) or not records:
        raise ArtifactError(f"{root / 'manifest.json'} records no pinned TTGIR entries.")
    entries: dict[str, list[_PinnedEntry]] = {}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ArtifactError(f"TTGIR evidence entries[{index}] must be an object.")
        symbol = _nonempty(record.get("symbol"), f"entries[{index}].symbol")
        kind = record.get("kind", "ttgir")
        if kind != "ttgir":
            raise ArtifactError(f"entries[{index}].kind must be 'ttgir', not {kind!r}.")
        path_text = _nonempty(record.get("path"), f"entries[{index}].path")
        relative = Path(path_text)
        if relative.is_absolute() or ".." in relative.parts:
            raise ArtifactError(
                f"entries[{index}].path {path_text!r} escapes the evidence directory; "
                "pinned dumps are relative to their manifest."
            )
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ArtifactError(
                f"entries[{index}].path {path_text!r} escapes the evidence directory {root}.")
        digest = _nonempty(record.get("sha256"), f"entries[{index}].sha256")
        if not _SHA256_RE.match(digest):
            raise ArtifactError(f"entries[{index}].sha256 must be a sha256 hex digest.")
        target = _nonempty(record.get("target"), f"entries[{index}].target")
        warps = record.get("num_warps")
        if warps is not None and (type(warps) is not int or warps < 1):
            raise ArtifactError(f"entries[{index}].num_warps must be a positive integer or null.")
        primary = record.get("primary")
        if not isinstance(primary, bool):
            raise ArtifactError(f"entries[{index}].primary must be a boolean.")
        entries.setdefault(symbol, []).append(
            _PinnedEntry(symbol=symbol, path=path, sha256=digest, target=target,
                         num_warps=warps, primary=primary))
    return entries


def collect_ttgir_facts(evidence_dir: str | Path) -> TtgirFacts:
    """Parse the pinned primary dump of every program, verifying its bytes."""

    root = Path(evidence_dir).resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise ArtifactError(
            f"{manifest_path}: pinned TTGIR evidence is missing; collect it with "
            "`flagmega analyze ttgir --artifact ... --dump-dir ... --output ...`.")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ArtifactError(f"{manifest_path}: cannot read the TTGIR evidence manifest: {error}.") from error
    if not isinstance(manifest, Mapping):
        raise ArtifactError(f"{manifest_path}: the TTGIR evidence manifest must be an object.")
    if manifest.get("schema") != TTGIR_SCHEMA:
        raise ArtifactError(
            f"{manifest_path}: schema must be {TTGIR_SCHEMA!r}, not {manifest.get('schema')!r}.")
    artifact = _nonempty(manifest.get("artifact"), "artifact")
    if not Path(artifact).is_absolute():
        raise ArtifactError("artifact must be an absolute path in the TTGIR evidence manifest.")
    manifest_sha = _nonempty(manifest.get("manifest_sha256"), "manifest_sha256")
    if not _SHA256_RE.match(manifest_sha):
        raise ArtifactError("manifest_sha256 must be a sha256 hex digest.")
    target = _nonempty(manifest.get("target"), "target")
    _require_ttgir_target(target)
    triton = manifest.get("triton_target")
    if triton is not None:
        triton = _nonempty(triton, "triton_target")

    entries = _pinned_entries(root, manifest)
    programs: list[TtgirProgramFacts] = []
    for symbol in sorted(entries):
        pinned = entries[symbol]
        primaries = [entry for entry in pinned if entry.primary]
        if len(primaries) != 1:
            raise ArtifactError(
                f"TTGIR evidence must mark exactly one primary dump for program {symbol!r}; "
                f"found {len(primaries)}.")
        primary = primaries[0]
        try:
            raw = primary.path.read_bytes()
        except OSError as error:
            raise ArtifactError(f"Cannot read pinned TTGIR dump {primary.path}: {error}.") from error
        if sha256(raw).hexdigest() != primary.sha256:
            raise ArtifactError(
                f"{primary.path}: TTGIR dump changed after collection (sha256 mismatch).")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ArtifactError(f"{primary.path}: TTGIR dump is not UTF-8: {error}.") from error
        header = _TARGET_RE.search(text)
        if header is None:
            raise ArtifactError(f"{primary.path}: not a Triton TTGIR dump (no ttg.target).")
        if header.group(1) != primary.target:
            raise ArtifactError(
                f"{primary.path}: dump target {header.group(1)!r} does not match the pinned "
                f"record {primary.target!r}.")
        programs.append(
            TtgirProgramFacts(
                symbol=symbol,
                sha256=primary.sha256,
                target=primary.target,
                num_warps=primary.num_warps,
                specializations=len(pinned),
                convert_layouts=parse_convert_layouts(text),
            )
        )
    return TtgirFacts(
        evidence=str(root),
        artifact=artifact,
        manifest_sha256=manifest_sha,
        target=target,
        triton_target=triton,
        programs=tuple(programs),
    )


def require_matching_artifact(facts: TtgirFacts, artifact_facts: Any) -> None:
    """Bind pinned evidence to the build's manifest digest."""

    if facts.manifest_sha256 != artifact_facts.manifest_sha256:
        raise ArtifactError(
            "The pinned TTGIR evidence was collected from a different build of the artifact "
            "(artifact.json changed); re-capture it before analyzing.")



@dataclass(frozen=True)
class TtgirDump:
    """One TTGIR file discovered in a Triton dump directory."""

    symbol: str
    source: str
    sha256: str
    target: str
    num_warps: int | None

    def to_data(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "source": self.source,
            "sha256": self.sha256,
            "target": self.target,
            "num_warps": self.num_warps,
        }


@dataclass(frozen=True)
class TtgirEntry:
    """One pinned specialization of one program entry."""

    symbol: str
    source: str
    sha256: str
    target: str
    num_warps: int | None
    primary: bool = False

    def to_data(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "source": self.source,
            "sha256": self.sha256,
            "target": self.target,
            "num_warps": self.num_warps,
            "primary": self.primary,
        }


@dataclass(frozen=True)
class TtgirEvidence:
    """Every program of one artifact with at least one collected dump."""

    artifact: str
    manifest_sha256: str
    target: str
    triton_target: str | None
    entries: tuple[TtgirEntry, ...]
    dump_dir: str = field(default="", repr=False, compare=False)

    def to_data(self) -> dict[str, Any]:
        return {
            "schema": TTGIR_SCHEMA,
            "artifact": self.artifact,
            "manifest_sha256": self.manifest_sha256,
            "target": self.target,
            "triton_target": self.triton_target,
            "entries": [entry.to_data() for entry in self.entries],
        }


def _parse_dump(path: Path, dump_dir: Path) -> TtgirDump:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise ArtifactError(f"Cannot read TTGIR dump {path}: {error}.") from error
    match = _TARGET_RE.search(text)
    if match is None:
        raise ArtifactError(f"{path} is not a Triton TTGIR dump: no ttg.target attribute.")
    warps = _WARPS_RE.search(text)
    return TtgirDump(
        symbol=path.stem,
        source=str(path.relative_to(dump_dir)),
        sha256=sha256(path.read_bytes()).hexdigest(),
        target=match.group(1),
        num_warps=None if warps is None else int(warps.group(1)),
    )


def collect_ttgir_dumps(dump_dir: str | Path) -> tuple[TtgirDump, ...]:
    """Discover every TTGIR file below ``dump_dir`` in a stable order."""

    root = Path(dump_dir).resolve()
    if not root.is_dir():
        raise ArtifactError(f"Triton dump directory is missing: {root}.")
    seen: dict[tuple[str, str], TtgirDump] = {}
    for path in root.rglob("*.ttgir"):
        dump = _parse_dump(path, root)
        seen.setdefault((dump.symbol, dump.sha256), dump)
    if not seen:
        raise ArtifactError(f"No TTGIR dumps were written below {root}.")
    return tuple(sorted(seen.values(), key=lambda dump: (dump.symbol, dump.sha256)))


def _program_symbols(manifest: Mapping[str, Any]) -> tuple[str, ...]:
    codegen = manifest.get("codegen")
    if not isinstance(codegen, Mapping) and isinstance(manifest.get("buckets"), (list, tuple)):
        anchor_id = manifest.get("anchor_bucket_id")
        for bucket in manifest["buckets"]:
            if isinstance(bucket, Mapping) and bucket.get("id") == anchor_id:
                codegen = bucket.get("codegen")
                break
    if not isinstance(codegen, Mapping):
        return ()
    symbols: list[str] = []
    for record in codegen.get("kernels") or ():
        if isinstance(record, Mapping):
            symbol = record.get("entry_symbol") or record.get("symbol")
            if isinstance(symbol, str) and symbol:
                symbols.append(symbol)
    if not symbols:
        for record in codegen.get("program_sources") or ():
            if isinstance(record, Mapping):
                symbol = record.get("symbol")
                if isinstance(symbol, str) and symbol:
                    symbols.append(symbol)
    if not symbols and isinstance(codegen.get("symbol"), str):
        symbols.append(codegen["symbol"])
    return tuple(sorted(set(symbols)))


def _require_ttgir_target(target: str) -> None:
    if not supports_ttgir(target):
        raise ArtifactError(f"TTGIR evidence is unavailable for {target!r} (Triton NPU backend).")


def collect_ttgir_evidence(
    artifact: str | Path,
    dump_dir: str | Path,
    *,
    symbols: Sequence[str] = (),
) -> TtgirEvidence:
    """Match dumps to every program the artifact launches, or fail."""

    root = Path(artifact).resolve()
    manifest_path = root / "artifact.json"
    if not manifest_path.is_file():
        raise ArtifactError(f"FlagMega artifact manifest is missing: {manifest_path}.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "executable":
        raise ArtifactError("TTGIR evidence requires an executable artifact.")
    target = str(manifest.get("target", ""))
    _require_ttgir_target(target)
    expected = tuple(sorted(set(symbols) if symbols else _program_symbols(manifest)))
    if not expected:
        raise ArtifactError("Executable artifact records no program entry symbols to trace.")
    expected_target = triton_target(target)

    dumps = collect_ttgir_dumps(dump_dir)
    by_symbol: dict[str, list[TtgirDump]] = {}
    for dump in dumps:
        by_symbol.setdefault(dump.symbol, []).append(dump)

    missing = [symbol for symbol in expected if symbol not in by_symbol]
    if missing:
        raise ArtifactError(
            "TTGIR dumps are missing for program entries: " + ", ".join(missing)
            + ". Capture them with TRITON_KERNEL_DUMP=1 and TRITON_DUMP_DIR pointed at one directory."
        )

    entries: list[TtgirEntry] = []
    for symbol in expected:
        candidates = by_symbol[symbol]
        if expected_target is not None:
            mismatched = [dump for dump in candidates if dump.target != expected_target]
            if mismatched:
                raise ArtifactError(
                    f"TTGIR dump target {mismatched[0].target!r} for {symbol!r} does not match "
                    f"the artifact target {target!r} ({expected_target!r})."
                )
        primary = min(candidate.sha256 for candidate in candidates)
        for dump in sorted(candidates, key=lambda dump: dump.sha256):
            entries.append(
                TtgirEntry(
                    symbol=symbol,
                    source=dump.source,
                    sha256=dump.sha256,
                    target=dump.target,
                    num_warps=dump.num_warps,
                    primary=dump.sha256 == primary,
                )
            )
    return TtgirEvidence(
        artifact=str(root),
        manifest_sha256=sha256(manifest_path.read_bytes()).hexdigest(),
        target=target,
        triton_target=expected_target,
        entries=tuple(entries),
        dump_dir=str(Path(dump_dir).resolve()),
    )


def write_ttgir_evidence(
    evidence: TtgirEvidence,
    output: str | Path,
    *,
    dump_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Copy pinned TTGIR bytes into ``output`` and write their manifest."""

    source_root = Path(dump_dir if dump_dir is not None else evidence.dump_dir).resolve()
    destination = Path(output).resolve()
    payloads: list[tuple[TtgirEntry, bytes, str]] = []
    for entry in evidence.entries:
        try:
            raw = (source_root / entry.source).read_bytes()
        except OSError as error:
            raise ArtifactError(f"Cannot read TTGIR dump {entry.source}: {error}.") from error
        digest = sha256(raw).hexdigest()
        if digest != entry.sha256:
            raise ArtifactError(f"TTGIR dump {entry.source} changed after collection.")
        name = (f"{entry.symbol}.ttgir"
                if entry.primary else f"{entry.symbol}.{entry.sha256[:12]}.ttgir")
        payloads.append((entry, raw, name))

    destination.mkdir(parents=True, exist_ok=True)
    records = []
    for entry, raw, name in payloads:
        (destination / name).write_bytes(raw)
        records.append({
            "symbol": entry.symbol,
            "kind": "ttgir",
            "path": name,
            "sha256": entry.sha256,
            "target": entry.target,
            "num_warps": entry.num_warps,
            "primary": entry.primary,
            "source": entry.source,
        })
    manifest = {
        **evidence.to_data(),
        "entries": records,
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


__all__ = [
    "TTGIR_SCHEMA",
    "ConvertLayoutOp",
    "TtgirDump",
    "TtgirEntry",
    "TtgirEvidence",
    "TtgirFacts",
    "TtgirProgramFacts",
    "collect_ttgir_dumps",
    "collect_ttgir_evidence",
    "collect_ttgir_facts",
    "parse_convert_layouts",
    "require_matching_artifact",
    "supports_ttgir",
    "triton_target",
    "write_ttgir_evidence",
]
