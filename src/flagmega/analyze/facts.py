# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Structural facts about every kernel of an executable artifact.

The analysis subject is the artifact itself, not a graph IR checkpoint: the
launch graph's operators are its kernels.  Facts are collected from three
artifact-owned sources -- the manifest, the final IR, and the generated
program sources -- without executing generated code.
"""

from __future__ import annotations

import ast
import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any

from flagmega.analyze.model import jsonable
from flagmega.artifacts import ARTIFACT_SCHEMA, ARTIFACT_SCHEMA_V3, load_artifact
from flagmega.artifacts.manifest import parse_sections, verify_sections
from flagmega.artifacts.program_sources import PROGRAM_SOURCE_KIND
from flagmega.artifacts.reader import read_artifact_manifest
from flagmega.errors import ArtifactError
from flagmega.io.artifact_paths import resolve_artifact_path

PROGRAM_INVOCATIONS = "FLAGMEGA_KERNEL_PROGRAMS"
PROGRAM_EXECUTION = "FLAGMEGA_PROGRAM_EXECUTION"


@dataclass(frozen=True)
class CallFact:
    """One kernel call inside a generated program."""

    name: str
    semantic_op: str | None = None
    semantic_candidate: str | None = None
    kernel: str | None = None
    lowered_from: str | None = None

    @property
    def resolved(self) -> bool:
        return self.semantic_op is not None

    def to_data(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "semantic_op": self.semantic_op,
            "semantic_candidate": self.semantic_candidate,
            "kernel": self.kernel,
            "lowered_from": self.lowered_from,
        }


@dataclass(frozen=True)
class KernelFact:
    """One generated program: a kernel in the artifact's launch graph."""

    entry_symbol: str
    program_kind: str
    invocation_kind: str
    grid: tuple[int, ...]
    num_warps: int | None
    maxnreg: int | None
    requires_grid_wide_sync: bool
    launches: int
    calls: tuple[CallFact, ...]
    functions: tuple[str, ...]

    @property
    def resolved_calls(self) -> tuple[CallFact, ...]:
        return tuple(call for call in self.calls if call.resolved)

    @property
    def semantic_ops(self) -> tuple[str, ...]:
        return tuple(sorted({call.semantic_op for call in self.resolved_calls if call.semantic_op is not None}))

    def to_data(self) -> dict[str, Any]:
        return {
            "entry_symbol": self.entry_symbol,
            "program_kind": self.program_kind,
            "invocation_kind": self.invocation_kind,
            "grid": list(self.grid),
            "num_warps": self.num_warps,
            "maxnreg": self.maxnreg,
            "requires_grid_wide_sync": self.requires_grid_wide_sync,
            "launches": self.launches,
            "functions": list(self.functions),
            "calls": [call.to_data() for call in self.calls],
        }


@dataclass(frozen=True)
class ArtifactFacts:
    """Everything the analysis rules may know about an artifact."""

    artifact: str
    target: str
    entry: str
    semantic_hash: str
    manifest_sha256: str
    codegen_backend: str
    functions: tuple[str, ...]
    kernels: tuple[KernelFact, ...]
    launches: int
    semantic_ops: Mapping[str, int]
    program_execution_schema: str | None
    source_paths: tuple[str, ...] = ()
    ir_path: str | None = None

    def to_data(self) -> dict[str, Any]:
        return {
            "artifact": self.artifact,
            "target": self.target,
            "entry": self.entry,
            "semantic_hash": self.semantic_hash,
            "manifest_sha256": self.manifest_sha256,
            "codegen_backend": self.codegen_backend,
            "functions": list(self.functions),
            "launches": self.launches,
            "semantic_ops": jsonable(dict(sorted(self.semantic_ops.items()))),
            "program_execution_schema": self.program_execution_schema,
            "kernels": [kernel.to_data() for kernel in self.kernels],
        }


def _literal_assignment(path: Path, name: str) -> Any:
    """Read a literal module-level assignment without executing the module."""

    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return None
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
            continue
        try:
            return ast.literal_eval(node.value)
        except (ValueError, SyntaxError, TypeError):
            return None
    return None


def _program_declarations(
    artifact: Path,
    records: Any,
    *,
    single_program: bool = False,
) -> tuple[dict[str, Mapping[str, Any]], Mapping[str, Any] | None]:
    invocations: dict[str, Mapping[str, Any]] = {}
    execution: Mapping[str, Any] | None = None
    for record in records if isinstance(records, (list, tuple)) else ():
        if not isinstance(record, Mapping) or not isinstance(record.get("source"), str):
            continue
        source = artifact / record["source"]
        declared = _literal_assignment(source, PROGRAM_INVOCATIONS)
        for entry in declared if isinstance(declared, (list, tuple)) else ():
            if not isinstance(entry, Mapping):
                continue
            symbol = entry.get("entry_symbol", entry.get("symbol") if single_program else None)
            if isinstance(symbol, str):
                invocations[symbol] = entry
        if execution is None:
            declared_execution = _literal_assignment(source, PROGRAM_EXECUTION)
            if isinstance(declared_execution, Mapping):
                execution = declared_execution
    return invocations, execution


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _function_index(execution: Mapping[str, Any] | None) -> tuple[tuple[str, ...], dict[str, list[str]]]:
    if not isinstance(execution, Mapping):
        return (), {}
    functions: list[str] = []
    by_entry: dict[str, list[str]] = {}
    for function in execution.get("functions", ()):
        if not isinstance(function, Mapping) or not isinstance(function.get("function"), str):
            continue
        name = function["function"]
        functions.append(name)
        for step in function.get("steps", ()):
            if (
                isinstance(step, Mapping)
                and step.get("kind") == "program"
                and isinstance(step.get("symbol"), str)
            ):
                by_entry.setdefault(step["symbol"], []).append(name)
    return tuple(functions), by_entry


def _single_program_events(codegen: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    """Walk the generated schedule of an entry and its device callees."""

    definitions = codegen.get("device_functions")
    schedules = {
        record["function"]: record["schedule"]
        for record in definitions if isinstance(record, Mapping)
        and isinstance(record.get("function"), str) and isinstance(record.get("schedule"), Mapping)
    } if isinstance(definitions, (list, tuple)) else {}
    events: list[Mapping[str, Any]] = []

    def visit(local_events: Any) -> None:
        for event in local_events if isinstance(local_events, (list, tuple)) else ():
            if not isinstance(event, Mapping):
                continue
            events.append(event)
            if event.get("kind") == "loop":
                visit(event.get("events"))
            elif event.get("kind") == "function_call" and isinstance(event.get("callee"), str):
                schedule = schedules.pop(event["callee"], None)
                if schedule is not None:
                    visit_schedule(schedule)

    def visit_schedule(schedule: Mapping[str, Any]) -> None:
        for key in ("consumer_events", "producer_events", "auxiliary_events"):
            visit(schedule.get(key, ()))

    visit(codegen.get("entry_events", ()))
    if isinstance(pipeline := codegen.get("pipeline_schedule"), Mapping):
        # The entry events already contain the pipeline's consumer events.
        for key in ("producer_events", "auxiliary_events"):
            visit(pipeline.get(key, ()))
    return tuple(events)


def _call_identities(module) -> dict[str, tuple[str | None, str | None]]:
    calls_by_node: dict[str, tuple[str | None, str | None]] = {}
    for node in module.nodes:
        if node.op != "tir.call":
            continue
        callee = node.attrs.get("callee")
        lowered_from = node.metadata.get("lowered_from")
        calls_by_node[node.id] = (
            None if callee is None else str(callee),
            None if lowered_from is None else str(lowered_from),
        )
    return calls_by_node


def _manifest_analysis_scope(manifest: Mapping[str, Any]) -> Mapping[str, Any]:
    if manifest.get("schema") != ARTIFACT_SCHEMA_V3:
        return manifest
    anchor_id = manifest.get("anchor_bucket_id")
    buckets = manifest.get("buckets")
    if isinstance(buckets, (list, tuple)):
        for bucket in buckets:
            if isinstance(bucket, Mapping) and bucket.get("id") == anchor_id:
                return bucket
    raise ArtifactError(f"Multi-bucket artifact is missing anchor bucket {anchor_id!r}.")


def _assemble_facts(artifact, manifest, dispatches, calls_by_node, manifest_sha256) -> ArtifactFacts:
    if manifest.get("status") != "executable":
        raise ArtifactError("Analysis requires an executable artifact, not compiler IR.")
    scope = _manifest_analysis_scope(manifest)
    codegen = scope.get("codegen")
    if not isinstance(codegen, Mapping):
        raise ArtifactError("Executable artifact records no codegen descriptor to analyze.")
    records = codegen.get("kernels")
    if records is not None and not isinstance(records, (list, tuple)):
        raise ArtifactError("Executable artifact records no kernels to analyze.")
    single_program = not records

    invocations, execution = _program_declarations(
        artifact, codegen.get("program_sources"), single_program=single_program)
    declared_execution = codegen.get("program_execution")
    if isinstance(declared_execution, Mapping):
        execution = declared_execution
    functions, functions_by_entry = _function_index(execution)

    if single_program:
        symbol = codegen.get("symbol")
        sources = codegen.get("program_sources", ())
        aliases = codegen.get("program_entry_aliases", {})
        if (
            not isinstance(symbol, str)
            or not symbol
            or not codegen.get("grid")
            or (sources and symbol not in aliases and not any(symbol in source["symbols"] for source in sources))
        ):
            raise ArtifactError("Executable artifact records no kernels to analyze.")
        events = _single_program_events(codegen)
        record = dict(codegen, entry_symbol=symbol)
        record.setdefault("calls", tuple(dict.fromkeys(
            event["call"] for event in events
            if event.get("kind") in {"tir.kernel_call", "pipeline_kernel_call"} and isinstance(event.get("call"), str)
        )))
        record.setdefault("requires_grid_wide_sync", any(
            (event.get("kind") == "barrier" and event.get("scope") in {"grid", "device"})
            or (event.get("barrier_before") and event.get("barrier_scope") in {"grid", "device"})
            for event in events
        ))
        records = (record,)
        if not functions:
            entry = str(scope.get("entry") or manifest.get("default_entry") or manifest.get("entry") or "")
            functions = (entry,) if entry else ()
            functions_by_entry[symbol] = list(functions)

    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        if not isinstance(record, Mapping):
            continue
        symbol = record.get("entry_symbol") or record.get("symbol")
        if isinstance(symbol, str) and symbol:
            grouped.setdefault(symbol, []).append(record)
    if not grouped:
        raise ArtifactError("Executable artifact records no kernels to analyze.")

    kernels: list[KernelFact] = []
    semantic_ops: dict[str, int] = {}
    for symbol in sorted(grouped):
        launches = grouped[symbol]
        declaration = invocations.get(symbol, launches[0])
        raw_calls = declaration.get("calls") or launches[0].get("calls") or ()
        calls: list[CallFact] = []
        for name in raw_calls:
            node_id = str(name)
            callee, lowered_from = calls_by_node.get(node_id, (None, None))
            if callee is None and single_program and "::" in node_id:
                # Inlined calls include the caller path in generated events.
                node_id = node_id.rsplit("::", 1)[-1]
                callee, lowered_from = calls_by_node.get(node_id, (None, None))
            if callee is None and "." in node_id:
                # Variant-qualified call sites (for example a split recurrent
                # kernel's ``core`` program) share their base call node.
                callee, lowered_from = calls_by_node.get(node_id.rsplit(".", 1)[0], (None, None))
            semantic_op, semantic_candidate = dispatches.get(callee, (None, None)) if callee else (None, None)
            calls.append(
                CallFact(
                    name=str(name),
                    semantic_op=semantic_op,
                    semantic_candidate=semantic_candidate,
                    kernel=callee,
                    lowered_from=lowered_from,
                )
            )
        kernel = KernelFact(
            entry_symbol=symbol,
            program_kind=str(declaration.get("program_kind") or launches[0].get("program_kind") or "unknown"),
            invocation_kind=str(
                declaration.get("invocation_kind") or launches[0].get("invocation_kind") or "program"
            ),
            grid=tuple(int(value) for value in (declaration.get("grid") or launches[0].get("grid") or ())),
            num_warps=_optional_int(declaration.get("num_warps", launches[0].get("num_warps"))),
            maxnreg=_optional_int(declaration.get("maxnreg", launches[0].get("maxnreg"))),
            requires_grid_wide_sync=bool(
                declaration.get("requires_grid_wide_sync", launches[0].get("requires_grid_wide_sync", False))
            ),
            launches=len(launches),
            calls=tuple(calls),
            functions=tuple(functions_by_entry.get(symbol, ())),
        )
        for semantic_op in kernel.semantic_ops:
            semantic_ops[semantic_op] = semantic_ops.get(semantic_op, 0) + 1
        kernels.append(kernel)

    return ArtifactFacts(
        artifact=str(artifact),
        target=str(manifest.get("target", "")),
        entry=str(scope.get("entry") or manifest.get("default_entry") or manifest.get("entry") or ""),
        semantic_hash=str(scope.get("semantic_hash") or manifest.get("semantic_hash") or ""),
        manifest_sha256=manifest_sha256,
        codegen_backend=str(manifest.get("codegen_backend")),
        functions=functions,
        kernels=tuple(kernels),
        launches=sum(kernel.launches for kernel in kernels),
        semantic_ops=dict(sorted(semantic_ops.items())),
        program_execution_schema=(
            None if not isinstance(execution, Mapping) else str(execution.get("schema", ""))
        ),
    )


def _ir_literals(path: Path | None) -> tuple[dict, dict]:
    """Index dispatches and calls from the generated builder syntax."""

    dispatches, calls = {}, {}
    if path is None:
        return dispatches, calls
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        keywords = {item.arg: item.value for item in node.keywords}
        name = _string_literal(keywords.get("name")) or _string_literal(keywords.get("id"))
        if not name:
            continue
        if node.func.attr == "kernel_definition" and isinstance(dispatch := keywords.get("dispatch"), ast.Call):
            attributes = {item.arg: _string_literal(item.value) for item in dispatch.keywords}
            dispatches[name] = (attributes.get("semantic_op"), attributes.get("semantic_candidate"))
        elif node.func.attr == "call" and (callee := _string_literal(keywords.get("callee"))):
            metadata = keywords.get("metadata")
            lowered = None
            if isinstance(metadata, ast.Dict):
                lowered = next((
                    _string_literal(value) for key, value in zip(metadata.keys, metadata.values, strict=True)
                    if _string_literal(key) == "lowered_from"
                ), None)
            calls[name] = (callee, lowered)
    return dispatches, calls


def _string_literal(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _static_manifest(artifact: Path) -> tuple[dict, tuple[str, ...], str | None, str]:
    manifest = read_artifact_manifest(artifact)
    if manifest.get("schema") not in {ARTIFACT_SCHEMA, ARTIFACT_SCHEMA_V3}:
        raise ArtifactError(f"Expected an artifact with schema {ARTIFACT_SCHEMA} or {ARTIFACT_SCHEMA_V3}.")
    scope = _manifest_analysis_scope(manifest)
    sections = parse_sections(scope.get("sections"))
    sources = tuple(section.path for kind in ("codegen.triton-python/v1", PROGRAM_SOURCE_KIND)
                    for section in sections if section.kind == kind)
    ir = next((section.path for section in sections if section.name == "ir.python"), None)
    if ir and not resolve_artifact_path(artifact, ir).is_file():
        ir = None
    verify_sections(artifact, tuple(section for section in sections if section.path == ir or section.path in sources))
    codegen = scope.get("codegen")
    if isinstance(codegen, Mapping):
        records = codegen.get("program_sources", ())
        if isinstance(records, (list, tuple)) and any(
            not isinstance(record, Mapping) or record.get("source") not in sources for record in records
        ):
            raise ArtifactError("Program source is missing from the artifact sections.")
    return manifest, sources, ir, sha256((artifact / "artifact.json").read_bytes()).hexdigest()


def _published_manifest(artifact: Path) -> tuple[dict, tuple[str, ...], str | None, str]:
    for root in (artifact, *artifact.parents):
        published = root / "published.json"
        if not published.is_file():
            continue
        document = json.loads(published.read_text(encoding="utf-8"))
        if not isinstance(document, dict) or document.get("schema") != "flagmega.optimize.published-artifacts/v1":
            raise ArtifactError(f"Invalid published artifact manifest: {published}")
        entries = document.get("entries", {})
        entry = entries.get(artifact.relative_to(root).as_posix()) if isinstance(entries, dict) else None
        if isinstance(entry, dict):
            return _published_entry(root, artifact, entry)
    raise ArtifactError(f"No artifact.json or matching published artifact entry at {artifact}.")


def _published_entry(root: Path, artifact: Path, entry: Mapping) -> tuple[dict, tuple[str, ...], str | None, str]:
    files = entry.get("files")
    manifest_sha = entry.get("artifact_sha256")
    if not isinstance(files, Mapping) or not isinstance(manifest_sha, str) or len(manifest_sha) != 64:
        raise ArtifactError("Invalid published artifact entry.")
    source, ir = None, None
    for name, expected in sorted(files.items()):
        filename = Path(name).name
        if filename != "generated_kernels.py" and not name.endswith("bufferized_tir/final.py"):
            continue
        path = resolve_artifact_path(root, name)
        try:
            relative = path.relative_to(artifact).as_posix()
        except ValueError as error:
            raise ArtifactError(f"Published artifact entry references a file outside {artifact}.") from error
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ArtifactError(f"Published artifact file does not match its digest: {path}")
        if filename == "generated_kernels.py":
            source = relative
        else:
            ir = relative
    if source is None:
        raise ArtifactError("Published artifact has no pinned generated_kernels.py.")
    invocations = _literal_assignment(artifact / source, PROGRAM_INVOCATIONS)
    execution = _literal_assignment(artifact / source, PROGRAM_EXECUTION)
    codegen = {
        "kernels": invocations,
        "program_execution": execution,
        "program_sources": [{"source": source}],
    }
    manifest = {
        "status": "executable", "target": entry.get("target"), "codegen_backend": "triton", "codegen": codegen,
        "entry": execution.get("entry", "") if isinstance(execution, Mapping) else "",
    }
    return manifest, (source,), ir, manifest_sha


def collect_artifact_facts(
    path: str | Path, *, verify_rdata_payload: bool = True, static_only: bool = False,
) -> ArtifactFacts:
    """Describe artifact kernels. Static queries validate source bytes and parse literals only."""

    artifact = Path(path).resolve()
    if static_only:
        load = _static_manifest if (artifact / "artifact.json").is_file() else _published_manifest
        manifest, sources, ir, manifest_sha = load(artifact)
        dispatches, calls = _ir_literals(resolve_artifact_path(artifact, ir) if ir else None)
        facts = _assemble_facts(artifact, manifest, dispatches, calls, manifest_sha)
        return replace(facts, source_paths=sources, ir_path=ir)
    manifest, module = load_artifact(artifact, verify_rdata_payload=verify_rdata_payload)
    dispatches = {
        definition.name: (getattr(definition.dispatch, "semantic_op", None),
                          getattr(definition.dispatch, "semantic_candidate", None))
        for definition in module.kernel_definitions
    }
    manifest_sha = sha256((artifact / "artifact.json").read_bytes()).hexdigest()
    return _assemble_facts(artifact, manifest, dispatches, _call_identities(module), manifest_sha)
