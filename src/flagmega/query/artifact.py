# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read-only queries for generated kernels and their compiler source chain."""

from __future__ import annotations

import ast
import os
import re
from collections.abc import Iterable
from pathlib import Path

from flagmega.analyze.facts import ArtifactFacts, KernelFact, collect_artifact_facts
from flagmega.io.artifact_paths import resolve_artifact_path
from flagmega.query.domain import _op_definitions, _op_sources, _term_pattern
from flagmega.query.graph import CodebaseGraph
from flagmega.query.registries import related_tests, source_mention

_MAX_REFERENCES = 24


def _assignments(nodes: Iterable[ast.stmt]) -> dict[str, str]:
    return {
        target.id: node.value.id
        for node in nodes if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name)
        for target in node.targets if isinstance(target, ast.Name)
    }


def _source_functions(facts: ArtifactFacts) -> tuple[dict, dict]:
    functions, contents, aliases = {}, {}, {}
    # Per-program sources have priority over the aggregate source.
    for relative in facts.source_paths:
        path = resolve_artifact_path(facts.artifact, relative)
        source = path.read_bytes().decode("utf-8")
        contents[relative] = source.splitlines(keepends=True)
        tree = ast.parse(source, filename=str(path))
        aliases.update(_assignments(tree.body))
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            candidates = [node]
            if node.name.startswith("_flagmega_build_"):
                candidates.extend(item for item in node.body if isinstance(item, ast.FunctionDef))
            for function in candidates:
                start = min((decorator.lineno for decorator in function.decorator_list), default=function.lineno)
                functions[function.name] = (relative, start, function.end_lineno or function.lineno)
    for name in aliases:
        symbol = name
        visited = set()
        while symbol in aliases and symbol not in visited:
            visited.add(symbol)
            symbol = aliases[symbol]
        if symbol in functions:
            functions[name] = functions[symbol]
    return functions, contents


def _match_kernels(facts: ArtifactFacts, kernel: str | None, *, required: bool) -> list[KernelFact]:
    if kernel is None:
        if required:
            raise ValueError("This artifact section requires --kernel NAME.")
        return list(facts.kernels)
    name = kernel.strip().casefold()
    exact = [item for item in facts.kernels if name == item.entry_symbol.casefold()]
    matches = exact or [item for item in facts.kernels if name and name in item.entry_symbol.casefold()]
    if not matches:
        raise ValueError(f"No generated kernel matches {kernel!r}.")
    return matches


def _kernel_row(kernel: KernelFact, spans: dict) -> dict:
    path, start, end = spans.get(kernel.entry_symbol, (None, None, None))
    return {
        "entry_symbol": kernel.entry_symbol, "program_kind": kernel.program_kind, "grid": list(kernel.grid),
        "num_warps": kernel.num_warps, "maxnreg": kernel.maxnreg, "launches": kernel.launches,
        "semantic_ops": list(kernel.semantic_ops), "source_path": path, "line_start": start, "line_end": end,
        "line_count": end - start + 1 if start is not None else None,
    }


def _snippet(path: str, lines: list[str], start: int, end: int, limit: int | None) -> dict:
    stop = min(start + limit - 1, end) if limit is not None else end
    return {
        "path": path, "line_start": start, "line_end": end, "truncated": stop < end,
        "code": "".join(lines[start - 1:stop]),
    }


def _kernel_source(kernels: list[KernelFact], spans: dict, contents: dict, max_lines: int) -> list[dict]:
    snippets = []
    for kernel in kernels:
        span = spans.get(kernel.entry_symbol)
        if span is None:
            continue
        path, start, end = span
        snippets.append({
            "entry_symbol": kernel.entry_symbol,
            **_snippet(path, contents[path], start, end, max_lines or None),
        })
    return snippets


def _call_terms(node: ast.Call) -> set[str]:
    direct = [*node.args, *(keyword.value for keyword in node.keywords)]
    literals = {item.value for item in direct if isinstance(item, ast.Constant) and isinstance(item.value, str)}
    for item in direct:
        if isinstance(item, ast.Dict):
            literals.update(value.value for value in item.values
                            if isinstance(value, ast.Constant) and isinstance(value.value, str))
    function = ast.unparse(node.func)
    return literals | {function, function.removeprefix("F."), function.removeprefix("T.")}


def _ir_snippets(facts: ArtifactFacts, kernels: list[KernelFact], max_lines: int) -> list[dict]:
    if not facts.ir_path:
        return []
    names = {value for kernel in kernels for value in (*kernel.functions, *kernel.semantic_ops, kernel.entry_symbol)}
    names.update(value for kernel in kernels for call in kernel.calls
                 for value in (call.name, call.kernel, call.lowered_from) if value)
    path = resolve_artifact_path(facts.artifact, facts.ir_path)
    source = path.read_bytes().decode("utf-8")
    lines = source.splitlines(keepends=True)
    matches = {
        (node.lineno, node.end_lineno or node.lineno)
        for node in ast.walk(ast.parse(source, filename=str(path)))
        if isinstance(node, ast.Call) and names.intersection(_call_terms(node))
    }
    snippets = []
    remaining = max_lines or None
    last = 0
    for start, end in sorted(matches):
        if remaining == 0:
            break
        if start <= last:
            continue
        limit = min(12, remaining) if remaining is not None else None
        snippets.append(_snippet(facts.ir_path, lines, start, end, limit))
        last = min(start + limit - 1, end) if limit is not None else end
        if remaining is not None:
            remaining -= last - start + 1
    return snippets


def query_artifact(
    artifact_dir: str | Path, *, kernel: str | None = None, section: str = "summary", max_lines: int = 200,
) -> dict:
    """Read generated function spans or matching IR snippets from an artifact."""

    if section not in {"summary", "source", "ir"}:
        raise ValueError("Artifact section must be summary, source, or ir.")
    if type(max_lines) is not int or max_lines < 0:
        raise ValueError("--max-lines must be a non-negative integer.")
    facts = collect_artifact_facts(artifact_dir, verify_rdata_payload=False, static_only=True)
    kernels = _match_kernels(facts, kernel, required=section != "summary")
    result = {"artifact": facts.artifact, "section": section}
    if section == "ir":
        return {**result, "snippets": _ir_snippets(facts, kernels, max_lines)}
    spans, contents = _source_functions(facts)
    if section == "source":
        return {**result, "sources": _kernel_source(kernels, spans, contents, max_lines)}
    return {
        **result, "target": facts.target, "codegen_backend": facts.codegen_backend,
        "manifest_sha256": facts.manifest_sha256, "launches": facts.launches,
        "kernels": [_kernel_row(item, spans) for item in kernels],
    }


def _artifact_seeds(artifact: str | Path, name: str) -> tuple[list[dict], set[str]]:
    facts = collect_artifact_facts(artifact, verify_rdata_payload=False, static_only=True)
    spans, _ = _source_functions(facts)
    try:
        kernels = _match_kernels(facts, name, required=True)
    except ValueError:
        name = name.casefold()
        kernels = [kernel for kernel in facts.kernels if any(
            name in term.casefold() for call in kernel.calls for term in _call_seeds(call)
        )]
    generated = [_kernel_row(kernel, spans) for kernel in kernels]
    seeds = {term for kernel in kernels for call in kernel.calls for term in _call_seeds(call)}
    return generated, seeds


def _call_seeds(call) -> set[str]:
    return {value for value in (call.name, call.kernel, call.semantic_op, call.semantic_candidate, call.lowered_from)
            if value}


def _search_terms(seeds: set[str]) -> set[str]:
    terms = set(seeds)
    for seed in seeds:
        base = re.sub(r"_[0-9a-f]{10,}$", "", seed.rsplit("::", 1)[-1]).removeprefix("kernel_")
        terms.add(base)
        if "." in base:
            terms.add(base.rsplit(".", 1)[-1])
    return {term for term in terms if len(term) >= 3 and not re.fullmatch(r"n\d+|main|call|tir", term, re.I)}


def _reference_pattern(terms: set[str], definitions: list[dict]) -> re.Pattern:
    expressions = [rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])" for term in sorted(terms)]
    if definitions:
        expressions.append(_term_pattern(definitions).pattern)
    return re.compile("|".join(expressions) or r"(?!)", re.I)


def _example_benchmarks(root: Path) -> list[Path]:
    examples = root / "examples"
    if not examples.is_dir():
        return []
    found: list[Path] = []
    for current, dirs, files in os.walk(examples):
        dirs[:] = sorted(name for name in dirs if not name.startswith(".") and name != "__pycache__")
        directory = Path(current)
        if directory.name == "kernels" and directory.parent.name == "benchmark":
            found.extend(
                directory / name for name in sorted(files)
                if name.startswith("bench_") and name.endswith(".py")
            )
    return found


def _chain_sources(graph: CodebaseGraph, root: Path, pattern: re.Pattern) -> dict:
    refs = _op_sources(graph, root, pattern)
    refs["policies"] = []
    for module in graph.modules.values():
        path = module.path
        category = None
        if "/targets/" in path and any(term in path for term in ("policy", "selection", "/target.py", "catalog")):
            category = "policies"
        elif "/codegen/" in path and "/kernels/" in path:
            category = "microkernels"
        if category and (hit := source_mention(root, path, pattern)):
            refs[category].append(hit)
    refs["tests"] = related_tests(root, pattern)
    refs["benchmarks"] = [
        hit for path in _example_benchmarks(root)
        if (hit := source_mention(root, path.relative_to(root).as_posix(), pattern))
    ]
    return refs


def _bounded_locations(rows: Iterable[dict]) -> list[dict]:
    unique = {(row["path"], row["line"]): row for row in rows}
    return [unique[key] for key in sorted(unique)[:_MAX_REFERENCES]]


def query_kernel(graph: CodebaseGraph, repo_root: Path | str, name: str, *, artifact: str | Path | None = None) -> dict:
    """Trace a name through op definitions, compiler source, tests and benchmarks."""

    name = name.strip()
    if not name:
        raise ValueError("Pass a kernel, operator, or hotspot name.")
    root = Path(repo_root)
    generated, seeds = _artifact_seeds(artifact, name) if artifact is not None else ([], set())
    terms = _search_terms({name, *seeds})
    folded = {term.casefold() for term in terms}
    definitions = [
        {key: op[key] for key in ("id", "class", "path", "line")}
        for op in _op_definitions(graph, root)
        if any(term in value.casefold() for term in folded
               for value in (op["id"], op["class"], op.get("functional_name") or ""))
    ]
    refs = _chain_sources(graph, root, _reference_pattern(terms, definitions))
    if not (generated or definitions or any(refs.values())):
        raise ValueError(f"No compiler source found for kernel or operator {name!r}.")
    return {
        "name": name, "artifact": str(Path(artifact).resolve()) if artifact else None,
        "generated": generated[:_MAX_REFERENCES], "definitions": _bounded_locations(definitions),
        **{key: _bounded_locations(rows) for key, rows in refs.items()},
    }
