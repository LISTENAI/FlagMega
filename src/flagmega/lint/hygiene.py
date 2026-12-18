# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check module names, import hooks and source layout."""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from collections.abc import Iterator, Mapping
from pathlib import Path

from flagmega.lint.sources import SOURCE_DIRECTORY, Finding, PythonSource, imports
from flagmega.lint.taxonomy import check_taxonomy

MODULE_HYGIENE = "arch/module-hygiene"
_FACADE_LIMITS = {
    "ir/functional.py": 200,
    "pattern_match/functional.py": 200,
    "runtime/core/module.py": 150,
    "runtime/backends/cpp/module.py": 100,
    "passes/tir/bufferize/planner.py": 300,
    "passes/functions/propagate_distributed_boundary_layout.py": 150,
    "codegen/triton/programs/pipeline_source.py": 150,
    "codegen/triton/kernel_call_renderers.py": 250,
}
_MAX_MODULE_LINES = 2500
_CALLABLE_EXPORTS = {
    "flagmega.ir.fusion",
    "flagmega.ir.types.data_type",
}
_TEMPLATE_IMPORT = re.compile(
    r"^[ \t]*((?:from[ \t]+[\w.]+[ \t]+import|import)[ \t]+(?:\([^)]*\)|(?:\\\n|[^\n;#])+))",
    re.MULTILINE,
)
_JINJA_TAG = re.compile(r"(?P<expression>\{\{.*?\}\})|\{%.*?%\}|\{#.*?#\}", re.DOTALL)


def _package_bindings(source: PythonSource) -> Iterator[tuple[int, str, str | None]]:
    pending = list(source.tree.body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node.lineno, node.name, None
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                yield node.lineno, bound, alias.name if alias.asname else bound
        elif isinstance(node, ast.ImportFrom):
            edges = imports(node, source.module)
            for alias, edge in zip(node.names, edges, strict=True):
                yield node.lineno, alias.asname or alias.name, edge.name
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
            for target in targets:
                for name in ast.walk(target):
                    if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store):
                        yield node.lineno, name.id, None
        else:
            pending.extend(child for child in ast.iter_child_nodes(node)
                           if isinstance(child, (ast.stmt, ast.ExceptHandler, ast.match_case)))


def _check_shadows(sources: Mapping[str, PythonSource]) -> Iterator[Finding]:
    children = defaultdict(set)
    for module in sources:
        parent, _, name = module.rpartition(".")
        children[parent].add(name)
    for source in sources.values():
        if not source.is_package or source.module not in children:
            continue
        for line, name, origin in _package_bindings(source):
            child = f"{source.module}.{name}"
            if name in children[source.module] and child not in _CALLABLE_EXPORTS and origin != child:
                yield source.finding(MODULE_HYGIENE, line, f"Package binding shadows submodule {child}")


_META_PATH_MUTATORS = frozenset({
    "append", "clear", "extend", "insert", "pop", "remove", "reverse", "sort",
    "__delitem__", "__iadd__", "__imul__", "__setitem__",
})


def _check_meta_path(source: PythonSource) -> Iterator[Finding]:
    nodes = tuple(ast.walk(source.tree))
    sys_names = {"sys"}
    path_names = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            sys_names.update(alias.asname or alias.name for alias in node.names if alias.name == "sys")
        elif isinstance(node, ast.ImportFrom) and node.module == "sys":
            path_names.update(alias.asname or alias.name for alias in node.names if alias.name == "meta_path")

    def sys_module(node: ast.AST) -> bool:
        return isinstance(node, ast.Name) and node.id in sys_names

    def meta_path(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Attribute) and node.attr == "meta_path" and sys_module(node.value)
            or isinstance(node, ast.Name) and node.id in path_names
        )

    for node in nodes:
        if _mutates_meta_path(node, sys_module, meta_path):
            yield source.finding(MODULE_HYGIENE, node.lineno, "Do not mutate sys.meta_path")


def _mutates_meta_path(node, sys_module, meta_path) -> bool:
    if isinstance(node, ast.Attribute) and meta_path(node):
        return isinstance(node.ctx, (ast.Store, ast.Del))
    if isinstance(node, ast.Subscript) and meta_path(node.value):
        return isinstance(node.ctx, (ast.Store, ast.Del))
    if isinstance(node, ast.AugAssign) and meta_path(node.target):
        return True
    if not isinstance(node, ast.Call):
        return False
    if isinstance(node.func, ast.Attribute):
        return node.func.attr in _META_PATH_MUTATORS and meta_path(node.func.value)
    return (
        isinstance(node.func, ast.Name) and node.func.id in {"setattr", "delattr"}
        and len(node.args) >= 2 and sys_module(node.args[0])
        and isinstance(node.args[1], ast.Constant) and node.args[1].value == "meta_path"
    )


def _check_template_imports(path: Path, source_root: Path, modules: set[str]) -> Iterator[Finding]:
    relative = path.relative_to(source_root)
    package = ".".join(("flagmega", *relative.parts[:-1]))
    template = path.read_text(encoding="utf-8")
    if "flagmega." not in template and "from ." not in template:
        return
    text = _JINJA_TAG.sub(
        lambda match: ("_template_expression" if match["expression"] else "") + "\n" * match[0].count("\n"),
        template,
    )
    for match in _TEMPLATE_IMPORT.finditer(text):
        fragment = match[1].strip()
        if "flagmega" not in fragment and not fragment.startswith("from ."):
            continue
        line_offset = text.count("\n", 0, match.start())
        try:
            edges = tuple(imports(ast.parse(fragment), package))
        except (ImportError, SyntaxError) as error:
            yield Finding(MODULE_HYGIENE, (SOURCE_DIRECTORY / relative).as_posix(), line_offset + 1, str(error))
            continue
        for edge in edges:
            target = edge.parent or edge.name
            if target.startswith("flagmega.") and target not in modules and "_template_expression" not in target:
                yield Finding(MODULE_HYGIENE, (SOURCE_DIRECTORY / relative).as_posix(), line_offset + edge.line,
                              f"Template imports an unknown module {target}")


def check_hygiene(
    sources: Mapping[str, PythonSource], source_root: Path, changed: set[Path],
) -> Iterator[Finding]:
    modules = set(sources)
    yield from _check_shadows(sources)
    retired = source_root / "_module_relocations.py"
    if retired.exists():
        path = SOURCE_DIRECTORY / retired.relative_to(source_root)
        yield Finding(MODULE_HYGIENE, path.as_posix(), 1, "Module relocation hooks are forbidden")
    for source in sources.values():
        yield from _check_meta_path(source)
        cap = _FACADE_LIMITS.get(source.path.as_posix())
        if cap is None and SOURCE_DIRECTORY / source.path in changed:
            cap = _MAX_MODULE_LINES
        if cap is not None and (count := len(source.text.splitlines())) > cap:
            yield source.finding(MODULE_HYGIENE, cap + 1, f"Module has {count} lines and its limit is {cap}")
    for path in sorted(source_root.rglob("*.jinja")):
        yield from _check_template_imports(path, source_root, modules)
    yield from check_taxonomy(sources, source_root)
