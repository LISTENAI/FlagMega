# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Static checks for evaluation, process environment, and native sources."""

from __future__ import annotations

import ast
import re
import shutil
import subprocess
from collections.abc import Iterator, Mapping
from pathlib import Path

from flagmega.lint.sources import SOURCE_DIRECTORY, Finding, PythonSource, cached_findings

SAFETY = "static/safety"
_NATIVE_HEADERS = SOURCE_DIRECTORY / "codegen/cpp/ftt/include"
_HEADER_GUARD = re.compile(r"^\s*#\s*(?:pragma\s+once\b|ifndef\s+[A-Za-z_]\w*)", re.MULTILINE)


def _aliases(tree: ast.AST, module: str, names: set[str]) -> tuple[set[str], dict[str, str]]:
    modules = {module}
    members = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.asname or alias.name for alias in node.names if alias.name == module)
        elif isinstance(node, ast.ImportFrom) and node.module == module and not node.level:
            members.update({alias.asname or alias.name: alias.name for alias in node.names if alias.name in names})
    return modules, members


def _member(node: ast.AST, modules: set[str], names: Mapping[str, str]) -> str | None:
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in modules:
        return node.attr
    return None


class _EnvironmentReads(ast.NodeVisitor):
    def __init__(self, modules: set[str], names: Mapping[str, str]) -> None:
        self.modules = modules
        self.names = names
        self.lines: set[int] = set()

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for expr in (*node.decorator_list, *node.args.defaults, *node.args.kw_defaults):
            if expr is not None:
                self.visit(expr)
        for parameter in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs,
                          node.args.vararg, node.args.kwarg):
            if parameter is not None and parameter.annotation is not None:
                self.visit(parameter.annotation)
        if node.returns is not None:
            self.visit(node.returns)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.visit_FunctionDef(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for expr in (*node.args.defaults, *node.args.kw_defaults):
            if expr is not None:
                self.visit(expr)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if _member(node, self.modules, self.names) in {"environ", "environb", "getenv", "getenvb"}:
            self.lines.add(node.lineno)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self.names:
            self.lines.add(node.lineno)


def environment_mutations(tree: ast.AST) -> Iterator[int]:
    modules, names = _aliases(tree, "os", {"environ", "environb", "putenv", "unsetenv"})
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            callee = node.func
            if _member(callee, modules, names) in {"putenv", "unsetenv"}:
                yield node.lineno
            if (
                isinstance(callee, ast.Attribute)
                and _member(callee.value, modules, names) in {"environ", "environb"}
                and callee.attr in {"update", "clear", "pop", "popitem", "setdefault", "__setitem__", "__delitem__"}
            ):
                yield node.lineno
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Delete)):
            targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else (node.target,)
            for target in targets:
                value = target.value if isinstance(target, ast.Subscript) else target
                if _member(value, modules, names) in {"environ", "environb"}:
                    yield node.lineno


def _check_python(source: PythonSource) -> Iterator[Finding]:
    if source.path.parts[0] == "codegen" and re.search(r"\b(?:eval|exec)\b", source.text):
        modules, names = _aliases(source.tree, "builtins", {"eval", "exec"})
        names.update({"eval": "eval", "exec": "exec"})
        for node in ast.walk(source.tree):
            if isinstance(node, ast.Call) and _member(node.func, modules, names) in {"eval", "exec"}:
                yield source.finding(SAFETY, node.lineno, "Codegen must not call eval or exec")
    if (source.path.parts[0] in {"ir", "passes", "targets", "codegen"}
            and re.search(r"\b(?:environb?|getenvb?)\b", source.text)):
        modules, names = _aliases(source.tree, "os", {"environ", "environb", "getenv", "getenvb"})
        reader = _EnvironmentReads(modules, names)
        reader.visit(source.tree)
        for line in reader.lines:
            yield source.finding(SAFETY, line, "Read process environment inside a function")


def check_safety(
    sources: Mapping[str, PythonSource], repo_root: Path, changed: set[Path],
) -> Iterator[Finding]:
    scoped = (source for source in sources.values() if source.path.parts[0] in {"ir", "passes", "targets", "codegen"})
    yield from cached_findings(repo_root, "static-safety", scoped, _check_python, Path(__file__))
    for header in sorted((repo_root / _NATIVE_HEADERS).rglob("*.h")):
        if not _HEADER_GUARD.search(header.read_text(encoding="utf-8")):
            yield Finding(SAFETY, header.relative_to(repo_root).as_posix(), 1, "C++ header has no include guard")
    formatter = shutil.which("clang-format")
    if formatter is not None:
        for path in sorted(changed):
            if path.suffix not in {".h", ".cpp"}:
                continue
            result = subprocess.run(
                [formatter, "--dry-run", "--Werror", str(path)], cwd=repo_root, capture_output=True,
                text=True, check=False, timeout=30,
            )
            if result.returncode:
                yield Finding(SAFETY, path.as_posix(), 1, result.stderr.strip() or "clang-format check failed")
