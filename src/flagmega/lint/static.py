# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate templates, contracts, generated stubs, and license headers."""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

from flagmega.lint.architecture import name_of
from flagmega.lint.cache import ParseCache
from flagmega.lint.sources import SOURCE_DIRECTORY, SPDX, Finding, PythonSource

if TYPE_CHECKING:
    from jinja2 import Environment, nodes

JINJA_AST = "static/jinja-ast"
STUBS_AND_TYPES = "static/stubs-and-types"
_CORE = ("io", "contracts", "abi", "hosting", "lint")
_DYNAMIC_LOADS = {
    ("triton/module.py.jinja", "kernel_template"),
    ("triton/module.py.jinja", "entry_template"),
    ("triton/entrypoints/elementwise.py.jinja", "kernel_template"),
    ("triton/kernels/quantized/block_fp8/_function.py.jinja", "native_gguf_activation_prologue"),
    ("triton/kernels/quantized/block_fp8/simt.py.jinja", "native_gguf_activation_prologue"),
    ("triton/kernels/quantized/matmul_glu/_function.py.jinja", "native_gguf_activation_prologue"),
    ("cpp/templates/module.cpp.jinja", "kernel_template"),
    ("cpp/templates/module.cpp.jinja", "entry_template"),
}


def _template_root(path: Path, codegen: Path) -> Path:
    return next(
        (root for root in (codegen / "triton", codegen / "cpp/templates") if path.is_relative_to(root)), codegen,
    )


def _template_references(expression: nodes.Expr) -> Iterator[tuple[str | None, str | None]]:
    from jinja2 import meta, nodes

    if isinstance(expression, nodes.Name):
        yield expression.name, None
    elif isinstance(expression, nodes.Filter) and expression.name == "default":
        yield from _template_references(expression.node)
        for fallback in expression.args:
            yield from _template_references(fallback)
    else:
        template = nodes.Template([nodes.Include(expression, True, False)])
        for reference in meta.find_referenced_templates(template):
            yield None, reference


def _template_parse(
    text: str, relative: Path, environment: Environment,
) -> list[list]:
    from jinja2 import nodes

    tree = environment.parse(text, filename=relative.as_posix())
    assignments = [
        [assignment.target.name, assignment.node.value]
        for assignment in tree.find_all(nodes.Assign)
        if isinstance(assignment.target, nodes.Name) and isinstance(assignment.node, nodes.Const)
        and isinstance(assignment.node.value, str)
    ]
    references = [
        [node.lineno, name, target]
        for node in tree.find_all((nodes.Include, nodes.Import, nodes.FromImport, nodes.Extends))
        for name, target in _template_references(node.template)
    ]
    return [assignments, references]


def _check_template(
    path: Path, root: Path, references: list, codegen: Path, assigned: Mapping[str, set[str]],
) -> Iterator[Finding]:
    template = path.relative_to(codegen).as_posix()
    resolved_root = root.resolve()
    relative = (SOURCE_DIRECTORY / "codegen" / template).as_posix()
    for line, name, literal in references:
        targets = assigned.get(name, {None}) if name is not None else (literal,)
        for reference in targets:
            if reference is None:
                if (template, name) not in _DYNAMIC_LOADS:
                    yield Finding(JINJA_AST, relative, line, "Template dependency cannot be resolved statically")
            elif not (root / reference).resolve().is_relative_to(resolved_root) or not (root / reference).is_file():
                yield Finding(JINJA_AST, relative, line, f"Missing template {reference!r}")


def check_jinja(repo_root: Path) -> Iterator[Finding]:
    from jinja2 import Environment, TemplateSyntaxError

    codegen = repo_root / SOURCE_DIRECTORY / "codegen"
    environment = Environment(extensions=("jinja2.ext.do",))
    digest = sha256(Path(__file__).read_bytes()).hexdigest()
    cache = ParseCache(repo_root, "jinja-ast", f"{version('jinja2')}:{digest}")
    templates = []
    assigned: dict[Path, dict[str, set[str]]] = {}
    for path in sorted(codegen.rglob("*.jinja")):
        relative = path.relative_to(repo_root)
        try:
            text = path.read_text(encoding="utf-8")
            fingerprint, facts = cache.get(relative, text)
            if facts is None:
                facts = _template_parse(text, relative, environment)
                cache.put(relative, fingerprint, facts)
        except (OSError, UnicodeError, TemplateSyntaxError) as error:
            yield Finding(JINJA_AST, relative.as_posix(), getattr(error, "lineno", 1) or 1, str(error))
            continue
        root = _template_root(path, codegen)
        assignments, references = facts
        templates.append((path, root, references))
        names = assigned.setdefault(root, {})
        for name, value in assignments:
            names.setdefault(name, set()).add(value)
    cache.save()
    for path, root, references in templates:
        yield from _check_template(path, root, references, codegen, assigned[root])


def _untyped_methods(source: PythonSource) -> Iterator[Finding]:
    protocol_names = {"Protocol"}
    for node in source.tree.body:
        if isinstance(node, ast.ImportFrom) and node.module in {"typing", "typing_extensions"}:
            protocol_names.update(alias.asname or alias.name for alias in node.names if alias.name == "Protocol")
    local_protocols: set[str] = set()
    for cls in source.tree.body:
        if not isinstance(cls, ast.ClassDef):
            continue
        bases = (base.value if isinstance(base, ast.Subscript) else base for base in cls.bases)
        if not any(name_of(base) in protocol_names | local_protocols for base in bases):
            continue
        local_protocols.add(cls.name)
        for method in cls.body:
            if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                missing = _untyped_parameters(method)
                if missing:
                    yield source.finding(
                        STUBS_AND_TYPES,
                        method.lineno,
                        f"{cls.name}.{method.name} lacks types for {', '.join(missing)}",
                    )


def _untyped_parameters(method: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    args = method.args
    positional = [*args.posonlyargs, *args.args]
    if (positional and positional[0].arg in {"self", "cls"}
            and all(name_of(decorator) != "staticmethod" for decorator in method.decorator_list)):
        positional.pop(0)
    missing = [arg.arg for arg in (*positional, *args.kwonlyargs, args.vararg, args.kwarg)
               if arg is not None and arg.annotation is None]
    if method.returns is None:
        missing.append("return value")
    return missing


def check_stubs_and_types(
    sources: Mapping[str, PythonSource], repo_root: Path, changed: set[Path],
) -> Iterator[Finding]:
    licensed = {path for path in changed if path.suffix == ".py"}
    for source in sources.values():
        if source.path.parts[0] in _CORE:
            licensed.add(SOURCE_DIRECTORY / source.path)
        if source.path.parts[0] == "contracts":
            yield from _untyped_methods(source)
    for path in sorted(licensed):
        with (repo_root / path).open(encoding="utf-8") as source_file:
            header = [source_file.readline().rstrip() for _ in range(6)]
        if SPDX not in header:
            yield Finding(STUBS_AND_TYPES, path.as_posix(), 1, f"Missing {SPDX}")
    if "flagmega.ir.functional" in sources:
        from flagmega.lint.op_stubs import expected_stubs

        for path, expected in expected_stubs():
            file = repo_root / path
            if not file.is_file() or file.read_bytes() != expected:
                yield Finding(STUBS_AND_TYPES, path.as_posix(), 1,
                              "Stale op stub. Run python scripts/generate_op_stubs.py --write.")
