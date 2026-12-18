# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Repository paths and shared Python import inspection."""

from __future__ import annotations

import ast
import subprocess
from collections.abc import Callable, Iterable, Iterator
from dataclasses import astuple, dataclass
from functools import cached_property
from hashlib import sha256
from importlib.util import resolve_name
from pathlib import Path

from flagmega.lint.cache import ParseCache

SOURCE_DIRECTORY = Path("src/flagmega")
SPDX = "# SPDX-License-Identifier: Apache-2.0"


@dataclass(frozen=True, order=True)
class Finding:
    rule: str
    path: str
    line: int
    message: str


@dataclass(frozen=True)
class Import:
    line: int
    parent: str | None
    name: str
    dynamic: bool = False
    type_only: bool = False

    def resolve(self, modules: set[str]) -> str:
        return self.name if self.parent is None or self.name in modules else self.parent


def _argument(call: ast.Call, index: int, keyword: str) -> ast.AST | None:
    if index < len(call.args):
        return call.args[index]
    return next((arg.value for arg in call.keywords if arg.arg == keyword), None)


def _literal(node: ast.AST | None) -> str:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else ""


def _dynamic_target(call: ast.Call, package: str, *, builtin: bool) -> str:
    name = _literal(_argument(call, 0, "name"))
    try:
        if builtin:
            level = _argument(call, 4, "level")
            if level is not None and not (isinstance(level, ast.Constant) and level.value == 0):
                return ""
            return name
        if not name.startswith("."):
            return name
        context = _argument(call, 1, "package")
        parent = package if isinstance(context, ast.Name) and context.id == "__package__" else _literal(context)
        return resolve_name(name, parent)
    except ImportError:
        return ""


def _loader_bindings(nodes):
    nodes = tuple(nodes)
    importlib_names = {"importlib"}
    builtin_names = {"builtins"}
    loaders = {"__import__": True}
    type_only = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "importlib":
                    importlib_names.add(alias.asname or alias.name)
                if alias.name == "builtins":
                    builtin_names.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and not node.level:
            for alias in node.names:
                if (node.module, alias.name) in {("importlib", "import_module"), ("builtins", "__import__")}:
                    loaders[alias.asname or alias.name] = node.module == "builtins"
        elif isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING":
            type_only.update(part for statement in node.body for part in ast.walk(statement))
    return importlib_names, builtin_names, loaders, type_only


def imports(tree: ast.AST, package: str) -> Iterator[Import]:
    """Yield imports in every scope, including guarded and dynamic dependencies."""
    nodes = tuple(ast.walk(tree))
    importlib_names, builtin_names, loaders, type_only = _loader_bindings(nodes)
    for node in nodes:
        guarded = node in type_only
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield Import(node.lineno, None, alias.name, type_only=guarded)
        elif isinstance(node, ast.ImportFrom):
            parent = node.module or ""
            if node.level:
                parent = resolve_name("." * node.level + parent, package)
            for alias in node.names:
                yield Import(node.lineno, parent, f"{parent}.{alias.name}", type_only=guarded)
        elif isinstance(node, ast.Call):
            func = node.func
            builtin = loaders.get(func.id) if isinstance(func, ast.Name) else None
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                if func.attr == "import_module" and func.value.id in importlib_names:
                    builtin = False
                if func.attr == "__import__" and func.value.id in builtin_names:
                    builtin = True
            if builtin is not None:
                target = _dynamic_target(node, package, builtin=builtin)
                yield Import(node.lineno, None, target, dynamic=True, type_only=guarded)


@dataclass
class PythonSource:
    path: Path
    module: str
    text: str
    imports: tuple[Import, ...]
    is_package: bool

    @cached_property
    def tree(self) -> ast.Module:
        return ast.parse(self.text, filename=(SOURCE_DIRECTORY / self.path).as_posix())

    @classmethod
    def read(cls, path: Path, source_root: Path, cache: ParseCache | None = None) -> PythonSource:
        relative = path.relative_to(source_root)
        parts = ("flagmega", *relative.with_suffix("").parts)
        is_package = parts[-1] == "__init__"
        module = ".".join(parts[:-1] if is_package else parts)
        package = module if is_package else ".".join(parts[:-1])
        source = path.read_text(encoding="utf-8")
        digest, records = cache.get(relative, source) if cache is not None else ("", None)
        if records is None:
            tree = ast.parse(source, filename=(SOURCE_DIRECTORY / relative).as_posix())
            edges = tuple(imports(tree, package))
            if cache is not None:
                cache.put(relative, digest, [list(astuple(edge)) for edge in edges])
        else:
            edges = tuple(Import(*record) for record in records)
        return cls(relative, module, source, edges, is_package)

    def finding(self, rule: str, line: int, message: str) -> Finding:
        return Finding(rule, (SOURCE_DIRECTORY / self.path).as_posix(), line, message)


def source_cache(repo_root: Path) -> ParseCache:
    version = sha256(Path(__file__).read_bytes()).hexdigest()
    return ParseCache(repo_root, "python-imports", version)


def git(repo_root: Path, *args: str) -> bytes | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root), *args], capture_output=True, check=False, timeout=10,
        )
    except FileNotFoundError:
        return None
    return completed.stdout if completed.returncode == 0 else None


def changed_paths(repo_root: Path) -> set[Path]:
    """Return existing tracked or untracked edits within this checkout."""
    top = git(repo_root, "rev-parse", "--show-toplevel")
    if top is None or Path(top.decode().rstrip()).resolve() != repo_root:
        return set()
    diff_args = ("--name-only", "--diff-filter=ACMRT", "-z")
    staged = git(repo_root, "diff", "--cached", *diff_args, "--")
    unstaged = git(repo_root, "diff", *diff_args, "--")
    untracked = git(repo_root, "ls-files", "--others", "--exclude-standard", "-z")
    names = set().union(*((output or b"").split(b"\0") for output in (staged, unstaged, untracked)))
    return {path for name in names if name and (repo_root / (path := Path(name.decode()))).is_file()}


def cached_findings(
    repo_root: Path, rule: str, sources: Iterable[PythonSource], check: Callable[[PythonSource], Iterator[Finding]],
    implementation: Path,
) -> Iterator[Finding]:
    version = sha256(Path(__file__).read_bytes() + implementation.read_bytes()).hexdigest()
    cache = ParseCache(repo_root, rule, version)
    for source in sources:
        fingerprint, rows = cache.get(source.path, source.text)
        if rows is None:
            rows = [list(astuple(finding)) for finding in check(source)]
            cache.put(source.path, fingerprint, rows)
        yield from (Finding(*row) for row in rows)
    cache.save()


def find_repo_root(start: Path | None = None) -> Path:
    origin = (start or Path.cwd()).resolve()
    cwd = Path.cwd().resolve()
    candidates = (origin, *origin.parents, cwd, *cwd.parents, Path(__file__).resolve().parents[3])
    for candidate in candidates:
        if (candidate / SOURCE_DIRECTORY).is_dir():
            return candidate
    return origin
