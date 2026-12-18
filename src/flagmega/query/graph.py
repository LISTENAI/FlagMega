# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read-only source graph and architecture metrics."""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from importlib.util import resolve_name
from pathlib import Path
from types import MappingProxyType

from flagmega.lint.layers import classify_module, matches_module
from flagmega.lint.sources import SOURCE_DIRECTORY, PythonSource, find_repo_root, source_cache
from flagmega.lint.taxonomy import _op_enumeration

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_BRANCHES = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, *_FUNCTIONS)
_STATEMENT_NODES = (ast.stmt, ast.ExceptHandler, ast.match_case)
_TRY_STATEMENTS = (ast.Try, getattr(ast, "TryStar", ast.Try))
_SUBSYSTEMS = {
    "L0": "io", "L3": "passes", "L5": "runtime", "L6": "tooling",
    "pattern_match": "contracts", "dialects_ops": "dialects",
    "codegen.triton": "codegen-triton", "codegen.cpp": "codegen-cpp",
    **dict.fromkeys(("evaluator", "rules", "egraph", "diagnostics"), "engines"),
}
FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


@dataclass(frozen=True)
class FunctionInfo:
    name: str
    line: int
    end_line: int
    signature: str
    complexity: int
    docstring: str
    is_public: bool
    is_abstract: bool


@dataclass(frozen=True)
class ClassInfo:
    name: str
    line: int
    end_line: int
    bases: tuple[str, ...]
    base_refs: tuple[str, ...]
    is_protocol: bool
    is_dataclass: bool
    is_abc: bool
    fields: tuple[str, ...]
    methods: tuple[FunctionInfo, ...]
    docstring: str


@dataclass(frozen=True)
class ModuleInfo:
    module: str
    path: str
    layer: str
    domain: str
    subsystem: str
    subpackage: str
    loc: int
    docstring: str
    internal_imports: tuple[str, ...]
    external_imports: tuple[str, ...]
    classes: tuple[ClassInfo, ...]
    functions: tuple[FunctionInfo, ...]
    fan_in: int
    fan_out: int
    max_complexity: int

    @property
    def all_functions(self) -> tuple[FunctionInfo, ...]:
        return (*self.functions, *(method for cls in self.classes for method in cls.methods))


@dataclass(frozen=True)
class SubsystemInfo:
    key: str
    layer: str
    modules: tuple[str, ...]
    module_count: int
    class_count: int
    function_count: int
    loc: int
    fan_in: int
    fan_out: int
    max_complexity: int


@dataclass(frozen=True)
class ComplexityInfo:
    module: str
    subsystem: str
    path: str
    name: str
    line: int
    complexity: int


@dataclass(frozen=True)
class DirectoryInfo:
    path: str
    file_count: int
    cap_applies: bool
    subsystems: tuple[str, ...]


@dataclass(frozen=True)
class CouplingInfo:
    source: str
    target: str
    source_subsystem: str
    target_subsystem: str
    edge_count: int
    example_source: str
    example_target: str
    source_line: int


@dataclass(frozen=True)
class RadarReport:
    top_fan_out: tuple[ModuleInfo, ...]
    top_fan_in: tuple[ModuleInfo, ...]
    top_loc: tuple[ModuleInfo, ...]
    top_complexity: tuple[ComplexityInfo, ...]
    near_flat_cap_dirs: tuple[DirectoryInfo, ...]
    cross_subdomain_hotspots: tuple[CouplingInfo, ...]


@dataclass(frozen=True)
class CodebaseGraph:
    repo_root: Path
    modules: Mapping[str, ModuleInfo]
    subsystems: Mapping[str, SubsystemInfo]
    edges: tuple[tuple[str, str], ...]
    edge_lines: Mapping[tuple[str, str], int]
    incoming: Mapping[str, tuple[str, ...]]

    def resolve(self, target: str | Path) -> tuple[ModuleInfo, ...]:
        """Resolve a module, package prefix, or absolute or repository-relative path."""
        target = str(target)
        path = Path(target)
        if path.is_absolute():
            path = path.resolve()
            if not path.is_relative_to(self.repo_root):
                raise ValueError(f"Source path {target!r} is outside this checkout.")
            path = path.relative_to(self.repo_root)
        if "/" in target or path.suffix == ".py":
            relative = path.as_posix()
            matches = tuple(module for module in self.modules.values() if
                            module.path == relative or module.path.startswith(relative + "/"))
        else:
            prefix = target if matches_module(target, "flagmega") else f"flagmega.{target}"
            matches = tuple(module for name, module in self.modules.items() if matches_module(name, prefix))
        if not matches:
            raise ValueError(f"Unknown module, package, or source path {target!r}.")
        return matches

    def radar(self, top: int = 15) -> RadarReport:
        if top < 1:
            raise ValueError("--top must be a positive integer.")
        return RadarReport(
            _rank(self.modules.values(), "fan_out", top),
            _rank(self.modules.values(), "fan_in", top),
            _rank(self.modules.values(), "loc", top),
            _complexity_ranking(self.modules.values(), top),
            _flat_directories(self.modules.values()),
            _coupling_ranking(self, top),
        )


def _rank(modules: Iterable[ModuleInfo], metric: str, top: int) -> tuple[ModuleInfo, ...]:
    return tuple(sorted(modules, key=lambda item: (-getattr(item, metric), item.module))[:top])


def _complexity_ranking(modules: Iterable[ModuleInfo], top: int) -> tuple[ComplexityInfo, ...]:
    items = [
        ComplexityInfo(module.module, module.subsystem, module.path, name, function.line, function.complexity)
        for module in modules
        for name, function in (
            *((f.name, f) for f in module.functions),
            *((f"{cls.name}.{f.name}", f) for cls in module.classes for f in cls.methods),
        )
    ]
    return tuple(sorted(items, key=lambda item: (-item.complexity, item.path, item.line))[:top])


def _flat_directories(modules: Iterable[ModuleInfo]) -> tuple[DirectoryInfo, ...]:
    directories = defaultdict(list)
    for module in modules:
        path = Path(module.path)
        if path.name != "__init__.py":
            directories[path.parent].append(module)
    items = [
        DirectoryInfo(path.as_posix(), len(files), not _op_enumeration(path.relative_to(SOURCE_DIRECTORY).parts),
                      tuple(sorted({file.subsystem for file in files})))
        for path, files in directories.items() if len(files) >= 14
    ]
    return tuple(sorted(items, key=lambda item: (-item.file_count, item.path)))


def _coupling_ranking(graph: CodebaseGraph, top: int) -> tuple[CouplingInfo, ...]:
    pairs = defaultdict(list)
    for caller, callee in graph.edges:
        source, target = graph.modules[caller], graph.modules[callee]
        if source.subpackage != target.subpackage:
            pairs[source.subpackage, target.subpackage].append((source, target))
    items = [
        CouplingInfo(source, target, left.subsystem, right.subsystem, len(edges), left.module, right.module,
                     graph.edge_lines[left.module, right.module])
        for (source, target), edges in pairs.items()
        for left, right in edges[:1]
    ]
    return tuple(sorted(items, key=lambda item: (-item.edge_count, item.source, item.target))[:top])


def _summary(node: ast.Module | ast.ClassDef | FunctionNode) -> str:
    return (ast.get_docstring(node) or "").strip().partition("\n")[0]


def _irrefutable(pattern: ast.pattern) -> bool:
    if isinstance(pattern, ast.MatchAs):
        return pattern.pattern is None or _irrefutable(pattern.pattern)
    if isinstance(pattern, ast.MatchOr):
        return any(_irrefutable(option) for option in pattern.patterns)
    return False


def _match_branches(node: ast.Match) -> int:
    last = node.cases[-1]
    return len(node.cases) - (last.guard is None and _irrefutable(last.pattern))


def _complexity(node: FunctionNode) -> int:
    """Count Ruff C901 branch points, including nested definitions and class bodies."""
    total = 1
    pending: list[ast.AST] = list(node.body)
    while pending:
        part = pending.pop()
        if isinstance(part, _BRANCHES):
            total += 1
        elif isinstance(part, _TRY_STATEMENTS):
            total += bool(part.orelse)
        elif isinstance(part, ast.Match):
            total += _match_branches(part)
        pending.extend(child for child in ast.iter_child_nodes(part) if isinstance(child, _STATEMENT_NODES))
    return total


def _function(node: FunctionNode, bindings: Mapping[str, str]) -> FunctionInfo:
    prefix = "async " if isinstance(node, ast.AsyncFunctionDef) else ""
    returns = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    signature = f"{prefix}{node.name}({ast.unparse(node.args)}){returns}"
    abstract = any(_reference(decorator, bindings) == "abc.abstractmethod" for decorator in node.decorator_list)
    return FunctionInfo(node.name, node.lineno, node.end_lineno or node.lineno, signature, _complexity(node),
                        _summary(node), not node.name.startswith("_"), abstract)


def _reference(node: ast.expr, bindings: Mapping[str, str]) -> str:
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Subscript):
        node = node.value
    name = ast.unparse(node)
    head, dot, tail = name.partition(".")
    return bindings.get(head, head) + dot + tail


def _fields(node: ast.ClassDef) -> Iterable[str]:
    for statement in node.body:
        if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
            yield ast.unparse(statement)
        if isinstance(statement, ast.Assign):
            for target in statement.targets:
                if isinstance(target, ast.Name):
                    yield f"{target.id} = {ast.unparse(statement.value)}"


def _class(node: ast.ClassDef, bindings: Mapping[str, str]) -> ClassInfo:
    refs = tuple(_reference(base, bindings) for base in node.bases)
    protocol = bool(set(refs) & {"typing.Protocol", "typing_extensions.Protocol", "Protocol"})
    is_abc = bool(set(refs) & {"abc.ABC", "ABC"}) or any(
        keyword.arg == "metaclass" and _reference(keyword.value, bindings) == "abc.ABCMeta"
        for keyword in node.keywords
    )
    dataclass_ = any(_reference(decorator, bindings) == "dataclasses.dataclass" for decorator in node.decorator_list)
    methods = tuple(_function(part, bindings) for part in node.body if isinstance(part, _FUNCTIONS))
    return ClassInfo(node.name, node.lineno, node.end_lineno or node.lineno,
                     tuple(ast.unparse(base) for base in node.bases), refs, protocol, dataclass_, is_abc,
                     tuple(_fields(node)), methods, _summary(node))


def module_bindings(tree: ast.Module, package: str) -> dict[str, str]:
    """Map locally imported names to qualified references for static resolution."""
    bindings = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                head = alias.name.partition(".")[0]
                bindings[alias.asname or head] = alias.name if alias.asname else head
        elif isinstance(node, ast.ImportFrom):
            parent = node.module or ""
            if node.level:
                parent = resolve_name("." * node.level + parent, package)
            bindings.update((alias.asname or alias.name, f"{parent}.{alias.name}") for alias in node.names)
    return bindings


def _subpackage(source: PythonSource, domain: str) -> str:
    parts = source.path.parts[:-1]
    if not parts:
        return source.module
    # Keep the first meaningful subdivision of a domain; retain vendor/arch for targets.
    depth = 3 if domain in {"targets", "codegen.triton", "codegen.cpp"} else 2
    if len(parts) < depth and not source.is_package:
        parts = (*parts, source.path.stem)
    return "flagmega." + ".".join(parts[:depth])


def _module(source: PythonSource, dependencies: Mapping[str, int]) -> ModuleInfo:
    layer, domain = classify_module(source.module)
    subsystem = _SUBSYSTEMS.get(layer, _SUBSYSTEMS.get(domain, domain))
    package = source.module if source.is_package else source.module.rpartition(".")[0]
    bindings = module_bindings(source.tree, package)
    classes = tuple(_class(node, bindings) for node in source.tree.body if isinstance(node, ast.ClassDef))
    functions = tuple(_function(node, bindings) for node in source.tree.body if isinstance(node, _FUNCTIONS))
    internal = tuple(sorted(name for name in dependencies if matches_module(name, "flagmega")))
    external = tuple(sorted(dependencies.keys() - set(internal)))
    max_complexity = max((f.complexity for f in (*functions, *(m for c in classes for m in c.methods))), default=0)
    return ModuleInfo(source.module, (SOURCE_DIRECTORY / source.path).as_posix(), layer, domain, subsystem,
                      _subpackage(source, domain), len(source.text.splitlines()), _summary(source.tree),
                      internal, external, classes, functions, 0, 0, max_complexity)


def _subsystems(modules: Mapping[str, ModuleInfo], edges: tuple[tuple[str, str], ...]) -> dict[str, SubsystemInfo]:
    incoming, outgoing = Counter(), Counter()
    for source, target in edges:
        source_key, target_key = modules[source].subsystem, modules[target].subsystem
        if source_key != target_key:
            outgoing[source_key] += 1
            incoming[target_key] += 1
    groups = defaultdict(list)
    for module in modules.values():
        groups[module.subsystem].append(module)
    return {
        key: SubsystemInfo(
            key, group[0].layer, tuple(module.module for module in group), len(group),
            sum(len(module.classes) for module in group), sum(len(module.all_functions) for module in group),
            sum(module.loc for module in group), incoming[key], outgoing[key],
            max(module.max_complexity for module in group),
        )
        for key, group in sorted(groups.items(), key=lambda item: (item[1][0].layer, item[0]))
    }


def _import_lines(source: PythonSource, names: set[str]) -> dict[str, int]:
    lines = {}
    for item in sorted(source.imports, key=lambda item: item.line):
        target = item.resolve(names)
        if target:
            lines.setdefault(target, item.line)
    return lines


def build_codebase_graph(repo_root: str | Path | None = None) -> CodebaseGraph:
    """Inspect the current checkout without importing indexed modules or writing a cache."""
    root = find_repo_root() if repo_root is None else Path(repo_root).resolve()
    source_root = root / SOURCE_DIRECTORY
    paths = sorted(path for path in source_root.rglob("*.py") if path.is_file())
    if not paths:
        raise ValueError(f"No FlagMega Python sources under {source_root}.")
    names = {".".join(("flagmega", *path.relative_to(source_root).with_suffix("").parts)).removesuffix(".__init__")
             for path in paths}
    cache = source_cache(root)
    modules = {}
    edge_lines = {}
    for path in paths:
        source = PythonSource.read(path, source_root, cache)
        dependencies = _import_lines(source, names)
        module = _module(source, dependencies)
        modules[module.module] = module
        for target in module.internal_imports:
            if target in names and target != module.module:
                edge_lines[module.module, target] = dependencies[target]
    edges = tuple(edge_lines)
    incoming = defaultdict(list)
    for source, target in edges:
        incoming[target].append(source)
    outgoing = Counter(source for source, _ in edges)
    modules = {name: replace(module, fan_in=len(incoming[name]), fan_out=outgoing[name])
               for name, module in modules.items()}
    dependents = {name: tuple(sorted(values)) for name, values in incoming.items()}
    return CodebaseGraph(root, MappingProxyType(modules), MappingProxyType(_subsystems(modules, edges)),
                         edges, MappingProxyType(edge_lines), MappingProxyType(dependents))
