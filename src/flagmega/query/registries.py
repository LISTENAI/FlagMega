# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Static projections of the built-in target and stage registries."""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from graphlib import TopologicalSorter
from itertools import pairwise
from pathlib import Path

from flagmega.lint.layers import matches_module
from flagmega.lint.sources import SOURCE_DIRECTORY
from flagmega.lint.taxonomy import _ALLOWED_VENDORS, _NATIVE_SUFFIXES
from flagmega.query.graph import CodebaseGraph, ModuleInfo, module_bindings

_STAGE_MODULE = "flagmega.stages"
_TARGET_MODULE = "flagmega.targets"


def read_tree(repo_root: Path, path: str) -> ast.Module:
    return ast.parse((repo_root / path).read_text(encoding="utf-8"), filename=path)


def declaration(nodes: list[ast.stmt], name: str) -> ast.expr | None:
    for node in nodes:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return node.value
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            return node.value
    return None


def literal(node: ast.expr | None, default=None):
    try:
        return ast.literal_eval(node) if node is not None else default
    except (ValueError, TypeError):
        return default


def source_mention(root: Path, path: str, pattern: re.Pattern) -> dict | None:
    content = (root / path).read_text(encoding="utf-8")
    match = pattern.search(content)
    if match or pattern.search(path):
        return {"path": path, "line": content.count("\n", 0, match.start()) + 1 if match else 1}
    return None


def related_tests(root: Path, pattern: re.Pattern) -> list[dict]:
    return [hit for path in sorted((root / "tests").rglob("test_*.py"))
            if (hit := source_mention(root, path.relative_to(root).as_posix(), pattern))]


def _targets(graph: CodebaseGraph, root: Path) -> dict[str, dict]:
    registry = graph.modules.get(_TARGET_MODULE)
    if registry is None:
        return {}
    tree = read_tree(root, registry.path)
    exports = literal(declaration(tree.body, "_EXPORT_MODULES"), {})
    builtins = literal(declaration(tree.body, "_BUILTIN_TARGETS"), ())
    records = {}
    for class_name in builtins:
        module = graph.modules.get(exports.get(class_name))
        if module is None:
            continue
        cls = next((node for node in read_tree(root, module.path).body
                    if isinstance(node, ast.ClassDef) and node.name == class_name), None)
        if cls is None:
            continue
        name = literal(declaration(cls.body, "name"))
        if isinstance(name, str):
            _, vendor, architecture, *_ = Path(module.path).relative_to(SOURCE_DIRECTORY).parts
            records[name] = {
                "name": name, "class": class_name, "module": module.module, "path": module.path, "line": cls.lineno,
                "vendor": vendor, "arch": architecture,
                "policy_version": literal(declaration(cls.body, "policy_version")),
            }
    return dict(sorted(records.items()))


def _platform_file(path: Path, vendor: str, arch: str) -> bool:
    parts = (*path.parts[:-1], path.name.split(".")[0])
    return any(left == vendor and right in {arch, "common"} for left, right in pairwise(parts))


def _target_modules(graph: CodebaseGraph, vendor: str, arch: str) -> list[ModuleInfo]:
    prefix = f"{_TARGET_MODULE}.{vendor}"
    others = _ALLOWED_VENDORS.get(vendor, frozenset()) - {arch, "common"}
    return [module for module in graph.modules.values() if matches_module(module.module, prefix)
            and module.module.removeprefix(prefix + ".").partition(".")[0] not in others]


def _symbols(modules: list[ModuleInfo], pattern: str, excluded: tuple[str, ...] = ()) -> list[dict]:
    regex = re.compile(pattern, re.IGNORECASE)
    return [{"path": module.path, "line": item.line, "name": name}
            for module in modules
            for name, item in (
                *((cls.name, cls) for cls in module.classes),
                *((f.name, f) for f in module.functions),
                *((f"{cls.name}.{f.name}", f) for cls in module.classes for f in cls.methods),
            )
            if regex.search(name) and not any(token in name.lower() for token in excluded)]


def _target_assets(graph: CodebaseGraph, root: Path, vendor: str, arch: str) -> dict:
    platform_modules = [module for module in graph.modules.values()
                        if _platform_file(Path(module.path), vendor, arch)]
    codegen = root / SOURCE_DIRECTORY / "codegen"
    platform_files = [path for path in sorted(codegen.rglob("*")) if path.is_file()
                      and (_platform_file(path.relative_to(codegen), vendor, arch)
                           or path.parent == codegen / "cpp/ftt/include/ftt/arch" / vendor)]
    return {
        "catalogs": [m.path for m in platform_modules if ".catalogs." in m.module] or
        [m.path for m in graph.modules.values() if m.module == "flagmega.codegen.triton.catalogs.portable"],
        "microkernels": [m.path for m in platform_modules if ".microkernels." in m.module],
        "templates": [path.relative_to(root).as_posix() for path in platform_files if path.suffix == ".jinja"],
        "native_assets": [path.relative_to(root).as_posix() for path in platform_files
                          if path.suffix in _NATIVE_SUFFIXES],
    }


def query_target(graph: CodebaseGraph, repo_root: Path | str, name: str | None = None) -> dict:
    """Read built-in registration, implementation, and platform assets for a target."""
    root = Path(repo_root)
    targets = _targets(graph, root)
    if name is None:
        return {"targets": list(targets.values())}
    if name not in targets:
        raise ValueError(f"Unknown target {name!r}; available: {', '.join(targets)}.")
    target = targets[name]
    vendor, arch = target["vendor"], target["arch"]
    modules = _target_modules(graph, vendor, arch)
    other_arches = tuple(sorted(_ALLOWED_VENDORS.get(vendor, frozenset()) - {arch, "common"}))
    hal = [m for m in graph.modules.values() if matches_module(m.module, f"flagmega.runtime.hal.{vendor}")]
    arch_terms = "|".join(map(re.escape, (name, name.replace("-", "_"), arch)))
    tests = related_tests(root, re.compile(
        rf"(?<![a-zA-Z0-9])(?:{arch_terms})(?![a-zA-Z0-9])|tests/targets/test_{re.escape(vendor)}_target\.py",
        re.IGNORECASE,
    ))
    tests.sort(key=lambda item: not item["path"].startswith("tests/targets/"))
    return {
        **target, "target_modules": [m.path for m in modules],
        "machines": _symbols(modules, r"Machine$", other_arches),
        "capabilities": _symbols(modules, r"Capability$", other_arches),
        "policies": _symbols(modules, r"policy|\.register_", other_arches),
        "target_passes": [m.path for m in modules if ".passes." in m.module and not m.path.endswith("/__init__.py")],
        "device_hal": _symbols(hal, r"DeviceHal$"), **_target_assets(graph, root, vendor, arch),
        "tests": tests,
    }


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _stage_calls(tree: ast.Module):
    for node in tree.body:
        if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                and _call_name(node.value.func) == "register_stage" and node.value.args):
            stage = node.value.args[0]
            if isinstance(stage, ast.Call) and _call_name(stage.func) == "Stage":
                yield stage


def _pipeline_calls(graph: CodebaseGraph, root: Path) -> list[ast.Call]:
    pipeline = graph.modules.get("flagmega.passes.core.pipeline")
    if pipeline is None:
        return []
    calls = (node for node in ast.walk(read_tree(root, pipeline.path))
             if isinstance(node, ast.Call) and len(node.args) >= 2)
    return sorted(calls, key=lambda node: node.lineno)


def _pipeline_order(stages: dict[str, dict], root: Path, graph: CodebaseGraph) -> list[str]:
    by_registrar = defaultdict(list)
    for name, stage in stages.items():
        for registration in stage["target_registrations"]:
            by_registrar[registration["registrar"]].append(name)
    preferred = {}
    for node in _pipeline_calls(graph, root):
        handler = _call_name(node.func)
        argument = literal(node.args[1])
        if handler == "PipelinePass" and argument in stages:
            preferred[argument] = None
        elif handler == "TargetPipelineExtension":
            preferred.update(dict.fromkeys(by_registrar[argument]))
    return list(preferred)


def _stage_order(stages: dict[str, dict], root: Path, graph: CodebaseGraph) -> list[str]:
    preferred = _pipeline_order(stages, root, graph)
    order = {name: i for i, name in enumerate((*preferred, *[name for name in stages if name not in preferred]))}
    producers = defaultdict(list)
    for name, stage in stages.items():
        if stage["input_stage"] != stage["output_stage"]:
            producers[stage["output_stage"]].append(name)
    sorter = TopologicalSorter({name: producers[stage["input_stage"]] for name, stage in stages.items()})
    sorter.prepare()
    result = []
    ready = set()
    while sorter.is_active():
        ready.update(sorter.get_ready())
        name = min(ready, key=order.__getitem__)
        ready.remove(name)
        result.append(name)
        sorter.done(name)
    return result


def _executable_nodes(node: ast.AST):
    pending = [node]
    while pending:
        part = pending.pop()
        yield part
        if isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef)):
            pending.extend(part.body)
        elif isinstance(part, ast.Lambda):
            pending.append(part.body)
        elif isinstance(part, ast.AnnAssign):
            pending.append(part.target)
            if part.value is not None:
                pending.append(part.value)
        else:
            pending.extend(ast.iter_child_nodes(part))


def _stage_symbols(nodes: list[ast.AST], local_functions: dict[str, ast.AST]) -> tuple[set[str], set[str]]:
    names, hooks = set(), set()
    while nodes:
        for part in _executable_nodes(nodes.pop()):
            if (isinstance(part, ast.Call) and _call_name(part.func) == "apply_target_hook" and len(part.args) > 1
                    and isinstance(hook := literal(part.args[1]), str)):
                hooks.add(hook)
            if not isinstance(part, (ast.Name, ast.Attribute)) or not isinstance(part.ctx, ast.Load):
                continue
            name = _call_name(part)
            if isinstance(part, ast.Attribute) and _call_name(part.value) in {"target", "_target"}:
                hooks.add(name)
            if name not in names and name in local_functions:
                nodes.append(local_functions[name])
            names.add(name)
    return names, hooks


def _definition(reference: str, graph: CodebaseGraph, root: Path, seen: frozenset[str] = frozenset()) -> dict | None:
    module_name, _, symbol = reference.rpartition(".")
    module = graph.modules.get(module_name)
    if module is None or reference in seen:
        return None
    classes = () if module.domain in {"contracts", "ir", "errors"} else module.classes
    for item in (*classes, *module.functions):
        if item.name == symbol:
            return {"name": symbol, "path": module.path, "line": item.line}
    package = module_name if module.path.endswith("/__init__.py") else module_name.rpartition(".")[0]
    binding = module_bindings(read_tree(root, module.path), package).get(symbol)
    return _definition(binding, graph, root, seen | {reference}) if binding else None


def _target_stage_registrations(graph: CodebaseGraph, root: Path) -> dict[str, list[dict]]:
    result = defaultdict(list)
    for module in graph.modules.values():
        if module.domain != "targets" or not any(
            method.name.startswith("register_") for cls in module.classes for method in cls.methods
        ):
            continue
        for registrar in ast.walk(read_tree(root, module.path)):
            if isinstance(registrar, ast.FunctionDef) and registrar.name.startswith("register_"):
                for stage, name, line in _registered_passes(registrar):
                    result[stage].append({"name": name, "path": module.path, "line": line,
                                          "registrar": registrar.name})
    return result


def _registered_passes(registrar: ast.FunctionDef):
    for node in ast.walk(registrar):
        if isinstance(node, ast.Call) and _call_name(node.func) == "add" and len(node.args) == 2:
            name, stage = map(literal, node.args)
            if isinstance(name, str) and isinstance(stage, str):
                yield stage, name, node.lineno


def _target_hooks(graph: CodebaseGraph) -> dict[str, list[dict]]:
    hooks = defaultdict(list)
    for module in graph.modules.values():
        if module.domain == "targets":
            for cls in module.classes:
                for method in cls.methods:
                    hooks[method.name].append({"name": f"{cls.name}.{method.name}", "path": module.path,
                                               "line": method.line})
    return hooks


def _stage_records(tree: ast.Module, graph: CodebaseGraph, root: Path, path: str) -> dict[str, dict]:
    bindings = module_bindings(tree, "flagmega")
    local = {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    registrations = _target_stage_registrations(graph, root)
    target_hooks = _target_hooks(graph)
    records = {}
    for call in _stage_calls(tree):
        name, input_stage, output_stage = map(literal, call.args[:3])
        options = {kw.arg: kw.value for kw in call.keywords}
        transforms = [call.args[3]]
        if "backend_transform" in options:
            transforms.append(options["backend_transform"])
        names, hooks = _stage_symbols(transforms, local)
        references = {bindings.get(symbol, f"{_STAGE_MODULE}.{symbol}") for symbol in names}
        passes = [entry for ref in sorted(references) if (entry := _definition(ref, graph, root)) is not None]
        passes.extend(entry for hook in sorted(hooks) for entry in target_hooks.get(hook, ()))
        compatible = options.get("compatible_input_stages")
        records[name] = {
            "name": name, "path": path, "line": call.lineno, "input_stage": input_stage, "output_stage": output_stage,
            "output_dialect": literal(options.get("output_dialect")), "selection_point": literal(
                options.get("selection_point"), False),
            "target_extension": literal(options.get("target_extension"), False),
            "compatible_input_stages": (
                sorted(literal(compatible.args[0], ())) if isinstance(compatible, ast.Call) else []
            ),
            "passes": passes, "target_registrations": registrations.get(name, []),
        }
    return records


def query_stage(graph: CodebaseGraph, repo_root: Path | str, name: str | None = None) -> dict:
    """Read stage registrations in pipeline order, with aliases and source locations."""
    root = Path(repo_root)
    if _STAGE_MODULE not in graph.modules:
        raise ValueError("No stage registry in this checkout.")
    path = graph.modules[_STAGE_MODULE].path
    tree = read_tree(root, path)
    aliases = literal(declaration(tree.body, "_STAGE_ALIASES"), {})
    records = _stage_records(tree, graph, root, path)
    output_dialects = {"imported": "high_level"}
    ordered = []
    for index, key in enumerate(_stage_order(records, root, graph), 1):
        item = records[key]
        input_dialect = output_dialects.get(item["input_stage"], "high_level")
        output_dialect = item["output_dialect"] or input_dialect
        output_dialects[item["output_stage"]] = output_dialect
        item.update(order=index, input_dialect=input_dialect, output_dialect=output_dialect,
                    aliases=sorted(alias for alias, stage in aliases.items() if stage == key))
        ordered.append(item)
    if name is None:
        return {"stages": ordered, "aliases": aliases}
    if (key := aliases.get(name, name)) not in records:
        raise ValueError(f"Unknown stage {name!r}; available: {', '.join(records)}.")
    return records[key]
