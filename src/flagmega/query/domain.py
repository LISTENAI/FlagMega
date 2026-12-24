# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Source-backed operator, extension, dependency, and symbol queries."""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from dataclasses import asdict
from functools import cache
from pathlib import Path

from flagmega.lint.sources import SOURCE_DIRECTORY
from flagmega.query.graph import ClassInfo, CodebaseGraph, ModuleInfo, module_bindings
from flagmega.query.placement import query_where as query_where
from flagmega.query.recipes import query_recipe as query_recipe
from flagmega.query.registries import (
    _pipeline_calls,
    _target_stage_registrations,
    _targets,
    declaration,
    literal,
    read_tree,
    related_tests,
    source_mention,
)
from flagmega.query.registries import query_stage as query_stage
from flagmega.query.registries import query_target as query_target

_EXTENSION_BASES = {
    "flagmega.hosting.compiler_host.CompilerHost",
    "flagmega.hosting.runtime_host.RuntimeHost",
    "flagmega.runtime.hal.base.DeviceHal",
    "flagmega.contracts.codegen.CodegenBackend",
    "flagmega.passes.core.pipeline.TargetPipelineExtension",
    "flagmega.runtime.programs.call_graph_runtime.BaseCallGraphRuntime",
}
_EXTENSION_REGISTRIES = {
    "flagmega.contracts.codegen.CodegenBackend": ("flagmega.hosting.compiler_host", "register_codegen_backend"),
    "flagmega.runtime.hal.base.DeviceHal": ("flagmega.runtime.hal", "builtin_device_hals"),
}
_TARGET_BASES = ("flagmega.targets.ftt.ftt.FttTarget", "flagmega.targets.ftt.pyftt.PyFttTarget")
_HOST_FACTORIES = {
    "flagmega.hosting.compiler_host.CompilerHost": "default_compiler_host",
    "flagmega.hosting.runtime_host.RuntimeHost": "default_runtime_host",
}
_TIR_POLICIES = {"TirSelectionPolicy", "TirLoweringPolicy", "MicrokernelSelectionPolicy"}
_OP_DOMAINS = (
    ("evaluator_providers", ("evaluator/providers/", "dialects/"), ("/providers/", "/evaluator", "/evaluate")),
    ("rewrite_rules", ("rules/", "dialects/"), ("/rules/",)),
    ("passes", ("passes/", "targets/", "dialects/"), ("/passes/",)),
    ("candidates", ("codegen/",), ("/candidates/", "/selection.py")),
    ("catalogs", ("codegen/",), ("/catalogs/",)),
    ("microkernels", ("codegen/",), ("/microkernels/",)),
    ("renderers", ("codegen/",), ("/renderers/", "/renderer.py", "/lowering.py", "/operator_profile.py")),
)


def _identifier(node: ast.AST) -> str:
    return ast.unparse(node).rsplit(".", 1)[-1]


def _op_decorator(node: ast.ClassDef, bindings: dict[str, str]) -> dict | None:
    for call in node.decorator_list:
        if not isinstance(call, ast.Call):
            continue
        name = _identifier(call.func)
        if bindings.get(name, name).rsplit(".", 1)[-1] != "op_definition":
            continue
        keywords = {kw.arg: literal(kw.value) for kw in call.keywords}
        op_id = literal(call.args[0]) if call.args else keywords.get("op_name")
        if isinstance(op_id, str):
            return {"id": op_id, **{k: keywords.get(k) for k in ("namespace", "functional_name", "display_name")}}
    return None


def _op_parameters(node: ast.ClassDef) -> tuple[list[dict], list[dict]]:
    parameters, attributes = [], []
    for statement in node.body:
        if not isinstance(statement, (ast.Assign, ast.AnnAssign)) or not isinstance(statement.value, ast.Call):
            continue
        call = statement.value
        constructor = _identifier(call.func)
        if constructor not in {"input_parameter", "variadic_input_parameter", "attribute_parameter"}:
            continue
        targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
        items = [{"name": target.id, "kind": constructor, "line": statement.lineno,
                  "declaration": ast.unparse(call)} for target in targets if isinstance(target, ast.Name)]
        (attributes if constructor == "attribute_parameter" else parameters).extend(items)
    return parameters, attributes


def _op_definitions(graph: CodebaseGraph, root: Path):
    for module in graph.modules.values():
        if not (module.module.startswith("flagmega.ir.ops.") or module.domain == "dialects_ops") or not module.classes:
            continue
        tree = read_tree(root, module.path)
        package = module.module if module.path.endswith("/__init__.py") else module.module.rpartition(".")[0]
        bindings = module_bindings(tree, package)
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            definition = _op_decorator(node, bindings)
            if definition is None and any(_identifier(base) in {"Op", "OpDefinition"} for base in node.bases):
                op_id = literal(declaration(node.body, "op_name")) or literal(declaration(node.body, "name"))
                definition = {"id": op_id} if isinstance(op_id, str) else None
            if definition:
                inputs, attributes = _op_parameters(node)
                yield {**definition, "class": node.name, "path": module.path, "line": node.lineno,
                       "parameters": inputs, "attributes": attributes,
                       "docstring": (ast.get_docstring(node) or "").partition("\n")[0]}


def _term_pattern(definitions: list[dict]) -> re.Pattern:
    ids = [rf"(?<![\w.]){re.escape(op['id'])}(?![\w.])" for op in definitions]
    stems = {value for op in definitions for value in (
        op["id"].rsplit(".", 1)[-1], op["class"], op.get("functional_name"),
    ) if value and len(value) >= 3}
    terms = [rf"(?<![a-zA-Z0-9]){re.escape(value)}(?![a-zA-Z0-9])" for value in sorted(stems)]
    return re.compile("|".join([*ids, *terms]), re.IGNORECASE)


def _op_sources(graph: CodebaseGraph, root: Path, pattern: re.Pattern) -> dict:
    evidence = {key: [] for key, _, _ in _OP_DOMAINS}
    prefix = SOURCE_DIRECTORY.as_posix() + "/"
    for module in graph.modules.values():
        relative = module.path.removeprefix(prefix)
        for key, roots, markers in _OP_DOMAINS:
            if (relative.startswith(roots) and any(marker in "/" + relative for marker in markers)
                    and (hit := source_mention(root, module.path, pattern))):
                evidence[key].append(hit)
    evidence["templates"] = [hit for path in sorted((root / SOURCE_DIRECTORY / "codegen").rglob("*.jinja"))
                             if (hit := source_mention(root, path.relative_to(root).as_posix(), pattern))]
    return evidence


def query_op(graph: CodebaseGraph, repo_root: Path | str, name: str) -> dict:
    """Find operator definitions and source locations that mention matching symbols."""
    root = Path(repo_root)
    name = name.strip().lower()
    definitions = sorted(_op_definitions(graph, root), key=lambda row: (row["id"], row["path"], row["line"]))
    matches = [op for op in definitions if op["id"].lower() == name]
    if not matches and name:
        matches = [op for op in definitions if any(name in value.lower() for value in (
            op["id"], op["class"], op.get("functional_name") or "",
        ))]
    if not matches:
        raise ValueError(f"Unknown op {name!r}; use an op id or a substring such as 'rms_norm'.")
    pattern = _term_pattern(matches)
    return {"name": name, "definitions": matches, **_op_sources(graph, root, pattern),
            "tests": related_tests(root, pattern)}


def _registered_extensions(graph: CodebaseGraph, root: Path, qualified: str, classes: dict) -> list[dict]:
    if qualified not in _EXTENSION_REGISTRIES:
        return []
    module_name, registrar = _EXTENSION_REGISTRIES[qualified]
    module = graph.modules.get(module_name)
    if module is None:
        return []
    tree = read_tree(root, module.path)
    package = module.module if module.path.endswith("/__init__.py") else module.module.rpartition(".")[0]
    signatures = {**module_bindings(tree, package)}
    result = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "create_default":
            signatures.update(module_bindings(ast.Module(body=node.body, type_ignores=[]), package))
        if isinstance(node, ast.Call) and _identifier(node.func) == registrar and node.args:
            result.extend(_registered_class(arg, node, signatures, classes, module.path) for arg in node.args)
        if isinstance(node, ast.FunctionDef) and node.name == registrar:
            for statement in node.body:
                if isinstance(statement, ast.Return) and isinstance(statement.value, ast.Tuple):
                    result.extend(_registered_class(arg, statement, signatures, classes, module.path)
                                  for arg in statement.value.elts)
    return [entry for entry in result if entry is not None]


def _registered_class(arg: ast.expr, node: ast.AST, bindings: dict, classes: dict, path: str) -> dict | None:
    if isinstance(arg, ast.Call) and (qualified := bindings.get(ast.unparse(arg.func))) in classes:
        module, cls = classes[qualified]
        return {"name": cls.name, "module": module.module, "path": module.path, "line": cls.line,
                "registration_path": path, "registration_line": node.lineno}
    return None


def _symbol_location(module: ModuleInfo, name: str, line: int) -> dict:
    return {"name": name, "module": module.module, "path": module.path, "line": line}


def _target_registrations(graph: CodebaseGraph, root: Path) -> list[dict]:
    registry = graph.modules.get("flagmega.targets")
    if registry is None:
        return []
    registrar = next((item for item in registry.functions if item.name == "_register_builtin_targets"), None)
    return [{
        **target, "name": target["class"], "target": target["name"], "registration_path": registry.path,
        "registration_line": registrar.line if registrar else 1,
    } for target in _targets(graph, root).values()]


def _pipeline_registrations(graph: CodebaseGraph, root: Path, module: ModuleInfo) -> list[dict]:
    declarations = []
    for call in _pipeline_calls(graph, root):
        if _identifier(call.func) == "TargetPipelineExtension":
            name, registrar = map(literal, call.args[:2])
            if isinstance(name, str) and isinstance(registrar, str):
                declarations.append({**_symbol_location(module, name, call.lineno), "registrar": registrar})
    hooks = {row["registrar"] for row in declarations}
    registrations = _target_stage_registrations(graph, root)
    return [*declarations, *({**row, "stage": stage} for stage, rows in registrations.items()
                             for row in rows if row["registrar"] in hooks)]


def _provider_registrations(graph: CodebaseGraph, root: Path) -> list[dict]:
    providers = []
    for module in graph.modules.values():
        if module.module.startswith("flagmega.evaluator.providers."):
            handlers = declaration(read_tree(root, module.path).body, "HANDLERS")
            if handlers is not None:
                providers.append(_symbol_location(module, module.module.rsplit(".", 1)[-1], handlers.lineno))
    return providers


def _host_registrations(module: ModuleInfo, cls: ClassInfo, factory: str) -> list[dict]:
    return [
        *(_symbol_location(module, method.name, method.line) for method in module.functions if method.name == factory),
        *(_symbol_location(module, f"{cls.name}.{method.name}", method.line)
          for method in cls.methods if method.name == "create_default"),
    ]


def _extension_index(graph: CodebaseGraph, root: Path, classes: dict):
    @cache
    def resolve(reference: str, seen: frozenset[str] = frozenset()) -> str:
        if reference in classes or reference in seen:
            return reference
        prefix, _, name = reference.rpartition(".")
        if prefix not in graph.modules:
            return reference
        module = graph.modules[prefix]
        package = prefix if module.path.endswith("/__init__.py") else prefix.rpartition(".")[0]
        binding = module_bindings(read_tree(root, module.path), package).get(name)
        return resolve(binding, seen | {reference}) if binding else reference

    @cache
    def parents(name: str) -> tuple[str, ...]:
        module, cls = classes[name]
        return tuple(ref for base in cls.base_refs
                     if (ref := resolve(base if "." in base else f"{module.module}.{base}")) in classes)

    @cache
    def ancestors(name: str, seen: frozenset[str] = frozenset()) -> frozenset[str]:
        if name in seen:
            return frozenset()
        bases = parents(name)
        return frozenset(bases).union(*(ancestors(base, seen | {name}) for base in bases))

    @cache
    def members(name: str, seen: frozenset[str] = frozenset()) -> dict[str, bool]:
        if name in seen:
            return {}
        inherited = {}
        for parent in reversed(parents(name)):
            inherited.update(members(parent, seen | {name}))
        cls = classes[name][1]
        inherited.update((re.split(r"[:=]", field, maxsplit=1)[0].strip(), False) for field in cls.fields)
        inherited.update((method.name, method.is_abstract) for method in cls.methods)
        return inherited

    return ancestors, members


def _implementation_scope(contract: str, module: ModuleInfo, cls: ClassInfo) -> bool:
    if contract == "TargetMachine":
        return module.domain == "targets" and cls.name.endswith("Machine")
    if contract == "TargetCapability":
        return module.domain == "targets" and cls.name.endswith("Capability")
    if contract == "StageRegistryProtocol":
        return module.domain in {"stages", "passes", "hosting"}
    if contract == "TirSelectionPolicy" and (
        ".microkernels." in module.module or cls.name.endswith("PackingPolicy")
    ):
        return False
    if contract in _TIR_POLICIES:
        return cls.name.endswith("Policy") and module.domain.startswith(("codegen", "targets"))
    return module.domain != "contracts"


def _protocol_implementations(qualified: str, cls: ClassInfo, classes: dict, members) -> list[dict]:
    required = set(members(qualified))
    if cls.name == "TargetMachine":
        # Machine data can be attached in constructors. The pipeline treats split planning as optional.
        required = {"annotate_workspaces"}
    if cls.name == "TargetCapability":
        # Some built-in capabilities expose the schema only in their snapshot.
        required.discard("schema")
    return [_symbol_location(module, candidate.name, candidate.line)
            for name, (module, candidate) in classes.items() if required and not candidate.is_protocol
            and _implementation_scope(cls.name, module, candidate)
            and required <= members(name).keys() and not any(members(name).values())]


def _workspace_implementations(graph: CodebaseGraph) -> list[dict]:
    implementations = []
    for module in graph.modules.values():
        if module.domain.startswith(("targets", "codegen")):
            implementations.extend(_symbol_location(module, item.name, item.line) for item in module.functions
                                   if item.name == "attach_workspace_requirements")
        if module.domain == "targets":
            implementations.extend(_symbol_location(module, f"{cls.name}.{method.name}", method.line)
                                   for cls in module.classes if not cls.is_protocol
                                   for method in cls.methods if method.name == "annotate_workspaces")
    return implementations


def _extension_registrations(graph: CodebaseGraph, root: Path, qualified: str, classes: dict) -> list[dict]:
    module, cls = classes[qualified]
    if qualified in _HOST_FACTORIES:
        return _host_registrations(module, cls, _HOST_FACTORIES[qualified])
    if qualified == "flagmega.contracts.target.Target":
        return _target_registrations(graph, root)
    if qualified == "flagmega.passes.core.pipeline.TargetPipelineExtension":
        return _pipeline_registrations(graph, root, module)
    if qualified == "flagmega.contracts.evaluator.EvaluateProvider":
        return _provider_registrations(graph, root)
    return _registered_extensions(graph, root, qualified, classes)


def _extension_implementations(graph: CodebaseGraph, qualified: str, classes: dict, members,
                               registrations: list[dict]) -> list[dict]:
    if qualified == "flagmega.contracts.target.Target":
        bases = [_symbol_location(module, cls.name, cls.line) for name in _TARGET_BASES if name in classes
                 for module, cls in (classes[name],)]
        return [*bases, *({k: row[k] for k in ("name", "module", "path", "line")} for row in registrations)]
    if qualified == "flagmega.contracts.tir_backend.WorkspaceAnnotator":
        return _workspace_implementations(graph)
    cls = classes[qualified][1]
    return _protocol_implementations(qualified, cls, classes, members) if cls.is_protocol else []


def _extension_entry(graph: CodebaseGraph, root: Path, name: str, classes: dict, members,
                     subclasses: list[dict]) -> dict:
    module, cls = classes[name]
    registrations = _extension_registrations(graph, root, name, classes)
    return {
        **_symbol_location(module, cls.name, cls.line),
        "is_protocol": cls.is_protocol, "is_abc": cls.is_abc, "docstring": cls.docstring,
        "methods": [{**asdict(method), "path": module.path} for method in cls.methods],
        "subclasses": subclasses, "registrations": registrations,
        "implementations": _extension_implementations(graph, name, classes, members, registrations),
    }


def query_ext(graph: CodebaseGraph, repo_root: Path | str, protocol: str | None = None) -> dict:
    """Find extension contracts, subclasses, structural implementations, and registration sites."""
    root = Path(repo_root)
    classes = {f"{module.module}.{cls.name}": (module, cls)
               for module in graph.modules.values() for cls in module.classes}
    extensions = {name: (module, cls) for name, (module, cls) in classes.items()
                  if name in _EXTENSION_BASES or (module.domain == "contracts" and (cls.is_protocol or cls.is_abc))}
    selected = {name: pair for name, pair in extensions.items()
                if protocol is None or protocol in {name, pair[1].name, name.removeprefix("flagmega.")}}
    if protocol is not None and not selected:
        raise ValueError(f"Unknown extension {protocol!r}; available: {', '.join(sorted(extensions))}.")
    ancestors, members = _extension_index(graph, root, classes)
    subclasses = defaultdict(list)
    for name, (module, cls) in classes.items():
        relevant = ancestors(name) & selected.keys()
        if relevant and not cls.is_protocol and not any(members(name).values()):
            for parent in relevant:
                subclasses[parent].append(_symbol_location(module, cls.name, cls.line))
    entries = [_extension_entry(graph, root, name, classes, members, subclasses[name]) for name in selected]
    return {"extensions": entries} if protocol is None else entries[0]


def _edge_record(graph: CodebaseGraph, source: str, target: str) -> dict:
    return {
        "source": source, "source_path": graph.modules[source].path, "source_line": graph.edge_lines[source, target],
        "target": target, "target_path": graph.modules[target].path,
    }


def query_deps(graph: CodebaseGraph, target: str | Path) -> dict:
    """List dependencies entering, leaving, and staying inside the selected scope."""
    modules = graph.resolve(target)
    names = {module.module for module in modules}
    outgoing, incoming, internal, cross = defaultdict(lambda: defaultdict(set)), set(), [], []
    for source, dependency in graph.edges:
        info = graph.modules[dependency]
        if source in names:
            outgoing[info.layer][info.domain].add(dependency)
            if dependency in names:
                internal.append(_edge_record(graph, source, dependency))
        if dependency in names and source not in names:
            incoming.add(source)
        if (source in names or dependency in names) and graph.modules[source].subpackage != info.subpackage:
            cross.append(_edge_record(graph, source, dependency))
    return {
        "target": str(target), "modules": [module.module for module in modules],
        "outgoing": {layer: {domain: sorted(values) for domain, values in sorted(domains.items())}
                     for layer, domains in sorted(outgoing.items())},
        "incoming": sorted(incoming), "fan_in": len(incoming),
        "internal_edges": internal, "cross_subdomain_edges": cross,
    }


def query_symbols(graph: CodebaseGraph, target: str | Path) -> dict:
    """List symbols and imports for exact modules or package scopes."""
    return {"target": str(target), "modules": [asdict(module) for module in graph.resolve(target)]}


def query_radar(graph: CodebaseGraph, top: int = 15) -> dict:
    """Return compact, serializable rankings of source architecture metrics."""
    report = graph.radar(top)
    return {
        "top_fan_out": [_metric_row(module, "fan_out") for module in report.top_fan_out],
        "top_fan_in": [_metric_row(module, "fan_in") for module in report.top_fan_in],
        "top_loc": [_metric_row(module, "loc") for module in report.top_loc],
        "top_complexity": [asdict(item) for item in report.top_complexity],
        "near_flat_cap_dirs": [asdict(item) for item in report.near_flat_cap_dirs],
        "cross_subdomain_hotspots": [asdict(item) for item in report.cross_subdomain_hotspots],
    }


def _metric_row(module: ModuleInfo, metric: str) -> dict:
    return {"module": module.module, "path": module.path, "line": 1, "subsystem": module.subsystem,
            metric: getattr(module, metric)}
