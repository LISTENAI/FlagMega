# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Static dependency policy for FlagMega's seven architectural layers."""

from __future__ import annotations

import sys
from collections.abc import Iterator, Mapping
from functools import cache
from graphlib import CycleError, TopologicalSorter

from flagmega.lint.sources import Finding, PythonSource

LAYER_DAG = "arch/layer-dag"
_DYNAMIC_LOADERS = {
    "flagmega", "flagmega.hosting",
    "flagmega.hosting.compiler_host", "flagmega.dialects", "flagmega.targets",
    # The ABI platform dispatcher is the sole optional vendor-contract loader.
    "flagmega.abi.platforms",
}

def matches_module(name: str, prefix: str) -> bool:
    return name == prefix or name.startswith(prefix + ".")


ALLOWED_DEPENDENCIES = {
    "L0": {"L0"},
    "L1": {"L0", "L1"},
    "L2": {"L0", "L1", "L2"},
    "L3": {"L0", "L1", "L2", "L3"},
    "L6": {"L0", "L1", "L2", "L3", "L4", "L5", "L6"},
}
_RUNTIME_ARTIFACT_MODULES = {
    "manifest", "reader", "rdata", "host_staging", "program_sources", "source_layout", "source_verification",
}
_STORAGE_READERS = {"safetensors", "gguf", "numpy", "torch"}
_PHASE_1_REMOVED_EDGES = {
    ("evaluator", "importer"),
    ("artifacts", "importer"),
    ("importer", "passes"),
    ("importer", "rules"),
}

_PHASE_2_REMOVED_EDGES = {
    ("ir", "evaluator"),
    ("ir", "passes"),
    ("ir", "rules"),
    ("egraph", "passes"),
    ("rules", "passes"),
    ("diagnostics", "passes"),
}


_PHASE_3_4_REMOVED_EDGES = {
    ("cli", "codegen.triton"),
    ("codegen.cpp", "codegen.triton"),
    ("codegen.triton", "codegen.cpp"),
    ("codegen", "runtime"),
    ("codegen.cpp", "runtime"),
    ("codegen.triton", "runtime"),
    ("stages", "codegen"),
    ("stages", "codegen.cpp"),
    ("stages", "codegen.triton"),
    ("stages", "targets"),
    ("passes", "codegen"),
    ("passes", "codegen.cpp"),
    ("passes", "codegen.triton"),
    ("passes", "targets"),
    ("passes", "artifacts"),
}


_CODEGEN_DOMAINS = {"codegen", "codegen.triton", "codegen.cpp"}
_PHASE_5_REMOVED_EDGES = (
    {(domain, other) for domain in _CODEGEN_DOMAINS for other in ("targets", "passes", "artifacts")}
    | {(other, domain) for domain in _CODEGEN_DOMAINS for other in ("targets", "artifacts")}
)


_PHASE_6_REMOVED_EDGES = {
    ("runtime", domain) for domain in (
        "codegen", "codegen.triton", "codegen.cpp", "targets", "passes", "rules",
        "egraph", "evaluator", "importer", "stages", "compiler",
    )
}


def _dialect_root(parts: list[str]) -> tuple[str, bool]:
    depth = {"hardware": 4, "quantized": 3}.get(parts[1] if len(parts) > 1 else "", 2)
    return ".".join(parts[:depth]), parts[depth:depth + 1] == ["ops"]


@cache
def classify_module(module_name: str) -> tuple[str, str]:
    if module_name == "flagmega":
        return "L6", "__init__"
    rel = module_name.removeprefix("flagmega.")
    parts = rel.split(".")
    top = parts[0]
    if rel in {"errors", "_version"} or top == "io":
        return "L0", top
    if top in {"ir", "pattern_match", "contracts", "weight_quantization"}:
        return "L1", top
    if top in {"diagnostics", "evaluator", "rules", "egraph", "abi"}:
        return "L2", top
    if top == "passes" or rel in {"stages", "selection"}:
        return "L3", top
    if top == "dialects":
        _, is_ops = _dialect_root(parts)
        return "L4", "dialects_ops" if is_ops else "dialects"
    if top == "codegen":
        return "L4", ".".join(parts[:2]) if len(parts) >= 2 and parts[1] in {"triton", "cpp"} else top
    if top in {"importer", "targets", "artifacts"}:
        return "L4", top
    if top == "runtime":
        return "L5", top
    if top in {"hosting", "serving", "analyze", "optimize", "lint", "query", "export"} or rel in {
        "__init__", "__main__", "compiler", "cli", "options",
    }:
        return "L6", top
    raise AssertionError(f"Unclassified flagmega module: {module_name!r}")


def _rule_violation(source: str, target: str) -> str | None:
    source_layer, source_domain = classify_module(source)
    if target != "flagmega" and not target.startswith("flagmega."):
        if source_domain == "abi" and matches_module(target, "triton"):
            return "abi-triton-dependency"
        if source_domain == "io" and target.split(".")[0] not in sys.stdlib_module_names | _STORAGE_READERS:
            return "io-storage-dependencies"
        return None
    target_layer, target_domain = classify_module(target)

    if (source_domain, target_domain) in _PHASE_1_REMOVED_EDGES:
        return "phase-1-boundary"
    if (source_domain, target_domain) in _PHASE_2_REMOVED_EDGES:
        return "phase-2-boundary"
    if (source_domain, target_domain) in _PHASE_3_4_REMOVED_EDGES or matches_module(
        target, "flagmega.codegen.triton.abi",
    ):
        return "phase-3-4-boundary"
    if (source_domain, target_domain) in _PHASE_5_REMOVED_EDGES:
        return "phase-5-boundary"
    if (source_domain, target_domain) in _PHASE_6_REMOVED_EDGES:
        return "phase-6-boundary"
    return _layer_edge(source, target, source_layer, source_domain, target_layer, target_domain)


def _layer_edge(
    source: str, target: str, source_layer: str, source_domain: str, target_layer: str, target_domain: str,
) -> str | None:
    if source_domain == "abi" and target_layer not in {"L0", "L1"} and target_domain != "abi":
        return "abi-core-dependencies"
    if source_domain == "io" and target_domain not in {"io", "errors"}:
        return "io-storage-dependencies"
    if source_domain == "cli" and target_domain == "codegen.triton":
        return "cli-backend-abi"
    if source_domain == "serving":
        if (target_layer in {"L0", "L1", "L5"} or target_domain in {"abi", "artifacts", "serving"}
                or target == "flagmega.hosting.runtime_host" or target.startswith("flagmega.hosting.runtime_host.")):
            return None
        return "serving-runtime-only"
    if source_layer in ALLOWED_DEPENDENCIES:
        if target_layer not in ALLOWED_DEPENDENCIES[source_layer]:
            return "upward-layer"
        if source_domain in {"ir", "contracts"} and target_domain == "pattern_match":
            return "core-pattern-match"
        if source_domain in {"diagnostics", "abi"} and target_domain in {"evaluator", "rules", "egraph"}:
            return "engine-isolation"
        if source_domain == "diagnostics" and target_domain == "abi":
            return "engine-isolation"
        return None

    if source_layer == "L5":
        return _runtime_edge(target, target_layer, target_domain)
    return _plugin_edge(source, target, source_domain, target_layer, target_domain)


def _runtime_edge(target: str, layer: str, domain: str) -> str | None:
    if layer == "L0" or domain in {"abi", "runtime"}:
        return None
    if layer == "L1" and not matches_module(target, "flagmega.ir.ops.nn"):
        return None
    if domain == "artifacts" and target.split(".")[2:3] and target.split(".")[2] in _RUNTIME_ARTIFACT_MODULES:
        return None
    return "runtime-compiler-isolation"


def _plugin_edge(source: str, target: str, source_domain: str, target_layer: str, target_domain: str) -> str | None:
    # Dialect definitions can compose operators within the same dialect.
    if (source_domain == target_domain == "dialects_ops"
            and _dialect_root(source.split(".")[1:])[0] == _dialect_root(target.split(".")[1:])[0]):
        return None
    # FTT packing is a dialect integration using the function-pass API.
    if (source == "flagmega.dialects.ftt.rules.promote_packing"
            and (target == "flagmega.passes.functions" or target.startswith("flagmega.passes.functions."))):
        return None

    lower_layers, domains = {
        "dialects_ops": ({"L0", "L1"}, set()),
        "dialects": ({"L0", "L1", "L2"}, {"dialects_ops"}),
        "importer": ({"L0", "L1"}, {"dialects_ops", "importer"}),
        "codegen": ({"L0", "L1", "L2"}, {"dialects_ops", "codegen"}),
        "codegen.triton": ({"L0", "L1", "L2"}, {"dialects_ops", "codegen", "codegen.triton"}),
        "codegen.cpp": ({"L0", "L1", "L2"}, {"dialects_ops", "codegen", "codegen.cpp"}),
        "targets": ({"L0", "L1", "L2", "L3"}, {"dialects", "dialects_ops", "targets"}),
        "artifacts": ({"L0", "L1", "L2"}, {"artifacts"}),
    }[source_domain]
    if target_layer in lower_layers or target_domain in domains:
        return None
    if (source_domain == target_domain == "dialects"
            and _dialect_root(source.split(".")[1:])[0] == _dialect_root(target.split(".")[1:])[0]):
        return None
    return "plugin-isolation"


def check_layers(sources: Mapping[str, PythonSource]) -> Iterator[Finding]:
    modules = set(sources)
    graph: TopologicalSorter[str] = TopologicalSorter()
    for source in sources.values():
        try:
            source_domain = _dag_domain(source.module)
        except AssertionError as error:
            yield source.finding(LAYER_DAG, 1, str(error))
            continue
        for edge in source.imports:
            target = edge.resolve(modules)
            if edge.dynamic and (not target or matches_module(target, "flagmega")):
                if source.module not in _DYNAMIC_LOADERS:
                    message = f"Dynamic import outside a loader: {target or '<expression>'}"
                    yield source.finding(LAYER_DAG, edge.line, message)
                if not target:
                    continue
            try:
                rule = _rule_violation(source.module, target)
            except AssertionError as error:
                yield source.finding(LAYER_DAG, edge.line, str(error))
                continue
            if rule is not None:
                yield source.finding(LAYER_DAG, edge.line, f"{source.module} -> {target} ({rule})")
            elif not edge.type_only and matches_module(target, "flagmega"):
                target_domain = _dag_domain(target)
                if target_domain != source_domain:
                    graph.add(source_domain, target_domain)
    try:
        graph.prepare()
    except CycleError as error:
        cycle = error.args[1]
        yield Finding(LAYER_DAG, "src/flagmega", 1, "Layer import cycle: " + " -> ".join(cycle))


def _dag_domain(module: str) -> str:
    layer, domain = classify_module(module)
    return f"{layer}.{domain}" if layer != "L6" else layer
