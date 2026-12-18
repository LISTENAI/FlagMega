# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical placement guidance for source changes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from flagmega.lint.layers import _RUNTIME_ARTIFACT_MODULES, ALLOWED_DEPENDENCIES, _rule_violation, classify_module
from flagmega.lint.sources import SOURCE_DIRECTORY
from flagmega.lint.taxonomy import _ALLOWED_VENDORS, _TRANSFORM_VERBS, OP_CATEGORY_SET, QUANTIZATION_FORMATS

_GATES = ("flagmega lint --json", "python scripts/generate_op_stubs.py --check")
_TRITON = "codegen/triton"
_PLATFORM = {"dialect-op", "target", "target-pass", "renderer", "microkernel", "candidate", "catalog",
             "template", "cuda-asset", "runtime-kernel", "hal"}
_CATEGORY = {"op", "evaluator", "pass", "renderer", "microkernel", "candidate", "catalog", "template"}
_DTYPE = {"dialect-op", "renderer", "microkernel", "candidate", "catalog", "template", "runtime-kernel"}
_PROBES = (
    "io", "errors", "ir", "contracts", "pattern_match", "abi", "evaluator", "rules", "egraph", "diagnostics",
    "passes", "dialects.ftt", "dialects.ftt.ops", "importer", "targets", "codegen", "codegen.triton", "codegen.cpp",
    "artifacts", "artifacts.manifest", "runtime", "hosting", "query",
)


@dataclass(frozen=True)
class _Placement:
    directory: str
    filename: str
    tests: str


_ROLES = {
    "op": _Placement("ir/ops/nn/{category}", "<name>.py", "tests/ir/ops"),
    "dialect-op": _Placement("dialects/{dialect}/ops", "<name>.py", "tests/ir/ops"),
    "evaluator": _Placement("evaluator/providers/nn", "{category}.py", "tests/evaluator"),
    "rule": _Placement("rules/neutral/fusion", "<verb>_<name>.py", "tests/rules/neutral"),
    "pass": _Placement("passes/graph/{category}", "<verb>_<name>.py", "tests/passes"),
    "target": _Placement("targets/{platform}", "target.py", "tests/targets"),
    "target-pass": _Placement("targets/{platform}/passes", "<verb>_<name>.py", "tests/targets"),
    "renderer": _Placement(f"{_TRITON}/renderers/{{category}}{{variant}}", "<name>.py", "tests/codegen/triton"),
    "microkernel": _Placement(f"{_TRITON}/microkernels/{{category}}{{variant}}", "<name>.py",
                              "tests/codegen/triton/microkernels"),
    "candidate": _Placement(f"{_TRITON}/candidates/{{category}}{{variant}}", "<name>.py",
                            "tests/codegen/triton/candidates"),
    "catalog": _Placement(f"{_TRITON}/catalogs/{{category}}{{variant}}", "<name>.py", "tests/codegen/triton"),
    "template": _Placement(f"{_TRITON}/kernels/{{category}}/{{family}}{{platforms}}", "<variant>.py.jinja",
                           "tests/codegen/triton/test_template_registry.py"),
    "cuda-asset": _Placement(f"{_TRITON}/assets/cuda/{{platform}}", "<name>.cu (or .cuh)", "tests/codegen/triton"),
    "runtime-kernel": _Placement("runtime/backends/triton/kernels/{runtime_platform}{format_dir}",
                                 "<name>.py", "tests/runtime"),
    "hal": _Placement("runtime/hal/{vendor}", "hal.py", "tests/architecture/test_devices.py"),
    "importer": _Placement("importer/models/<model>", "importer.py", "tests/importer"),
    "test": _Placement("tests/<subsystem>", "test_<name>.py", "tests"),
}
_PLATFORM_CATALOG = _Placement(f"{_TRITON}/catalogs/platforms/{{vendor}}", "{arch}.py", "tests/codegen/triton")


def _platform(value: str | None) -> tuple[str, str]:
    if value is None:
        return "<vendor>", "<arch>"
    vendor, _, architecture = value.partition("/")
    if vendor not in _ALLOWED_VENDORS:
        raise ValueError(f"Unknown platform vendor {vendor!r}; choose from {', '.join(sorted(_ALLOWED_VENDORS))}.")
    choices = sorted(_ALLOWED_VENDORS[vendor])
    if architecture not in choices:
        platforms = ", ".join(f"{vendor}/{arch}" for arch in choices)
        raise ValueError(f"Invalid platform {value!r}; choose from {platforms}.")
    return vendor, architecture


def _validate_option(label: str, value: str | None, choices, roles: set[str], role: str) -> None:
    if value is None:
        return
    if choices and value not in choices:
        raise ValueError(f"Unknown {label} {value!r}; choose from {', '.join(sorted(choices))}.")
    if role not in roles:
        raise ValueError(f"Role {role!r} does not use {label}; choose from {', '.join(sorted(roles))}.")


def _placement_values(role: str, platform: str | None, category: str | None, dtype: str | None) -> dict[str, str]:
    vendor, arch = _platform(platform)
    if role == "cuda-asset":
        if platform and vendor != "nvidia":
            raise ValueError("Role 'cuda-asset' requires an nvidia/<arch> platform.")
        vendor = "nvidia"
    platforms = f"/platforms/{platform}" if platform else ""
    format_dir = f"/{dtype}" if dtype else ""
    dialect = f"hardware/{platform}" if platform else f"quantized/{dtype}" if dtype else "<dialect>"
    variant = platforms or (format_dir if role == "renderer" else "")
    return {
        "vendor": vendor, "arch": arch, "platform": f"{vendor}/{arch}", "platforms": platforms,
        "variant": variant, "runtime_platform": platform or "portable",
        "format_dir": format_dir, "category": category or ("quantized" if dtype else "<category>"),
        "dialect": dialect, "family": "<family>",
    }


def _import_guidance(directory: str) -> tuple[str, list[str], list[str]]:
    module = "flagmega." + ".".join(Path(directory).parts)
    layer, domain = classify_module(module)
    if layer in ALLOWED_DEPENDENCIES and domain != "abi":
        return layer, sorted(ALLOWED_DEPENDENCIES[layer]), []
    candidates = (*_PROBES, *(f"artifacts.{name}" for name in _RUNTIME_ARTIFACT_MODULES))
    allowed = {name for name in candidates if _rule_violation(module, f"flagmega.{name}") is None}
    probes = {classify_module(f"flagmega.{name}")[0] for name in allowed}
    if _rule_violation(module, module) is None:
        probes.add(layer)
    return layer, sorted(probes), sorted(allowed) if layer == "L5" else []


def query_where(role: str, platform: str | None = None, category: str | None = None,
                dtype: str | None = None) -> dict:
    """Return taxonomy placement and layer guidance for an implementation role."""
    if role not in _ROLES:
        raise ValueError(f"Unknown role {role!r}; choose from {', '.join(sorted(_ROLES))}.")
    _validate_option("platform", platform, None, _PLATFORM, role)
    _validate_option("category", category, OP_CATEGORY_SET, _CATEGORY, role)
    _validate_option("dtype", dtype, QUANTIZATION_FORMATS, _DTYPE, role)
    if dtype and category not in {None, "quantized"}:
        raise ValueError("A dtype requires the quantized category.")
    if role == "dialect-op" and platform and dtype:
        raise ValueError("Choose either a hardware platform or a quantized dialect format for a dialect op.")
    placement = _ROLES[role]
    if role == "catalog" and platform and category is None and dtype is None:
        placement = _PLATFORM_CATALOG
    values = _placement_values(role, platform, category, dtype)
    directory = placement.directory.format_map(values)
    filename = placement.filename.format_map(values)
    if dtype and (role == "microkernel" or (role == "renderer" and platform)):
        filename = f"{dtype}_{filename}"
    layer, imports, domains = (None, [], []) if role == "test" else _import_guidance(directory)
    return {
        "role": role, "directory": directory if role == "test" else (SOURCE_DIRECTORY / directory).as_posix(),
        "filename": filename, "layer": layer, "allowed_import_layers": imports,
        **({"allowed_import_domains": domains} if domains else {}),
        "platform": platform, "category": category, "dtype": dtype,
        "transform_verbs": sorted(_TRANSFORM_VERBS) if "<verb>" in filename else [],
        "verify_commands": [f"python -m pytest {placement.tests} -q", *_GATES],
    }
