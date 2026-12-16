# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qualify optimization artifacts against source hygiene and portable compilation."""

from __future__ import annotations

import ast
from collections.abc import Collection, Iterator
from pathlib import Path
import re
from typing import Any

from flagmega.ir._legacy_launch_recipes import LEGACY_EXPERIMENT_SOURCE_PATHS

GENERALIZATION_GATE_SCHEMA = "flagmega.optimize.generalization-gate/v1"

# Existing compiler compatibility paths slated for the subsequent refactors.
# Keep this frozen so a new source file always gets checked.
LEGACY_PRE_REFACTOR_ALLOWLIST: frozenset[str] = LEGACY_EXPERIMENT_SOURCE_PATHS | frozenset({
    "src/flagmega/artifacts/source_layout.py",
    "src/flagmega/codegen/cpp/renderer.py",
    "src/flagmega/codegen/triton/renderers/quantized/iq4_q8_kernels.py",
    "src/flagmega/codegen/triton/renderers/quantized/iq4_q8_occupancy_renderer.py",
    "src/flagmega/codegen/triton/renderers/quantized/iq4_q8_persistent_renderer.py",
    "src/flagmega/codegen/triton/renderers/quantized/iq4_q8_pipeline_renderer.py",
    "src/flagmega/codegen/triton/renderers/quantized/iq4_q8_renderer.py",
    "src/flagmega/codegen/triton/renderers/quantized/iq4_q8_transport_renderer.py",
    "src/flagmega/codegen/triton/renderers/quantized/iq4_streaming_renderer.py",
    "src/flagmega/codegen/triton/kernel_call_renderers.py",
    "src/flagmega/codegen/triton/kernels/_shared/_iq4_streaming.py.jinja",
    "src/flagmega/evaluator/iq4_q8.py",
    "src/flagmega/ir/functional.py",
    "src/flagmega/ir/ops/math/_iq4_q8.py",
    "src/flagmega/ir/ops/nn/__init__.py",
    "src/flagmega/ir/ops/nn/recurrent/_gdn_state.py",
    "src/flagmega/ir/ops/nn/attention/dsa_indexer.py",
    "src/flagmega/ir/ops/nn/attention/dsa_paged_attention.py",
    "src/flagmega/ir/ops/nn/recurrent/gdn_recurrent_core.py",
    "src/flagmega/ir/ops/nn/recurrent/gdn_state_slice.py",
    "src/flagmega/ir/ops/nn/attention/packed_qwen3_paged_attention.py",
    "src/flagmega/ir/ops/nn/attention/paged_attention.py",
    "src/flagmega/ir/ops/nn/attention/qkv_rope_with_cache.py",
    "src/flagmega/ir/ops/nn/attention/qsa_indexer.py",
    "src/flagmega/ir/ops/nn/attention/qwen3_paged_attention.py",
    "src/flagmega/ir/ops/nn/residual/qwen4_hc_pre.py",
    "src/flagmega/ir/ops/nn/moe/staged_routing.py",
    "src/flagmega/ir/ops/nn/attention/update_paged_attention_kv_cache.py",
    "src/flagmega/ir/ops/nn/attention/update_paged_attention_kv_cache_pair.py",
    "src/flagmega/ir/tir/serialization.py",
    "src/flagmega/passes/tir/kernel_definitions.py",
    "src/flagmega/passes/tir/split_k_dense_glu.py",
    "src/flagmega/targets/portable_triton_implementations.py",
})

_SOURCE = Path("src/flagmega")
_MODEL_SCOPES = frozenset(("ir", "passes", "targets", "codegen", "runtime", "stages.py"))
_EXEMPT_COMPAT_SHIMS = frozenset({
    _SOURCE / "ir/_legacy_launch_recipes.py",
    _SOURCE / "runtime/_legacy_residency.py",
})
_TOPOLOGY = _SOURCE / "targets/topology.py"
_ROUND_RULE = "gen/no-experiment-round-id"
_MODEL_RULE = "gen/no-model-or-node-id-leak"
_DIVISOR_RULE = "gen/no-hardcoded-sm-divisor"
_ROUND_FRAGMENT = r"(?:[rq]0[0-9]{2}|h00[0-9])"
_ROUND_TOKEN = re.compile(_ROUND_FRAGMENT)
_ROUND_ID = re.compile(rf"(?<![^\W_]){_ROUND_FRAGMENT}(?![^\W_])", re.IGNORECASE)
_MODEL_FRAGMENTS = ("qwen", "llama", "deepseek", "mixtral", "glm5", "decode_linear_gguf_", "decode_qsa_gguf_")
_MODEL_ID = re.compile("|".join(_MODEL_FRAGMENTS), re.IGNORECASE)
_TEMPLATE_ARITHMETIC = re.compile(r"(?://|%)\s*\(?\s*36\b|\bphysical_sm_count\s*=\s*\(?\s*132\b")
_POSSIBLE_STRING_COMPOSITION = re.compile(r"""\\[0-7xuUN]|(?<=\w)["']{1,3}\s*[rRuUbBfF]{0,2}["']{1,3}(?=\w)""")
_TEMPLATE_COMMENTS = re.compile(r"{#.*?#}", re.DOTALL)


def _literal_hits(value: str, check_model: bool) -> Iterator[tuple[str, str]]:
    for match in _ROUND_ID.finditer(value):
        yield _ROUND_RULE, match[0]
    if check_model:
        for match in _MODEL_ID.finditer(value):
            yield _MODEL_RULE, match[0]


def _python_hits(source: str, check_model: bool, check_divisor: bool) -> Iterator[tuple[int, str, str]]:
    folded = source.lower()
    check_literals = (
        _ROUND_TOKEN.search(folded)
        or (check_model and any(fragment in folded for fragment in _MODEL_FRAGMENTS))
        or _POSSIBLE_STRING_COMPOSITION.search(source)
    )
    # Alternate integer spellings and multiline expressions are resolved by
    # the AST after a lightweight check for an operator or keyword.
    check_divisor = check_divisor and (
        "physical_sm_count" in source or (
            ("//" in source or "%" in source)
            and any(marker in folded for marker in ("36", "3_", "0x", "0o", "0b"))
        )
    )
    if not (check_literals or check_divisor):
        return
    for node in ast.walk(ast.parse(source)):
        # These AST nodes carry identifiers and decoded literals. Comments
        # never enter the tree.
        if isinstance(node, ast.Constant):
            values = (node.value,)
        elif isinstance(node, ast.Name):
            values = (node.id,)
        elif isinstance(node, ast.Attribute):
            values = (node.attr,)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.MatchAs, ast.MatchStar)):
            values = (node.name,)
        elif isinstance(node, ast.alias):
            values = (node.name, node.asname)
        elif isinstance(node, ast.ImportFrom):
            values = (node.module,)
        elif isinstance(node, ast.arg):
            values = (node.arg,)
        elif isinstance(node, ast.keyword):
            values = (node.arg,)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            values = node.names
        elif isinstance(node, ast.ExceptHandler):
            values = (node.name,)
        elif isinstance(node, ast.MatchMapping):
            values = (node.rest,)
        else:
            values = ()
        for value in values:
            if check_literals and isinstance(value, str):
                for rule, match in _literal_hits(value, check_model):
                    yield node.lineno, rule, match
        if not check_divisor:
            continue
        if (isinstance(node, ast.BinOp) and isinstance(node.op, (ast.FloorDiv, ast.Mod))
                and isinstance(node.right, ast.Constant) and node.right.value == 36):
            op = "//" if isinstance(node.op, ast.FloorDiv) else "%"
            yield node.lineno, _DIVISOR_RULE, f"{op} 36"
        if isinstance(node, ast.keyword):
            names, value = (node.arg,), node.value
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
            names = tuple(t.id if isinstance(t, ast.Name) else getattr(t, "attr", None) for t in targets)
            value = node.value
        else:
            continue
        if "physical_sm_count" in names and isinstance(value, ast.Constant) and value.value == 132:
            yield node.lineno, _DIVISOR_RULE, "physical_sm_count=132"


def _template_hits(source: str, check_model: bool) -> Iterator[tuple[int, str, str]]:
    source = _TEMPLATE_COMMENTS.sub(lambda m: "".join("\n" if c == "\n" else " " for c in m[0]), source)
    for line, text in enumerate(source.splitlines(), 1):
        for rule, match in _literal_hits(text, check_model):
            yield line, rule, match
    for match in _TEMPLATE_ARITHMETIC.finditer(source):
        yield source.count("\n", 0, match.start()) + 1, _DIVISOR_RULE, match[0]


def scan_source_hygiene(
    repo_root: Path, *, allow_legacy_files: Collection[str] | None = None, strict: bool = False,
) -> dict[str, Any]:
    """Check compiler sources, reporting grandfathered paths separately."""
    allowed = (frozenset() if strict else LEGACY_PRE_REFACTOR_ALLOWLIST
               if allow_legacy_files is None else frozenset(allow_legacy_files) & LEGACY_PRE_REFACTOR_ALLOWLIST)
    repo_root = Path(repo_root)
    violations: list[dict[str, Any]] = []
    legacy_violations: list[dict[str, Any]] = []
    source_root = repo_root / _SOURCE
    if not source_root.is_dir():
        return {"ok": False, "violations": [], "legacy_violations": [], "files_scanned": 0,
                "error": f"Compiler source directory {source_root} is missing."}

    files_scanned = 0
    for path in sorted(source_root.rglob("*")):
        if path.suffix not in (".py", ".jinja") or not path.is_file():
            continue
        relative = path.relative_to(repo_root)
        scope = relative.relative_to(_SOURCE).parts[0]
        if scope == "importer" or relative in _EXEMPT_COMPAT_SHIMS:
            continue
        files_scanned += 1
        check_model = scope in _MODEL_SCOPES
        try:
            source = path.read_text(encoding="utf-8")
            hits = set(_python_hits(source, check_model, relative != _TOPOLOGY) if path.suffix == ".py"
                       else _template_hits(source, check_model))
            hits.update((1, rule, match) for rule, match in _literal_hits(path.name, check_model))
        except (OSError, UnicodeError, SyntaxError) as error:
            violations.append({"rule": "gen/unreadable-source", "path": relative.as_posix(),
                               "line": getattr(error, "lineno", None), "match": str(error)})
            continue
        output = legacy_violations if relative.as_posix() in allowed else violations
        output.extend({"rule": rule, "path": relative.as_posix(), "line": line, "match": match}
                      for line, rule, match in sorted(hits))
    return {"ok": not violations, "violations": violations, "legacy_violations": legacy_violations,
            "files_scanned": files_scanned}


def _projection_module(shape):
    from flagmega import ir

    m, n, k = shape

    class Projection(ir.Module):
        def forward(self):
            x = self.input("x", ir.tensor_type("bfloat16", (m, k)))
            weights = self.input("weights", ir.tensor_type("bfloat16", (n, k)))
            y = ir.F.math.matmul(x, weights, transpose_b=True, reduction_order="relaxed", name="projection")
            self.function("main", (x, weights), (y,))

    return Projection(dialect="high_level", stage="imported", entry="main").build()


def verify_heterogeneous_topology_compilation() -> dict[str, Any]:
    """Compile the same synthetic projection and its perturbed shape on each ISA."""
    from copy import copy

    from flagmega import CompileOptions, Compiler, verify_module
    from flagmega.errors import FlagMegaError, IRVerificationError
    from flagmega.targets import (
        ASCEND_910B_20AIC, ASCEND_910C_24AIC, Ascend910Target,
        H800_SXM_132SM, RTX_5060TI_36SM, RTX_5090_170SM, NvidiaSm90Target, NvidiaSm120Target,
    )

    targets = (
        (NvidiaSm120Target(topology=RTX_5060TI_36SM), (4, 8), 36),
        (NvidiaSm90Target(topology=H800_SXM_132SM), (8, 16), 132),
        (NvidiaSm120Target(topology=RTX_5090_170SM), (10, 16), 170),
        (Ascend910Target(topology=ASCEND_910C_24AIC), (6, 4), 24),
        (Ascend910Target(topology=ASCEND_910B_20AIC), (4, 4), 20),
    )
    profiles = []
    for target, expected_grid, expected_count in targets:
        grid = target.options.placements[0].hierarchy
        count = target.machine.distributed_operation_cost_model().physical_sm_count
        profiles.append({
            "target": target.name, "topology": target.machine.topology.profile_id,
            "placement": list(grid), "physical_sm_count": count,
            "ok": (grid, count) == (expected_grid, expected_count),
        })
    cases = []
    for target, _, _ in targets:
        for shape in ((1, 256, 512), (1, 384, 768)):
            compiler = Compiler(CompileOptions(target=target.name, codegen_backend="triton"))
            if target.machine.topology != compiler.target.machine.topology:
                compiler.target = copy(target)
                compiler.target.codegen_backend = "triton"
            case: dict[str, Any] = {
                "target": target.name, "topology": target.machine.topology.profile_id, "shape": list(shape),
            }
            try:
                if (compiler.target.machine.topology != target.machine.topology
                        or compiler.target.options.placements != target.options.placements
                        or type(compiler.target.capability) is not type(target.capability)):
                    raise IRVerificationError("The compiler did not select the expected ISA and device topology.")
                module = compiler.compile(_projection_module(shape), stop_after="packaged_tir").module
                verify_module(module, expected_stage="packaged_tir", expected_dialect="semantic_tir")
                compiler.target.verify(module)
                case.update(ok=True, stage=module.stage, dialect=module.dialect)
            except FlagMegaError as error:
                case.update(ok=False, error=str(error))
            cases.append(case)
    return {"ok": all(item["ok"] for item in (*profiles, *cases)), "profiles": profiles, "cases": cases}


def evaluate_generalization_gate(repo_root: Path | None = None) -> dict[str, Any]:
    if repo_root is None:
        cwd = Path.cwd()
        repo_root = next((path for path in (cwd, *cwd.parents) if (path / _SOURCE).is_dir()),
                         Path(__file__).resolve().parents[3])
    hygiene = scan_source_hygiene(repo_root)
    heterogeneous = verify_heterogeneous_topology_compilation()
    ok = hygiene["ok"] and heterogeneous["ok"]
    passed = sum(case["ok"] for case in heterogeneous["cases"])
    profiles = sum(profile["ok"] for profile in heterogeneous["profiles"])
    summary = (f"{len(hygiene['violations'])} source hygiene violation(s), "
               f"{passed}/{len(heterogeneous['cases'])} compiler cases, "
               f"{profiles}/{len(heterogeneous['profiles'])} topology checks passed")
    if hygiene.get("error"):
        summary = f"{hygiene['error']} {summary}"
    return {"schema": GENERALIZATION_GATE_SCHEMA, "ok": ok, "hygiene": hygiene,
            "heterogeneous_compile": heterogeneous, "summary": summary}
