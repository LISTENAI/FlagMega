# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qualify optimization artifacts against source hygiene and portable compilation."""

from __future__ import annotations

import ast
import re
from collections.abc import Collection, Iterator, Mapping
from pathlib import Path
from typing import Any

from flagmega.abi.formats.iq4_xs_q8_1.contract import INTERFACE, NUMERICAL_PROFILE, SCHEMA, WIDE_ALIGNED_VARIANTS
from flagmega.abi.formats.iq4_xs_q8_1.launch_recipes import (
    OCCUPANCY_ROW_SCHEMA,
    PERSISTENT_ROW_SCHEMA,
    TRANSPORT_ROW_SCHEMA,
)
from flagmega.artifacts.source_layout import EXPERT_PACK_SCHEMA, RANKED_EXPERT_PACK_SCHEMA, ROUTE_PROFILE_SCHEMA
from flagmega.ir.schemas.states.gdn import GDN_STATE_REF_KIND
from flagmega.ir.schemas.states.ple import PLE_STATE_REF_KIND

GENERALIZATION_GATE_SCHEMA = "flagmega.optimize.generalization-gate/v1"

FROZEN_VARIANT_TEMPLATE_PATHS = frozenset({
    "src/flagmega/codegen/triton/kernels/_shared/_iq4_streaming.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_glu/_r047_accumulate_pair.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_glu/_r047_fixed_columns.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_glu/_r047_multiwarp.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_glu/q8_r003_v2.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_glu/q8_r006_consumer_barrier_v3.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_glu/r006_glu_persistent_v1.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_glu/r006_glu_transport_t1.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_glu/r006_glu_transport_t2.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_glu/r006_glu_transport_t3.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_glu/r047_glu_occupancy_v1.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_glu/r047_glu_occupancy_ws_v1.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_interleaved/q8_r003_v2.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_interleaved/q8_r006_consumer_barrier_v3.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_projection/q8_r003_v2.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_projection/q8_r006_consumer_barrier_v3.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_projection/r006_glu_transport_t3.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/q8_1_prepare/q8_r003_v2.py.jinja",
    "src/flagmega/codegen/triton/renderers/quantized/iq4_xs_q8_1/occupancy.py",
    "src/flagmega/codegen/triton/renderers/quantized/iq4_xs_q8_1/persistent.py",
    "src/flagmega/codegen/triton/renderers/quantized/iq4_xs_q8_1/pipeline.py",
    "src/flagmega/codegen/triton/renderers/quantized/iq4_xs_q8_1/projection.py",
    "src/flagmega/codegen/triton/renderers/quantized/iq4_xs_q8_1/transport.py",
    "src/flagmega/codegen/triton/renderers/quantized/iq4_xs_q8_1/streaming.py",
})

# These decoded strings are persisted protocol values.
_REJECTED_METADATA_KEY = "r004_native_model_request"
_FROZEN_VARIANT_IDS = frozenset(("r001", "r003", "r006", "r047", "h001", "h003"))
FROZEN_WIRE_SCHEMA_LITERALS: Mapping[str, tuple[str, ...]] = {
    "src/flagmega/ir/formats/iq4_xs_q8_1.py": (INTERFACE, NUMERICAL_PROFILE, SCHEMA),
    "src/flagmega/abi/formats/iq4_xs_q8_1/contract.py": (*WIDE_ALIGNED_VARIANTS,),
    "src/flagmega/abi/formats/iq4_xs_q8_1/launch_recipes.py": (
        PERSISTENT_ROW_SCHEMA, TRANSPORT_ROW_SCHEMA, OCCUPANCY_ROW_SCHEMA,
    ),
    "src/flagmega/artifacts/source_layout.py": (EXPERT_PACK_SCHEMA, RANKED_EXPERT_PACK_SCHEMA, ROUTE_PROFILE_SCHEMA),
    "src/flagmega/targets/nvidia/sm90/passes/split_k_dense_glu.py": ("qwen3.layer.mlp.paired_gu.weight",),
    "src/flagmega/ir/schemas/states/gdn.py": (GDN_STATE_REF_KIND,),
    "src/flagmega/ir/schemas/states/ple.py": (PLE_STATE_REF_KIND,),
    "src/flagmega/runtime/hal/nvidia/residency.py": (PERSISTENT_ROW_SCHEMA, TRANSPORT_ROW_SCHEMA, OCCUPANCY_ROW_SCHEMA),
    "src/flagmega/dialects/quantized/iq4_xs_q8_1/ops/__init__.py": (_REJECTED_METADATA_KEY,),
    "src/flagmega/optimize/generalization_gate.py": (
        *FROZEN_VARIANT_TEMPLATE_PATHS, *_FROZEN_VARIANT_IDS, _REJECTED_METADATA_KEY,
    ),
}

_SOURCE = Path("src/flagmega")
_MODEL_SCOPES = frozenset(("ir", "passes", "targets", "codegen", "runtime", "stages.py"))
_TOPOLOGY = _SOURCE / "targets/core/topology.py"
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


def _node_strings(node: ast.AST) -> tuple:
    if isinstance(node, ast.Constant):
        return (node.value,)
    if isinstance(node, ast.Name):
        return (node.id,)
    if isinstance(node, ast.Attribute):
        return (node.attr,)
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.MatchAs, ast.MatchStar)):
        return (node.name,)
    if isinstance(node, ast.alias):
        return (node.name, node.asname)
    if isinstance(node, ast.ImportFrom):
        return (node.module,)
    if isinstance(node, ast.arg):
        return (node.arg,)
    if isinstance(node, ast.keyword):
        return (node.arg,)
    if isinstance(node, (ast.Global, ast.Nonlocal)):
        return node.names
    if isinstance(node, ast.ExceptHandler):
        return (node.name,)
    if isinstance(node, ast.MatchMapping):
        return (node.rest,)
    return ()


def _python_hits(source: str, check_model: bool, check_divisor: bool) -> Iterator[tuple[int, str, str, str | None]]:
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
        for value in _node_strings(node) if check_literals else ():
            if isinstance(value, str):
                for rule, match in _literal_hits(value, check_model):
                    yield node.lineno, rule, match, value if isinstance(node, ast.Constant) else None
        if not check_divisor:
            continue
        if (isinstance(node, ast.BinOp) and isinstance(node.op, (ast.FloorDiv, ast.Mod))
                and isinstance(node.right, ast.Constant) and node.right.value == 36):
            op = "//" if isinstance(node.op, ast.FloorDiv) else "%"
            yield node.lineno, _DIVISOR_RULE, f"{op} 36", None
        if isinstance(node, ast.keyword):
            names, value = (node.arg,), node.value
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
            names = tuple(t.id if isinstance(t, ast.Name) else getattr(t, "attr", None) for t in targets)
            value = node.value
        else:
            continue
        if "physical_sm_count" in names and isinstance(value, ast.Constant) and value.value == 132:
            yield node.lineno, _DIVISOR_RULE, "physical_sm_count=132", None


def _template_hits(source: str, check_model: bool) -> Iterator[tuple[int, str, str, None]]:
    source = _TEMPLATE_COMMENTS.sub(lambda m: "".join("\n" if c == "\n" else " " for c in m[0]), source)
    for line, text in enumerate(source.splitlines(), 1):
        for rule, match in _literal_hits(text, check_model):
            yield line, rule, match, None
    for match in _TEMPLATE_ARITHMETIC.finditer(source):
        yield source.count("\n", 0, match.start()) + 1, _DIVISOR_RULE, match[0], None


def scan_source_hygiene(
    repo_root: Path, *, allow_legacy_files: Collection[str] | None = None, strict: bool = False,
) -> dict[str, Any]:
    """Check compiler sources for hardware and workload-specific literals."""
    allowed = FROZEN_WIRE_SCHEMA_LITERALS.keys() | FROZEN_VARIANT_TEMPLATE_PATHS
    if strict:
        allowed = set()
    elif allow_legacy_files is not None:
        allowed &= set(allow_legacy_files)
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
        if scope == "importer":
            continue
        files_scanned += 1
        check_model = scope in _MODEL_SCOPES
        try:
            source = path.read_text(encoding="utf-8")
            hits = set(_python_hits(source, check_model, relative != _TOPOLOGY) if path.suffix == ".py"
                       else _template_hits(source, check_model))
            hits.update((1, rule, match, None) for rule, match in _literal_hits(path.name, check_model))
        except (OSError, UnicodeError, SyntaxError) as error:
            violations.append({"rule": "gen/unreadable-source", "path": relative.as_posix(),
                               "line": getattr(error, "lineno", None), "match": str(error)})
            continue
        relative_name = relative.as_posix()
        frozen_literals = FROZEN_WIRE_SCHEMA_LITERALS.get(relative_name, ())
        for line, rule, match, literal in sorted(hits, key=lambda hit: hit[:3]):
            frozen_variant = (
                relative_name in FROZEN_VARIANT_TEMPLATE_PATHS
                and rule == _ROUND_RULE and match.lower() in _FROZEN_VARIANT_IDS
            )
            inherited = relative_name in allowed and (literal in frozen_literals or frozen_variant)
            output = legacy_violations if inherited else violations
            output.append({"rule": rule, "path": relative_name, "line": line, "match": match})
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
    from flagmega import CompileOptions, Compiler, verify_module
    from flagmega.errors import FlagMegaError, IRVerificationError
    from flagmega.targets import (
        ASCEND_910B_20AIC,
        ASCEND_910C_24AIC,
        H800_SXM_132SM,
        RTX_5060TI_36SM,
        RTX_5090_170SM,
        Ascend910Target,
        NvidiaSm90Target,
        NvidiaSm120Target,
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
            compiler = Compiler(CompileOptions(
                target=target.name, topology=target.machine.topology.profile_id, codegen_backend="triton",
            ))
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
