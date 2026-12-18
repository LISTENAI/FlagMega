# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for example 03 compiler artifacts and benchmarks.

When the example 03 compiler output is available locally, the Python IR
checkpoint must load and verify at its recorded stage, its committed ``.il``
dump must be byte-for-byte what the printer derives from it, the bufferized TIR dump must record every selection
decision it applied, and the generated Triton package must parse with a
self-consistent program table. Nothing here compiles a kernel or touches a GPU.
"""

from __future__ import annotations

import ast
import json
import re
from collections import Counter
from importlib import import_module
from itertools import combinations
from pathlib import Path
from typing import Any

import pytest

import flagmega as fm
from flagmega.contracts.target import ModuleProfile
from flagmega.ir.serde.printer import text_source

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "examples" / "03-qwen3.8-27b" / "nvidia-rtx5060ti-iq4"
IR_CHECKPOINT = (
    EXAMPLE / "artifacts" / "ir" / "unused_functions_removed" / "final.py"
)
TEXT_IR = IR_CHECKPOINT.with_suffix(".il")
BUFFERIZED_TIR = EXAMPLE / "artifacts" / "ir" / "bufferized_tir" / "final.script"
GENERATED_KERNELS = EXAMPLE / "artifacts" / "generated" / "generated_kernels.py"

PROGRAM_KEYS = {
    "argument_bindings",
    "call_path",
    "calls",
    "data_placement",
    "dynamic_argument_indices",
    "entry_symbol",
    "execution_mesh",
    "grid",
    "invocation_kind",
    "num_warps",
    "program_kind",
    "requires_grid_wide_sync",
    "symbol",
}
BINDING_KINDS = {"argument", "immediate", "pointer"}
MESH_KINDS = {"dynamic", "fixed"}
MESH_MAPPINGS = {"row_major", "x-fast"}
EXECUTION_SCHEMA = "flagmega.structured-program-execution/v1"
MESH_SCHEMA = "flagmega.execution-mesh/v1"
SELECTION_COUNTS = {
    "distribution": 4,
    "launch": 11,
    "microkernel": 1,
    "tir": 34,
    "vectorization": 3,
}
EXPECTED_PROGRAM_COUNT = 726
EXPECTED_CALL_COUNT = 728
EXPECTED_ENTRY_COUNT = 29
DISTRIBUTION_POLICY = (
    "ftt-auto-distributed/v11(placements=x=1/b,"
    "split=pyftt-block-cyclic/v1(block_bytes=128))"
)
SELECTION_POLICIES = {
    "distribution": DISTRIBUTION_POLICY,
    "launch": "pyftt-nvidia-sm120/v1",
    "microkernel": "pyftt-nvidia-sm120/v1",
    "tir": "pyftt-nvidia-sm120/v1",
    "vectorization": "ftt-auto-vectorize/v3(lane_bytes=16,max_axes=1)",
}
SELECTION_ORIGINS = {
    "distribution": "ortools-cp-sat",
    "launch": "default-policy",
    "microkernel": "default-policy",
    "tir": "default-policy",
    "vectorization": "default-policy",
}


def _top_level_assignments(tree: ast.Module) -> dict[str, ast.expr]:
    assignments: dict[str, ast.expr] = {}
    for statement in tree.body:
        if not isinstance(statement, ast.Assign):
            continue
        for target in statement.targets:
            if isinstance(target, ast.Name):
                assignments[target.id] = statement.value
    return assignments


def _table(assignments: dict[str, ast.expr], name: str) -> Any:
    if name not in assignments:
        raise AssertionError(f"{GENERATED_KERNELS.name} does not define {name}.")
    return ast.literal_eval(assignments[name])


def _is_emitted(symbol: str, assignments: set[str]) -> bool:
    # A logical program name is assigned directly, or expanded into one
    # assignment per independent namespace (``..._core``, ``..._prep``, ...).
    return symbol in assignments or any(
        name.startswith(f"{symbol}_") for name in assignments
    )


def _selection_records(source: str) -> list[tuple[str, str, str, str]]:
    # The bufferized dump ends with a ``// selections`` section recording the
    # compiler's decisions. Each entry is an ordinary ``T.Select`` call, so it
    # parses without executing any generated code.
    marker = "// selections"
    assert source.count(marker) == 1
    section = source.split(marker, 1)[1]
    records: list[tuple[str, str, str, str]] = []
    for line in section.splitlines():
        if not line.startswith("T.Select("):
            continue
        call = ast.parse(line, mode="eval").body
        assert isinstance(call, ast.Call)
        assert len(call.args) == 2
        point_id, candidate_id = (ast.literal_eval(arg) for arg in call.args)
        keywords = {
            keyword.arg: ast.literal_eval(keyword.value)
            for keyword in call.keywords
        }
        origin = keywords["origin"]
        policy = keywords["policy"]
        assert type(point_id) is str and point_id
        assert type(candidate_id) is str and candidate_id
        assert type(origin) is str and origin
        assert type(policy) is str and policy
        records.append((point_id, candidate_id, origin, policy))
    return records


@pytest.fixture(scope="module")
def published_bundle():
    bundle = EXAMPLE / "artifacts"
    if not any(bundle.rglob("*.py")):
        pytest.skip("requires the local RTX 5060 Ti artifact publication")
    return bundle


@pytest.fixture(scope="module")
def generated_kernels(published_bundle) -> tuple[ast.Module, dict[str, Any]]:
    path = published_bundle / "generated" / "generated_kernels.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    assignments = _top_level_assignments(tree)
    return tree, {
        "programs": _table(assignments, "FLAGMEGA_KERNEL_PROGRAMS"),
        "execution": _table(assignments, "FLAGMEGA_PROGRAM_EXECUTION"),
        "offsets": _table(assignments, "FLAGMEGA_FUNCTION_OFFSET_TABLES"),
    }


def test_committed_text_ir_matches_the_printer(published_bundle) -> None:
    # This checkpoint comes from a trusted local publication.
    module = fm.load_module(
        IR_CHECKPOINT,
        expected_stage="unused_functions_removed",
        expected_dialect="high_level",
    )
    assert module.entry == "main"
    assert sum(node.op == "nn.gdn_fused_q8" for node in module.nodes) == 1
    committed = TEXT_IR.read_text(encoding="utf-8")
    assert committed
    assert text_source(module) == committed


def test_bufferized_tir_records_every_selection_decision() -> None:
    source = BUFFERIZED_TIR.read_text(encoding="utf-8")
    assert re.fullmatch(
        r"// FlagMega bufferized_tir stage=bufferized_tir "
        r"semantic_hash=[0-9a-f]{64}",
        source.splitlines()[0],
    )
    # The selections close the dump, so their presence also proves the dump
    # was not truncated.
    records = _selection_records(source)
    assert len(records) == sum(SELECTION_COUNTS.values())
    assert len({point_id for point_id, *_ in records}) == len(records)

    counts = dict.fromkeys(SELECTION_COUNTS, 0)
    expected_variants = {
        "decode_linear_0_mlp_gate_up": "iq4_q8_glu_wpr_v1",
        "decode_attention_1_mlp_gate_up": "iq4_q8_glu_wpr_v1",
        "decode_linear_0_mlp_down": "sm120_mlp_down_v1",
        "decode_attention_1_mlp_down": "sm120_mlp_down_v1",
        "decode_linear_0_recurrent.fused_q8": "gdn_fused_q8.sm120_2launch_q8",
        "decode_linear_0_in_proj_qkv.q8_prepare.norm_q8": "norm_apply_q8.sm120_fused",
        "decode_attention_1_q.q8_prepare": "norm_apply_q8.sm120_fused",
        "logits.q8_prepare": "norm_apply_q8.sm120_fused",
        "decode_linear_0_mlp_gate_up.q8_prepare.norm_q8": "add_rms_norm_q8.sm120_fused",
        "decode_attention_1_mlp_gate_up.q8_prepare.norm_q8": "add_rms_norm_q8.sm120_fused",
        "decode_linear_0_output.vectorized.compute.norm_stats_combine": "add_norm_stats.sm120_fast",
        "decode_attention_1_output.vectorized.compute.norm_stats_combine": "add_norm_stats.sm120_fast",
        "decode_attention_1_q.q8": "warp_row_v1",
        "decode_attention_1_k": "warp_row_v1",
        "decode_attention_1_v": "warp_row_v1",
        "n58.gqa": "gqa_decode_attn.sm120_fused",
        "logits": "lm_head_warp_row_v1",
        "next_token": "sm120_two_pass",
    }
    candidates = {point: candidate for point, candidate, *_ in records}
    for point, variant in expected_variants.items():
        assert candidates[f"tir.{point}"].endswith(f".{variant}")

    semantic_kernels = Counter(re.findall(
        r"T\.Kernel\(SemanticOp: '([^']+)', SemanticCandidate: '([^']+)'", source
    ))
    assert semantic_kernels["nn.gdn_fused_q8", "tir.gdn_fused_q8.sm120_2launch_q8"] == 1
    assert semantic_kernels["nn.add_rms_norm_q8_prepare", "tir.add_rms_norm_q8.sm120_fused"] == 2
    assert semantic_kernels["nn.norm_apply_q8_prepare", "tir.norm_apply_q8.sm120_fused"] == 3
    assert semantic_kernels["ftt.add_norm_stats", "tir.add_norm_stats.sm120_fast"] == 1
    assert "distributed.boxing" not in source
    for point_id, candidate_id, origin, policy in records:
        kind = point_id.split(".", 1)[0]
        assert kind in SELECTION_COUNTS
        counts[kind] += 1
        assert candidate_id
        assert origin == SELECTION_ORIGINS[kind]
        assert policy == SELECTION_POLICIES[kind]
    assert counts == SELECTION_COUNTS

    # Every distribution choice targets the same single data owner.
    assert all(
        "mesh_x_1_b" in candidate_id
        for point_id, candidate_id, _, _ in records
        if point_id.startswith("distribution.")
    )


def test_bufferized_tir_prunes_consumed_vectorization_selections(published_bundle) -> None:
    records = _selection_records(BUFFERIZED_TIR.read_text(encoding="utf-8"))
    # The GQA and norm/Q8 fusions prune the selections they consume.
    boundary = fm.load_module(IR_CHECKPOINT)
    assert Counter(record.point_id.split(".", 1)[0] for record in boundary.selections) == {
        "vectorization": 13,
    }
    boundary_records = {
        (record.point_id, record.candidate_id, record.origin, record.policy)
        for record in boundary.selections
    }
    pruned_vectorizations = {
        # fuse_sm120_gqa_decode
        "vectorization.n40",
        "vectorization.n46",
        # fuse_sm120_norm_q8
        "vectorization.decode_linear_0_attention_residual",
        "vectorization.n14",
        "vectorization.decode_linear_0_post_norm",
        "vectorization.decode_attention_1_input_norm",
        "vectorization.decode_attention_1_attention_residual",
        "vectorization.n65",
        "vectorization.decode_attention_1_post_norm",
        "vectorization.final_norm",
    }
    carried_records = {record for record in records if record[0].startswith("vectorization.")}
    assert carried_records <= boundary_records
    assert {point for point, *_ in boundary_records - carried_records} == pruned_vectorizations


def test_generated_kernel_program_table_is_self_consistent(
    generated_kernels: tuple[ast.Module, dict[str, Any]],
) -> None:
    tree, tables = generated_kernels
    programs = tables["programs"]
    assert len(programs) == EXPECTED_PROGRAM_COUNT
    assert sum(len(program["calls"]) for program in programs) == EXPECTED_CALL_COUNT

    assignments = set(_top_level_assignments(tree))
    builders = {
        statement.name
        for statement in tree.body
        if isinstance(statement, ast.FunctionDef)
        and statement.name.startswith("_flagmega_build_")
    }
    symbols = [program["symbol"] for program in programs]
    assert len(set(symbols)) == len(symbols)

    entries: set[str] = set()
    calls = 0
    for program in programs:
        assert PROGRAM_KEYS <= set(program)
        symbol = program["symbol"]
        entry = program["entry_symbol"]
        assert type(symbol) is str and symbol.startswith("flagmega_main_")
        assert type(entry) is str and entry.startswith("flagmega_main_")
        assert program["program_kind"] == "ordinary"
        assert program["invocation_kind"] == "program"
        assert program["requires_grid_wide_sync"] is False

        grid = program["grid"]
        assert isinstance(grid, list) and len(grid) == 3
        assert all(type(value) is int and value > 0 for value in grid)
        assert type(program["num_warps"]) is int and program["num_warps"] > 0
        # The generated table only sets a register limit for entries with
        # a declared cap. The GLU contract explicitly leaves it unset.
        if "maxnreg" in program and program["maxnreg"] is not None:
            assert type(program["maxnreg"]) is int and program["maxnreg"] > 0

        bindings = program["argument_bindings"]
        indices = program["dynamic_argument_indices"]
        assert isinstance(bindings, list)
        assert isinstance(indices, list)
        assert indices == sorted(set(indices))
        assert all(0 <= index < len(bindings) for index in indices)
        assert all(binding["kind"] in BINDING_KINDS for binding in bindings)

        call_path = program["call_path"]
        assert isinstance(call_path, list)
        assert all(type(step) is str for step in call_path)
        program_calls = program["calls"]
        assert isinstance(program_calls, list) and program_calls
        assert all(type(call) is str and call for call in program_calls)
        calls += len(program_calls)

        placement = program["data_placement"]
        assert isinstance(placement, dict)
        assert placement["hierarchy"]
        assert all(
            type(value) is int and value > 0
            for value in placement["hierarchy"]
        )

        mesh = program["execution_mesh"]
        assert mesh["schema"] == MESH_SCHEMA
        assert mesh["scope"] == "device"
        assert mesh["kind"] in MESH_KINDS
        if mesh["kind"] == "fixed":
            assert mesh["mapping"] in MESH_MAPPINGS
            assert isinstance(mesh["axes"], list) and mesh["axes"]
            assert all(
                type(value) is int and value > 0 for value in mesh["shape"]
            )
        entries.add(entry)

    assert calls == EXPECTED_CALL_COUNT
    assert len(entries) == EXPECTED_ENTRY_COUNT
    assert entries <= assignments
    assert builders == {f"_flagmega_build_{entry}" for entry in entries}
    entry_fusions = [program for program in programs if len(program["calls"]) > 1]
    assert len(entry_fusions) == 1
    assert entry_fusions[0]["calls"] == [
        "token_embedding.packed",
        "position_embeddings",
        "layer_0_call.norm_stats",
    ]
    assert entry_fusions[0]["grid"] == [1, 1, 1]
    assert entry_fusions[0]["num_warps"] == 4


def test_generated_execution_and_offset_tables_are_coherent(
    generated_kernels: tuple[ast.Module, dict[str, Any]],
) -> None:
    tree, tables = generated_kernels
    assignments = set(_top_level_assignments(tree))

    execution = tables["execution"]
    assert execution["schema"] == EXECUTION_SCHEMA
    assert execution["entry"] == "main"
    functions = execution["functions"]
    assert isinstance(functions, list) and functions
    assert {f["function"] for f in functions} == {"main", "decode_attention_1", "decode_linear_0"}
    called = Counter()
    unmaterialized_programs = []
    for function in functions:
        assert type(function["function"]) is str and function["function"]
        steps = function["steps"]
        assert isinstance(steps, list) and steps
        for step_index, step in enumerate(steps):
            assert step["kind"] in {"program", "call"}
            if step["kind"] == "program":
                if not _is_emitted(step["symbol"], assignments):
                    unmaterialized_programs.append(
                        (function["function"], step_index, step["symbol"])
                    )
            else:
                assert step["call"] and step["callee"]
                called[step["callee"]] += 1

    assert called == {"decode_linear_0": 48, "decode_attention_1": 16}
    # Fused launches replace these logical steps in the flattened program table.
    assert unmaterialized_programs == [
        ("main", 65, "flagmega_main_program_23"),
        ("decode_linear_0", 3, "flagmega_main_program_4"),
        ("decode_linear_0", 9, "flagmega_main_program_10"),
        ("decode_attention_1", 0, "flagmega_main_program_11"),
        ("decode_attention_1", 7, "flagmega_main_program_18"),
        ("decode_attention_1", 11, "flagmega_main_program_22"),
    ]
    entries = {program["entry_symbol"] for program in tables["programs"]}
    assert {
        "flagmega_main_gqa_decode_attn_fused",
        "flagmega_main_gqa_advance_seq",
    } <= entries

    offsets = tables["offsets"]
    assert isinstance(offsets, list) and offsets
    for initializer in offsets:
        assert initializer["name"]
        assert initializer["dtype"] == "int64"
        values = initializer["values"]
        assert isinstance(values, list) and values
        assert all(type(value) is int for value in values)


def test_sm120_mtp_projection_uses_ordinary_warp_row_variant() -> None:
    from flagmega.codegen.triton.candidates.quantized.platforms.nvidia.sm120.iq4_xs_q8_1 import variant
    from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.warp_row import MULTIROW_VARIANT, VARIANT

    for rows, expected in ((1, VARIANT), (6, MULTIROW_VARIANT)):
        assert variant("iq4_q8_projection", 10240, 5120, "bfloat16", rows=rows) == expected
        assert variant("iq4_q8_interleaved", 5120, 12288, "bfloat16", rows=rows) == expected
    assert variant("iq4_q8_projection", 10240, 5120, "bfloat16", rows=7) is None


@pytest.mark.parametrize("rows", range(1, 7))
def test_sm120_mtp_vocab_projection_selects_the_lm_head(rows):
    from flagmega.codegen.triton.candidates.quantized.platforms.nvidia.sm120.iq4_xs_q8_1 import variant

    expected = "lm_head_warp_row_v1" if rows == 1 else "lm_head_warp_row_m_v1"
    assert variant("iq4_q8_projection", 5120, 248320, "float32", rows=rows) == expected
    assert variant("iq4_q8_projection", 5120, 248320, "bfloat16", rows=rows) is None


@pytest.mark.parametrize("ordinary", [True, False])
def test_sm120_draft_norm_candidates_are_scoped_to_ordinary_decode(ordinary):
    from flagmega.codegen.triton.candidates.core import TritonCandidateContext
    from flagmega.ir import IRBuilder, Placement, tensor_type
    from flagmega.targets.nvidia.sm120.target import NvidiaSm120Target

    builder = IRBuilder(dialect="high_level", stage="imported", metadata=dict(
        scope="mtp-draft", mode="mtp-1" if ordinary else "prefill",
        model_type="qwen3_5", tokens_per_call=1, hidden_size=5120))
    value = builder.var("value", tensor_type("bfloat16", (1, 5120)), id="value")
    scale = builder.var("scale", tensor_type("float32", (5120,)), id="scale")
    bias = builder.var("bias", scale.type, id="bias")
    stats = builder.call("nn.norm_stats", (value,), tensor_type("float32", (1, 1, 1)),
                         id="enorm_stats", attrs={"axis": -1, "use_mean": False})
    attrs = {"axis": -1, "epsilon": 1e-6, "use_mean": False, "round_before_scale": False}
    norm = builder.call("nn.norm_apply", (value, stats, scale, bias), value.type, id="mtp_enorm", attrs=attrs)
    builder.function("main", [value, scale, bias], [norm])
    module = builder.build(entry="main")
    target = NvidiaSm120Target().with_placement(Placement((1,), "x", "b")).for_profile(ModuleProfile.from_module(module))
    context = TritonCandidateContext(module, target, {}, {}, {}, frozenset(), False,
                                     target.machine.triton_implementation_model(), codegen_backend="triton")
    for node, implementation in ((stats, "tir.norm_stats.sm120_fast"), (norm, "tir.norm_apply.sm120_fast")):
        provider = target.tir_selection_policy.registry.provider_for(node.op)
        proposal = provider.propose(node, context)
        assert proposal is not None
        assert any(candidate.id == implementation for candidate in proposal.candidates) is ordinary


def _published_readonly_spans(artifact: Path) -> set[tuple[int, int, str]]:
    # Read the printed buffer_plan and get its weight keys from the graph's
    # readonly buffer declarations. The published bundle has no binary data.
    script = (artifact / "ir" / "bufferized_tir" / "final.script").read_text(encoding="utf-8")
    starts = {
        name: int(start)
        for name, start in re.findall(
            r"^T\.PhysicalBuffer\('([^']+)', Location: rdata, Start: (\d+),", script, re.M,
        )
    }
    keys = dict(re.findall(
        r"Name: '([^']+)', storage='rdata', alignment=\d+, key='([^']+)'", script,
    ))
    views = re.findall(
        r"^T\.Buffer\(.*?MemSpan: T\.MemSpan\('([^']+)', Start: (\d+), Size: (\d+)\)"
        r".*?Storage: rdata, .*?\) // %(\S+)$",
        script, re.M,
    )
    assert len(views) == sum(
        line.startswith("T.Buffer(") and "Storage: rdata," in line
        for line in script.splitlines()
    )
    assert starts and {physical for physical, *_ in views} == starts.keys()
    return {
        (starts[physical] + int(start), int(nbytes), keys[buffer])
        for physical, start, nbytes, buffer in views
    }


def test_published_mtp_readonly_spans_share_one_layout() -> None:
    suite = EXAMPLE / "artifacts" / "mtp"
    plans = {
        name: _published_readonly_spans(suite / name)
        for name in ("verify_t6", "draft_mtp1", "draft_kv_t6")
    }
    for (left, left_spans), (right, right_spans) in combinations(plans.items(), 2):
        for a in left_spans:
            for b in right_spans:
                assert a == b or a[0] + a[1] <= b[0] or b[0] + b[1] <= a[0], (
                    f"{left} readonly span {a} conflicts with {right} span {b}"
                )
    target_draft_shared = plans["verify_t6"] & plans["draft_mtp1"]
    assert {key.split(".")[0] for _, _, key in target_draft_shared} == {
        "w_model_language_model_embed_tokens_weight", "w_lm_head_weight",
    }
    assert plans["draft_kv_t6"] <= plans["draft_mtp1"]


def test_publication_matches_canonical_verify_t6_digest(published_bundle) -> None:
    from flagmega.optimize import artifacts as artifacts_mod

    verify_t6_digest = "c9e41ba927ba72eeeceaf8bb8988d5ba470f80a4a237c50629f6d4ed4639b725"
    assert artifacts_mod.verify_published(
        published_bundle, expected_best_sha256=verify_t6_digest, allow_superseded=False,
    ) == []


def test_published_artifact_paths_are_outside_tmp() -> None:
    manifest = json.loads((EXAMPLE / "artifacts" / "published.json").read_text(encoding="utf-8"))
    assert all(not entry["artifact_path"].startswith("/tmp/") for entry in manifest["entries"].values())


@pytest.mark.parametrize("subdir", [".", "mtp/verify_t6", "mtp/draft_mtp1", "mtp/draft_kv_t6"])
def test_published_kernel_helper_imports_resolve_to_canonical_objects(published_bundle, subdir) -> None:
    path = published_bundle / subdir / "generated" / "generated_kernels.py"
    tree = ast.parse(path.read_bytes(), filename=str(path))
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend((alias.name, (), node.lineno) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imports.append((node.module, tuple(alias.name for alias in node.names), node.lineno))
    imports = [(module, symbols, line) for module, symbols, line in imports
               if module == "flagmega" or module.startswith("flagmega.")]
    assert imports
    for module, symbols, line in imports:
        assert module.startswith("flagmega.runtime.backends.triton.kernels."), (path, line, module)
        canonical = import_module(module)
        for symbol in symbols:
            assert getattr(canonical, symbol) is not None, (path, line, module, symbol)


def test_published_artifacts_manifest_and_mtp_suite_checkpoints(published_bundle) -> None:
    from flagmega.optimize import artifacts as artifacts_mod

    bundle = published_bundle
    assert artifacts_mod.verify_published(bundle) == []

    expected_mtp = {
        "mtp/verify_t6": (726, 29, "nn.gdn_fused_q8"),
        "mtp/draft_mtp1": (21, 21, "nn.dual_rms_norm_q8_prepare"),
        "mtp/draft_kv_t6": (15, 15, "nn.dual_rms_norm_q8_prepare"),
    }
    for subdir, (prog_count, entry_count, expected_op) in expected_mtp.items():
        checkpoint = bundle / subdir / "ir" / "unused_functions_removed" / "final.py"
        companion = checkpoint.with_suffix(".il")
        module = fm.load_module(
            checkpoint,
            expected_stage="unused_functions_removed",
            expected_dialect="high_level",
        )
        assert text_source(module) == companion.read_text(encoding="utf-8")

        script = (bundle / subdir / "ir" / "bufferized_tir" / "final.script").read_text(encoding="utf-8")
        assert script.startswith("// FlagMega bufferized_tir stage=bufferized_tir semantic_hash=")
        assert f"SemanticOp: '{expected_op}'" in script, subdir
        assert "distributed.boxing" not in script

        gk_path = bundle / subdir / "generated" / "generated_kernels.py"
        tree = ast.parse(gk_path.read_text(encoding="utf-8"), filename=str(gk_path))
        assignments = _top_level_assignments(tree)
        programs = _table(assignments, "FLAGMEGA_KERNEL_PROGRAMS")
        assert len(programs) == prog_count, subdir
        assert len({p["entry_symbol"] for p in programs}) == entry_count, subdir
        assert all(
            p["program_kind"] == "ordinary"
            and (not p["requires_grid_wide_sync"] or p["grid"] == [1, 1, 1])
            for p in programs
        ), subdir

    verify_script = (bundle / "mtp/verify_t6/ir/bufferized_tir/final.script").read_text(encoding="utf-8")
    assert "elements_per_program: 1024" in verify_script
    draft_kv_module = fm.load_module(bundle / "mtp/draft_kv_t6/ir/unused_functions_removed/final.py")
    assert draft_kv_module.metadata.get("mode") == "mtp-kv-sync"


def test_example_03_directory_layout_keeps_root_clean() -> None:
    entries = {entry.name for entry in EXAMPLE.iterdir() if entry.name not in {".local", "__pycache__"}}
    assert entries == {".gitignore", "README.md", "compile.py", "model.json", "artifacts", "benchmark", "figures", "mtp"}
    assert (EXAMPLE / "benchmark" / "prompts.json").is_file()
    assert (EXAMPLE / "benchmark" / "reference_tokens.json").is_file()
    assert (EXAMPLE / "benchmark" / "benchmark.py").is_file()
    assert (EXAMPLE / "benchmark" / "numerics.py").is_file()
    assert (EXAMPLE / "benchmark" / "benchmark_sota_mtp.py").is_file()
    assert (EXAMPLE / "benchmark" / "sota_per_op_mtp_bench.py").is_file()
    assert len(list((EXAMPLE / "benchmark" / "kernels").glob("bench_*.py"))) >= 17
    for name in ("build_mtp_suite.py", "numerics_mtp.py", "benchmark_mtp.py"):
        assert (EXAMPLE / "mtp" / name).is_file()


@pytest.fixture
def kernel_benchmarks(monkeypatch):
    benchmark = EXAMPLE / "benchmark"
    for directory in (EXAMPLE / "mtp", benchmark, benchmark / "kernels"):
        monkeypatch.syspath_prepend(str(directory))
    return benchmark / "kernels"


def test_kernel_benchmark_repository_paths_resolve(kernel_benchmarks) -> None:
    scripts = sorted(kernel_benchmarks.glob("bench_*.py"))
    assert len(scripts) >= 17
    missing = []
    for script in scripts:
        tree = ast.parse(script.read_bytes(), filename=str(script))
        # Import declarations also reference local helpers and FlagMega kernel modules.
        assert Path(import_module(script.stem).__file__).resolve() == script
        for node in ast.walk(tree):
            if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                    and node.value.startswith(("src/flagmega/", "tests/", "examples/"))
                    and not (REPO / node.value).is_file()):
                missing.append((script.name, node.lineno, node.value))
    assert not missing


def test_prologue_embedding_sweep_reads_both_templates(kernel_benchmarks, monkeypatch) -> None:
    module = import_module("bench_fused_prologue_norm_m6")
    paths = []

    def record_decoder(path, _directory, _name):
        paths.append(path)
        assert path.read_text(encoding="utf-8")

    monkeypatch.setattr(module, "embedding_decoder", record_decoder)
    assert module.embedding_graphs(rows=(), tiles=()) == {}
    directory = Path(fm.__file__).resolve().parent / "codegen/triton/kernels/embedding/embedding"
    assert paths == [directory / "decode.py.jinja", directory / "platforms/nvidia/sm120/decode.py.jinja"]


def test_gdn_prefix_commit_provenance_paths_resolve(kernel_benchmarks) -> None:
    module = import_module("bench_gdn_prefix_commit_and_draft_proj_m6")
    owned, protected = module.provenance_paths()
    package = Path(fm.__file__).resolve().parent
    assert len(owned) == 10
    assert sum(name.startswith("src/flagmega/") for name in owned) == 6
    for name, path in owned.items():
        relative = Path(name)
        expected = (package / relative.relative_to("src/flagmega")
                    if relative.is_relative_to("src/flagmega") else REPO / relative)
        assert path == expected
        assert path.is_file(), path
    assert protected == package / "runtime/backends/triton/kernels/nvidia/sm120/iq4_xs_q8_1/common.py"
    assert protected.is_file()


def test_gdn_g002_snapshot_resolves_relative_import(kernel_benchmarks, tmp_path) -> None:
    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.glu_wpr import _packets

    module = import_module("bench_gdn_prefix_commit_and_draft_proj_m6")
    rel_path = Path("src/flagmega/runtime/backends/triton/kernels/nvidia/sm120/gdn_q8.py")
    assert (REPO / rel_path).is_file()
    (tmp_path / rel_path.name).write_text("from .iq4_xs_q8_1.glu_wpr import _packets\n", encoding="utf-8")
    snapshot = module.snapshot_module(tmp_path, rel_path)
    assert snapshot.__package__ == "flagmega.runtime.backends.triton.kernels.nvidia.sm120"
    assert snapshot._packets is _packets


def test_lm_head_mtp_sampler_template_resolves(kernel_benchmarks, tmp_path) -> None:
    module = import_module("bench_iq4_xs_q8_1_lm_head_mtp_m6")
    sampler = module.greedy_jit(tmp_path, rows=6)
    assert Path(sampler.__file__).is_file()
    assert sampler.partials and sampler.finalize
