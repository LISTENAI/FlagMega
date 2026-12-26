# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stable human/agent command-line interface for FlagMega."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from enum import Enum
from pathlib import Path
from typing import Any

from flagmega.abi.native.cpu_policy import CPU_EXECUTION_POLICY, CPU_WORKER_EXECUTION_POLICY
from flagmega.abi.package.runtime_binding import describe_function_runtime_binding
from flagmega.abi.programs.schedule import describe_function_schedule
from flagmega.artifacts import load_artifact, write_artifact, write_multi_bucket_artifact
from flagmega.artifacts.multi_bucket import bucket_path
from flagmega.compiler import Compiler
from flagmega.diagnostics import DumpFlags, dump_flags_text, parse_dump_flags
from flagmega.errors import (
    ArtifactError,
    CheckpointError,
    CodegenError,
    FlagMegaError,
    IRSchemaError,
    IRVerificationError,
    ReviewRequired,
    RuntimeContractError,
    UnsupportedSelectionError,
)
from flagmega.importer import Checkpoint, checkpoint_from_path, import_model, import_model_layer
from flagmega.importer.core.model import select_entry
from flagmega.ir import IRModule, companion_suffix, emit_module, load_module, verify_module
from flagmega.ir.schemas.shape_bucket import (
    BINDING_KEY,
    DECLARATION_SCHEMA_V2,
    _bucket_spec_index,
    shape_bucket_declaration,
    shape_bucket_specs,
)
from flagmega.lint.command import CLI_SCHEMA
from flagmega.optimize import cli as _optimize_cli
from flagmega.optimize import stage_ir
from flagmega.options import CompileOptions, parse_placement
from flagmega.query.command import add_query_subparser, run_query_command
from flagmega.runtime import load as load_runtime
from flagmega.selection import emit_plan, load_plan, override_plan
from flagmega.stages import stage_names
from flagmega.targets import get_target, target_names
from flagmega.weight_quantization import WEIGHT_QUANTIZATIONS


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="flagmega", description="Editable staged compiler for FlagTree")
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify = subparsers.add_parser("verify", help="Load and verify a Python IR checkpoint")
    verify.add_argument("input")
    verify.add_argument("--expect-stage")
    verify.add_argument("--expect-dialect")
    _json_option(verify)

    inspect = subparsers.add_parser("inspect", help="Inspect a Python IR checkpoint")
    inspect.add_argument("input")
    _json_option(inspect)

    schedule = subparsers.add_parser(
        "schedule",
        help="Inspect the physical call schedule of bufferized Python IR",
    )
    schedule.add_argument("input")
    schedule.add_argument("--function")
    _json_option(schedule)

    diff = subparsers.add_parser("diff", help="Compare two Python IR checkpoints")
    diff.add_argument("lhs")
    diff.add_argument("rhs")
    _json_option(diff)

    candidates = subparsers.add_parser("candidates", help="List compiler selection points")
    candidates.add_argument("input")
    _json_option(candidates)

    select = subparsers.add_parser("select", help="Write an agent/user selection override plan")
    select.add_argument("input")
    select.add_argument("--point", required=True)
    select.add_argument("--candidate", required=True)
    select.add_argument("--output", required=True)
    select.add_argument("--rationale", default="Explicit CLI override.")
    _json_option(select)

    import_command = subparsers.add_parser(
        "import", allow_abbrev=False, help="Import a supported model into editable Python IR",
    )
    import_command.add_argument("--model", required=True)
    import_command.add_argument("--revision")
    import_command.add_argument("--numerical-profile", default="nncase", help="Explicit importer numerical contract")
    import_command.add_argument("--layer", type=int, default=0)
    import_command.add_argument("--full-model", action="store_true")
    _import_options(import_command)
    _bucket_options(import_command)
    import_command.add_argument("--output", required=True)
    _json_option(import_command)

    stage = subparsers.add_parser("stage", help="Run exactly one named compiler stage")
    stage.add_argument("stage", choices=stage_names())
    stage.add_argument("--input", required=True)
    stage.add_argument("--output", required=True)
    stage.add_argument("--decisions")
    _codegen_option(stage, default_backend=None, include_cpp_executable_options=False)
    _compiler_options(stage)

    compile_command = subparsers.add_parser(
        "compile", allow_abbrev=False, help="Compile an imported checkpoint end to end",
    )
    compile_source = compile_command.add_mutually_exclusive_group(required=True)
    compile_source.add_argument("--input")
    compile_source.add_argument("--model")
    compile_command.add_argument("--revision")
    compile_command.add_argument(
        "--numerical-profile", help="Importer contract; with --input it must match the saved IR"
    )
    compile_command.add_argument("--layer", type=int, default=0)
    compile_command.add_argument("--full-model", action="store_true")
    _import_options(compile_command)
    compile_command.add_argument(
        "--checkpoint",
        help="Checkpoint root used to materialize weights when compiling an edited --input IR",
    )
    compile_command.add_argument("--output", required=True, help="Artifact output directory")
    compile_command.add_argument("--stop-after")
    compile_command.add_argument("--emit-executable", action="store_true")
    _codegen_option(compile_command, default_backend=None)
    compile_command.add_argument(
        "--execution-policy", choices=(CPU_EXECUTION_POLICY, CPU_WORKER_EXECUTION_POLICY),
        help="cpu-aarch64 execution policy: emulated-grid/v1 (test oracle) or cpu-worker/v1 (OpenMP team)",
    )
    compile_command.add_argument(
        "--worker-count", type=int,
        help="cpu-worker/v1 team size (1..1024); omitted defaults to one worker per host core",
    )
    compile_command.add_argument(
        "--weight-quantization", choices=WEIGHT_QUANTIZATIONS,
        help="cpu-aarch64 weight storage: bf16 (default) or int8 (requires cpu-worker/v1 and the C++ backend)",
    )
    compile_command.add_argument(
        "--checkpoint-integrity-report",
        help="Completed local checkpoint SHA-256 audit to reuse for unchanged source files",
    )
    compile_rdata_cache = compile_command.add_mutually_exclusive_group()
    compile_rdata_cache.add_argument("--rdata-cache-dir")
    compile_rdata_cache.add_argument("--no-rdata-cache", action="store_true")
    _stage_evidence_option(compile_command)
    _compiler_options(compile_command)

    for name in ("resume", "replay"):
        command = subparsers.add_parser(name, help=f"{name.capitalize()} compilation from a Python checkpoint")
        command.add_argument("--input", required=True)
        command.add_argument("--output", required=True)
        command.add_argument("--stop-after")
        command.add_argument("--checkpoint", help="Checkpoint root used to materialize executable rdata")
        command.add_argument(
            "--in-place-gguf",
            action="store_true",
            help="Open GGUF checkpoints with the in-place source-referenced loader used by ggml/Hexagon builds",
        )
        emission = command.add_mutually_exclusive_group()
        emission.add_argument("--emit-executable", action="store_true")
        emission.add_argument(
            "--emit-source", action="store_true",
            help="Render verified Triton source for a bufferized IR artifact without packing weights",
        )
        _codegen_option(command, default_backend=None)
        command.add_argument(
            "--checkpoint-integrity-report",
            help="Completed local checkpoint SHA-256 audit to reuse for unchanged source files",
        )
        rdata_cache = command.add_mutually_exclusive_group()
        rdata_cache.add_argument("--rdata-cache-dir")
        rdata_cache.add_argument("--no-rdata-cache", action="store_true")
        _stage_evidence_option(command)
        _compiler_options(command)

    analyze = subparsers.add_parser(
        "analyze", help="Analyze executable kernels, Triton cache evidence, or compare analyses")
    analyze.add_argument("--artifact", help="Executable artifact (required for artifact analysis and TTGIR)")
    analyze.add_argument(
        "subject", nargs="?", choices=("ttgir", "cubin", "diff"),
        help="Collect TTGIR evidence, analyze a Triton cache, or compare analysis documents")
    analyze.add_argument("--dump-dir", help="Triton IR dump directory (TRITON_DUMP_DIR) for analyze ttgir")
    analyze.add_argument("--cache-dir", help="Triton cache directory for analyze cubin")
    analyze.add_argument("--target", help="Target for analyze cubin, for example nvidia-sm90")
    analyze.add_argument("--disassemble", action="store_true", help="Use cuobjdump when cached SASS is absent")
    analyze.add_argument("--lhs", help="Before analysis JSON document for analyze diff")
    analyze.add_argument("--rhs", help="After analysis JSON document for analyze diff")
    analyze.add_argument(
        "--ttgir-evidence",
        help="Pinned TTGIR evidence directory; its convert_layout findings join the analysis",
    )
    analyze.add_argument(
        "--pack", action="append", default=[], dest="packs",
        help="Rule pack to run (default: every registered pack)")
    analyze.add_argument(
        "--rule", action="append", default=[], dest="rules",
        help="Rule to run (default: every rule in the selected packs)")
    analyze.add_argument("--format", choices=("json", "markdown"), default="json")
    analyze.add_argument("--output", help="Write the analysis document or report to this path")
    analyze.add_argument(
        "--skip-rdata-verify", action="store_true",
        help="Skip packed-weight payload verification while reading the artifact")
    _json_option(analyze)

    artifact = subparsers.add_parser("artifact", help="Artifact operations")
    artifact_subparsers = artifact.add_subparsers(dest="artifact_command", required=True)
    artifact_verify = artifact_subparsers.add_parser("verify")
    artifact_verify.add_argument("path")
    _json_option(artifact_verify)
    artifact_refresh = artifact_subparsers.add_parser(
        "refresh-codegen", help="Recompile a Triton artifact against its existing verified buffer plan")
    artifact_refresh.add_argument("path")
    artifact_refresh.add_argument("--target", required=True, choices=target_names())
    artifact_refresh.add_argument("--codegen-backend", required=True, choices=("triton",))
    artifact_refresh.add_argument("--input", help="Verified bufferized IR with the same readonly data contract")
    _json_option(artifact_refresh)
    artifact_run = artifact_subparsers.add_parser("run")
    artifact_run.add_argument("path")
    artifact_run.add_argument("--input", action="append", required=True, dest="inputs")
    artifact_run.add_argument("--output", required=True)
    artifact_run.add_argument("--device", default="cuda:0")
    artifact_run.add_argument("--steps", type=int, default=1)
    artifact_run.add_argument(
        "--dump-ttgir",
        help="Dump every compiled program's TTGIR into this directory and pin a hashed manifest")
    _json_option(artifact_run)

    artifact_precompile = artifact_subparsers.add_parser(
        "precompile-cubins",
        help="Precompile and bundle direct-launch kernel binaries (.cubin) into assets/cubins/",
    )
    artifact_precompile.add_argument("path", help="Executable artifact directory")
    artifact_precompile.add_argument("--device", default="cuda:0", help="Target accelerator device (default: cuda:0)")
    artifact_precompile.add_argument(
        "--fast-load", action="store_true",
        help="Skip redundant integrity re-hashing for an already-verified local artifact",
    )
    _json_option(artifact_precompile)

    artifact_export_serve = artifact_subparsers.add_parser(
        "export-serve",
        help="Export a minimal serve-only binary artifact (dense cubins or unpacked Hexagon ggml runtime bundle)",
    )
    artifact_export_serve.add_argument(
        "path", help="Source executable artifact directory or unpacked Hexagon runtime directory (with release.json)",
    )
    artifact_export_serve.add_argument("--output", required=True, help="Output directory for minimal serve artifact")
    artifact_export_serve.add_argument("--device", default="cuda:0", help="Target accelerator device (default: cuda:0)")
    artifact_export_serve.add_argument(
        "--dflash2-checkpoint", type=Path,
        help="Package a local DFlash2 drafter with a compatible speculative verification artifact",
    )
    artifact_export_serve.add_argument(
        "--dflash2-vocab", type=Path,
        help="Draft vocabulary file (defaults to draft_vocab.txt in the drafter directory)",
    )
    artifact_export_serve.add_argument(
        "--prefill-artifact", action="append", default=[],
        help="Optional fixed-token C++ prefill chunk artifact directory with shared leading weights (repeatable)",
    )
    artifact_export_serve.add_argument(
        "--precompile-cubins", action="store_true",
        help="Capture direct-launch cubins on --device before exporting if not already present",
    )
    artifact_export_serve.add_argument(
        "--fast-load", action="store_true",
        help="Skip redundant integrity re-hashing on an already-verified local source artifact",
    )
    artifact_export_serve.add_argument(
        "--hardware", default=None,
        help="Hexagon bundle hardware SKU (default for unpacked Hexagon bundles: qualcomm-x2-elite-extreme)",
    )
    artifact_export_serve.add_argument(
        "--quantization", default=None,
        help="Hexagon bundle quantization label (default: release.json quantization, else q4_k_m)",
    )
    artifact_export_serve.add_argument(
        "--gguf", default=None, help="Hexagon bundle GGUF model file under assets/model/",
    )
    artifact_export_serve.add_argument(
        "--gguf-sha256", default=None, help="Expected SHA-256 of --gguf verified against the bundled file",
    )
    artifact_export_serve.add_argument("--model-family", default=None, help="Hexagon bundle model family label")
    artifact_export_serve.add_argument("--parameter-size", default=None, help="Hexagon bundle parameter size label")
    artifact_export_serve.add_argument(
        "--hardlink-gguf", action=argparse.BooleanOptionalAction, default=True,
        help="Hardlink --gguf instead of copying when on the same filesystem (default: true)",
    )
    _json_option(artifact_export_serve)

    artifact_build_hex = artifact_subparsers.add_parser(
        "build-hexagon",
        help="Compile a GGUF model recipe into one Hexagon program library and ggml-flagos part manifests",
    )
    artifact_build_hex.add_argument("--model", required=True, help="Path to a Hexagon model recipe JSON file")
    artifact_build_hex.add_argument("--target", required=True, help="Hexagon target (hexagon-v73 or hexagon-v81)")
    artifact_build_hex.add_argument("--gguf", required=True, help="Source GGUF model file")
    artifact_build_hex.add_argument("--out", required=True, help="Output directory for library and part manifests")
    artifact_build_hex.add_argument("--context", type=int, help="KV capacity in tokens (multiple of 256)")
    artifact_build_hex.add_argument("--force", action="store_true", help="Re-render every program")
    artifact_build_hex.add_argument("--keep-weights", action="store_true", help="Keep per-part rdata.bin files")
    _json_option(artifact_build_hex)

    artifact_publish = artifact_subparsers.add_parser(
        "publish",
        help="Export a precompiled minimal serve-only binary artifact and publish it to Hugging Face (Option B branch)",
    )
    artifact_publish.add_argument("path", help="Source executable artifact directory")
    artifact_publish.add_argument("--repo", required=True, help="Target Hub repository (owner/repo)")
    artifact_publish.add_argument(
        "--hardware", required=True, help="Exact hardware card model (for example nvidia-rtx5060ti)",
    )
    artifact_publish.add_argument(
        "--quantization", required=True, help="Data type / quantization label (for example nvfp4, iq4_xs, bf16)",
    )
    artifact_publish.add_argument("--model-name", help="Display model name for flagmega-hub.json and README")
    artifact_publish.add_argument("--branch", help="Override variant branch name (default: <hardware>-<quantization>)")
    artifact_publish.add_argument("--checkpoint", help="Optional local checkpoint directory to upload tokenizer/ from")
    artifact_publish.add_argument("--tokenizer-repo", help="Optional upstream Hub repo for tokenizer files")
    artifact_publish.add_argument("--min-vram-gb", type=float, help="Optional minimum VRAM requirement in GB")
    artifact_publish.add_argument("--flagtree-ref", help="Optional pinned FlagTree revision recorded in index")
    artifact_publish.add_argument(
        "--private", action=argparse.BooleanOptionalAction, default=True,
        help="Create/require a private Hugging Face repository (default: true)",
    )
    artifact_publish.add_argument(
        "--endpoint", default="https://huggingface.co", help="Hub endpoint (default: https://huggingface.co)",
    )
    artifact_publish.add_argument("--token", help="Hub token (defaults to HF_TOKEN / HUGGING_FACE_HUB_TOKEN)")
    artifact_publish.add_argument("--token-file", help="Path to a file containing the Hub auth token")
    artifact_publish.add_argument("--staging-dir", help="Temporary staging directory on the same filesystem")
    artifact_publish.add_argument("--workers", type=int, default=8, help="Concurrent upload workers (default: 8)")
    artifact_publish.add_argument(
        "--device", default="cuda:0", help="Accelerator device for precompiling cubins if needed (default: cuda:0)",
    )
    artifact_publish.add_argument(
        "--prefill-artifact", action="append", default=[],
        help="Optional fixed-token C++ prefill chunk artifact directory with shared leading weights (repeatable)",
    )
    artifact_publish.add_argument(
        "--dry-run", action="store_true", help="Export and verify locally without uploading to the Hub",
    )
    _json_option(artifact_publish)

    from flagmega.lint import command as lint_command

    lint_command.add_options(subparsers.add_parser("lint", help=lint_command.HELP))
    add_query_subparser(subparsers)

    opt = subparsers.add_parser("opt", help="SOTA-first optimization workflow")
    _optimize_cli.add_parser(opt)

    from flagmega.serving.server import add_serve_subparser

    add_serve_subparser(subparsers)
    return parser


def _json_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", dest="json_output")


def _stage_evidence_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dump-stages", metavar="all|none|STAGE,...",
        help="Keep all or selected IR stage boundaries in the opt job directory, or disable capture with 'none'. "
        "Executable builds in a job capture distribution and bufferized TIR boundaries by default.",
    )


def _codegen_option(
    parser: argparse.ArgumentParser,
    *,
    default_backend: str | None = "triton",
    include_cpp_executable_options: bool = True,
) -> None:
    from flagmega.hosting import default_compiler_host

    help_text = (
        f"Executable source backend (default: {default_backend})"
        if default_backend is not None
        else "Select the backend for backend-specific passes and proposals. Omitting this option leaves "
        "codegen_backend unset (None) and preserves target-defined stage defaults. An explicit backend such "
        "as cpp can change which rewrites run."
    )
    if default_backend is None and include_cpp_executable_options:
        help_text = "Executable source backend (default: target backend or triton)"
    parser.add_argument(
        "--codegen-backend",
        choices=default_compiler_host().codegen_backends.names,
        default=default_backend,
        help=help_text,
    )
    if include_cpp_executable_options:
        parser.add_argument("--cpp-operator-profile", choices=("cta-globaltimer-v1", "cta-globaltimer-v2"),
                            help="Separate eager diagnostic operator timestamps; ordinary timing ineligible")
        parser.add_argument("--cpp-max-registers", type=int,
                            help="Optional NVIDIA executable C++ register limit per thread (1..255)")


def _import_options(parser: argparse.ArgumentParser) -> None:
    buckets = parser.add_mutually_exclusive_group()
    buckets.add_argument("--buckets", help="Comma-separated inclusive token ranges or a ShapeBucket/v2 JSON file")
    buckets.add_argument("--no-shape-bucket", action="store_true", help="Compile the full bounded dynamic interval")
    parser.add_argument("--max-num-seqs", type=int, help="Maximum active sequences and selected logits rows")
    parser.add_argument("--max-batched-tokens", type=int, help="Upper bound on the total input tokens in one call")
    parser.add_argument("--fixed-tokens", type=int, help="Fixed tokens per call for static decode/verify/prefill")
    parser.add_argument("--context-tokens", type=int, help="KV cache capacity in tokens for model import")
    parser.add_argument("--qsa-query-block", type=int,
                        help="Opt-in QSA query block size for shared sparse-attention selection")
    parser.add_argument("--entry", help="Select a named function from the imported module")
    parser.add_argument(
        "--in-place-gguf",
        action="store_true",
        help="Open GGUF checkpoints with the in-place source-referenced loader used by ggml/Hexagon builds",
    )


def _bucket_options(parser: argparse.ArgumentParser) -> None:
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--bucket", help="Select one bucket by id or zero-based index")
    selection.add_argument("--shape-bucket-segment", type=int, help="Select a shape bucket by segment index")


def _compiler_options(parser: argparse.ArgumentParser) -> None:
    from flagmega.hosting import default_compiler_host

    parser.add_argument("--target", choices=target_names(), default="nvidia-sm90")
    parser.add_argument(
        "--topology",
        choices=("auto", *sorted(default_compiler_host().topology_presets)),
        help="Device topology profile preset or 'auto' to probe the active GPU; "
             "updates default placement unless --placement is also given",
    )
    parser.add_argument(
        "--placement",
        type=parse_placement,
        help="Physical placement, for example cyx=4x8x16/cbb",
    )
    parser.add_argument("--work-dir")
    parser.add_argument(
        "--bufferize-opt-level",
        choices=("fast", "optimized"),
        help="Buffer allocation: fast (first-fit) or optimized (SAT). If omitted, use the target default "
        "for a new allocation or preserve the saved level on resume. Resume before Bufferize to change it.",
    )
    parser.add_argument(
        "--dump-flags",
        type=parse_dump_flags,
        default=DumpFlags.NONE,
        metavar="FLAGS",
        help="Comma-separated dump categories (pass-ir,compile,rewrite,egraph-cost,evaluator,schedule,codegen or all)",
    )
    parser.add_argument(
        "--emit-every-stage",
        action="store_true",
        help="Compatibility alias that adds the compile dump flag",
    )
    parser.add_argument("--require-review", action="store_true")
    _bucket_options(parser)
    parser.add_argument("--require-adapter-free", action="store_true",
                        help="Require zero runtime representation adapters after packing and distribution")
    _json_option(parser)


def _options(args: argparse.Namespace, module: IRModule | None = None) -> CompileOptions:
    codegen_backend = getattr(args, "codegen_backend", None)
    if codegen_backend is None and args.command in {"compile", "resume", "replay"}:
        codegen_backend = getattr(get_target(args.target), "codegen_backend", None) or "triton"
    return CompileOptions(
        target=args.target,
        emit_every_stage=bool(args.emit_every_stage),
        require_review=bool(args.require_review),
        work_dir=None if args.work_dir is None else Path(args.work_dir),
        dump_flags=DumpFlags(args.dump_flags),
        bufferize_opt_level=args.bufferize_opt_level,
        placement=args.placement,
        topology=getattr(args, "topology", None),
        codegen_backend=codegen_backend,
        shape_bucket_segment=(
            getattr(args, "shape_bucket_segment", None) if module is None else _bucket_index(args, module)
        ),
        require_adapter_free=args.require_adapter_free,
        execution_policy=getattr(args, "execution_policy", None),
        worker_count=getattr(args, "worker_count", None),
        weight_quantization=getattr(args, "weight_quantization", None),
    )


def _summary(module: IRModule) -> dict[str, object]:
    return {
        "ir_version": module.ir_version,
        "dialect": module.dialect,
        "stage": module.stage,
        "semantic_hash": module.semantic_hash,
        "entry": module.entry,
        "nodes": len(module.nodes),
        "functions": len(module.functions),
        "constant_phase": str(module.metadata.get("constant_phase", "open")),
        "constant_recipes": len(module.constant_recipes),
        "selection_points": len(module.selection_points),
        "selections": len(module.selections),
    }


def _selection_points(module: IRModule) -> list[dict[str, object]]:
    selected = module.selection_map
    return [
        {
            "id": point.id,
            "kind": point.kind,
            "owner": point.owner,
            "default": point.default_candidate,
            "selected": selected.get(point.id).candidate_id if point.id in selected else None,
            "alternatives": [candidate.to_data() for candidate in point.candidates],
        } for point in module.selection_points
    ]


def _handle_verify(args: argparse.Namespace) -> dict[str, Any]:
    module = load_module(args.input, expected_stage=args.expect_stage, expected_dialect=args.expect_dialect)
    return _ok(args.command, input_semantic_hash=module.semantic_hash, module=_summary(module))


def _handle_inspect(args: argparse.Namespace) -> dict[str, Any]:
    module = load_module(args.input)
    return _ok(
        args.command,
        input_semantic_hash=module.semantic_hash,
        module=_summary(module),
        metadata=dict(module.metadata),
        constant_recipes=[{
            "id": recipe.id,
            "fingerprint": recipe.fingerprint,
            "nodes": len(recipe.nodes),
            "outputs": list(recipe.outputs),
        } for recipe in module.constant_recipes],
        selection_points=_selection_points(module),
    )


def _handle_schedule(args: argparse.Namespace) -> dict[str, Any]:
    module = load_module(
        args.input,
        expected_stage="bufferized_tir",
        expected_dialect="bufferized_tir",
    )
    schedule = describe_function_schedule(
        module,
        function_name=args.function,
    )
    runtime_binding = describe_function_runtime_binding(
        module,
        function_name=args.function,
    )
    return _ok(
        args.command,
        input_semantic_hash=module.semantic_hash,
        schedule=schedule,
        runtime_binding=runtime_binding,
    )


def _handle_diff(args: argparse.Namespace) -> dict[str, Any]:
    lhs = load_module(args.lhs)
    rhs = load_module(args.rhs)
    lhs_nodes = {node.id: node.to_data() for node in lhs.nodes}
    rhs_nodes = {node.id: node.to_data() for node in rhs.nodes}
    changed = sorted(node_id for node_id in lhs_nodes.keys() & rhs_nodes.keys()
                     if lhs_nodes[node_id] != rhs_nodes[node_id])
    lhs_recipes = {recipe.id: recipe.to_data() for recipe in lhs.constant_recipes}
    rhs_recipes = {recipe.id: recipe.to_data() for recipe in rhs.constant_recipes}
    changed_recipes = sorted(recipe_id for recipe_id in lhs_recipes.keys() & rhs_recipes.keys()
                             if lhs_recipes[recipe_id] != rhs_recipes[recipe_id])
    return _ok(
        args.command,
        input_semantic_hash=lhs.semantic_hash,
        output_semantic_hash=rhs.semantic_hash,
        equal=lhs.semantic_hash == rhs.semantic_hash,
        added_nodes=sorted(rhs_nodes.keys() - lhs_nodes.keys()),
        removed_nodes=sorted(lhs_nodes.keys() - rhs_nodes.keys()),
        changed_nodes=changed,
        added_constant_recipes=sorted(rhs_recipes.keys() - lhs_recipes.keys()),
        removed_constant_recipes=sorted(lhs_recipes.keys() - rhs_recipes.keys()),
        changed_constant_recipes=changed_recipes,
    )


def _handle_candidates(args: argparse.Namespace) -> dict[str, Any]:
    module = load_module(args.input)
    return _ok(
        args.command,
        input_semantic_hash=module.semantic_hash,
        selection_points=_selection_points(module),
        next_actions=[{"argv": ["flagmega", "select", args.input, "--point", "POINT", "--candidate", "CANDIDATE"]}],
    )


def _handle_select(args: argparse.Namespace) -> dict[str, Any]:
    module = load_module(args.input)
    plan = override_plan(module, ((args.point, args.candidate), ), rationale=args.rationale)
    output = emit_plan(plan, args.output)
    return _ok(
        args.command,
        input_semantic_hash=module.semantic_hash,
        outputs=[str(output)],
        selection_records=[record.to_data() for record in plan.records],
    )


def _bucket_index(args: argparse.Namespace, module: IRModule) -> int | None:
    if args.bucket is None:
        return args.shape_bucket_segment
    declaration = shape_bucket_declaration(module)
    if declaration is None or not declaration["enable"]:
        raise IRSchemaError("--bucket requires an enabled shape-bucket declaration.")
    selector = args.bucket
    if declaration["schema"] != DECLARATION_SCHEMA_V2:
        if not selector.isdecimal():
            raise IRSchemaError("Legacy shape buckets require an integer index.")
        return int(selector)
    ids = tuple(spec.id for spec in shape_bucket_specs(declaration))
    if selector not in ids and selector.isdecimal():
        selector = int(selector)
    return _bucket_spec_index(ids, selector)


def _read_import_buckets(specification: str | None) -> dict:
    if specification is None or specification == "default":
        return {}
    path = Path(specification)
    if path.suffix == ".json" or path.is_file():
        return {"shape_bucket": json.loads(path.read_text())}
    ranges = []
    for item in specification.split(","):
        try:
            first, separator, last = item.partition("-")
            low, high = int(first), int(last) if separator else int(first)
        except ValueError as error:
            raise IRSchemaError(f"Invalid bucket interval {item!r}.") from error
        name = "decode" if low == high == 1 else str(low) if low == high else f"{low}-{high}"
        ranges.append((name, low, high))
    return {"buckets": ranges}


def _import_from_args(args: argparse.Namespace) -> IRModule:
    options = dict(revision=args.revision, numerical_profile=args.numerical_profile or "nncase",
                   max_num_seqs=args.max_num_seqs, max_batched_tokens=args.max_batched_tokens,
                   enable_shape_bucket=not args.no_shape_bucket, entry=args.entry,
                   **_read_import_buckets(args.buckets))
    if args.fixed_tokens is not None:
        options["num_tokens"] = args.fixed_tokens
    if args.context_tokens is not None:
        options["context_tokens"] = args.context_tokens
    if args.qsa_query_block is not None:
        options["qsa_query_block"] = args.qsa_query_block
    if getattr(args, "in_place_gguf", False):
        options["in_place_gguf"] = True
    if args.full_model:
        target = getattr(args, "target", None)
        if target is not None and getattr(get_target(target), "codegen_platform", "nvidia") not in {
            "nvidia", "amd", "iluvatar",
        }:
            options["cuda_graph_decode"] = False
        return import_model(args.model, **options)
    return import_model_layer(args.model, layer=args.layer, **options)


def _handle_import(args: argparse.Namespace) -> dict[str, Any]:
    module = _import_from_args(args)
    selection = _bucket_index(args, module)
    if selection is not None:
        declaration = shape_bucket_declaration(module)
        if declaration is None or not declaration["enable"]:
            raise IRSchemaError("Selecting a bucket requires an enabled shape-bucket declaration.")
        key = "bucket" if declaration["schema"] == DECLARATION_SCHEMA_V2 else "segment"
        declaration = {**declaration, key: selection}
        module = verify_module(replace(module, metadata={**module.metadata, "shape_bucket": declaration}))
        shape_bucket_declaration(module)
    output = emit_module(module, args.output)
    return _ok(
        args.command,
        output_semantic_hash=module.semantic_hash,
        outputs=[str(output), str(output.with_suffix(companion_suffix(module)))],
        module=_summary(module),
    )


def _handle_stage(args: argparse.Namespace) -> dict[str, Any]:
    module = load_module(args.input)
    plan = None if args.decisions is None else load_plan(args.decisions)
    compiler = Compiler(_options(args, module))
    result = compiler.run_stage(module, args.stage, plan=plan, output=args.output)
    return _ok(
        args.command,
        input_semantic_hash=module.semantic_hash,
        output_semantic_hash=result.module.semantic_hash,
        outputs=[
            str(result.checkpoint or args.output),
            str(Path(result.checkpoint or args.output).with_suffix(companion_suffix(result.module))),
        ],
        module=_summary(result.module),
        selection_points=_selection_points(result.module),
        dump_flags=dump_flags_text(compiler.options.effective_dump_flags),
    )


def _handle_compile(args: argparse.Namespace) -> dict[str, Any]:
    options = _options(args)
    codegen_backend = options.codegen_backend
    from flagmega.codegen.cpp.build import validate_cpp_max_registers
    validate_cpp_max_registers(
        args.cpp_max_registers, target=args.target, codegen_backend=codegen_backend,
        emit_executable=args.emit_executable)
    if args.cpp_operator_profile is not None:
        from flagmega.codegen.cpp.operator_profile import validate_option
        validate_option(args.cpp_operator_profile, target=args.target,
                        codegen_backend=codegen_backend, emit_executable=args.emit_executable)
    from_model = args.command == "compile" and args.model is not None
    source = _import_from_args(args) if from_model else load_module(args.input)
    if args.command == "compile" and not from_model:
        source = select_entry(source, args.entry)
        if any(value is not None for value in (
            args.max_batched_tokens, args.max_num_seqs, args.buckets,
            args.fixed_tokens, args.context_tokens, args.qsa_query_block,
        )):
            raise IRSchemaError("Set token bounds, bucket ranges, KV context, and QSA query blocks "
                                "when importing the checkpoint.")
        if args.no_shape_bucket:
            declaration = shape_bucket_declaration(source)
            if BINDING_KEY in source.metadata:
                raise IRSchemaError("Disabling buckets requires a checkpoint before refinement.")
            if declaration is not None:
                source = replace(source, metadata={
                    **source.metadata, "shape_bucket": {**declaration, "enable": False},
                })
    compiler = Compiler(_options(args, source))
    if (args.command == "compile" and args.input is not None and args.numerical_profile is not None
            and args.numerical_profile != source.metadata.get("numerical_contract", "nncase")):
        raise IRSchemaError("--numerical-profile does not match the saved IR; select the contract at import.")
    declaration = shape_bucket_declaration(source)
    checkpoint_path = args.model if from_model else getattr(args, "checkpoint", None)
    fan_out = (args.emit_executable and args.stop_after is None and declaration is not None
               and declaration["enable"] and declaration["schema"] == DECLARATION_SCHEMA_V2
               and len(declaration["buckets"]) > 1 and "bucket" not in declaration
               and BINDING_KEY not in source.metadata and compiler.options.shape_bucket_segment is None)
    evidence = None
    with stage_ir.capture(args.dump_stages, executable=args.emit_executable) as capture:
        observer = capture.record if capture is not None else None
        multi = None
        if fan_out:
            multi = compiler.compile_buckets(source, stop_after=args.stop_after, on_boundary=observer)
            result = multi.anchor.result
        else:
            result = compiler.compile(source, stop_after=args.stop_after, on_boundary=observer)
        if capture is not None:
            capture.check_requested()
        in_place_gguf = bool(getattr(args, "in_place_gguf", False))
        checkpoint = (
            None
            if checkpoint_path is None
            else (
                checkpoint_from_path(checkpoint_path, in_place_gguf=True)
                if in_place_gguf
                else checkpoint_from_path(checkpoint_path)
            )
        )
        integrity_report = getattr(args, "checkpoint_integrity_report", None)
        if integrity_report is not None:
            attach_report = getattr(checkpoint, "attach_integrity_report", None)
            if attach_report is None:
                raise CheckpointError("Checkpoint integrity reports require a safetensors or GGUF checkpoint.")
            attach_report(integrity_report)
        # An early stop writes an editable IR artifact. Keep the original
        # checkpoint available to resume, when readonly buffers exist.
        if (args.stop_after is not None and not args.emit_executable
                and getattr(result.module, "stage", None) != "bufferized_tir"):
            checkpoint = None
        rdata_cache_dir = _rdata_cache_dir(args, checkpoint)
        if multi is not None:
            backend_options = {key: value for key, value in (
                ("cpp_max_registers", args.cpp_max_registers), ("cpp_operator_profile", args.cpp_operator_profile),
            ) if value is not None}
            artifact = write_multi_bucket_artifact(
                multi, args.output, target=args.target, checkpoint=checkpoint,
                codegen_backend=codegen_backend, backend_options=backend_options, rdata_cache_dir=rdata_cache_dir,
            )
        else:
            artifact = write_artifact(
                result.module,
                args.output,
                target=args.target,
                checkpoint=checkpoint,
                emit_executable=args.emit_executable,
                emit_source=getattr(args, "emit_source", False),
                codegen_backend=codegen_backend,
                cpp_max_registers=args.cpp_max_registers,
                cpp_operator_profile=args.cpp_operator_profile,
                dumper=result.diagnostics.dumper,
                rdata_cache_dir=rdata_cache_dir,
            )
        if capture is not None:
            anchor_ir = None if multi is None else artifact / bucket_path(multi.anchor.spec.id) / "ir" / "final.py"
            evidence = capture.publish(artifact, final_ir=anchor_ir)
    return _ok(
        args.command,
        input_semantic_hash=source.semantic_hash,
        output_semantic_hash=result.module.semantic_hash,
        outputs=[str(artifact)],
        module=_summary(result.module),
        reports=[report.to_data() for report in result.reports],
        **({"buckets": [{"id": bucket.spec.id, "ranges": bucket.spec.ranges}
                        for bucket in multi.buckets]} if multi is not None else {}),
        dump_flags=dump_flags_text(compiler.options.effective_dump_flags),
        rdata_cache_dir=(None if rdata_cache_dir is None else str(rdata_cache_dir)),
        **({"stage_evidence": str(evidence)} if evidence is not None else {}),
    )


def _handle_artifact_verify(args: argparse.Namespace) -> dict[str, Any]:
    from flagmega.artifacts.reader import read_artifact_manifest
    from flagmega.hosting.compiler_host import default_compiler_host
    from flagmega.serving.arm_ggml import has_arm_ggml, verify_configured_arm_ggml
    from flagmega.serving.hexagon_ggml import is_hexagon_ggml_manifest, verify_hexagon_ggml_artifact

    path = Path(args.path).expanduser().resolve()
    if has_arm_ggml(path):
        bundle = verify_configured_arm_ggml(path)
        return _ok(
            "artifact.verify", input_semantic_hash=bundle.module.semantic_hash,
            artifact=bundle.artifact, provider_manifest=bundle.provider, module=_summary(bundle.module),
        )
    descriptor = read_artifact_manifest(path)
    if is_hexagon_ggml_manifest(descriptor):
        manifest = verify_hexagon_ggml_artifact(args.path, verify_payloads=True)
        return _ok(
            "artifact.verify",
            input_semantic_hash=manifest.get("artifact_semantic_hash"),
            artifact=manifest,
            module=None,
        )
    backend = None
    if descriptor.get("flagmega_artifact_version") in (2, 3) and descriptor.get("status") == "executable":
        registry = default_compiler_host().codegen_backends
        name = descriptor.get("codegen_backend")
        if isinstance(name, str) and name in registry.names:
            backend = registry.get(name)
    manifest, module = load_artifact(args.path, backend=backend)
    return _ok(
        "artifact.verify",
        input_semantic_hash=module.semantic_hash,
        artifact=manifest,
        module=_summary(module),
    )


def _handle_artifact_refresh(args: argparse.Namespace) -> dict[str, Any]:
    from flagmega.artifacts import refresh_artifact_codegen
    from flagmega.hosting.compiler_host import default_compiler_host

    artifact = refresh_artifact_codegen(
        args.path, target=args.target, input_ir=args.input,
        backend=default_compiler_host().codegen_backends.get(args.codegen_backend),
    )
    return _ok(
        "artifact.refresh-codegen", output=str(artifact), target=args.target, codegen_backend=args.codegen_backend,
    )


def _handle_artifact_run(args: argparse.Namespace) -> dict[str, Any]:
    try:
        import torch
    except ImportError as error:
        raise RuntimeContractError("Artifact CLI run requires PyTorch tensor serialization.") from error
    dump_ttgir = getattr(args, "dump_ttgir", None)
    device = _artifact_run_device(args.device, torch)
    inputs = tuple(torch.load(path, map_location=device, weights_only=True) for path in args.inputs)
    if args.steps <= 0:
        raise RuntimeContractError("Artifact run --steps must be positive.")
    from flagmega.runtime import MultiBucketCallGraphRuntime

    runtime = load_runtime(args.path, device=device)
    try:
        if dump_ttgir is not None:
            import os

            from flagmega.analyze.ttgir import supports_ttgir

            target = str(runtime.manifest.get("target", ""))
            if not supports_ttgir(target):
                raise ArtifactError(f"TTGIR evidence is unavailable for {target!r} (Triton NPU backend).")
            os.environ["TRITON_KERNEL_DUMP"] = "1"
            os.environ["TRITON_DUMP_DIR"] = str((Path(dump_ttgir) / "raw").resolve())
        if hasattr(runtime, "run_cli_steps"):
            if len(inputs) not in {1, args.steps}:
                raise RuntimeContractError(
                    "Stateful artifact expects one reusable input tensor or exactly "
                    f"--steps tensors, got {len(inputs)} inputs for {args.steps} steps."
                )
            step_inputs = inputs * args.steps if len(inputs) == 1 else inputs
            serialized_output = runtime.run_cli_steps(step_inputs)
        elif hasattr(runtime, "create_state"):
            raise RuntimeContractError(
                f"Stateful runtime {type(runtime).__name__!r} does not implement run_cli_steps()."
            )
        else:
            if args.steps != 1:
                raise RuntimeContractError("Stateless artifacts only support --steps 1.")
            if isinstance(runtime, MultiBucketCallGraphRuntime):
                outputs = tuple(output.detach().cpu() for output in runtime.run(*inputs))
                serialized_output = outputs[0] if len(outputs) == 1 else outputs
            elif hasattr(runtime, "run"):
                runtime.prepare(*inputs)
                serialized_output = runtime.run(*inputs).detach().cpu()
            else:
                serialized_output = _run_raw_tir_artifact(runtime, inputs, torch)
        # The FlagCX context replaces the CUDA-side state used by the caller's
        # NCCL process group.  Do not issue a second NCCL barrier here: the
        # generated cooperative kernel already synchronizes its participating
        # ranks, and rank zero serializes only after its own stream is idle.
        rank = _artifact_run_rank()
        output_path = Path(args.output)
        if rank is None or rank == 0:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(serialized_output, output_path)
        ttgir = None
        if dump_ttgir is not None and (rank is None or rank == 0):
            from flagmega.analyze.ttgir import collect_ttgir_evidence, write_ttgir_evidence

            raw = Path(dump_ttgir) / "raw"
            evidence = collect_ttgir_evidence(args.path, raw)
            ttgir = write_ttgir_evidence(evidence, dump_ttgir, dump_dir=raw)
        result = _ok(
            "artifact.run",
            input_semantic_hash=runtime.ir_module.semantic_hash,
            outputs=[str(output_path)],
            device=device,
            steps=args.steps,
            prepare_count=runtime.prepare_count,
            resources=runtime.resource_report,
            **({"ttgir": ttgir} if ttgir is not None else {}),
        )
        return result
    finally:
        # Release FlagCX even when a validation, compilation, or launch
        # error aborts this rank.  The process group ownership policy in
        # communication.py decides whether the caller group is retained.
        runtime.close(synchronize=False)


def _handle_artifact_precompile_cubins(args: argparse.Namespace) -> dict[str, Any]:
    from flagmega.serving.publish import precompile_artifact_cubins

    summary = precompile_artifact_cubins(
        args.path, device=args.device, trust_verified=bool(args.fast_load),
    )
    return _ok("artifact.precompile-cubins", **summary.to_dict())


def _handle_artifact_export_serve(args: argparse.Namespace) -> dict[str, Any]:
    from flagmega.artifacts.reader import read_artifact_manifest
    from flagmega.serving.publish import precompile_artifact_cubins
    from flagmega.serving.serve_export import export_serve_artifact, is_unpacked_hexagon_runtime_bundle

    src = Path(args.path).expanduser().resolve()
    cubin_manifest = src / "assets" / "cubins" / "manifest.json"
    if args.precompile_cubins and not is_unpacked_hexagon_runtime_bundle(src) and not cubin_manifest.is_file():
        src_manifest = read_artifact_manifest(src)
        if str(src_manifest.get("codegen_backend") or "triton") != "cpp":
            precompile_artifact_cubins(src, device=args.device, trust_verified=bool(args.fast_load))
    export_kwargs: dict[str, Any] = {}
    if args.prefill_artifact:
        export_kwargs["prefill_artifacts"] = tuple(args.prefill_artifact)
    for attr, key in (
        ("hardware", "hardware"),
        ("quantization", "quantization"),
        ("gguf", "gguf_path"),
        ("gguf_sha256", "gguf_sha256"),
        ("model_family", "model_family"),
        ("parameter_size", "parameter_size"),
        ("dflash2_checkpoint", "dflash2_checkpoint"),
        ("dflash2_vocab", "dflash2_vocab"),
    ):
        value = getattr(args, attr, None)
        if value is not None:
            export_kwargs[key] = value
    if not bool(getattr(args, "hardlink_gguf", True)):
        export_kwargs["hardlink_gguf"] = False
    result = export_serve_artifact(
        src, args.output, device=args.device, verify=True, trust_verified=bool(args.fast_load), **export_kwargs,
    )
    return _ok("artifact.export-serve", **result.to_dict())


def _handle_artifact_build_hexagon(args: argparse.Namespace) -> dict[str, Any]:
    import contextlib
    import os

    from flagmega.hosting.hexagon_build import ModelSpec, build

    gguf_path = Path(args.gguf).expanduser().resolve()
    if not gguf_path.is_file():
        raise ArtifactError(f"GGUF model file not found: {gguf_path}")
    model_path = Path(args.model).expanduser().resolve()
    if not model_path.is_file():
        raise ArtifactError(f"Hexagon model recipe file not found: {model_path}")
    prev_require = os.environ.get("FLAGMEGA_HEXAGON_REQUIRE_KERNELS")
    if prev_require is None:
        os.environ["FLAGMEGA_HEXAGON_REQUIRE_KERNELS"] = "1"
    try:
        spec = ModelSpec.load(model_path)
        out_dir = Path(args.out).expanduser().resolve()
        with contextlib.redirect_stdout(sys.stderr):
            library = build(
                spec,
                gguf_path,
                out_dir,
                target=args.target,
                context=args.context,
                force=bool(args.force),
                keep_weights=bool(args.keep_weights),
            )
    finally:
        if prev_require is None:
            os.environ.pop("FLAGMEGA_HEXAGON_REQUIRE_KERNELS", None)
    return _ok(
        "artifact.build-hexagon",
        model=spec.name,
        target=args.target,
        context=int(args.context or spec.context),
        library=str(library),
        parts_file=str(out_dir / "parts.txt"),
        subparts=len(spec.parts),
    )


def _handle_artifact_publish(args: argparse.Namespace) -> dict[str, Any]:
    from flagmega.serving.publish import publish_artifact_to_hub

    token = args.token
    if not token and args.token_file:
        token = Path(args.token_file).expanduser().read_text(encoding="utf-8").strip()
    publish_kwargs: dict[str, Any] = {
        "repo_id": args.repo,
        "hardware": args.hardware,
        "quantization": args.quantization,
        "model_name": args.model_name,
        "branch": args.branch,
        "checkpoint": args.checkpoint,
        "tokenizer_repo": args.tokenizer_repo,
        "min_vram_gb": args.min_vram_gb,
        "flagtree_ref": args.flagtree_ref,
        "private": bool(args.private),
        "endpoint": args.endpoint,
        "token": token,
        "staging_dir": args.staging_dir,
        "num_workers": int(args.workers),
        "verify": True,
        "device": args.device,
        "dry_run": bool(args.dry_run),
    }
    if args.prefill_artifact:
        publish_kwargs["prefill_artifacts"] = tuple(args.prefill_artifact)
    result = publish_artifact_to_hub(args.path, **publish_kwargs)
    return _ok("artifact.publish", **result.to_dict())


def _run(args: argparse.Namespace) -> dict[str, Any]:
    command = (args.command, args.artifact_command) if args.command == "artifact" else args.command
    handler = _COMMAND_HANDLERS.get(command)
    if handler is None:
        raise AssertionError(f"Unhandled command {args.command!r}.")
    return handler(args)


def _rdata_cache_dir(
    args: argparse.Namespace,
    checkpoint: Checkpoint | None,
) -> Path | None:
    """Resolve an explicit cache, the job cache, or the artifact-local default."""

    import os

    if checkpoint is None or bool(getattr(args, "no_rdata_cache", False)):
        return None
    requested = getattr(args, "rdata_cache_dir", None)
    if requested is not None:
        return Path(requested)
    job_cache = os.environ.get("FLAGMEGA_OPT_RDATA_CACHE_DIR")
    if job_cache:
        return Path(job_cache)
    return Path(args.output).parent / ".flagmega-rdata-cache"


def _artifact_run_rank() -> int | None:
    """Return the torchrun rank when the CLI is launched in distributed mode."""
    import os

    raw = os.environ.get("RANK")
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError as error:
        raise RuntimeContractError(f"RANK must be an integer, got {raw!r}.") from error


def _run_raw_tir_artifact(runtime, inputs, torch):
    from flagmega.runtime.core.module import _torch_dtype

    arguments = runtime.external_arguments
    if len(inputs) != len(arguments):
        raise RuntimeContractError(
            f"TIR entry expects {len(arguments)} external buffers, got {len(inputs)}."
        )
    for argument, value in zip(arguments, inputs, strict=True):
        if argument.get("runtime_value_kind") == "scalar":
            continue
        buffer = runtime.buffer_plan.buffer_map[argument["buffer"]]
        extent = buffer.physical_access_span.end.maximum
        if (extent is None or not isinstance(value, torch.Tensor)
                or value.dtype != _torch_dtype(torch, buffer.dtype)
                or value.numel() * value.element_size() < extent):
            raise RuntimeContractError(f"TIR external buffer {buffer.id!r} has an invalid dtype or extent.")
    runtime.prepare(*inputs)
    runtime.run_into(*inputs)
    return tuple(value.detach().cpu() for argument, value in zip(arguments, inputs, strict=True)
                 if argument.get("role") == "result")


def _initialize_gcu_device(torch):
    """Import torch_gcu before ``artifact run`` deserializes inputs to GCU.

    The runtime HAL runs ``prepare_process_environment`` after the artifact is
    loaded, while the CLI loads its ``--input`` tensors first.  Import the
    extension here so ``torch.load(map_location="gcu:N")`` has the GCU device
    registration/serialization hooks, and apply the same int64 default the
    HAL uses before the import.
    """
    from flagmega.runtime.core.device_backend import initialize_gcu_runtime

    try:
        return initialize_gcu_runtime(torch)
    except ImportError as error:
        raise RuntimeContractError("Running a GCU artifact requires torch_gcu.") from error


def _artifact_run_device(requested: str, torch) -> str:
    """Resolve the default accelerator device to each torchrun worker's local rank."""
    import os

    from flagmega.runtime.core.device_backend import device_namespace

    kind = requested.partition(":")[0]
    if kind == "npu":
        try:
            namespace = device_namespace(torch, requested)
        except ImportError as error:
            raise RuntimeContractError("Running an NPU artifact requires torch_npu.") from error
    elif kind == "gcu":
        namespace = _initialize_gcu_device(torch)
    elif kind == "cuda":
        namespace = torch.cuda
    else:
        return requested
    if _artifact_run_rank() is None or requested != f"{kind}:0":
        return requested
    local_rank = os.environ.get("LOCAL_RANK")
    if local_rank is None:
        return requested
    try:
        index = int(local_rank)
    except ValueError as error:
        raise RuntimeContractError(
            f"LOCAL_RANK must be an integer, got {local_rank!r}."
        ) from error
    if namespace is None:
        raise RuntimeContractError(
            f"Running a {kind.upper()} artifact requires torch_{kind}."
        )
    count = int(namespace.device_count())
    if index < 0 or index >= count:
        raise RuntimeContractError(
            f"LOCAL_RANK {index} is outside the visible {kind.upper()} device range "
            f"[0, {count})."
        )
    return f"{kind}:{index}"


def _analysis_output(args: argparse.Namespace, command: str, key: str, data: dict, report: str, **fields):
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        text = report if args.format == "markdown" else json.dumps(data, indent=2, sort_keys=True) + "\n"
        output.write_text(text, encoding="utf-8")
    return _ok(command, format=args.format, report=report, **{key: data}, **fields)


def _run_analysis_cubin(args: argparse.Namespace) -> dict[str, Any]:
    from flagmega.analyze import collect_cubin_facts, render_cubin_report, run_cubin_analysis

    if not args.cache_dir:
        raise FlagMegaError("analyze cubin requires --cache-dir DIR.")
    facts = collect_cubin_facts(
        args.cache_dir, artifact=args.artifact, target=args.target, disassemble=args.disassemble,
        verify_rdata_payload=not args.skip_rdata_verify,
    )
    document = run_cubin_analysis(facts, packs=args.packs, rules=args.rules)
    return _analysis_output(
        args, "analyze.cubin", "analysis", document.to_data(), render_cubin_report(document), artifact=facts.artifact,
    )


def _run_analysis_diff(args: argparse.Namespace) -> dict[str, Any]:
    from flagmega.analyze import diff_analysis_documents, render_diff_report

    if not args.lhs or not args.rhs:
        raise FlagMegaError("analyze diff requires --lhs FILE and --rhs FILE.")
    try:
        lhs, rhs = (json.loads(Path(path).read_text(encoding="utf-8")) for path in (args.lhs, args.rhs))
    except (OSError, ValueError) as error:
        raise FlagMegaError(f"Cannot read analysis JSON: {error}.") from error
    diff = diff_analysis_documents(lhs, rhs)
    return _analysis_output(args, "analyze.diff", "diff", diff, render_diff_report(diff))


def _run_analyze(args: argparse.Namespace) -> dict[str, Any]:
    if args.subject == "cubin":
        return _run_analysis_cubin(args)
    if args.subject == "diff":
        return _run_analysis_diff(args)
    if not args.artifact:
        raise FlagMegaError("Artifact analysis and analyze ttgir require --artifact DIR.")
    if args.subject == "ttgir":
        from flagmega.analyze.ttgir import collect_ttgir_evidence, write_ttgir_evidence

        if not args.dump_dir:
            raise FlagMegaError("analyze ttgir requires --dump-dir DIR (Triton's TRITON_DUMP_DIR).")
        if not args.output:
            raise FlagMegaError("analyze ttgir requires --output DIR for the pinned evidence.")
        evidence = collect_ttgir_evidence(args.artifact, args.dump_dir)
        manifest = write_ttgir_evidence(evidence, args.output, dump_dir=args.dump_dir)
        return _ok(
            "analyze.ttgir",
            artifact=evidence.artifact,
            target=evidence.target,
            evidence=manifest,
            output=str(Path(args.output).resolve()),
        )

    from flagmega.analyze import (
        collect_artifact_facts,
        collect_ttgir_facts,
        render_report,
        render_ttgir_report,
        require_matching_artifact,
        run_analysis,
        run_ttgir_analysis,
    )

    facts = collect_artifact_facts(
        args.artifact, verify_rdata_payload=not args.skip_rdata_verify)
    requested_packs = tuple(args.packs)
    # ``--ttgir-evidence`` makes the TTGIR pack directly selectable on the
    # ordinary analyze command. This keeps the command useful for callers
    # that already have a pinned evidence directory while preserving the
    # artifact-only subject check when evidence is absent.
    ttgir_only = bool(args.ttgir_evidence and requested_packs and
                      set(requested_packs) <= {"triton-ttgir-v1"})
    if ttgir_only:
        data = None
        report = None
    else:
        document = run_analysis(facts, packs=requested_packs, rules=tuple(args.rules))
        data = document.to_data()
        report = render_report(document)
    ttgir_data: dict[str, Any] | None = None
    ttgir_report: str | None = None
    if args.ttgir_evidence:
        ttgir_facts = collect_ttgir_facts(args.ttgir_evidence)
        require_matching_artifact(ttgir_facts, facts)
        ttgir_document = run_ttgir_analysis(
            ttgir_facts,
            packs=requested_packs if ttgir_only else (),
            rules=tuple(args.rules),
        )
        ttgir_data = ttgir_document.to_data()
        ttgir_report = render_ttgir_report(ttgir_document)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        if args.format == "markdown":
            text = (report if ttgir_report is None else ttgir_report) if report is None else (
                report if ttgir_report is None else report + "\n" + ttgir_report
            )
        else:
            payload = data if ttgir_data is None else (
                ttgir_data if data is None else {"artifact": data, "ttgir": ttgir_data}
            )
            text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        output.write_text(text, encoding="utf-8")
    fields: dict[str, Any] = {
        "artifact": facts.artifact,
        "format": args.format,
        "analysis": ttgir_data if data is None else data,
        "report": ttgir_report if report is None else report,
    }
    if ttgir_data is not None:
        fields["ttgir"] = {
            "analysis": ttgir_data,
            "report": ttgir_report,
            "evidence": str(Path(args.ttgir_evidence).resolve()),
        }
    return _ok("analyze", **fields)


def _ok(command: str, **fields: Any) -> dict[str, Any]:
    return {"schema": CLI_SCHEMA, "ok": True, "command": command, **fields}


def _json_value(value: Any) -> Any:
    """Convert frozen IR values to the stable, plain CLI JSON boundary."""

    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [_json_value(item) for item in sorted(value, key=repr)]
    if isinstance(value, Enum):
        return _json_value(value.value)
    if isinstance(value, Path):
        return str(value)
    to_data = getattr(value, "to_data", None)
    if callable(to_data):
        return _json_value(to_data())
    return value


_COMMAND_HANDLERS = {
    'verify': _handle_verify,
    'inspect': _handle_inspect,
    'schedule': _handle_schedule,
    'diff': _handle_diff,
    'candidates': _handle_candidates,
    'select': _handle_select,
    'import': _handle_import,
    'stage': _handle_stage,
    'compile': _handle_compile,
    'resume': _handle_compile,
    'replay': _handle_compile,
    'analyze': _run_analyze,
    ('artifact', 'verify'): _handle_artifact_verify,
    ('artifact', 'refresh-codegen'): _handle_artifact_refresh,
    ('artifact', 'run'): _handle_artifact_run,
    ('artifact', 'precompile-cubins'): _handle_artifact_precompile_cubins,
    ('artifact', 'export-serve'): _handle_artifact_export_serve,
    ('artifact', 'build-hexagon'): _handle_artifact_build_hexagon,
    ('artifact', 'publish'): _handle_artifact_publish,
}


def _exit_code(error: BaseException) -> int:
    if isinstance(error, (IRSchemaError, IRVerificationError, CheckpointError)):
        return 10
    if isinstance(error, UnsupportedSelectionError):
        return 20
    if isinstance(error, ReviewRequired):
        return 30
    if isinstance(error, ArtifactError):
        return 50
    if isinstance(error, CodegenError):
        return 40
    if isinstance(error, RuntimeContractError):
        return 60
    if isinstance(error, FlagMegaError):
        return 1
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "opt":
        return _optimize_cli.main(args)
    if args.command == "query":
        return run_query_command(args)
    if args.command == "lint":
        from flagmega.lint import command as lint_command

        return lint_command.run(args)
    if args.command == "serve":
        from flagmega.serving.server import run_serve_command

        return run_serve_command(args)
    try:
        result = _run(args)
    except Exception as error:
        if isinstance(error, FlagMegaError):
            error_data = error.to_data()
        else:
            error_data = {"code": "internal_error", "message": str(error), "stage": None, "node_id": None}
        result = {"schema": CLI_SCHEMA, "ok": False, "command": args.command, "error": error_data}
        if getattr(args, "json_output", False):
            print(json.dumps(_json_value(result), sort_keys=True))
        else:
            print(f"flagmega: {error_data['code']}: {error_data['message']}", file=sys.stderr)
        return _exit_code(error)
    if getattr(args, "json_output", False):
        print(json.dumps(_json_value(result), sort_keys=True))
    elif (args.command == "analyze" and getattr(args, "subject", None) != "ttgir"
          and getattr(args, "format", "json") == "markdown"):
        print(result["report"])
    else:
        print(json.dumps(_json_value(result), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
