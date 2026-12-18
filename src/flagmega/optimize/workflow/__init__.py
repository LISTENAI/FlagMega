# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read-only workflow receipts, handoffs and post-build evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from flagmega.optimize import task
from flagmega.optimize.errors import TaskError
from flagmega.optimize.workflow.context import CONTEXT_ROLES, build_context_pack, render_context_pack
from flagmega.optimize.workflow.eval_gate import DEFAULT_GATES, EVAL_GATES, render_eval, run_eval
from flagmega.optimize.workflow.schemas import SCHEMA_KINDS, VALIDATION_KINDS, render_schema, schema_document
from flagmega.optimize.workflow.schemas import validate_document as validate_document
from flagmega.optimize.workflow.summary import render_job_summary as render_job_summary
from flagmega.optimize.workflow.summary import summarize_job as summarize_job
from flagmega.optimize.workflow.summary import with_wait_brief as with_wait_brief


def add_parsers(subparsers, json_option) -> None:
    schema = subparsers.add_parser("schema", help="Show a compact optimization document template")
    schema.add_argument("kind", choices=SCHEMA_KINDS)
    json_option(schema)

    validate = subparsers.add_parser("validate", help="Dry-run validation of a plan or job result")
    validate.add_argument("--kind", required=True, choices=VALIDATION_KINDS)
    validate.add_argument("--file", required=True)
    validate.add_argument("--work-dir")
    json_option(validate)

    context = subparsers.add_parser("context-pack", help="Build a compact role-specific handoff")
    context.add_argument("--role", required=True, choices=CONTEXT_ROLES)
    context.add_argument("--kernel")
    context.add_argument("--artifact")
    context.add_argument("--cache-dir")
    context.add_argument("--work-dir")
    context.add_argument("--output")
    json_option(context)

    evaluate = subparsers.add_parser("eval", help="Run selected post-build evaluation gates")
    evaluate.add_argument("--artifact", required=True)
    evaluate.add_argument("--work-dir")
    evaluate.add_argument("--gates", help=f"Comma-separated subset of {', '.join(EVAL_GATES)}")
    evaluate.add_argument("--cache-dir")
    evaluate.add_argument("--numerics-cmd")
    evaluate.add_argument("--bench-cmd")
    evaluate.add_argument("--log-dir")
    evaluate.add_argument("--continue-on-error", action="store_true")
    json_option(evaluate)


def _work_dir(args: argparse.Namespace) -> Path | None:
    return Path(args.work_dir) if args.work_dir else task.discover_work_dir()


def run_schema(args: argparse.Namespace):
    document = schema_document(args.kind)
    return {"document": document}, render_schema(document).splitlines()


def run_validate(args: argparse.Namespace):
    data = validate_document(args.kind, args.file, _work_dir(args))
    state = " and current run state" if data["checked_state"] else ""
    return data, [f"Valid {args.kind} structure{state} in {data['path']}", *data["warnings"]]


def run_context(args: argparse.Namespace):
    root = _work_dir(args)
    if root is None:
        raise TaskError("no active optimization run; use --work-dir or run opt init --apply")
    data = build_context_pack(
        root, role=args.role, kernel=args.kernel, artifact=args.artifact, cache_dir=args.cache_dir,
    )
    report = render_context_pack(data)
    fields = {"context_pack": data}
    if args.output:
        path = Path(args.output).resolve()
        contents = (
            json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n" if args.json_output else report
        )
        try:
            task.atomic_write_text(path, contents)
        except OSError as error:
            raise TaskError(f"cannot write context pack {path}: {error}") from error
        fields["output"] = str(path)
    return fields, report.splitlines()


def run_evaluation(args: argparse.Namespace):
    gates = args.gates
    if gates is None:
        optional = (("cubin", args.cache_dir), ("numerics", args.numerics_cmd), ("bench", args.bench_cmd))
        gates = (*DEFAULT_GATES, *(gate for gate, argument in optional if argument is not None))
    report = run_eval(
        args.artifact, gates=gates, work_dir=_work_dir(args), cache_dir=args.cache_dir, numerics_cmd=args.numerics_cmd,
        bench_cmd=args.bench_cmd, log_dir=args.log_dir, continue_on_error=args.continue_on_error,
    )
    return report, render_eval(report)
