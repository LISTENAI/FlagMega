# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The lint command can start without loading the compiler or runtime CLI."""

from __future__ import annotations

import argparse
import json
import sys

from flagmega.errors import FlagMegaError, LintError
from flagmega.lint import PACKS, RULES, evaluate_lint_gate

CLI_SCHEMA = "flagmega.cli/v1"
HELP = "Check source architecture, static analysis, and coding style"


def add_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--changed-only", action="store_true", help="Report findings in git-changed files")
    parser.add_argument("--pack", action="append", choices=PACKS, help="Select a lint pack (repeatable)")
    parser.add_argument("--rule", action="append", choices=RULES, help="Select a lint rule (repeatable)")
    parser.add_argument("--json", action="store_true", dest="json_output")


def run(args: argparse.Namespace) -> int:
    result: dict[str, object] = {"schema": CLI_SCHEMA, "command": "lint"}
    try:
        report = evaluate_lint_gate(
            packs=args.pack or (), rules=args.rule or (), changed_only=args.changed_only,
        )
        if not report["ok"]:
            raise LintError(report)
    except Exception as error:
        result.update(ok=False, error=_describe_error(error))
        if isinstance(error, LintError):
            result.update({key: value for key, value in error.report.items() if key != "schema"})
        if args.json_output:
            print(json.dumps(result, sort_keys=True))
        else:
            print(f"flagmega: {error}", file=sys.stderr)
            if isinstance(error, LintError):
                for finding in error.report["findings"]:
                    label = f"{finding['path']}:{finding['line']} {finding['rule']}"
                    print(f"{label}: {finding['message']}", file=sys.stderr)
        return 1
    result.update({key: value for key, value in report.items() if key != "schema"})
    print(json.dumps(result, sort_keys=True, indent=None if args.json_output else 2))
    return 0


def _describe_error(error: Exception) -> dict[str, object]:
    if isinstance(error, FlagMegaError):
        return error.to_data()
    return {"code": "internal_error", "message": str(error), "stage": None, "node_id": None}
