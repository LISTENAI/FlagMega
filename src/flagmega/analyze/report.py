# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Human-readable rendering of an analysis document."""

from __future__ import annotations

import json
from typing import Any

from flagmega.analyze.engine import run_cubin_analysis as run_cubin_analysis
from flagmega.analyze.model import AnalysisDocument


def _evidence_text(evidence: Any) -> str:
    return json.dumps(evidence, sort_keys=True, indent=2, ensure_ascii=False)


def render_cubin_report(document: AnalysisDocument) -> str:
    """Render program resources, instruction counts and structural findings."""

    lines = [
        "# Cubin analysis", "",
        f"- cache: `{document.subject['cache_dir']}`",
        f"- target: `{document.subject.get('target') or 'mixed or unknown'}`",
        f"- findings: {document.summary['total']}", "",
        "| Symbol | Regs | Stack / local R/W | Smem | Warps | Waves | LDG128 / TMA | PDL wait / release |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for p in document.facts["programs"]:
        lines.append(
            f"| `{p['symbol']}` | {p['registers']} | "
            f"{p['stack_frame_bytes']} B / {p['local_loads']}/{p['local_stores']} | "
            f"{p['shared_memory_bytes']} B | {p['num_warps']} | {p['theoretical_occupancy_waves']} | "
            f"{p['ld_global_128']}/{p['tma_bulk_loads']} | {p['pdl_wait_count']}/{p['pdl_launch_dependents_count']} |"
        )
    if document.findings:
        lines.extend(["", "## Findings", ""])
        lines.extend(
            f"- `{f.rule}` ({f.severity}) `{f.location['entry_symbol']}` — {f.remedy}"
            for f in document.findings
        )
    return "\n".join(lines) + "\n"


def render_report(document: AnalysisDocument) -> str:
    """Render a stable Markdown report of one analysis document."""

    subject = document.subject
    lines = [
        "# Artifact analysis",
        "",
        f"- artifact: `{subject.get('artifact', '')}`",
        f"- target: `{subject.get('target', '')}`",
        f"- entry: `{subject.get('entry', '')}`",
        f"- kernels: {subject.get('kernels', 0)}"
        f" ({subject.get('launches', 0)} launches)",
        f"- manifest sha256: `{subject.get('manifest_sha256', '')}`",
        f"- document sha256: `{document.sha256}`",
        "",
        "## Rules",
        "",
    ]
    for pack in document.ruleset.get("packs", ()):
        for rule in pack.get("rules", ()):
            lines.append(f"- `{rule['name']}` ({rule['severity']}): {rule['description']}")
    summary = document.summary
    lines += [
        "",
        "## Summary",
        "",
        f"- total: {summary['total']}",
        f"- warning: {summary['by_severity']['warning']}",
        f"- error: {summary['by_severity']['error']}",
        "",
    ]
    if not document.findings:
        lines += ["No findings.", ""]
        return "\n".join(lines)
    lines += ["## Findings", ""]
    for finding in document.findings:
        location = finding.location
        symbol = location.get("entry_symbol", "")
        lines += [
            f"### `{finding.rule}` — `{symbol}`",
            "",
            f"- severity: {finding.severity}",
            f"- location: `{json.dumps(dict(location), sort_keys=True)}`",
            f"- fingerprint: `{finding.fingerprint}`",
            "",
            "Evidence:",
            "",
            "```json",
            _evidence_text(dict(finding.evidence)),
            "```",
            "",
        ]
        if finding.remedy:
            lines += [f"Remedy: {finding.remedy}", ""]
    return "\n".join(lines)


def render_ttgir_report(document: AnalysisDocument) -> str:
    """Render a stable Markdown report of one TTGIR analysis document."""

    subject = document.subject
    target = subject.get("target", "")
    triton = subject.get("triton_target")
    lines = [
        "# TTGIR analysis",
        "",
        f"- artifact: `{subject.get('artifact', '')}`",
        f"- evidence: `{subject.get('evidence', '')}`",
        f"- target: `{target}`" + (f" (Triton `{triton}`)" if triton else ""),
        f"- programs: {subject.get('programs', 0)}",
        f"- manifest sha256: `{subject.get('manifest_sha256', '')}`",
        f"- document sha256: `{document.sha256}`",
        "",
        "## Rules",
        "",
    ]
    for pack in document.ruleset.get("packs", ()):
        for rule in pack.get("rules", ()):
            lines.append(f"- `{rule['name']}` ({rule['severity']}): {rule['description']}")
    summary = document.summary
    lines += [
        "",
        "## Summary",
        "",
        f"- total: {summary['total']}",
        f"- warning: {summary['by_severity']['warning']}",
        f"- error: {summary['by_severity']['error']}",
        "",
    ]
    if not document.findings:
        lines += ["No findings.", ""]
        return "\n".join(lines)
    lines += ["## Findings", ""]
    for finding in document.findings:
        location = finding.location
        symbol = location.get("entry_symbol", "")
        lines += [
            f"### `{finding.rule}` — `{symbol}`",
            "",
            f"- severity: {finding.severity}",
            f"- location: `{json.dumps(dict(location), sort_keys=True)}`",
            f"- fingerprint: `{finding.fingerprint}`",
            "",
        ]
        transitions = finding.evidence.get("transitions", ())
        if transitions:
            lines += ["Transitions:", ""]
            for item in transitions:
                lines.append(f"- `{item['from']}` -> `{item['to']}` x{item['count']}")
            lines.append("")
        if finding.remedy:
            lines += [f"Remedy: {finding.remedy}", ""]
    return "\n".join(lines)
