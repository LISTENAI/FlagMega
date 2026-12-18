# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic structural analysis of executable artifacts.

Each kernel of the artifact's launch graph is one operator.  Analysis turns
that structure into findings with stable fingerprints, so an optimization run
can record what was found, waive what it accepts, and later prove the finding
disappeared by re-running the same ruleset.
"""

from flagmega.analyze.cubin import (
    CUBIN_SCHEMA,
    CubinFacts,
    CubinProgramFacts,
    collect_cubin_facts,
    load_cubin_evidence,
    write_cubin_evidence,
)
from flagmega.analyze.diff import ANALYSIS_DIFF_SCHEMA, diff_analysis_documents, render_diff_report
from flagmega.analyze.engine import (
    RULESET_SCHEMA,
    SUBJECT_KINDS,
    Rule,
    RulePack,
    analysis_subject,
    build_ruleset,
    registered_packs,
    run_analysis,
    run_cubin_analysis,
    run_ttgir_analysis,
    select_packs,
    ttgir_subject,
)
from flagmega.analyze.facts import (
    ArtifactFacts,
    CallFact,
    KernelFact,
    collect_artifact_facts,
)
from flagmega.analyze.model import (
    ANALYSIS_SCHEMA,
    SEVERITIES,
    AnalysisDocument,
    Finding,
    canonical_json,
    finding_fingerprint,
)
from flagmega.analyze.report import render_cubin_report, render_report, render_ttgir_report
from flagmega.analyze.ttgir import (
    ConvertLayoutOp,
    TtgirFacts,
    TtgirProgramFacts,
    collect_ttgir_facts,
    parse_convert_layouts,
    require_matching_artifact,
)

__all__ = [
    "ANALYSIS_DIFF_SCHEMA",
    "ANALYSIS_SCHEMA",
    "CUBIN_SCHEMA",
    "RULESET_SCHEMA",
    "SEVERITIES",
    "SUBJECT_KINDS",
    "AnalysisDocument",
    "ArtifactFacts",
    "CallFact",
    "ConvertLayoutOp",
    "CubinFacts",
    "CubinProgramFacts",
    "Finding",
    "KernelFact",
    "Rule",
    "RulePack",
    "analysis_subject",
    "build_ruleset",
    "canonical_json",
    "TtgirFacts",
    "TtgirProgramFacts",
    "collect_artifact_facts",
    "collect_cubin_facts",
    "collect_ttgir_facts",
    "diff_analysis_documents",
    "finding_fingerprint",
    "load_cubin_evidence",
    "parse_convert_layouts",
    "require_matching_artifact",
    "registered_packs",
    "render_cubin_report",
    "render_diff_report",
    "render_report",
    "render_ttgir_report",
    "run_analysis",
    "run_cubin_analysis",
    "run_ttgir_analysis",
    "select_packs",
    "ttgir_subject",
    "write_cubin_evidence",
]
