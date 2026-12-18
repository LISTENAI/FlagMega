# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Rule packs, selection and document assembly.

A rule is a pure function from artifact facts plus one kernel to findings.
Packs group rules under a stable name so ``flagmega opt`` can freeze the
ruleset that produced a review and re-run exactly that ruleset later.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from flagmega.analyze.cubin import CubinFacts
from flagmega.analyze.facts import ArtifactFacts
from flagmega.analyze.model import (
    SEVERITIES,
    AnalysisDocument,
    Finding,
    jsonable,
    ordered_findings,
)
from flagmega.errors import UnsupportedSelectionError

RULESET_SCHEMA = "flagmega.analysis-ruleset/v1"

SUBJECT_KINDS = ("artifact", "ttgir", "cubin")

RuleCheck = Callable[[Any, Any], Sequence[Finding]]


@dataclass(frozen=True)
class Rule:
    """One named structural check."""

    name: str
    severity: str
    description: str
    remedy: str
    check: RuleCheck

    def __post_init__(self) -> None:
        if self.severity not in SEVERITIES:
            raise ValueError(f"Unknown rule severity {self.severity!r}.")
        if not self.name or "/" not in self.name:
            raise ValueError("Rule names are '<prefix>/<slug>'.")

    def to_data(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "severity": self.severity,
            "description": self.description,
            "remedy": self.remedy,
        }


@dataclass(frozen=True)
class RulePack:
    """A named, versioned group of rules over one kind of subject."""

    name: str
    version: str
    description: str
    rules: tuple[Rule, ...]
    subject: str = "artifact"
    prefix: str = ""

    def __post_init__(self) -> None:
        if self.subject not in SUBJECT_KINDS:
            raise ValueError(f"Unknown pack subject {self.subject!r}; expected {SUBJECT_KINDS}.")
        expected = self.prefix or self.name.split("-")[0]
        for rule in self.rules:
            if not rule.name.startswith(f"{expected}/"):
                raise ValueError(f"Rule {rule.name!r} does not belong to pack {self.name!r}.")

    def to_data(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "subject": self.subject,
            "description": self.description,
            "rules": [rule.to_data() for rule in self.rules],
        }


def registered_packs() -> tuple[RulePack, ...]:
    """Return every built-in pack in registration order."""

    from flagmega.analyze.packs.cubin import CUBIN_PACK
    from flagmega.analyze.packs.kernel import KERNEL_PACK
    from flagmega.analyze.packs.ttgir import TTGIR_PACK

    return (KERNEL_PACK, TTGIR_PACK, CUBIN_PACK)


def select_packs(
    *,
    packs: Sequence[str] = (),
    rules: Sequence[str] = (),
    subject: str = "artifact",
) -> tuple[RulePack, ...]:
    """Resolve requested pack/rule names for one subject kind."""

    if subject not in SUBJECT_KINDS:
        raise UnsupportedSelectionError(
            f"Unknown analysis subject {subject!r}; expected one of {SUBJECT_KINDS}.")
    available = registered_packs()
    by_pack = {pack.name: pack for pack in available}
    requested_packs = tuple(dict.fromkeys(packs))
    unknown_packs = [name for name in requested_packs if name not in by_pack]
    if unknown_packs:
        raise UnsupportedSelectionError(
            f"Unknown analysis pack {unknown_packs[0]!r}; registered packs: "
            + ", ".join(pack.name for pack in available)
        )
    wrong_subject = [
        name for name in requested_packs if by_pack[name].subject != subject
    ]
    if wrong_subject:
        raise UnsupportedSelectionError(
            f"Analysis pack {wrong_subject[0]!r} analyzes {by_pack[wrong_subject[0]].subject!r} "
            f"subjects, not {subject!r}."
        )

    selected = [
        pack for pack in available
        if pack.subject == subject and (not requested_packs or pack.name in requested_packs)
    ]

    requested_rules = tuple(dict.fromkeys(rules))
    if requested_rules:
        known = {rule.name: rule for pack in selected for rule in pack.rules}
        unknown_rules = [name for name in requested_rules if name not in known]
        if unknown_rules:
            raise UnsupportedSelectionError(
                f"Unknown analysis rule {unknown_rules[0]!r}; registered rules: "
                + ", ".join(sorted(rule.name for pack in available for rule in pack.rules))
            )
        wanted = set(requested_rules)
        selected = [
            RulePack(
                name=pack.name,
                version=pack.version,
                description=pack.description,
                rules=tuple(rule for rule in pack.rules if rule.name in wanted),
                subject=pack.subject,
                prefix=pack.prefix,
            )
            for pack in selected
        ]
        selected = [pack for pack in selected if pack.rules]

    if not selected:
        raise UnsupportedSelectionError("Analysis selection matches no registered rule.")
    return tuple(selected)


def build_ruleset(packs: Sequence[RulePack]) -> dict[str, Any]:
    return {
        "schema": RULESET_SCHEMA,
        "packs": [pack.to_data() for pack in packs],
    }


def analysis_subject(facts: ArtifactFacts) -> dict[str, Any]:
    """Identify the analyzed artifact without duplicating its kernel facts."""

    return {
        "kind": "artifact",
        "artifact": facts.artifact,
        "target": facts.target,
        "entry": facts.entry,
        "semantic_hash": facts.semantic_hash,
        "manifest_sha256": facts.manifest_sha256,
        "codegen_backend": facts.codegen_backend,
        "kernels": len(facts.kernels),
        "launches": facts.launches,
    }


def ttgir_subject(facts: Any) -> dict[str, Any]:
    """Identify one pinned TTGIR evidence set without duplicating its programs."""

    return {
        "kind": "ttgir",
        "evidence": facts.evidence,
        "artifact": facts.artifact,
        "target": facts.target,
        "triton_target": facts.triton_target,
        "manifest_sha256": facts.manifest_sha256,
        "programs": len(facts.programs),
    }


def run_analysis(
    facts: ArtifactFacts,
    *,
    packs: Sequence[str] = (),
    rules: Sequence[str] = (),
) -> AnalysisDocument:
    """Run every selected rule over every kernel and return the document."""

    selected = select_packs(packs=packs, rules=rules, subject="artifact")
    return _run_rules(facts, facts.kernels, analysis_subject(facts), selected)


def _run_rules(
    facts: Any, programs: Sequence[Any], subject: Mapping[str, Any], selected: Sequence[RulePack],
) -> AnalysisDocument:
    findings: list[Finding] = []
    for pack in selected:
        for rule in pack.rules:
            for program in programs:
                produced = rule.check(facts, program)
                for finding in produced:
                    if finding.rule != rule.name:
                        raise ValueError(
                            f"Rule {rule.name!r} produced a finding for {finding.rule!r}."
                        )
                    findings.append(finding)
    return AnalysisDocument(
        subject=subject,
        ruleset=build_ruleset(selected),
        facts=jsonable(facts.to_data()),
        findings=ordered_findings(findings),
    )


def run_ttgir_analysis(
    facts: Any,
    *,
    packs: Sequence[str] = (),
    rules: Sequence[str] = (),
) -> AnalysisDocument:
    """Run every selected TTGIR rule over every pinned program."""

    selected = select_packs(packs=packs, rules=rules, subject="ttgir")
    return _run_rules(facts, facts.programs, ttgir_subject(facts), selected)


def run_cubin_analysis(
    facts: CubinFacts, *, packs: Sequence[str] = (), rules: Sequence[str] = (),
) -> AnalysisDocument:
    """Run the selected static microarchitecture rules over the cache facts."""

    selected = select_packs(packs=packs, rules=rules, subject="cubin")
    subject = {
        "kind": "cubin",
        "cache_dir": facts.cache_dir,
        "target": facts.target,
        "artifact": facts.artifact,
        "manifest_sha256": facts.manifest_sha256,
        "programs": len(facts.programs),
    }
    return _run_rules(facts, facts.programs, subject, selected)


def finding_data(finding: Finding) -> Mapping[str, Any]:
    return finding.to_data()
