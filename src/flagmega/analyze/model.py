# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Analysis findings as deterministic, comparable data.

An analysis document is the contract between the analyzer, the CLI and
``flagmega opt``: every finding names the rule that produced it, the
structural evidence behind it, and a fingerprint derived only from that
evidence.  Nothing here reads timings; a finding is a fact about the compiled
program, not a performance claim.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any

ANALYSIS_SCHEMA = "flagmega.analysis/v1"
SEVERITIES = ("info", "warning", "error")
_SEVERITY_RANK = {name: rank for rank, name in enumerate(SEVERITIES)}


def jsonable(value: Any) -> Any:
    """Return the stable JSON representation used by documents and hashes."""

    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def canonical_json(value: Any) -> str:
    """Serialize ``value`` so equal facts always produce equal bytes."""

    return json.dumps(
        jsonable(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def digest(value: Any) -> str:
    return sha256(canonical_json(value).encode("utf-8")).hexdigest()


def finding_fingerprint(
    rule: str,
    location: Mapping[str, Any],
    evidence: Mapping[str, Any],
) -> str:
    """Identify one finding by its rule and structural evidence only."""

    return digest({"rule": rule, "location": location, "evidence": evidence})


@dataclass(frozen=True)
class Finding:
    """One structural observation produced by one rule."""

    rule: str
    severity: str
    location: Mapping[str, Any] = field(default_factory=dict)
    evidence: Mapping[str, Any] = field(default_factory=dict)
    remedy: str = ""
    fingerprint: str = ""

    def __post_init__(self) -> None:
        if not self.rule:
            raise ValueError("A finding must name its rule.")
        if self.severity not in _SEVERITY_RANK:
            raise ValueError(
                f"Unknown finding severity {self.severity!r}; expected one of {', '.join(SEVERITIES)}."
            )
        if not self.fingerprint:
            object.__setattr__(
                self,
                "fingerprint",
                finding_fingerprint(self.rule, self.location, self.evidence),
            )

    def to_data(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "severity": self.severity,
            "location": jsonable(self.location),
            "evidence": jsonable(self.evidence),
            "remedy": self.remedy,
            "fingerprint": self.fingerprint,
        }


def ordered_findings(findings: Sequence[Finding]) -> tuple[Finding, ...]:
    """Sort findings by severity, rule and location, dropping exact repeats."""

    unique: dict[str, Finding] = {}
    for finding in findings:
        unique.setdefault(finding.fingerprint, finding)
    return tuple(
        sorted(
            unique.values(),
            key=lambda finding: (
                _SEVERITY_RANK[finding.severity],
                finding.rule,
                canonical_json(finding.location),
                finding.fingerprint,
            ),
        )
    )


@dataclass(frozen=True)
class AnalysisDocument:
    """A complete, self-describing analysis of one artifact."""

    subject: Mapping[str, Any]
    ruleset: Mapping[str, Any]
    facts: Mapping[str, Any]
    findings: tuple[Finding, ...] = ()

    @property
    def summary(self) -> dict[str, Any]:
        by_severity = {name: 0 for name in SEVERITIES}
        by_rule: dict[str, int] = {}
        for finding in self.findings:
            by_severity[finding.severity] += 1
            by_rule[finding.rule] = by_rule.get(finding.rule, 0) + 1
        return {
            "total": len(self.findings),
            "by_severity": by_severity,
            "by_rule": dict(sorted(by_rule.items())),
        }

    def to_data(self) -> dict[str, Any]:
        return {
            "schema": ANALYSIS_SCHEMA,
            "subject": jsonable(self.subject),
            "ruleset": jsonable(self.ruleset),
            "facts": jsonable(self.facts),
            "findings": [finding.to_data() for finding in self.findings],
            "summary": self.summary,
        }

    @property
    def sha256(self) -> str:
        return digest(self.to_data())
