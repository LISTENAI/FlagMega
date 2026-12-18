# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target-independent capability filtering and selection provenance."""

def candidate_requirements(candidate) -> tuple[str, ...]:
    value = candidate.facts.get("requires", ())
    if isinstance(value, str):
        return (value,)
    return tuple(str(item) for item in value)
