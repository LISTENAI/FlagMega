# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""AMD RDNA FlagMega target machine package (FlagMega-on-Radeon)."""

from flagmega.targets.amd.capability import (
    AmdCapability,
    gfx1100_capability,
    gfx1151_capability,
    gfx1201_capability,
)
from flagmega.targets.amd.machine import AmdGfx1100Machine, AmdGfx1151Machine, AmdGfx1201Machine

__all__ = [
    "AmdCapability",
    "gfx1100_capability",
    "gfx1151_capability",
    "gfx1201_capability",
    "AmdGfx1100Machine",
    "AmdGfx1151Machine",
    "AmdGfx1201Machine",
]
