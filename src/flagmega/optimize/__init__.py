# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The staged optimization workflow behind ``flagmega opt``.

The package is deliberately independent of the compiler import path: only
``flagmega opt`` loads it, so an ordinary compile never pays for the
workflow state machine.
"""

from __future__ import annotations

OPTIMIZE_SCHEMA = "flagmega.optimize/v1"

__all__ = ["OPTIMIZE_SCHEMA"]
