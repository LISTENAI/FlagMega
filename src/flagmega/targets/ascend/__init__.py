# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend target machine and capability policies."""

from flagmega.targets.ascend.capability import Ascend910Capability
from flagmega.targets.ascend.machine import Ascend910Machine, ascend_triton_implementation_model

__all__ = ["Ascend910Capability", "Ascend910Machine", "ascend_triton_implementation_model"]
