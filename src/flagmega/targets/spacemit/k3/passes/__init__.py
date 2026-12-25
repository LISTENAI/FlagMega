# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SpacemiT K3 target-specific IR passes."""

from flagmega.targets.spacemit.k3.passes.pack_weights import pack_k3_weights

__all__ = ["pack_k3_weights"]
