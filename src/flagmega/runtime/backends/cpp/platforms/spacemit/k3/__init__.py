# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SpacemiT K3 native C++ call-graph runtime adapter."""

from flagmega.runtime.backends.cpp.platforms.spacemit.k3.runtime import (
    SpacemitK3CallGraphRuntime,
    create_spacemit_k3_runtime,
)

__all__ = ["SpacemitK3CallGraphRuntime", "create_spacemit_k3_runtime"]
