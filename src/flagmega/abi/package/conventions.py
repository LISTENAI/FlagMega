# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Resolve which calling convention an execution package uses.

The convention is a platform ABI fact, so it is derived from the template
target's ``platform`` through ``abi.platforms``. Nothing here names a vendor,
and no per-model metadata restates it: a new model on an existing platform
inherits the convention automatically.

``codegen_template_target`` is therefore expected to carry exactly ``platform``
and ``architecture``. Lowering has never written a convention key in a
reachable commit, and no artifact or checkpoint inside the repository carries
one, so there is no legacy key to honour; reading one here would let stale
per-model metadata silently override the platform and would keep the two-key
invariant unprovable.
"""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.abi.platforms import pool_function_arguments_for_platform


def pool_function_arguments_for_module(module) -> bool:
    """Resolve the function-pool ABI without importing compiler target plugins."""
    template_target = module.metadata.get("codegen_template_target")
    if not isinstance(template_target, Mapping):
        return True
    return pool_function_arguments_for_platform(
        template_target.get("platform"), template_target.get("architecture"),
    )


__all__ = ["pool_function_arguments_for_module"]
