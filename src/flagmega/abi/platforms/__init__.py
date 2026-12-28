# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Optional platform contracts used by generic ABI and codegen services."""

from __future__ import annotations

from collections.abc import Mapping
from importlib import import_module


def _load_platform(platform: object):
    """Load a platform package only when a checkpoint selects it."""
    if not isinstance(platform, str) or not platform.isidentifier():
        return None
    module_name = f"{__name__}.{platform}"
    try:
        return import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name != module_name:
            raise
        return None


def pool_function_arguments_for_platform(platform: object, architecture: object = None) -> bool:
    """Return a platform calling convention, optionally specialized by architecture.

    Platform packages may expose ``pool_function_arguments_for_architecture``
    for architecture-specific exceptions. Existing callers that provide only a
    platform keep the package's platform-level default. Unknown platforms and
    packages without a declaration use pooled arguments.
    """
    package = _load_platform(platform)
    if package is None:
        return True
    if architecture is not None:
        policy = getattr(package, "pool_function_arguments_for_architecture", None)
        if callable(policy):
            return bool(policy(architecture))
    return bool(getattr(package, "POOL_FUNCTION_ARGUMENTS", True))


def collect_source_roots(
    platform: str, bindings: Mapping[str, Mapping[str, object]],
) -> tuple[dict[str, object], ...]:
    """Dispatch optional source-root policies to the owning platform package."""
    package = _load_platform(platform)
    collector = getattr(package, "collect_source_roots", None) if package is not None else None
    return () if collector is None else tuple(collector(bindings))


__all__ = ["collect_source_roots", "pool_function_arguments_for_platform"]
