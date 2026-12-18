# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compiler host, registration and per-invocation state."""

from flagmega.contracts.target import ModuleProfile, TargetBuildContext

_LAZY_EXPORTS = {
    "CompileSession": "session",
    "CompilerHost": "compiler_host",
    "TargetRegistration": "compiler_host",
    "default_compiler_host": "compiler_host",
    "RuntimeHost": "runtime_host",
}


def __getattr__(name):
    from importlib import import_module

    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value


__all__ = [
    "CompileSession", "CompilerHost", "ModuleProfile", "RuntimeHost",
    "TargetBuildContext", "TargetRegistration", "default_compiler_host",
]
