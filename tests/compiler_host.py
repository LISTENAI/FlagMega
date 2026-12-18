# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build a test compiler using an explicitly supplied target policy."""

from dataclasses import replace

from flagmega import CompileOptions, Compiler
from flagmega.hosting import CompilerHost


def compiler_for_target(target, options=None):
    options = replace(options or CompileOptions(), target=target.name)
    host = CompilerHost.create_default()
    host.targets.pop(target.name, None)

    def factory(context):
        configure = getattr(target, "for_profile", None)
        if configure is not None and context.module_profile is not None:
            return configure(context.module_profile)
        return target

    host.register_target(target.name, factory)
    return Compiler(options, host=host)
