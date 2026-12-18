# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""One immutable compiler invocation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from flagmega.contracts.codegen import CodegenBackend
from flagmega.contracts.target import Target
from flagmega.diagnostics import DiagnosticSession
from flagmega.options import CompileOptions
from flagmega.passes.core.pipeline import PipelineGroup, PipelinePass, expand_pipeline_passes
from flagmega.stages import Stage

if TYPE_CHECKING:
    from flagmega.hosting.compiler_host import CompilerHost


@dataclass(frozen=True)
class CompileSession:
    host: CompilerHost
    options: CompileOptions
    target: Target
    codegen_backend: CodegenBackend | None
    diagnostics: DiagnosticSession

    def resolve_stage(self, name: str) -> Stage:
        return self.host.stages.get(name)

    def expand_group(self, group: PipelineGroup) -> tuple[PipelinePass, ...]:
        return expand_pipeline_passes(group, self.target)
