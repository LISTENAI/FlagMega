# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Interruptible FlagMega compiler orchestration."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from flagmega.diagnostics import DiagnosticSession, DumpFlags, StageReport
from flagmega.errors import ReviewRequired, StageError
from flagmega.hosting import CompilerHost, default_compiler_host
from flagmega.ir import IRModule, emit_module, load_module, verify_module
from flagmega.options import CompileOptions
from flagmega.passes import (
    FunctionalPass,
    PassManager,
)
from flagmega.passes.core.shape_bucket import (
    bind_shape_buckets,
    module_dimension_symbols,
    shape_bucket_declaration,
    shape_bucket_segments,
)
from flagmega.passes.distributed.search.proposal_analysis import PROPOSAL_ANALYSIS
from flagmega.selection import SelectionPlan, apply_plan


@dataclass(frozen=True)
class CompileResult:
    module: IRModule
    reports: tuple[StageReport, ...]
    checkpoint: Path | None = None
    diagnostics: DiagnosticSession | None = None


class Compiler:
    def __init__(self, options: CompileOptions | None = None, *, host: CompilerHost | None = None) -> None:
        self.options = options or CompileOptions()
        self.host = default_compiler_host() if host is None else host
        self._base_target = self.host.create_session(self.options).target

    @property
    def target(self):
        return self._base_target

    def _verify_bufferize_level(self, module: IRModule) -> None:
        level = self.options.bufferize_opt_level
        plan = module.metadata.get("buffer_plan")
        if level is not None and plan is not None and plan.get("optimization_level", "optimized") != level:
            raise StageError(
                "Changing bufferize optimization level requires resuming before Bufferize; "
                "buffer offsets, call bindings and synchronization must be regenerated.",
                stage=module.stage,
            )

    def run_stage(
        self,
        module: IRModule,
        stage_name: str,
        *,
        plan: SelectionPlan | None = None,
        output: str | Path | None = None,
    ) -> CompileResult:
        verify_module(module)
        self._verify_bufferize_level(module)
        session = self.host.create_session(self.options, module=module)
        if plan is not None:
            module = apply_plan(module, plan)
            verify_module(module)
        stage = session.resolve_stage(stage_name)
        started = time.perf_counter()
        manager_name = f"00_{stage.name}"
        pass_manager = PassManager(
            manager_name,
            dumper=session.diagnostics.create_pass_manager_dumper(manager_name),
        )
        pass_manager.add(
            FunctionalPass(
                stage.name,
                lambda value: stage.run(
                    value, session.target, require_adapter_free=self.options.require_adapter_free,
                    codegen_backend=session.codegen_backend,
                )))
        pass_result = pass_manager.run(module)
        result = pass_result.module
        checkpoint = None
        if output is not None:
            checkpoint = emit_module(result, output)
        report = session.diagnostics.record(
            stage_name,
            module,
            result,
            started,
            dump_name=manager_name,
            pass_executions=pass_result.executions,
        )
        if stage.selection_point and self.options.require_review:
            raise ReviewRequired(
                f"Stage {stage.name!r} produced a selection point and review is required.",
                stage=result.stage,
            )
        return CompileResult(result, (report, ), checkpoint, session.diagnostics)

    def _select_shape_bucket_segment(self, module: IRModule) -> IRModule:
        """Apply ``CompileOptions.shape_bucket_segment`` to the declaration."""

        index = self.options.shape_bucket_segment
        if index is None:
            return module
        declaration = shape_bucket_declaration(module)
        if declaration is None:
            raise StageError(
                "CompileOptions.shape_bucket_segment requires a module with a "
                "shape-bucket ('shape_bucket') metadata declaration.", stage=module.stage)
        segments = shape_bucket_segments(declaration)
        if index >= len(segments):
            raise StageError(
                f"shape_bucket_segment {index} is outside the declared range "
                f"0..{len(segments) - 1}.")
        binding = module.metadata.get("shape_bucket_binding")
        if binding is not None and int(binding["segment"]) != index:
            raise StageError(
                f"Module is already specialized to shape-bucket segment "
                f"{binding['segment']}; it cannot be re-specialized to {index}.",
                stage=module.stage)
        selected = {**dict(module.metadata["shape_bucket"]), "segment": index}
        return replace(module, metadata={**dict(module.metadata), "shape_bucket": selected})

    def compile(
        self, module: IRModule, *, stop_after: str | None = None,
        on_boundary: Callable[[IRModule], None] | None = None,
    ) -> CompileResult:
        verify_module(module)
        self._verify_bufferize_level(module)
        session = self.host.create_session(self.options, module=module)
        module = self._select_shape_bucket_segment(module)
        pipeline_groups = session.host.pipeline_groups
        if module.stage == "packed" and self.options.shape_bucket_segment is not None:
            # This entry point has already passed the early specialization
            # stage. Bind the requested bucket before using the packed types.
            module = verify_module(bind_shape_buckets(module))
        if stop_after is not None:
            # An agent's misspelled boundary must not run the remaining
            # pipeline and freeze decisions it intended to edit.
            groups = {group.name: group.output_stage for group in pipeline_groups}
            stop_after = groups.get(stop_after, stop_after)
            names = session.host.stages.names()
            valid = {module.stage, *names, *(session.resolve_stage(name).output_stage for name in names)}
            if stop_after not in valid:
                raise StageError(f"Unknown compiler stop boundary {stop_after!r}.", stage=module.stage)
        session.diagnostics.dumper.create_sub_dumper("Import").dump_module(
            module,
            "IRImport",
            category=DumpFlags.IMPORT_OPS,
        )
        reports: list[StageReport] = []
        current = module
        if on_boundary is not None:
            on_boundary(current)
        # A trusted checkpoint may already be at the requested boundary.
        # Checking only after scheduling another pass consumes later stages
        # (including decisions/freeze) before an agent can edit the proposal.
        stop_stages = {stop_after}
        if stop_after in session.host.stages.names():
            stop_stages.add(session.resolve_stage(stop_after).output_stage)
        stopped = current.stage in stop_stages
        for group in pipeline_groups:
            if stopped:
                break
            if current.stage not in group.active_stages:
                continue
            members = session.expand_group(group)
            # The static import path keeps its exact pass inventory: a module
            # that neither declares a bucket nor carries a symbolic dimension
            # has nothing to bind, so the specialization pass is not even
            # entered (and its dumps do not renumber existing passes).
            if (shape_bucket_declaration(current) is None
                    and not module_dimension_symbols(current)
                    and "bind-shape-buckets" not in stop_stages
                    and "shape_buckets_bound" not in stop_stages):
                members = tuple(
                    member for member in members
                    if member.stage != "bind-shape-buckets"
                )
            manager_name = f"{len(reports):02d}_{group.name}"
            pass_manager = PassManager(
                manager_name,
                dumper=session.diagnostics.create_pass_manager_dumper(manager_name),
            )
            stopped, review_stage = self._schedule_pipeline_members(
                members, session, pass_manager, stop_stages, current.stage,
            )
            source = current
            started = time.perf_counter()
            pass_result = pass_manager.run(current, after_pass=on_boundary)
            current = pass_result.module
            if not stopped and review_stage is None and current.stage != group.output_stage:
                raise StageError(
                    f"Pass manager {group.name!r} expected output stage {group.output_stage!r}, "
                    f"got {current.stage!r}.",
                    stage=current.stage,
                )
            report = session.diagnostics.record(
                group.name,
                source,
                current,
                started,
                dump_name=manager_name,
                pass_executions=pass_result.executions,
            )
            reports.append(report)
            if review_stage is not None:
                raise ReviewRequired(
                    f"Pass manager {group.name!r} produced selection stage {review_stage!r} and review is required.",
                    stage=review_stage,
                )
            if stopped:
                break
        final_stage = pipeline_groups[-1].output_stage if pipeline_groups else None
        if not stopped and current.stage != final_stage:
            raise StageError(f"No nncase-shaped pipeline group accepts stage {current.stage!r}.")
        checkpoint = None
        if self.options.work_dir is not None:
            checkpoint = emit_module(current, self.options.work_dir / "final.py")
        return CompileResult(current, tuple(reports), checkpoint, session.diagnostics)

    def _schedule_pipeline_members(self, members, session, pass_manager, stop_stages, simulated_stage):
        for member in members:
            stage = session.resolve_stage(member.stage)
            if not stage.accepts(simulated_stage):
                continue
            pass_manager.add(
                FunctionalPass(
                    member.name,
                    lambda value, selected_stage=stage: selected_stage.run(
                        value, session.target, require_adapter_free=self.options.require_adapter_free,
                        codegen_backend=session.codegen_backend,
                    ),
                    # Only the proposal annotation pass preserves this graph.
                    # An intervening agent pass invalidates it by default;
                    # another compile/resume owns a fresh AnalysisManager.
                    preserves=frozenset({PROPOSAL_ANALYSIS})
                    if stage.name == "propose-distribution" else frozenset(),
                ))
            simulated_stage = stage.output_stage
            if stage.output_stage in stop_stages:
                return True, None
            if stage.selection_point and self.options.require_review:
                return False, stage.output_stage
        return False, None

    def compile_checkpoint(
        self,
        input_path: str | Path,
        *,
        output: str | Path | None = None,
        stop_after: str | None = None,
    ) -> CompileResult:
        result = self.compile(load_module(input_path), stop_after=stop_after)
        checkpoint = result.checkpoint
        if output is not None:
            checkpoint = emit_module(result.module, output)
        return replace(result, checkpoint=checkpoint)
