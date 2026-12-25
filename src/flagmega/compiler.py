# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Interruptible FlagMega compiler orchestration."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from flagmega.abi.programs import g32_decode
from flagmega.diagnostics import DiagnosticSession, DumpFlags, StageReport
from flagmega.errors import IRVerificationError, ReviewRequired, StageError
from flagmega.hosting import CompilerHost, default_compiler_host
from flagmega.ir import IRModule, emit_module, load_module, logical_type, verify_module
from flagmega.ir.bufferization.leaves import buffer_leaves
from flagmega.ir.core.graph_walk import function_nodes, reachable_functions
from flagmega.ir.schemas.pinned_readonly import PinnedReadonlyPlan, extract_pinned_readonly_plan
from flagmega.ir.schemas.shape_bucket import (
    BINDING_KEY,
    DECLARATION_KEY,
    DECLARATION_SCHEMA_V2,
    ShapeBucketSpec,
)
from flagmega.ir.types.chip_sharding import ChipShardingSignature
from flagmega.ir.types.dim_expr import dim_variable_bounds, iter_dim_vars
from flagmega.options import CompileOptions
from flagmega.passes import (
    FunctionalPass,
    PassManager,
)
from flagmega.passes.core.bucket_readonly import share_bucket_readonly
from flagmega.passes.core.shape_bucket import (
    bind_shape_buckets,
    module_dimension_symbols,
    refine_shape_bucket,
    shape_bucket_declaration,
    shape_bucket_segments,
    shape_bucket_specs,
)
from flagmega.passes.distributed.pass_driver import extract_constant_chip_sbps
from flagmega.passes.distributed.search.proposal_analysis import PROPOSAL_ANALYSIS
from flagmega.rules import DataflowRewriter
from flagmega.rules.neutral.algebraic.fold_singleton_gather import fold_singleton_gather_rule
from flagmega.selection import SelectionPlan, apply_plan


def _compile_entry(module: IRModule) -> IRModule:
    if not module.metadata.get("model_entries") or module.stage not in {"imported", "canonical"}:
        return module
    functions = reachable_functions(module)
    required = {node.id for function in functions for node in function_nodes(module, function)}
    return replace(module, functions=functions, nodes=tuple(node for node in module.nodes if node.id in required))


def _profile_entry(module: IRModule) -> IRModule:
    declaration = shape_bucket_declaration(module)
    if (declaration is not None and declaration["enable"] and declaration["schema"] == DECLARATION_SCHEMA_V2
            and BINDING_KEY not in module.metadata and module.stage in {"imported", "canonical"}):
        return refine_shape_bucket(module)
    return module


@dataclass(frozen=True)
class CompileResult:
    module: IRModule
    reports: tuple[StageReport, ...]
    checkpoint: Path | None = None
    diagnostics: DiagnosticSession | None = None


@dataclass(frozen=True)
class CompiledBucket:
    spec: ShapeBucketSpec
    result: CompileResult

    @property
    def module(self) -> IRModule:
        return self.result.module


@dataclass(frozen=True)
class MultiBucketCompileResult:
    buckets: tuple[CompiledBucket, ...]
    declaration: Mapping[str, object] | None
    anchor_bucket_id: str
    locked_constant_chip_sbps: Mapping[str, ChipShardingSignature] | None
    pinned_readonly_plan: PinnedReadonlyPlan | None
    source_module: IRModule

    @property
    def anchor(self) -> CompiledBucket:
        return next(bucket for bucket in self.buckets if bucket.spec.id == self.anchor_bucket_id)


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
        module = self._select_shape_bucket_segment(_compile_entry(module))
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
        is_v2 = declaration["schema"] == DECLARATION_SCHEMA_V2
        count = len(shape_bucket_specs(declaration) if is_v2 else shape_bucket_segments(declaration))
        if index >= count:
            raise StageError(
                f"shape_bucket_segment {index} is outside the declared range "
                f"0..{count - 1}.")
        binding = module.metadata.get(BINDING_KEY)
        if binding is not None and int(binding["segment"]) != index:
            raise StageError(
                f"Module is already specialized to shape-bucket segment "
                f"{binding['segment']}; it cannot be re-specialized to {index}.",
                stage=module.stage)
        selector_key = "bucket" if is_v2 else "segment"
        selected = {**module.metadata[DECLARATION_KEY], selector_key: index}
        return replace(module, metadata={**module.metadata, DECLARATION_KEY: selected})

    def compile(
        self, module: IRModule, *, stop_after: str | None = None,
        on_boundary: Callable[[IRModule], None] | None = None,
    ) -> CompileResult:
        return self._compile(module, stop_after=stop_after, on_boundary=on_boundary)

    def compile_buckets(
        self, module: IRModule, *, buckets: Sequence[int | str] | None = None,
        stop_after: str | None = None,
        share_readonly: bool = True,
        on_boundary: Callable[[IRModule], None] | None = None,
    ) -> MultiBucketCompileResult:
        """Compile interval variants, sharing the anchor layout by default."""

        if not share_readonly and stop_after is None:
            raise StageError("Executable buckets require a shared readonly layout.", stage=module.stage)
        verify_module(module)
        module = _compile_entry(module)
        declaration = shape_bucket_declaration(module)
        is_interval = declaration and declaration["enable"] and declaration["schema"] == DECLARATION_SCHEMA_V2
        if not is_interval:
            if buckets is not None:
                raise StageError(
                    "Bucket selection requires an enabled shape-bucket/v2 declaration.", stage=module.stage,
                )
            result = self.compile(module, stop_after=stop_after, on_boundary=on_boundary)
            entry = result.module.function_map[result.module.entry]
            bounds = dim_variable_bounds(
                variable
                for value in (*entry.parameters, *entry.outputs)
                for _, leaf, _ in buffer_leaves(value, result.module.node_map[value].type)
                for axis in logical_type(leaf).shape
                for variable in iter_dim_vars(axis)
            )
            spec = ShapeBucketSpec(0, "default", bounds, {})
            pinned = extract_pinned_readonly_plan(result.module) if "buffer_plan" in result.module.metadata else None
            return MultiBucketCompileResult(
                (CompiledBucket(spec, result),), declaration, spec.id, None, pinned, module,
            )

        specs = self._requested_buckets(module, shape_bucket_specs(declaration), buckets)
        if len(specs) > 1 and (
            BINDING_KEY in module.metadata or module.stage not in {"imported", "canonical", "shape_buckets_bound"}
        ):
            raise StageError(
                "Multi-bucket fan-out requires a symbolic checkpoint before bucket-specific decomposition.",
                stage=module.stage,
            )
        anchor = max(specs, key=lambda spec: (
            not spec.is_static_point, sum(high for _, high in spec.ranges.values()), spec.index,
        ))
        split_fusions = (
            len(specs) > 1 and stop_after is None
            and self.options.codegen_backend in (None, "triton")
            and (
                (self.options.target == "nvidia-sm120" and module.metadata.get("fp32_residual_fusions") is True)
                or (self.options.target in ("iluvatar-bi-v150", "iluvatar-mr100")
                    and module.metadata.get("numerical_contract") == g32_decode.REFERENCE)
            )
            and any(spec.id == "prefill" and not spec.is_static_point for spec in specs)
        )
        target_specializes_buckets = bool(
            len(specs) > 1 and stop_after is None
            and getattr(self.host.create_session(self.options, module=module).target,
                        "specializes_buckets_before_fusion", False)
        )
        if split_fusions or target_specializes_buckets:
            return self._compile_specialized_buckets(module, declaration, specs, anchor, on_boundary)
        packed = None
        if len(specs) > 1 and stop_after is None:
            symbolic = replace(module, metadata={
                **module.metadata, DECLARATION_KEY: {**declaration, "enable": False}, "pinned_readonly": True,
            })
            packed = self._compile(symbolic, stop_after="packed", on_boundary=on_boundary).module
        compiled = {}
        locks = pinned = None
        for spec in (anchor, *(spec for spec in specs if spec != anchor)):
            selected = {**declaration, "bucket": spec.id}
            prefix = module if packed is None else packed
            refined = refine_shape_bucket(replace(prefix, metadata={**prefix.metadata, DECLARATION_KEY: selected}))
            if prefix is packed and spec.is_static_point:
                refined = DataflowRewriter((fold_singleton_gather_rule(),)).rewrite(refined)
            work_dir = self.options.work_dir
            options = replace(self.options, work_dir=None if work_dir is None else work_dir / f"bucket-{spec.index}",
                              shape_bucket_segment=None)
            compiler = type(self)(options, host=self.host)
            constants = None

            def capture_distribution(boundary, *, observe=spec == anchor):
                nonlocal constants
                if observe and on_boundary is not None:
                    on_boundary(boundary)
                if share_readonly and boundary.stage == "distributed":
                    constants = extract_constant_chip_sbps(boundary)

            result = compiler._compile(
                refined, stop_after=stop_after, on_boundary=capture_distribution,
                locked_constant_chip_sbps=locks, pinned_readonly_plan=pinned, preserve_sharded_views=True,
            )
            if share_readonly:
                readonly = (extract_pinned_readonly_plan(result.module)
                            if "buffer_plan" in result.module.metadata else None)
                if spec == anchor:
                    locks, pinned = constants, readonly
                else:
                    if constants != locks:
                        raise IRVerificationError(
                            "Bucket constant chip sharding differs from the anchor.", stage=result.module.stage,
                        )
                    if pinned is not None:
                        pinned.verify_matches(readonly, stage=result.module.stage)
            compiled[spec.id] = CompiledBucket(spec, result)
        return MultiBucketCompileResult(
            tuple(compiled[spec.id] for spec in specs), declaration, anchor.id, locks, pinned, module,
        )

    def _compile_specialized_buckets(self, module, declaration, specs, anchor, on_boundary):
        # Specialize before graph fusion. Static decode and interval prefill
        # choose different fusions, then share one readonly layout.
        stages = []
        for spec in specs:
            selected = {**declaration, "bucket": spec.id}
            refined = refine_shape_bucket(replace(module, metadata={**module.metadata, DECLARATION_KEY: selected}))
            work_dir = self.options.work_dir
            options = replace(self.options, work_dir=None if work_dir is None else work_dir / f"bucket-{spec.index}",
                              shape_bucket_segment=None)
            compiler = type(self)(options, host=self.host)
            observe = on_boundary if spec == anchor else None
            result = compiler._compile(refined, stop_after="memory_placed_tir", on_boundary=observe,
                                       preserve_sharded_views=True)
            stages.append((spec, compiler, observe, result))
        shared = share_bucket_readonly(tuple(result.module for _, _, _, result in stages))
        buckets = []
        pinned = None
        for (spec, compiler, observe, first), current in zip(stages, shared, strict=True):
            if self.options.target in ("iluvatar-bi-v150", "iluvatar-mr100"):
                current = replace(current, metadata={**current.metadata, "shared_bucket_readonly": True})
            result = compiler._compile(current, stop_after=None, on_boundary=observe, pinned_readonly_plan=pinned)
            if pinned is None:
                pinned = extract_pinned_readonly_plan(result.module)
            buckets.append(CompiledBucket(spec, replace(result, reports=(*first.reports, *result.reports))))
        return MultiBucketCompileResult(tuple(buckets), declaration, anchor.id, None, pinned, module)

    def _requested_buckets(self, module, specs, buckets):
        if buckets is None and self.options.shape_bucket_segment is not None:
            buckets = (self.options.shape_bucket_segment,)
        if buckets is None:
            return specs
        by_selector = {key: spec for spec in specs for key in (spec.id, spec.index)}
        chosen = set()
        for selector in buckets:
            if type(selector) not in (str, int) or selector not in by_selector:
                raise StageError(f"Unknown shape bucket {selector!r}.", stage=module.stage)
            chosen.add(by_selector[selector].id)
        if not chosen:
            raise StageError("Select at least one shape bucket.", stage=module.stage)
        return tuple(spec for spec in specs if spec.id in chosen)

    def _compile(
        self, module, *, stop_after, on_boundary, locked_constant_chip_sbps=None, pinned_readonly_plan=None,
        preserve_sharded_views=False,
    ) -> CompileResult:
        stage_options = {}
        if preserve_sharded_views:
            stage_options["freeze-constants"] = {"preserve_sharded_views": True}
        if locked_constant_chip_sbps is not None:
            distribution = {"locked_constant_chip_sbps": locked_constant_chip_sbps}
            stage_options.update({"propose-distribution": distribution, "auto-distributed": distribution})
        if pinned_readonly_plan is not None:
            stage_options["bufferize"] = {"pinned_readonly_plan": pinned_readonly_plan}
        verify_module(module)
        self._verify_bufferize_level(module)
        module = self._select_shape_bucket_segment(_compile_entry(module))
        session = self.host.create_session(self.options, module=_profile_entry(module))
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
                members, session, pass_manager, stop_stages, current.stage, stage_options,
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

    def _schedule_pipeline_members(self, members, session, pass_manager, stop_stages, simulated_stage, stage_options):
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
                        transform_options=stage_options.get(selected_stage.name),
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
