# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Schedule typed pipeline stages and nested producer and consumer events."""

from __future__ import annotations

import keyword
from collections.abc import Callable, Mapping

from flagmega.abi.memory.descriptor_resources import DescriptorResources
from flagmega.abi.memory.function_pool_abi import ROW_INDEX, function_pool_actuals, function_pool_aliases
from flagmega.abi.programs.pipeline_function_abi import descriptor_requests, instantiate_resources
from flagmega.codegen.triton.programs.function_call import emit_function_call_arguments
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    KernelEventFactory as KernelEventFactory,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    PipelineTransferEmitter as PipelineTransferEmitter,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _append_deferred_releases as _append_deferred_releases,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _collect_trip_closes as _collect_trip_closes,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _Context as _Context,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _execution_shared_buffers as _execution_shared_buffers,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _handoff_index as _handoff_index,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _identifier as _identifier,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _join_arguments as _join_arguments,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _post_loop_closes as _post_loop_closes,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _split_drains as _split_drains,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _stage_commits_per_trip as _stage_commits_per_trip,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _static_bound as _static_bound,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _substitute as _substitute,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _top_level_region as _top_level_region,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _trip_count as _trip_count,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _triton_dtype as _triton_dtype,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _wrap_around_priming as _wrap_around_priming,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    function_call_storage_roots as function_call_storage_roots,
)
from flagmega.errors import (
    CodegenError,
    IRSchemaError,
)
from flagmega.ir import (
    Barrier,
    For,
    IRModule,
    KernelInvoke,
    PipelineDrain,
    PipelineHandoff,
    PipelineStage,
    PrimFunctionCall,
    ProducerConsumerRegion,
    Sequential,
    kernel_dispatch_of,
    synchronization_scope_name,
    verify_buffer_plan,
)


class _PipelineSourceBuilder(PipelineTransferEmitter):
    def __init__(
        self,
        module: IRModule,
        bindings: Mapping[str, Mapping[str, object]],
        encoded_calls: Mapping[str, list[dict[str, object]]],
        kernel_event_factory: KernelEventFactory,
        function_builder: Callable,
        descriptor_instantiator: Callable,
        pool_abis: Mapping[str, Mapping] | None = None,
        has_offset_tables: bool = False,
    ) -> None:
        self.module = module
        self.bindings = bindings
        self.encoded_calls = encoded_calls
        self.kernel_event_factory = kernel_event_factory
        self.function_builder = function_builder
        self.descriptor_instantiator = descriptor_instantiator
        self.pool_abis = {} if pool_abis is None else pool_abis
        self.has_offset_tables = has_offset_tables
        self.descriptor_specs = DescriptorResources()
        self.function_instances: dict[tuple[str, ...], dict[str, object]] = {}
        self.drained_stage_ids: set[str] = set()
        self.stages: list[dict[str, object]] = []
        self.stage_by_key: dict[tuple[str, ...], dict[str, object]] = {}
        self.logical_stage_leaves: dict[tuple[str, ...], tuple[str, ...]] = {}
        self.handoffs: list[dict[str, object]] = []
        self.in_loop = False
        self.loop_variable = None
        self.loop_trips = 0
        # True when this function itself receives a bank row index to forward.
        self.row_index_formal = False
        self._deferred_drains: dict[str, list[dict[str, object]]] = {}
        self.handoff_by_key: dict[tuple[str, ...], dict[str, object]] = {}
        self.event_cache: dict[tuple[str, ...], dict[str, object]] = {}
        self.consumer_events: list[dict[str, object]] = []
        self.producer_events: list[dict[str, object]] = []
        self.auxiliary_events: list[dict[str, object]] = []
        self.auxiliary_event_keys: set[tuple[str, ...]] = set()
        self.incoming_readiness = None
        self.incoming_readiness_uses = 0
        self.host_scope = False

    def build(
        self, region: ProducerConsumerRegion | Sequential, context: _Context
    ) -> dict[str, object]:
        self._visit_body(
            region.consume_body if isinstance(region, ProducerConsumerRegion) else region, "consumer", context,
            (context.function_name,), self.consumer_events,
        )
        if isinstance(region, ProducerConsumerRegion):
            self._visit_body(
                region.produce_body, "producer", context,
                (context.function_name,), self.producer_events,
            )
        if isinstance(region, ProducerConsumerRegion) and not self.stages:
            raise CodegenError(
                f"Pipeline entry @{context.function_name} has no leaf transfer stage."
            )
        if self.incoming_readiness is not None and self.incoming_readiness_uses != 1:
            raise CodegenError("Imported readiness must be consumed once at its typed mutable transfer.")
        # A wrap-around wait guards the arena bytes this body's own later
        # stages refill, so its release belongs after them, not next to the
        # wait.  Each role body is appended to independently because the
        # handoff is rendered in whichever body contains it.
        self.producer_events = _append_deferred_releases(self.producer_events)
        self.auxiliary_events = _append_deferred_releases(self.auxiliary_events)
        self._resolve_drains(self.consumer_events)
        self._resolve_drains(self.producer_events)
        self._resolve_drains(self.auxiliary_events)
        # When the caller repeats this function once per loop trip, its pipe
        # streams close in the caller after the final trip; a drain cannot
        # precede that close from inside this body, so defer it upward.
        if self.in_loop:
            # Every drain follows its stream's close out of the loop: one
            # pipe instance serves all trips, so the close is after the loop
            # and `tle.pipe.drain` needs it in the same async task.  Arena
            # hazards that need per-trip waiting are handoffs instead.
            self.producer_events, producer_drains = _split_drains(
                self.producer_events
            )
            self.consumer_events, consumer_drains = _split_drains(
                self.consumer_events
            )
            self.auxiliary_events, auxiliary_drains = _split_drains(
                self.auxiliary_events
            )
            self._deferred_drains = {
                "producer": producer_drains,
                "consumer": consumer_drains,
                "auxiliary": auxiliary_drains,
            }
        producer_warps = {int(value["producer_warps"]) for value in self.stages}
        producer_registers = {
            int(value["producer_registers"]) for value in self.stages
        }
        if len(producer_warps) > 1 or len(producer_registers) > 1:
            raise CodegenError(
                "One producer task cannot combine stages with different worker "
                "warp/register contracts."
            )
        auxiliary_stages = [
            value for value in self.stages
            if value["auxiliary_consumer"] is not None
        ]
        auxiliary_warps = {
            int(value["auxiliary_consumer"]["warps"])
            for value in auxiliary_stages
        }
        auxiliary_registers = {
            int(value["auxiliary_consumer"]["registers"])
            for value in auxiliary_stages
        }
        if (
            len(auxiliary_warps) > 1
            or len(auxiliary_registers) > 1
        ):
            raise CodegenError(
                "One auxiliary consumer task cannot combine stages with "
                "different warp/register contracts."
            )
        shared_arena_required_nbytes = max((
            int(workspace["offset_bytes"]) + int(workspace["nbytes"])
            for stage in self.stages
            for workspace in stage["workspaces"]
        ), default=0)
        shared_arena_alignment_bytes = max((
            max(int(workspace["alignment_bytes"]),
                int(workspace["allocation_alignment_bytes"]))
            for stage in self.stages
            for workspace in stage["workspaces"]
        ), default=16)
        shared_arena_nbytes = 0
        if shared_arena_required_nbytes:
            shared_space = next(
                value for value in verify_buffer_plan(self.module).memory_spaces
                if value.name == "shared"
            )
            try:
                shared_arena_nbytes = shared_space.allocation_bytes(
                    shared_arena_required_nbytes
                )
            except IRSchemaError as error:
                raise CodegenError(
                    "Triton Shared arena allocation violates the target "
                    f"memory-space contract: {error}"
                ) from error
        return {
            "schema": "flagmega.triton-pipeline-source-schedule/v3",
            "drained_stage_ids": tuple(sorted(self.drained_stage_ids)),
            "stages": self.stages,
            "handoffs": self.handoffs,
            "consumer_events": self.consumer_events,
            "producer_events": self.producer_events,
            "auxiliary_events": self.auxiliary_events,
            # Writers whose stream stays open across loop trips; the caller
            # closes each once after the final trip.
            "trip_scoped_drains": self._deferred_drains,
            "trip_scoped_closes": [
                *_post_loop_closes(self.producer_events, 1),
                *(
                    close
                    for event in self.producer_events
                    for close in (event.get("trip_scoped_closes") or ())
                ),
            ],
            "consumer_endpoints": [
                *(
                    str(channel["reader_name"])
                    for stage in self.stages
                    for channel in stage["channels"]
                ),
                *(
                    str(workspace["variable"])
                    for stage in self.stages
                    for workspace in stage["consumer_workspaces"]
                ),
                *(
                    str(endpoint)
                    for stage in self.stages
                    if stage["auxiliary_consumer"] is not None
                    for endpoint in stage["auxiliary_consumer"][
                        "primary_endpoints"
                    ]
                ),
                *(
                    str(value["writer_name"])
                    for value in self.handoffs
                    if value["semantic"]
                ),
            ],
            "producer_endpoints": [
                *(
                    str(channel["writer_name"])
                    for stage in self.stages
                    for channel in stage["channels"]
                ),
                *(
                    str(value["reader_name"])
                    for value in self.handoffs
                    if value["semantic"]
                ),
                *(('_flagmega_incoming_source_reader',) if self.incoming_readiness is not None else ()),
            ],
            "auxiliary_endpoints": [
                str(endpoint)
                for stage in self.stages
                if stage["auxiliary_consumer"] is not None
                for endpoint in stage["auxiliary_consumer"]["endpoints"]
            ],
            "shared_arena_nbytes": shared_arena_nbytes,
            "shared_arena_alignment_bytes": shared_arena_alignment_bytes,
            "shared_arena_required_nbytes": shared_arena_required_nbytes,
            "producer_warps": producer_warps.pop() if producer_warps else None,
            "producer_registers": producer_registers.pop() if producer_registers else None,
            "auxiliary_consumer_warps": (
                None if not auxiliary_warps else auxiliary_warps.pop()
            ),
            "auxiliary_consumer_registers": (
                None if not auxiliary_registers else auxiliary_registers.pop()
            ),
        }

    def _visit_body(
        self,
        body: Sequential,
        role: str,
        context: _Context,
        region_path: tuple[str, ...],
        output: list[dict[str, object]],
    ) -> None:
        for statement in body.fields:
            if isinstance(statement, Sequential):
                self._visit_body(statement, role, context, region_path, output)
                continue
            if isinstance(statement, For):
                self._visit_loop(context, statement, role, region_path, output)
                continue
            if isinstance(statement, Barrier):
                # A producer partition reads global arenas the consumer wrote,
                # and the transfer pipe orders only the shared-memory slots it
                # hands over.  LowerTransferPipelineRegions keeps the hazard's
                # barrier in both bodies for that reason, so both roles emit
                # it rather than the consumer alone.
                output.append({
                    "kind": "barrier",
                    "scope": synchronization_scope_name(statement.scope),
                    "axis_group_axes": tuple(statement.axis_group_axes),
                    "after": tuple(statement.after),
                    "before": statement.before,
                    "hazards": tuple(statement.hazards),
                    "ranges": tuple(value.to_data() for value in statement.ranges),
                })
                continue
            if isinstance(statement, PipelineHandoff):
                handoff = self._handoff(
                    (*region_path, statement.handoff_id),
                    wrap_around=bool(statement.wrap_around),
                )
                output.append({
                    "kind": "handoff",
                    "handoff_id": statement.handoff_id,
                    "endpoint": handoff[
                        "writer_name" if role == "consumer" else "reader_name"
                    ],
                    "action": "commit" if role == "consumer" else "wait",
                    # A reusable slot must be released after it is consumed,
                    # or the next iteration's commit waits on a full pipe. A
                    # one-shot slot is never reused and needs no release.
                    #
                    # A wrap-around handoff is the exception: it guards the
                    # arena bytes the stages after it are about to refill, so
                    # releasing here -- immediately after the wait -- would
                    # let the next trip's commit proceed before those stages
                    # have run.  Its release is deferred to the end of the
                    # body instead, which is where the guarded work finishes.
                    "release": (bool(handoff.get("repeated")) or self.in_loop)
                               and role != "consumer"
                               and not statement.wrap_around,
                    # Deferred release for the wrap-around case above.
                    "deferred_release": (
                        bool(statement.wrap_around) and role != "consumer"
                    ),
                    # phase = (iter // capacity) % 2, so a reusable slot must
                    # advance its index with the loop or the next iteration
                    # waits on a phase the pipe has already passed.  The pipe
                    # indexes slots with i32 while a loop variable is i64.
                    #
                    # A wrap-around edge spans the trip boundary.  Its wait
                    # sits at the producer's head and its commit at the
                    # consumer's tail, so trip i's producer must be released
                    # by trip i-1's consumer: the consumer runs one index
                    # ahead, and a priming commit before the loop supplies
                    # index 0 for the first trip.  Using one index on both
                    # sides would make trip i wait on its own later commit.
                    "index": _handoff_index(
                        self.loop_variable,
                        ahead=bool(statement.wrap_around) and role == "consumer",
                    ),
                    # The enclosing loop reads this to emit the priming
                    # commit the first trip's wait depends on.
                    "wrap_around": bool(statement.wrap_around),
                    # The writer side of a reusable slot must acquire before
                    # committing, or a later trip's commit overruns a slot the
                    # reader has not released yet.
                    "acquire": (bool(handoff.get("repeated")) or self.in_loop)
                               and role == "consumer",
                })
                continue
            if isinstance(statement, PipelineDrain):
                output.append({
                    "kind": "drain",
                    "logical_stage": (*region_path, statement.stage_id),
                    "role": role,
                    "arena_reuse": bool(statement.arena_reuse),
                })
                if role == "consumer":
                    self.auxiliary_events.append({
                        "kind": "drain",
                        "logical_stage": (*region_path, statement.stage_id),
                        "role": "auxiliary",
                        "arena_reuse": bool(statement.arena_reuse),
                    })
                continue
            if isinstance(statement, PipelineStage):
                self._visit_pipeline_stage(role, statement, output, context, region_path)
                continue
            if isinstance(statement, (PrimFunctionCall, KernelInvoke)):
                if role != "consumer":
                    raise CodegenError(
                        "A pipeline producer body may contain calls only through "
                        "PipelineStage."
                    )
                self._visit_call(statement, role, context, output, staged=False)
                continue
            raise CodegenError(
                f"Pipeline source generation does not support "
                f"{type(statement).__name__} in @{context.function_name}; lower "
                "structured task control flow to explicit source-schedule nodes."
            )

    def _visit_loop(self, context, statement, role, region_path, output):
        # A structured loop keeps its body as one region: emit the body
        # once, nested inside a loop event, so the generated source
        # repeats it per iteration instead of unrolling the schedule.
        # The region marker's own body is empty: the loop's calls live
        # in the body function's ExecutionFunction. Visit that body so
        # the generated loop actually executes one iteration's work.
        from .loop_carry import loop_copy
        buffers = self.bindings[context.function_name]['call_abi'].get('loop_buffers', {})
        def copies(source_field, result_field, statement=statement, buffers=buffers):
            events = []
            for carry in statement.carry_bindings:
                event = loop_copy(buffers[getattr(carry,source_field)], buffers[getattr(carry,result_field)])
                for key in ('source','source_offset','result','result_offset','active','writer_active','value'):
                    if isinstance(event.get(key),str):
                        event[key] = _substitute(event[key], context.actual_by_formal)
                events.append(event)
            return events
        carry_barrier = {'kind':'barrier','scope':synchronization_scope_name(statement.carry_scope),
                         'axis_group_axes':(), 'loop_carry':True}
        carry_prologue = [*copies('initial','current'), carry_barrier] if statement.carry_bindings else []
        nested: list[dict[str, object]] = []
        outer_in_loop = self.in_loop
        outer_loop_variable = self.loop_variable
        outer_loop_trips = self.loop_trips
        self.in_loop = True
        self.loop_variable = statement.loop_var.name
        self.loop_trips = _trip_count(
            _static_bound(statement.domain.start),
            _static_bound(statement.domain.stop),
            _static_bound(statement.domain.step),
        )
        region_body = statement.body
        if statement.body_function and not getattr(region_body, "fields", ()):
            callee = self.module.execution_function_map.get(statement.body_function)
            if callee is None:
                raise CodegenError(
                    "A structured loop references unmaterialized "
                    f"@{statement.body_function}."
                )
            region = _top_level_region(callee.body, callee.name) or callee.body
            if isinstance(region, ProducerConsumerRegion):
                # The body's own producer side belongs to its transfer
                # pipeline, which this loop does not re-establish.
                raise CodegenError(
                    f"Structured loop body @{callee.name} owns a transfer "
                    "pipeline; lower it to a callable region first."
                )
            region_body = region
        try:
            self._visit_body(
                region_body, role, context,
                (*region_path, statement.loop_var.name), nested,
            )
        finally:
            self.in_loop = outer_in_loop
            self.loop_variable = outer_loop_variable
            self.loop_trips = outer_loop_trips
        if statement.carry_bindings:
            nested.append(carry_barrier)
            nested.extend(copies('yielded','staging'))
            nested.append(carry_barrier)
            nested.extend(copies('staging','current'))
            nested.append(carry_barrier)
        # A trip-scoped stream closes once after the final trip, and
        # `tle.pipe.drain` requires that close to precede it in the
        # same async task, so the matching drain moves out with it.
        trips = _trip_count(
            _static_bound(statement.domain.start),
            _static_bound(statement.domain.stop),
            _static_bound(statement.domain.step),
        )
        hoisted = (
            _collect_trip_closes(nested, trips)
            if role == "producer" else []
        )
        nested, hoisted_drains = _split_drains(nested)
        for event in nested:
            hoisted_drains.extend(event.get("trip_scoped_drains") or ())
        # A wrap-around handoff orders each trip's producer against
        # the previous trip's consumer.  The first trip has no
        # previous one, so prime the slot here: without it the loop
        # cannot start, and with it every trip waits on a commit
        # that has already happened.  The handoff may belong to a
        # callee, which instantiates it into this schedule, so the
        # instantiated registry is what names the endpoints.
        if role == "consumer":
            output.extend(_wrap_around_priming(self.handoffs))

        output.append({
            "kind": "loop",
            "loop_var": statement.loop_var.name,
            # The manifest is JSON, so publish plain bounds rather
            # than DimConst objects.
            "start": _static_bound(statement.domain.start),
            "stop": _static_bound(statement.domain.stop),
            "step": _static_bound(statement.domain.step),
            "body_function": statement.body_function,
            "iter_args": tuple(value.name for value in statement.iter_args),
            "yield_values": tuple(value.name for value in statement.yield_values),
            "events": nested,
            **({'prologue_events':carry_prologue,
                'epilogue_events':[*copies('current','result'),carry_barrier]}
               if statement.carry_bindings else {}),
        })
        # The loop ran every trip's acquire/commit on one pipe
        # instance, so each trip-scoped writer closes exactly once,
        # after the final trip, at the iteration the stream reached.
        output.extend(hoisted)
        output.extend(hoisted_drains)

    def _visit_pipeline_stage(self, role, statement, output, context, region_path):
        if (role == "producer" and self.incoming_readiness is not None
                and statement.operation.call_id == self.incoming_readiness.before_call_id):
            output.append({
                "kind": "handoff", "endpoint": "_flagmega_incoming_source_reader",
                "action": "wait", "release": False, "deferred_release": False,
                "index": "0", "wrap_around": False, "acquire": False,
            })
            self.incoming_readiness_uses += 1
        before = len(self.stages)
        before_events = len(output)
        self._visit_stage(
            statement, role, context, region_path, output
        )
        key = (*region_path, statement.stage_id)
        if role == "consumer":
            leaves = tuple(
                str(value["id"]) for value in self.stages[before:]
            )
            if not leaves:
                # A nested stage may reference leaf stages already
                # registered by an equivalent path only in malformed IR.
                raise CodegenError(
                    f"Pipeline stage {statement.stage_id!r} produced no "
                    "leaf transfer stages."
                )
            # A nested pipeline function exports only pipe endpoints
            # whose lifetimes remain open at its boundary. Drains in
            # the callee have already consumed their endpoints and
            # must not be repeated when the caller drains the
            # enclosing PipelineStage. This matches nncase's
            # PipelineDeviceFunctionInterface residual drain ABI.
            internally_drained: set[str] = set()
            for event in output[before_events:]:
                internally_drained.update(event.get("drained_stages", ()))
                if event["kind"] != "drain":
                    continue
                inner_key = tuple(
                    str(value) for value in event["logical_stage"]
                )
                try:
                    internally_drained.update(
                        self.logical_stage_leaves[inner_key]
                    )
                except KeyError as error:
                    raise CodegenError(
                        "Nested pipeline drain references an unknown "
                        f"logical stage {inner_key}."
                    ) from error
            self.logical_stage_leaves[key] = tuple(
                leaf for leaf in leaves
                if leaf not in internally_drained
            )

    def _visit_stage(
        self,
        stage: PipelineStage,
        role: str,
        context: _Context,
        region_path: tuple[str, ...],
        output: list[dict[str, object]],
    ) -> None:
        operation = stage.operation
        if not isinstance(operation, (PrimFunctionCall, KernelInvoke)):
            raise CodegenError(
                "Entry pipeline source generation expects materialized "
                "PrimFunctionCall stages."
            )
        incoming_reader = None
        if stage.source_readiness is not None:
            if self.in_loop:
                raise CodegenError("Imported readiness does not support repeated call epochs.")
            incoming_reader = self._handoff(
                (*region_path, stage.source_readiness.handoff_id))["reader_name"]
        self._visit_call(operation, role, context, output, staged=True,
                         source_readiness=stage.source_readiness, incoming_reader=incoming_reader)

    @staticmethod
    def _static_bound(value):
        return _static_bound(value)

    def _visit_call(
        self,
        call: PrimFunctionCall,
        role: str,
        context: _Context,
        output: list[dict[str, object]],
        *,
        staged: bool,
        source_readiness=None,
        incoming_reader=None,
    ) -> None:
        primitive = self.module.kernel_callable_map.get(call.callee)
        if primitive is not None:
            return self._visit_primitive_call(primitive, call, role, staged, source_readiness, output, context)

        execution = self.module.execution_function_map.get(call.callee)
        if execution is None:
            raise CodegenError(
                f"Pipeline call {call.call_id!r} references unknown @{call.callee}."
            )
        nested = self._nested_context(context, call, execution.name)
        region = _top_level_region(execution.body, execution.name)
        if not self.host_scope and staged != (region is not None):
            raise CodegenError(
                f"Call {call.call_id!r} PipelineStage placement differs from "
                f"ExecutionFunction @{execution.name}."
            )
        key = (*context.call_path, call.call_id)
        instance = self.function_instances.get(key)
        definition = self.function_builder(execution.name, self.in_loop, source_readiness)
        if instance is None:
            if self.host_scope:
                if role != 'consumer' or staged or source_readiness is not None:
                    raise CodegenError('A host call cannot transport CTA pipeline state.')
                resources, names = {'stages': [], 'handoffs': []}, {}
            else:
                resources, names = instantiate_resources(
                    definition["schedule"], nested.shared_by_name,
                    f"_flagmega_{_identifier('__'.join(key))}",
                )
            if source_readiness is not None:
                if not incoming_reader:
                    raise CodegenError("An imported readiness formal lacks a caller reader endpoint.")
                names['_flagmega_incoming_source_reader'] = incoming_reader
            self.stages.extend(resources["stages"])
            # A callee invoked from a structured loop performs its handoffs
            # once per iteration, so their slots must be reusable.
            self.handoffs.extend(
                {**value, "repeated": True} if self.in_loop else value
                for value in resources["handoffs"]
            )
            descriptor_binding_start = len(self.descriptor_specs.argument_bindings)
            descriptors = self.descriptor_instantiator(
                {"host_tensor_descriptor_requests": descriptor_requests(
                    definition["host_tensor_descriptor_specs"])},
                nested.storage_roots, self.descriptor_specs, key,
            )
            actuals = [
                nested.actual_by_formal[str(formal)]
                for formal in self.bindings[execution.name]["signature"]
                if formal not in function_pool_aliases(self.pool_abis.get(execution.name))
            ]
            pool_actuals = function_pool_actuals(
                self.bindings[context.function_name], call, self.pool_abis.get(execution.name),
                context.actual_by_formal, has_tables=self.has_offset_tables,
                # Inside a counted loop the callee's bank row is the trip.
                # A function between the loop and the bank user receives the
                # index as its own formal and forwards it unchanged.
                row_index=self.loop_variable or (
                    ROW_INDEX if self.row_index_formal else None
                ),
            )
            instance = {
                "names": names,
                "arguments": [*actuals, *descriptors, *pool_actuals],
                "descriptor_argument_bindings": dict(
                    zip(
                        definition["host_tensor_descriptor_specs"].parameters(),
                        self.descriptor_specs.argument_bindings[descriptor_binding_start:],
                        strict=True,
                    )
                ),
                "drained_stages": ()
                if self.host_scope
                else tuple(names[value] for value in definition["schedule"]["drained_stage_ids"]),
            }
            self.function_instances[key] = instance
            self.drained_stage_ids.update(instance["drained_stages"])
            if not self.host_scope and definition["schedule"]["auxiliary_events"]:
                self.auxiliary_events.append(self._function_event(call, definition, instance, "auxiliary"))
        if self.host_scope:
            arguments = tuple(instance["arguments"])
            output.append(
                {
                    "kind": "function_call",
                    "call": call.call_id,
                    "callee": call.callee,
                    "symbol": definition["symbol"],
                    "arguments": ", ".join(arguments),
                    "argument_expressions": arguments,
                    "descriptor_argument_bindings": instance["descriptor_argument_bindings"],
                    "endpoint_bindings": {},
                    "drained_stages": (),
                    "barrier_before": False,
                    "host_invocation": True,
                }
            )
        else:
            output.append(self._function_event(call, definition, instance, role))

    def _visit_primitive_call(self, primitive, call, role, staged, source_readiness, output, context):
        dispatch = kernel_dispatch_of(primitive)
        if dispatch is None:
            raise CodegenError(
                f"Pipeline call {call.call_id!r} references general TIR "
                f"PrimFunction @{call.callee}; only a selected kernel ABI is supported."
            )
        is_pipeline = (
            dispatch.microkernel is not None
            and dispatch.microkernel.transfer_pipeline is not None
        )
        if self.host_scope:
            if role != 'consumer' or staged or source_readiness is not None:
                raise CodegenError('A host invocation cannot carry native pipeline endpoints.')
            output.append(self._kernel_event(context, call))
            return
        if staged != is_pipeline:
            raise CodegenError(
                f"Pipeline role structure for call {call.call_id!r} differs "
                "from its selected transfer contract."
            )
        event = self._kernel_event(context, call)
        if not is_pipeline:
            output.append(event)
            return
        stage_plan = self._leaf_stage(context, call, event)
        endpoints = [
            str(channel[
                "reader_name" if role == "consumer" else "writer_name"
            ])
            for channel in stage_plan["channels"]
        ]
        if role == "consumer":
            endpoints.extend(
                str(workspace["variable"])
                for workspace in stage_plan["consumer_workspaces"]
            )
            auxiliary = stage_plan["auxiliary_consumer"]
            if auxiliary is not None:
                endpoints.extend(
                    str(value) for value in auxiliary["primary_endpoints"]
                )
        expected = tuple(event[f"pipeline_{role}_parameters"])
        if len(endpoints) != len(expected):
            raise CodegenError(
                f"Pipeline stage {call.call_id!r} {role} endpoint arity "
                "differs from its prepared helper ABI."
            )
        arguments = _join_arguments(endpoints, str(event["arguments"]))
        # A counted loop calls this stage once per trip against ONE pipe
        # instance, where the straight-line schedule gave every call site
        # its own instance.  One instance means one lifetime: `stage =
        # iter % capacity` and `phase = (iter // capacity) % 2`, so the
        # iteration stream has to keep advancing across trips and stay
        # gap-free, or a later trip waits on a phase the pipe has already
        # passed.  Pass the trip's base iteration so the stage offsets its
        # own indices; `close` is emitted once after the loop instead.
        # A stage whose commit count per invocation is not statically
        # known (paged attention closes at a run-time `sequence`) cannot
        # have its iteration base advanced by a fixed stride, so it keeps
        # the per-trip lifecycle the straight-line schedule gives it.
        commits = _stage_commits_per_trip(event) if self.in_loop else 0
        # A stage whose commit count is decided at run time still issues
        # the SAME count every trip (paged attention's stream length
        # follows the context, not the layer), so it can scale its own
        # base: give it the trip index and the trip count and let it do
        # the arithmetic, including closing on the final trip.
        dynamic = bool(self.in_loop) and not commits
        if commits:
            arguments = _join_arguments(
                (arguments,),
                f"({self.loop_variable}) * {commits}",
            )
        elif dynamic:
            arguments = _join_arguments(
                (arguments,),
                f"({self.loop_variable}), {self.loop_trips}",
            )
        output.append({
            **event,
            "kind": "pipeline_kernel_call",
            "role": role,
            "symbol": f"{event['symbol']}__{role}",
            "arguments": arguments,
            **({"census_endpoint": endpoints[0]} if event.get("census_selected") else {}),
            "trip_scoped_pipe": bool(commits),
            "trip_scoped_dynamic": dynamic,
            # Instantiated writer endpoints, so the enclosing loop can
            # close this stage's stream once after the final trip.
            "trip_scoped_writers": tuple(
                str(channel["writer_name"])
                for channel in stage_plan["channels"]
            ) if commits and role == "producer" else (),
        })
        if role == "consumer":
            self._append_auxiliary_event(
                (*context.call_path, call.call_id), event, stage_plan
            )
        return

    @staticmethod
    def _function_event(call, definition, instance, role):
        names = instance["names"]
        endpoints = [names[value] for value in definition["schedule"][f"{role}_endpoints"]]
        suffix = "auxiliary_consumer" if role == "auxiliary" else role
        arguments = (*endpoints, *instance["arguments"])
        return {
            "kind": "function_call",
            "call": call.call_id,
            "callee": call.callee,
            "symbol": f"{definition['symbol']}__{suffix}",
            "arguments": ", ".join(arguments),
            "argument_expressions": arguments,
            "descriptor_argument_bindings": instance["descriptor_argument_bindings"],
            "endpoint_bindings": dict(zip(
                definition["schedule"][f"{role}_endpoints"], endpoints, strict=True,
            )),
            "barrier_before": False,
            "drained_stages": instance["drained_stages"],
            # Per-trip stage closes deferred to the caller, remapped to this
            # instance's endpoint names.
            "trip_scoped_closes": [
                {**close, "endpoint": names.get(
                    str(close["endpoint"]), str(close["endpoint"]))}
                for close in definition["schedule"].get("trip_scoped_closes", ())
            ],
            # Drains the callee deferred because its stream now closes in the
            # caller, after the final trip.
            "trip_scoped_drains": [
                {**drain, "endpoints": [
                    names.get(str(value), str(value))
                    for value in drain.get("endpoints", ())
                ]}
                for drain in (definition["schedule"].get("trip_scoped_drains") or {}).get(role, ())
            ],
        }

    def _kernel_event(
        self, context: _Context, call: PrimFunctionCall
    ) -> dict[str, object]:
        key = (*context.call_path, call.call_id)
        cached = self.event_cache.get(key)
        if cached is not None:
            return dict(cached)
        try:
            encoded = next(
                value for value in self.encoded_calls[context.function_name]
                if str(value["call"]) == call.call_id
            )
        except (KeyError, StopIteration) as error:
            raise CodegenError(
                f"Pipeline call {call.call_id!r} has no encoded kernel ABI in "
                f"@{context.function_name}."
            ) from error
        actual_by_formal = context.actual_by_formal
        if "census_layer_actual" in encoded:
            from .trace_config import CENSUS_LAYER_ARGUMENT
            actual_by_formal = {**actual_by_formal, CENSUS_LAYER_ARGUMENT:
                               _substitute(str(encoded["census_layer_actual"]), actual_by_formal)}
        event = self.kernel_event_factory(
            context.function_name,
            encoded,
            actual_by_formal,
            context.storage_roots,
            key,
            self.descriptor_specs,
        )
        if "census_layer_actual" in encoded:
            event["census_selected"] = True
        # Pipeline source is built only from a materialized ExecutionFunction;
        # all required synchronization is already present as Barrier nodes in
        # that body.  ``barrier_before`` is retained by the flat package path
        # for legacy/pre-schedule modules, but must not be emitted a second
        # time here.
        event["barrier_before"] = False
        event["barrier_scope"] = None
        event["barrier_axis_group_axes"] = ()
        self.event_cache[key] = dict(event)
        return event

    def _leaf_stage(
        self,
        context: _Context,
        call: PrimFunctionCall,
        event: Mapping[str, object],
    ) -> dict[str, object]:
        key = (*context.call_path, call.call_id)
        existing = self.stage_by_key.get(key)
        if existing is not None:
            return existing
        encoded = next(
            value for value in self.encoded_calls[context.function_name]
            if str(value["call"]) == call.call_id
        )
        contract = encoded.get("pipeline_contract")
        local_workspaces = encoded.get("shared_workspaces")
        if not isinstance(contract, Mapping) or not isinstance(
            local_workspaces, (tuple, list)
        ):
            raise CodegenError(
                f"Pipeline stage {call.call_id!r} has no encoded resource contract."
            )
        channels = contract.get("channels")
        prepared_channels = encoded.get("pipeline_channels")
        consumer_workspace_indices = contract.get(
            "consumer_shared_workspace_indices", ()
        )
        if (
            not isinstance(channels, (tuple, list))
            or not channels
            or not isinstance(prepared_channels, (tuple, list))
            or len(prepared_channels) != len(channels)
        ):
            raise CodegenError(
                "A transfer-pipelined source stage must expose matching typed "
                "and prepared channels."
            )
        if not isinstance(consumer_workspace_indices, (tuple, list)):
            raise CodegenError(
                "Transfer-pipeline consumer Shared workspace indices must be a sequence."
            )
        if len(local_workspaces) != len(call.shared_workspace_buffers):
            raise CodegenError(
                f"Pipeline stage {call.call_id!r} Shared ABI arity differs from "
                "its caller-owned buffers."
            )
        actual_buffers = tuple(
            context.shared_by_name.get(value.name, value)
            for value in call.shared_workspace_buffers
        )
        workspaces = []
        stem = _identifier("__".join(key))
        for index, (local, actual) in enumerate(zip(
            local_workspaces, actual_buffers, strict=True
        )):
            shape = tuple(int(value) for value in local["shape"])
            actual_shape = tuple(value.fixed_value for value in actual.dimensions)
            if shape != actual_shape or str(local["dtype"]) != actual.elem_type.value:
                raise CodegenError(
                    f"Pipeline stage {call.call_id!r} Shared workspace {index} "
                    "differs from its selected typed descriptor."
                )
            workspaces.append({
                **dict(local),
                "name": str(local["name"]),
                "buffer_name": actual.name,
                "variable": f"_flagmega_{stem}_shared_{index}",
                "dtype": _triton_dtype(actual.elem_type.value),
                "element_type": actual.elem_type.value,
                "shape": actual_shape,
                "strides": tuple(value.fixed_value for value in actual.strides),
                "offset_bytes": actual.mem_span.absolute_start.fixed_value,
                "nbytes": actual.mem_span.size.fixed_value,
                "physical_buffer": actual.mem_span.buffer.id,
                # The view's layout requirement and its allocation's base
                # alignment are distinct, especially after edit/resume.
                "allocation_alignment_bytes": actual.mem_span.buffer.alignment,
                "matrix_compatible": bool(
                    local.get("matrix_compatible", False)
                ),
            })
        raw_capacity = contract.get("capacity")
        capacity = int(
            encoded["num_stages"]
            if raw_capacity is None
            else raw_capacity
        )
        ordinal = len(self.stages)
        channel_plans = []
        owned_indices: set[int] = set()
        _materialize_leaf_channels(
            channels, workspaces, owned_indices, capacity, call, stem, prepared_channels, channel_plans
        )
        try:
            consumer_workspaces = [
                workspaces[int(index)] for index in consumer_workspace_indices
            ]
        except (IndexError, TypeError, ValueError) as error:
            raise CodegenError(
                "Transfer pipeline references an invalid consumer Shared workspace."
            ) from error
        consumer_index_set = {int(value) for value in consumer_workspace_indices}
        if (
            len(consumer_index_set) != len(consumer_workspaces)
            or owned_indices & consumer_index_set
            or owned_indices | consumer_index_set != set(range(len(workspaces)))
        ):
            raise CodegenError(
                "Every Shared workspace must have exactly one transfer-channel "
                "or consumer owner."
            )
        for index, workspace in enumerate(workspaces):
            workspace["pipe_owned"] = index in owned_indices
            workspace["consumer_owned"] = index in consumer_index_set
        auxiliary_plan = self._auxiliary_consumer_plan(
            key,
            encoded,
            channel_plans,
            workspaces,
            consumer_index_set,
        )
        plan = {
            "id": f"stage_{ordinal}_{stem}",
            "call": str(event["call"]),
            "workspaces": workspaces,
            "channels": channel_plans,
            "consumer_workspaces": consumer_workspaces,
            "auxiliary_consumer": auxiliary_plan,
            "producer_warps": int(encoded["producer_warps"]),
            "producer_registers": int(encoded["producer_registers"]),
        }
        self.stages.append(plan)
        self.stage_by_key[key] = plan
        return plan

    def _nested_context(
        self,
        context: _Context,
        call: PrimFunctionCall,
        callee: str,
    ) -> _Context:
        caller_binding = self.bindings[context.function_name]
        callee_binding = self.bindings[callee]
        event = next(
            value for value in caller_binding["call_abi"]["events"]
            if value["kind"] == "function_call"
            and str(value["call"]) == call.call_id
        )
        local_actuals = emit_function_call_arguments(
            self.module, caller_binding, event, callee_binding=callee_binding
        )
        signature = callee_binding["signature"]
        if len(local_actuals) != len(signature):
            raise CodegenError(
                f"Pipeline call {call.call_id!r} does not match @{callee} ABI."
            )
        actual_by_formal = {
            str(formal): _substitute(str(actual), context.actual_by_formal)
            for formal, actual in zip(signature, local_actuals, strict=True)
        }
        storage_roots = function_call_storage_roots(
            caller_binding, callee_binding, event, context.storage_roots
        )
        local_shared = _execution_shared_buffers(
            self.module.execution_function_map[callee]
        )
        actual_shared = tuple(
            context.shared_by_name.get(value.name, value)
            for value in call.shared_workspace_buffers
        )
        if len(local_shared) != len(actual_shared):
            raise CodegenError(
                f"Pipeline call {call.call_id!r} exposes {len(actual_shared)} "
                f"Shared buffers, but @{callee} owns {len(local_shared)}."
            )
        shared_by_name = {
            local.name: actual
            for local, actual in zip(local_shared, actual_shared, strict=True)
        }
        return _Context(
            callee,
            actual_by_formal,
            storage_roots,
            shared_by_name,
            (*context.call_path, call.call_id),
        )


def _materialize_leaf_channels(
    channels, workspaces, owned_indices, capacity, call, stem, prepared_channels, channel_plans
):
    for channel_index, channel in enumerate(channels):
        if not isinstance(channel, Mapping):
            raise CodegenError("Transfer-pipeline channel must be a mapping.")
        channel_name = str(channel.get("name", ""))
        if not channel_name.isidentifier() or keyword.iskeyword(channel_name):
            raise CodegenError(
                f"Pipeline channel {channel_name!r} is not a Python identifier."
            )
        try:
            indices = tuple(
                int(value) for value in channel["shared_workspace_indices"]
            )
        except (KeyError, TypeError, ValueError) as error:
            raise CodegenError(
                f"Pipeline channel {channel_name!r} has invalid Shared indices."
            ) from error
        if not indices or any(
            index < 0 or index >= len(workspaces) or index in owned_indices
            for index in indices
        ):
            raise CodegenError(
                f"Pipeline channel {channel_name!r} has invalid or multiply "
                "owned Shared workspaces."
            )
        owned_indices.update(indices)
        for index in indices:
            workspace = workspaces[index]
            if (
                not workspace["shape"]
                or int(workspace["shape"][0]) != capacity
            ):
                raise CodegenError(
                    f"Pipeline stage {call.call_id!r} capacity {capacity} "
                    f"differs from Shared workspace {workspace['name']!r} "
                    "leading dimension."
                )
        channel_stem = (
            stem if len(channels) == 1
            else f"{stem}_{_identifier(channel_name)}"
        )
        prepared = prepared_channels[channel_index]
        if (
            not isinstance(prepared, Mapping)
            or str(prepared.get("name", "")) != channel_name
            or tuple(prepared.get("workspace_names", ()))
            != tuple(workspaces[index]["name"] for index in indices)
        ):
            raise CodegenError(
                f"Pipeline channel {channel_name!r} prepared helper ABI "
                "differs from its typed workspace contract."
            )
        raw_fields = prepared.get("fields")
        if not isinstance(raw_fields, (tuple, list)) or len(raw_fields) != len(indices):
            raise CodegenError(
                f"Pipeline channel {channel_name!r} has no one-to-one pipe fields."
            )
        fields = []
        for field, index in zip(raw_fields, indices, strict=True):
            if (
                not isinstance(field, Mapping)
                or str(field.get("workspace_name", ""))
                != str(workspaces[index]["name"])
            ):
                raise CodegenError(
                    f"Pipeline channel {channel_name!r} pipe field differs "
                    "from its Shared workspace binding."
                )
            field_name = str(field.get("name", ""))
            if not field_name.isidentifier() or keyword.iskeyword(field_name):
                raise CodegenError(
                    f"Pipeline channel {channel_name!r} field {field_name!r} "
                    "is not a Python identifier."
                )
            fields.append({
                "name": field_name,
                "workspace": workspaces[index],
            })
        channel_plans.append({
            "name": channel_name,
            "pipe_name": f"_flagmega_{channel_stem}_pipe",
            "reader_name": f"_flagmega_{channel_stem}_reader",
            "writer_name": f"_flagmega_{channel_stem}_writer",
            "capacity": capacity,
            "fields": fields,
        })
