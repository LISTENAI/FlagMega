# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Emit transfer events and reuse pipeline handoffs and resources."""

from __future__ import annotations

import keyword
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import pairwise

from flagmega.abi.memory.function_pool_abi import function_pool_signature
from flagmega.abi.memory.pool_abi import emit_pool_scope_base
from flagmega.errors import CodegenError
from flagmega.ir import (
    Buffer,
    ProducerConsumerRegion,
    Sequential,
    execution_calls_of,
)

KernelEventFactory = Callable[
    [
        str,
        Mapping[str, object],
        Mapping[str, str],
        Mapping[str, tuple[str, int]],
        tuple[str, ...],
        list[Mapping[str, object]],
    ],
    dict[str, object],
]


@dataclass(frozen=True)
class _Context:
    function_name: str
    actual_by_formal: Mapping[str, str]
    storage_roots: Mapping[str, tuple[str, int]]
    shared_by_name: Mapping[str, Buffer]
    call_path: tuple[str, ...]


def _workspace_geometry(workspace):
    return tuple(workspace.get(key) for key in (
        "offset_bytes", "nbytes", "shape", "strides", "dtype", "slot_dim",
        "alignment_bytes", "allocation_alignment_bytes", "matrix_compatible",
    ))


def _reuse_straight_line_resources(schedule, definitions, encoded_calls):
    """Reuse CTA streams across matched, unconditional role invocations."""
    roles = ("consumer", "producer")
    root_events = [schedule[f"{role}_events"] for role in roles]
    if (schedule["auxiliary_events"] or schedule["producer_warps"] != 1
            or any(event["kind"] == "loop" for events in root_events for event in events)):
        return
    calls = [[event for event in events if event["kind"] == "function_call"]
             for events in root_events]
    if [event["call"] for event in calls[0]] != [event["call"] for event in calls[1]]:
        return

    channels = {channel["writer_name"]: channel for stage in schedule["stages"]
                for channel in stage["channels"]}
    workspaces = {workspace["variable"]: workspace for stage in schedule["stages"]
                  for workspace in stage["workspaces"]}
    handoffs = {handoff["writer_name"]: handoff for handoff in schedule["handoffs"]}
    replacements = {}
    closes = []
    for callee in dict.fromkeys(event["callee"] for event in calls[0]):
        definition = definitions[callee, False]
        cell = definition["schedule"]
        body = [cell[f"{role}_events"] for role in roles]
        if cell["auxiliary_events"] or any(
            event["kind"] in {"loop", "drain", "function_call"}
            or event.get("census_selected")
            for events in body for event in events
        ):
            continue
        instances = [(consumer, producer) for consumer, producer in zip(*calls, strict=True)
                     if consumer["callee"] == callee]
        if len(instances) < 2 or any(
            event.get("participation_active", "True") != "True"
            for pair in instances for event in pair
        ):
            continue
        # Slot positions must refer to the same physical Shared bytes, even
        # when the logical buffer names differ across invocations.
        bindings = [producer["endpoint_bindings"] for _, producer in instances]
        selected = {event["call"]: event for event in encoded_calls[callee]}
        producer_stages = [event for event in body[1] if event["kind"] == "pipeline_kernel_call"]
        consumer_stages = {event["call"]: event for event in body[0]
                           if event["kind"] == "pipeline_kernel_call"}
        if len(producer_stages) != len(cell["stages"]):
            continue
        _reuse_pipeline_stage_rings(
            cell,
            producer_stages,
            selected,
            definition,
            root_events,
            instances,
            channels,
            bindings,
            consumer_stages,
            replacements,
            roles,
            body,
            closes,
        )

        reused_handoff = False
        for handoff in cell["handoffs"]:
            if handoff["repeated"] or handoff["wrap_around"] or not handoff["semantic"]:
                continue
            reader, writer = handoff["reader_name"], handoff["writer_name"]
            waits = [event for event in body[1] if event.get("endpoint") == reader]
            commits = [event for event in body[0] if event.get("endpoint") == writer]
            if len(waits) != 1 or len(commits) != 1:
                continue
            actuals = [handoffs[consumer["endpoint_bindings"][writer]] for consumer, _ in instances]
            canonical = actuals[0]
            canonical.update(repeated=True, capacity=2)
            for actual in actuals[1:]:
                actual["omit_reused_pipe"] = True
                replacements[actual["reader_name"]] = canonical["reader_name"]
                replacements[actual["writer_name"]] = canonical["writer_name"]
            waits[0].update(index="_flagmega_pipe_trip", release=True)
            commits[0].update(index="_flagmega_pipe_trip", acquire=True)
            reused_handoff = True

        if reused_handoff or any(
            event.get("trip_scoped_pipe") or event.get("trip_scoped_dynamic")
            or event.get("reused_terminal") for event in producer_stages
        ):
            definition["typed_signature_arguments"] = [
                *definition["typed_signature_arguments"], "_flagmega_pipe_trip",
            ]
            for trip, pair in enumerate(instances):
                for event in pair:
                    event["argument_expressions"] += (f"tl.full((), {trip}, tl.int32)",)

    _reuse_entry_handoffs(root_events, calls, definitions, handoffs, replacements)
    _issue_historical_attention_tiles(root_events[0], calls[0], definitions, encoded_calls)

    canonical_views = {}
    _rewrite_reused_pipeline_resources(schedule, canonical_views, workspaces, replacements, roles, root_events)
    schedule["producer_events"].extend(closes)


def _reuse_pipeline_stage_rings(
    cell,
    producer_stages,
    selected,
    definition,
    root_events,
    instances,
    channels,
    bindings,
    consumer_stages,
    replacements,
    roles,
    body,
    closes,
):
    for stage, producer in zip(cell["stages"], producer_stages, strict=True):
        call = selected[producer["call"]]
        commits = _stage_commits_per_trip(producer)
        fixed_terminal = (call["family"], call["variant"]) == (
            "qkv_parallel_linear", "packed_gemv_smem_pipeline",
        )
        open_stream = call["family"] in {"dense_matmul", "dense_matmul_glu"} and call["variant"] in {
            "packed_tensor_descriptor_smem_pipeline_gemv_norm_stats",
            "packed_tensor_descriptor_smem_pipeline_gemv",
        }
        dynamic_stream = (
            (call["family"], call["variant"]) == ("paged_attention_partial", "mma_tma_smem_pipeline")
            and _fixed_context_across_calls(call, selected, definition, root_events[0], instances)
        )
        if not dynamic_stream and (not commits or not (fixed_terminal or open_stream)):
            continue
        rings = [
            [channels[binding[channel["writer_name"]]] for binding in bindings]
            for channel in stage["channels"]
        ]
        if not all(_same_bf16_ring(ring) for ring in rings):
            continue
        if dynamic_stream:
            for event in (producer, consumer_stages[producer["call"]]):
                event["trip_scoped_dynamic"] = True
                event["arguments"] += f", _flagmega_pipe_trip, {len(instances)}"
            for ring in rings:
                _bind_reused_ring(ring, replacements)
            continue
        if len(rings) != 1:
            continue
        actuals = rings[0]
        canonical = actuals[0]
        formal = stage["channels"][0]["writer_name"]
        if fixed_terminal:
            # The legacy helper closes at a local sequence. Its terminal
            # also toggles one slot and must be retired by both roles
            # before the next invocation binds its history.
            capacity = canonical["capacity"]
            if capacity > 32:
                continue
            rounds, tail = divmod(commits + 1, capacity)
            parity = sum(((rounds + (slot < tail)) % 2) << slot for slot in range(capacity))
            for role, name in zip(roles, ("reader_name", "writer_name"), strict=True):
                for trip, channel in enumerate(actuals):
                    history = (trip % 2) * parity
                    root_call = instances[trip][roles.index(role)]
                    endpoint = channel[name]
                    root_call["argument_expressions"] = tuple(
                        f"{canonical[name]}.with_slot_history(tl.full((), {history}, tl.int32))"
                        if argument == endpoint else argument
                        for argument in root_call["argument_expressions"]
                    )
            first, second = consumer_stages[producer["call"]], producer
            for events, event, endpoint, terminal in (
                (body[0], first, stage["channels"][0]["reader_name"], commits),
                (body[1], second, formal, None),
            ):
                events.insert(events.index(event) + 1, {
                    "kind": "drain", "endpoints": (endpoint,),
                    "drain_epoch": "_flagmega_pipe_trip", "drain_terminal": terminal,
                })
        _bind_reused_ring(actuals, replacements)
        if fixed_terminal:
            producer["reused_terminal"] = True
        else:
            for event in (producer, consumer_stages[producer["call"]]):
                event["trip_scoped_pipe"] = True
                event["arguments"] += f", _flagmega_pipe_trip * {commits}"
            closes.append({
                "kind": "pipe_close", "endpoint": canonical["writer_name"],
                "iteration": len(instances) * commits,
            })


def _rewrite_reused_pipeline_resources(schedule, canonical_views, workspaces, replacements, roles, root_events):
    for stage in schedule["stages"]:
        for workspace in stage["consumer_workspaces"]:
            name = workspace["variable"]
            canonical = canonical_views.setdefault(_workspace_geometry(workspaces[name]), name)
            if name != canonical:
                workspace["reuse_view"] = canonical
                replacements[name] = canonical
    for role, events in zip(roles, root_events, strict=True):
        for event in events:
            if event["kind"] == "handoff":
                event["endpoint"] = replacements.get(event["endpoint"], event["endpoint"])
            if event["kind"] == "function_call":
                event["argument_expressions"] = tuple(
                    replacements.get(arg, arg) for arg in event["argument_expressions"]
                )
                event["arguments"] = ", ".join(event["argument_expressions"])
                event["endpoint_bindings"] = {
                    formal: replacements.get(actual, actual)
                    for formal, actual in event["endpoint_bindings"].items()
                }
        key = f"{role}_endpoints"
        schedule[key] = [endpoint for endpoint in schedule[key] if endpoint not in replacements]


def _reuse_entry_handoffs(root_events, calls, definitions, handoffs, replacements):
    """Reuse the producer's incoming readiness ring in entry execution order."""
    consumer_events, producer_events = root_events
    incoming = "_flagmega_incoming_source_reader"
    publications = [event for event in consumer_events if event.get("action") == "commit"]
    if len(publications) < 2:
        return
    resources = [handoffs[event["endpoint"]] for event in publications]
    if any(not value["semantic"] or value["repeated"] or value["wrap_around"] for value in resources):
        return
    readers = [value["reader_name"] for value in resources]
    uses = [
        (endpoint, event)
        for event in producer_events
        if (endpoint := (event.get("endpoint") if event.get("action") == "wait"
                        else event.get("endpoint_bindings", {}).get(incoming))) in readers
    ]
    if [endpoint for endpoint, _ in uses] != readers:
        return

    callees = {}
    for _, wait in uses:
        if wait["kind"] != "function_call":
            continue
        callee = wait["callee"]
        definition = definitions[callee, False]
        local = [event for event in definition["schedule"]["producer_events"]
                 if event.get("endpoint") == incoming and event.get("action") == "wait"]
        callers = [event for event in calls[1] if event["callee"] == callee]
        if len(local) != 1 or any(
            event.get("endpoint_bindings", {}).get(incoming) not in readers for event in callers
        ):
            return
        callees[callee] = (definition, local[0])
    if any(event.get("participation_active", "True") != "True" for events in calls for event in events):
        return

    epoch_arg = "_flagmega_incoming_epoch"
    for definition, wait in callees.values():
        definition["typed_signature_arguments"] = [*definition["typed_signature_arguments"], epoch_arg]
        wait.update(index=epoch_arg, release=True)
    consumer_calls = {event["call"]: event for event in calls[0]}
    for epoch, (resource, publication, (_, wait)) in enumerate(zip(resources, publications, uses, strict=True)):
        canonical = resources[0]
        if epoch == 0:
            canonical.update(repeated=True, capacity=2)
        else:
            resource["omit_reused_pipe"] = True
            for endpoint in ("reader_name", "writer_name"):
                replacements[resource[endpoint]] = canonical[endpoint]
        publication.update(index=str(epoch), acquire=True)
        if wait["kind"] == "function_call":
            literal = f"tl.full((), {epoch}, tl.int32)"
            wait["argument_expressions"] += (literal,)
            consumer_calls[wait["call"]]["argument_expressions"] += (literal,)
        else:
            wait.update(index=str(epoch), release=True)


def _issue_historical_attention_tiles(root, callers, definitions, encoded_calls):
    """Move only immutable KV transfers before the append handoff."""
    if len(callers) < 2 or callers[0]["callee"] == callers[1]["callee"]:
        return
    first, *later = callers
    callee = later[0]["callee"]
    if any(event["callee"] != callee for event in later):
        return
    if any(event not in callers and event["kind"] not in {"barrier", "handoff"}
           for event in root[root.index(first):root.index(later[-1]) + 1]):
        return
    fronts = []
    readers = []
    for name in (first["callee"], callee):
        calls = encoded_calls[name]
        owners = [call for call in calls if call["family"] == "packed_qkv_cache_front"]
        attention = [call for call in calls if call["family"] == "paged_attention_partial"]
        if len(owners) != 1 or len(attention) != 1:
            return
        front, = owners
        reader, = attention
        if (front["variant"] != "decode" or not front.get("reuse_slot_mapping")
                or reader["variant"] != "mma_tma_smem_pipeline"
                or any(reader.get(key) != front.get(key)
                       for key in ("slot_mapping", "block_table", "layer_id", "kv_cache"))):
            return
        fronts.append(front)
        readers.append(reader)

    # In the first call, the whole grid observes the initial slot before
    # any later incoming relay can authorize an early producer read.
    first_schedule = definitions[first["callee"], False]["schedule"]
    first_definition = definitions[first["callee"], False]
    first_selected = {call["call"]: call for call in encoded_calls[first["callee"]]}
    if not _fixed_context_across_calls(readers[0], first_selected, first_definition, root, [(first, None)]):
        return
    if not any(event["kind"] == "barrier" and event["scope"] == "grid"
               and not event["axis_group_axes"] and event["after"] == (fronts[0]["call"],)
               and event["before"] == readers[0]["call"]
               for event in first_schedule["consumer_events"]):
        return

    def state_actuals(event, front):
        definition = definitions[event["callee"], False]
        formals = definition["schedule"]["consumer_endpoints"] + definition["typed_signature_arguments"]
        names = [front[key] for key in ("slot_mapping", "query_start_loc", "sequence_lengths", "block_table",
                                       "kv_cache", "advance_sequence")]
        if all(name in formals for name in names):
            return tuple(event["argument_expressions"][formals.index(name)] for name in names)
        return ()

    snapshots = [state_actuals(event, fronts[0 if event is first else 1]) for event in callers]
    if (not all(snapshots) or len({snapshot[:-1] for snapshot in snapshots}) != 1
            or any(snapshot[-1] != "tl.full((), False, tl.int1)" for snapshot in snapshots[:-1])
            or snapshots[-1][-1] not in {"tl.full((), True, tl.int1)", "tl.full((), False, tl.int1)"}):
        return
    schedule = definitions[callee, False]["schedule"]
    producer = schedule["producer_events"]
    reader = readers[-1]
    indices = [i for i, e in enumerate(producer)
               if e["kind"] == "pipeline_kernel_call" and e["call"] == reader["call"]]
    if len(indices) != 1 or indices[0] < 2:
        return
    index, = indices
    append, incoming, attention = producer[index - 2:index + 1]
    if (not attention.get("trip_scoped_dynamic") or append.get("action") != "wait"
            or not append.get("acquire_global") or not append.get("release")
            or incoming.get("action") != "wait" or incoming.get("endpoint") != "_flagmega_incoming_source_reader"):
        return
    prior_calls = {e["call"] for e in producer[:index - 2] if e["kind"] == "pipeline_kernel_call"}
    prior_workspaces = [workspace for stage in schedule["stages"] if stage["call"] in prior_calls
                        for workspace in stage["workspaces"]]
    kv_workspaces = [workspace for stage in schedule["stages"] if stage["call"] == reader["call"]
                     for workspace in stage["workspaces"]]
    if any(a["offset_bytes"] < b["offset_bytes"] + b["nbytes"]
           and b["offset_bytes"] < a["offset_bytes"] + a["nbytes"]
           for a in prior_workspaces for b in kv_workspaces):
        return
    fronts[-1]["reuse_published_metadata"] = True
    reader["early_kv_handoff"] = True
    attention["arguments"] += f', {append["endpoint"]}, {append["index"]}'
    del producer[index - 2]


def _same_bf16_ring(channels):
    def geometry(channel):
        return channel["capacity"], tuple(
            (field["name"], _workspace_geometry(field["workspace"]))
            for field in channel["fields"]
        )

    return len({geometry(channel) for channel in channels}) == 1 and all(
        field["workspace"]["dtype"] == "tl.bfloat16" for field in channels[0]["fields"]
    )


def _bind_reused_ring(channels, replacements):
    canonical = channels[0]
    for channel in channels[1:]:
        channel["omit_reused_pipe"] = True
        for endpoint in ("reader_name", "writer_name"):
            replacements[channel[endpoint]] = canonical[endpoint]


def _fixed_context_across_calls(call, selected, definition, root, instances):
    """Check that every trip of the attention stream sees the same KV length."""
    # This producer reads slot_mapping, which the fused update writes from
    # sequence_lengths before it conditionally advances the cursor. A frontend
    # with a different publication contract keeps its separate pipes.
    update_kind = ("packed_qkv_cache_front", "decode")
    supported = {
        update_kind,
        ("qkv_parallel_linear", "packed_gemv_smem_pipeline"),
        ("paged_attention_partial", "mma_tma_smem_pipeline"),
        ("paged_attention_combine", "decode"),
        ("dense_matmul", "packed_tensor_descriptor_smem_pipeline_gemv_norm_stats"),
        ("dense_matmul_glu", "packed_tensor_descriptor_smem_pipeline_gemv"),
    }
    kinds = [(value["family"], value["variant"]) for value in selected.values()]
    if not set(kinds) <= supported or kinds.count(update_kind) != 1:
        return False
    updates = [value for value in selected.values() if (value["family"], value["variant"]) == update_kind]
    update, = updates
    if any(update.get(key) != call.get(key) for key in ("slot_mapping", "block_table")):
        return False
    if call.get("context_shards", 0) < 1 or call.get("block_n", 0) < 1:
        return False
    formals = definition["schedule"]["consumer_endpoints"] + definition["typed_signature_arguments"]
    context_args = [update.get(key) for key in ("sequence_lengths", "slot_mapping", "block_table", "advance_sequence")]
    if not all(name in formals for name in context_args):
        return False
    indices = [formals.index(name) for name in context_args]
    callers = [consumer for consumer, _ in instances]
    start, end = root.index(callers[0]), root.index(callers[-1])
    if any(event not in callers and event["kind"] not in {"barrier", "handoff"}
           for event in root[start:end + 1]):
        return False
    snapshots = [tuple(event["argument_expressions"][index] for index in indices)
                 for event in callers]
    if len({snapshot[:-1] for snapshot in snapshots}) != 1:
        return False
    return all(snapshot[-1] == "tl.full((), False, tl.int1)" for snapshot in snapshots[:-1]) and (
        snapshots[-1][-1] in {"tl.full((), False, tl.int1)", "tl.full((), True, tl.int1)"}
    )


def _elide_redundant_source_barriers(consumer_events, producer_events):
    """A matched consumer grid barrier publishes through the CTA handoff."""
    publications = {
        event["handoff_id"]: barrier
        for barrier, event in pairwise(consumer_events)
        if barrier["kind"] == "barrier" and barrier["scope"] == "grid"
        and not barrier["axis_group_axes"] and event.get("action") == "commit" and not event.get("wrap_around")
    }
    for index in range(len(producer_events) - 1, 0, -1):
        event = producer_events[index]
        barrier = producer_events[index - 1]
        following = next((item for item in producer_events[index + 1:]
                          if item.get("action") != "wait"), {})
        if (event.get("action") == "wait" and barrier["kind"] == "barrier"
                and barrier == publications.get(event.get("handoff_id"))
                and following.get("kind") == "pipeline_kernel_call"
                and following["call"] == barrier["before"]):
            event["acquire_global"] = True
            del producer_events[index - 1]


class PipelineTransferEmitter:
    def _auxiliary_consumer_plan(
        self,
        key: tuple[str, ...],
        encoded: Mapping[str, object],
        channels: list[dict[str, object]],
        workspaces: list[dict[str, object]],
        consumer_indices: set[int],
    ) -> dict[str, object] | None:
        contract = encoded["pipeline_contract"].get("auxiliary_consumer")
        prepared = encoded.get("pipeline_auxiliary_consumer")
        if contract is None:
            if prepared is not None:
                raise CodegenError(
                    "Prepared auxiliary consumer has no typed contract."
                )
            return None
        if not isinstance(contract, Mapping) or not isinstance(prepared, Mapping):
            raise CodegenError(
                "Auxiliary consumer requires matching typed and prepared ABI."
            )
        try:
            channel_indices = tuple(
                int(value) for value in contract["channel_indices"]
            )
            workspace_indices = tuple(
                int(value)
                for value in contract.get(
                    "consumer_shared_workspace_indices", ()
                )
            )
        except (KeyError, TypeError, ValueError) as error:
            raise CodegenError(
                "Auxiliary consumer has invalid channel/workspace indices."
            ) from error
        if (
            not channel_indices
            or len(set(channel_indices)) != len(channel_indices)
            or any(index < 0 or index >= len(channels) for index in channel_indices)
            or len(set(workspace_indices)) != len(workspace_indices)
            or any(index not in consumer_indices for index in workspace_indices)
            or tuple(prepared.get("channel_indices", ())) != channel_indices
            or tuple(prepared.get("consumer_shared_workspace_indices", ()))
            != workspace_indices
        ):
            raise CodegenError(
                "Auxiliary consumer ownership differs from its prepared helper ABI."
            )
        parameters = encoded.get("parameters")
        if not isinstance(parameters, Mapping):
            raise CodegenError(
                "Auxiliary consumer requires implementation worker parameters."
            )
        try:
            warps = int(parameters["auxiliary_consumer_warps"])
            registers = int(parameters["auxiliary_consumer_registers"])
        except (KeyError, TypeError, ValueError) as error:
            raise CodegenError(
                "Auxiliary consumer requires integer warp/register resources."
            ) from error
        if warps <= 0 or registers <= 0:
            raise CodegenError(
                "Auxiliary consumer warp/register resources must be positive."
            )
        start = self._handoff((*key, "auxiliary", "start"))
        done = self._handoff((*key, "auxiliary", "done"))
        start["semantic"] = False
        done["semantic"] = False
        selected_channels = [channels[index] for index in channel_indices]
        selected_workspaces = [workspaces[index] for index in workspace_indices]
        return {
            "channel_indices": channel_indices,
            "consumer_shared_workspace_indices": workspace_indices,
            "primary_endpoints": (
                start["writer_name"], done["reader_name"],
            ),
            "endpoints": (
                *(value["reader_name"] for value in selected_channels),
                start["reader_name"],
                done["writer_name"],
                *(value["variable"] for value in selected_workspaces),
            ),
            "drain_endpoints": tuple(
                value["reader_name"] for value in selected_channels
            ),
            "warps": warps,
            "registers": registers,
        }

    def _append_auxiliary_event(
        self,
        key: tuple[str, ...],
        event: Mapping[str, object],
        stage: Mapping[str, object],
    ) -> None:
        auxiliary = stage["auxiliary_consumer"]
        if auxiliary is None or key in self.auxiliary_event_keys:
            return
        prepared = event.get("pipeline_auxiliary_consumer")
        if not isinstance(prepared, Mapping):
            raise CodegenError(
                "Auxiliary consumer stage has no prepared helper ABI."
            )
        endpoints = tuple(str(value) for value in auxiliary["endpoints"])
        if len(endpoints) != len(tuple(prepared.get("parameters", ()))):
            raise CodegenError(
                "Auxiliary consumer endpoint arity differs from its helper ABI."
            )
        self.auxiliary_events.append({
            **event,
            "kind": "pipeline_kernel_call",
            "role": "auxiliary_consumer",
            "symbol": f"{event['symbol']}__auxiliary_consumer",
            "arguments": _join_arguments(endpoints, str(event["arguments"])),
        })
        self.auxiliary_event_keys.add(key)

    def _handoff(
        self, key: tuple[str, ...], *, wrap_around: bool = False
    ) -> dict[str, object]:
        existing = self.handoff_by_key.get(key)
        if existing is not None:
            return existing
        stem = _identifier("__".join(key))
        handoff = {
            "id": f"handoff_{len(self.handoffs)}_{stem}",
            "pipe_name": f"_flagmega_{stem}_handoff",
            "reader_name": f"_flagmega_{stem}_handoff_reader",
            "writer_name": f"_flagmega_{stem}_handoff_writer",
            "semantic": True,
            # A handoff inside a structured loop is performed once per
            # iteration, so a one-shot slot would be consumed by the first
            # iteration and the next would wait on it forever.
            "repeated": self.in_loop,
            # This edge's producer side waits for the *previous* trip's
            # consumer, so the first trip has no predecessor and the pipe is
            # primed with one commit before the loop.
            "wrap_around": bool(wrap_around),
        }
        self.handoffs.append(handoff)
        self.handoff_by_key[key] = handoff
        return handoff

    def _resolve_drains(self, events: list[dict[str, object]]) -> None:
        resolved = []
        for event in events:
            if event["kind"] == "loop":
                # A loop's nested events are part of the same role body, so
                # their drains resolve against the same stage leaves.
                nested_events = list(event["events"])
                self._resolve_drains(nested_events)
                event["events"] = tuple(nested_events)
                resolved.append(event)
                continue
            if event["kind"] != "drain":
                resolved.append(event)
                continue
            key = tuple(str(value) for value in event.pop("logical_stage"))
            try:
                leaves = self.logical_stage_leaves[key]
            except KeyError as error:
                raise CodegenError(
                    f"Pipeline drain references unknown logical stage {key}."
                ) from error
            by_id = {str(value["id"]): value for value in self.stages}
            role = event.pop("role")
            self.drained_stage_ids.update(leaves)
            endpoints = []
            for leaf in leaves:
                stage = by_id[leaf]
                auxiliary = stage["auxiliary_consumer"]
                if role == "producer":
                    endpoints.extend(
                        channel["writer_name"] for channel in stage["channels"]
                    )
                elif role == "auxiliary":
                    if auxiliary is not None:
                        endpoints.extend(auxiliary["drain_endpoints"])
                else:
                    excluded = (
                        set(auxiliary["channel_indices"])
                        if auxiliary is not None else set()
                    )
                    endpoints.extend(
                        channel["reader_name"]
                        for index, channel in enumerate(stage["channels"])
                        if index not in excluded
                    )
            if endpoints:
                event["endpoints"] = [str(value) for value in endpoints]
                resolved.append(event)
        events[:] = resolved


def function_call_storage_roots(
    caller_binding: Mapping[str, object],
    callee_binding: Mapping[str, object],
    event: Mapping[str, object],
    caller_roots: Mapping[str, tuple[str, int]],
) -> dict[str, tuple[str, int]]:
    """Propagate verified physical storage roots through one function call."""

    edges = {
        str(edge["formal"]): edge
        for edge in (*event["arguments"], *event["results"])
    }
    result: dict[str, tuple[str, int]] = {}
    for argument in callee_binding["arguments"]:
        formal_buffer = str(argument["buffer"])
        try:
            edge = edges[formal_buffer]
        except KeyError as error:
            raise CodegenError(
                f"TIR nested call {event['call']!r} has no storage edge for "
                f"callee buffer {formal_buffer!r}."
            ) from error
        if edge.get("actual_runtime_value_kind") != "pointer":
            continue
        actual_abi = edge["actual_abi"]
        local_root = str(
            actual_abi.get("listenai_typed_pool_argument") or edge["actual_runtime_argument"]
        )
        try:
            root_name, root_offset = caller_roots[local_root]
        except KeyError as error:
            raise CodegenError(
                f"TIR nested call {event['call']!r} cannot resolve caller "
                f"storage root {local_root!r}."
            ) from error
        storage = str(actual_abi.get("storage"))
        byte_offset = (
            int(actual_abi.get("pool_byte_offset", 0))
            if bool(actual_abi.get("pooled", False))
            else 0
        )
        result[str(argument["name"])] = (
            root_name, root_offset + byte_offset
        )

    caller_pools = {
        str(pool["storage"]): pool
        for pool in caller_binding["pools"]
    }
    caller_typed_views = {
        (str(view["storage"]), str(view["dtype"])): view
        for view in caller_binding.get("listenai_typed_pool_views", ())
    }
    callee_typed_views = tuple(callee_binding.get("listenai_typed_pool_views", ()))
    frames = {
        str(frame["memory_space"]): frame
        for frame in event["memory_pools"]
    }
    for pool in callee_binding["pools"]:
        storage = str(pool["storage"])
        local_views = tuple(view for view in callee_typed_views if str(view["storage"]) == storage)
        if local_views:
            from flagmega.abi.platforms.listenai.typed_pool_views import typed_view_call_binding

            for local_view in local_views:
                caller_view = caller_typed_views.get((storage, str(local_view["dtype"])))
                if caller_view is None:
                    raise CodegenError(
                        f"TIR nested call {event['call']!r} has no caller typed root "
                        f"for {storage}/{local_view['dtype']}."
                    )
                typed_binding = typed_view_call_binding(caller_binding, local_view, event)
                root_name, root_offset = caller_roots[str(caller_view["name"])]
                result[str(local_view["name"])] = (
                    root_name,
                    root_offset + int(typed_binding["byte_offset"]),
                )
            continue
        try:
            caller_pool = caller_pools[storage]
            caller_pool_name = str(caller_pool["name"])
            root_name, root_offset = caller_roots[caller_pool_name]
        except KeyError as error:
            raise CodegenError(
                f"TIR nested call {event['call']!r} cannot bind callee "
                f"{storage!r} storage."
            ) from error
        frame = frames.get(storage)
        if frame is not None:
            root_name = emit_pool_scope_base(caller_pool, root_name)
            root_offset += int(frame["offset"])
        result[str(pool["name"])] = (root_name, root_offset)
    return result


def _top_level_region(
    body: Sequential, function_name: str
) -> ProducerConsumerRegion | None:
    regions = tuple(
        value for value in body.fields if isinstance(value, ProducerConsumerRegion)
    )
    if not regions:
        return None
    if len(body.fields) != 1 or len(regions) != 1:
        raise CodegenError(
            f"Pipeline function @{function_name} must contain exactly one "
            "top-level ProducerConsumerRegion."
        )
    return regions[0]


def _execution_shared_buffers(function) -> tuple[Buffer, ...]:
    result: list[Buffer] = []
    seen: set[str] = set()
    for call in execution_calls_of(function):
        for buffer in call.shared_workspace_buffers:
            if buffer.name not in seen:
                seen.add(buffer.name)
                result.append(buffer)
    return tuple(result)


def _substitute(expression: str, values: Mapping[str, str]) -> str:
    if expression in values:
        return values[expression]
    names = tuple(sorted(values, key=len, reverse=True))
    if not names:
        return expression
    pattern = re.compile(
        r"(?<![A-Za-z0-9_])(" + "|".join(map(re.escape, names))
        + r")(?![A-Za-z0-9_])"
    )
    return pattern.sub(lambda match: f"({values[match.group(1)]})", expression)


def _identifier(value: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9_]+", "_", value).strip("_").lower()
    if not stem:
        raise CodegenError("Pipeline source identity cannot be empty.")
    if stem[0].isdigit() or keyword.iskeyword(stem):
        stem = f"pipeline_{stem}"
    return stem


def _triton_dtype(value: str) -> str:
    mapping = {
        "bfloat16": "tl.bfloat16",
        "float16": "tl.float16",
        "float32": "tl.float32",
        "int8": "tl.int8",
        "uint8": "tl.uint8",
        "int16": "tl.int16",
        "int32": "tl.int32",
        "int64": "tl.int64",
    }
    try:
        return mapping[value]
    except KeyError as error:
        raise CodegenError(
            f"Pipeline Shared workspace has unsupported Triton dtype {value!r}."
        ) from error


def _join_arguments(first: list[str], rest: str) -> str:
    prefix = ", ".join(first)
    if not prefix:
        return rest
    return prefix if not rest else f"{prefix}, {rest}"


def _append_deferred_releases(events):
    """Move each wrap-around wait's release to the end of the body.

    The wait guards arena bytes the following stages refill, so the slot
    cannot go back to the writer until those stages have run.
    """

    releases: list[dict[str, object]] = []
    seen: set[str] = set()

    def walk(items):
        for event in items or ():
            if event.get("kind") == "loop":
                walk(event.get("events"))
                continue
            if event.get("kind") != "handoff":
                continue
            if not event.pop("deferred_release", False):
                continue
            endpoint = str(event["endpoint"])
            if endpoint in seen:
                continue
            seen.add(endpoint)
            releases.append({
                "kind": "handoff",
                "endpoint": endpoint,
                "action": "release",
                "index": event.get("index", "0"),
            })

    walk(events)
    return [*events, *releases]


def _wrap_around_priming(handoffs):
    """Build the pre-loop commit each wrap-around handoff needs.

    Only the committing side is primed: the waiting side's first trip is
    satisfied by this commit instead of by a predecessor trip.  The slot is
    acquired first, exactly as the in-loop commit does, so capacity-1
    accounting stays balanced.  The consumer owns the writer endpoint of a
    semantic handoff, which is the side that commits.
    """

    result: list[dict[str, object]] = []
    for handoff in handoffs or ():
        if not handoff.get("wrap_around"):
            continue
        result.append({
            "kind": "handoff",
            "endpoint": str(handoff["writer_name"]),
            "action": "commit",
            "index": "0",
            "acquire": True,
            "release": False,
        })
    return result


def _handoff_index(loop_variable, *, ahead=False):
    """Render a handoff's slot index, optionally one trip ahead.

    The pipe indexes slots with i32 while a loop variable is i64, so a loop
    trip's index is narrowed. A call site that is not inside a loop supplies a
    constant instead: it carries no Triton value to narrow, and ``.to`` on a
    Python int raises during kernel compilation, so it is emitted as-is.
    """

    if loop_variable is None:
        return "1" if ahead else "0"
    text = str(loop_variable).strip()
    if text.lstrip("+-").isdigit():
        return str(int(text) + 1) if ahead else text
    offset = " + 1" if ahead else ""
    return f"(({loop_variable}){offset}).to(tl.int32)"


def _split_drains(events):
    """Separate a loop body's events from the drains that must follow it.

    One pipe instance serves every trip, so its close is after the loop, and
    `tle.pipe.drain` needs that close in the same async task and in both
    tasks at once.  A drain therefore cannot stay inside a repeated body at
    all; the arena hazards that would need per-trip waiting are expressed as
    handoffs by LowerTransferPipelineRegions instead.
    """

    body: list[dict[str, object]] = []
    drains: list[dict[str, object]] = []
    for event in events or ():
        if event.get("kind") == "drain":
            drains.append(event)
            continue
        if event.get("kind") == "loop":
            inner, inner_drains = _split_drains(event.get("events"))
            if inner_drains:
                event = {**event, "events": inner}
                drains.extend(inner_drains)
        body.append(event)
    return body, drains


def _collect_trip_closes(events, trips: int):
    """Gather trip-scoped closes from a loop body, scaled to the trip count."""

    closes: list[dict[str, object]] = []
    seen: set[str] = set()

    def walk(items):
        for event in items or ():
            if event.get("kind") == "loop":
                walk(event.get("events"))
                continue
            for close in (*_post_loop_closes([event], 1),
                          *(event.get("trip_scoped_closes") or ())):
                endpoint = str(close["endpoint"])
                if endpoint in seen:
                    continue
                seen.add(endpoint)
                closes.append({
                    "kind": "pipe_close",
                    "endpoint": endpoint,
                    "iteration": trips * int(close["iteration"]),
                })
    walk(events)
    return closes


def source_signature_probe(signature, pool_abi, has_tables: bool):
    """Return the callee signature, to test whether it carries a row index."""

    return function_pool_signature(tuple(signature), pool_abi, has_tables=has_tables)


def _trip_count(start: int, stop: int, step: int) -> int:
    """Return how many times a counted loop executes its body."""

    if step <= 0:
        raise CodegenError(f"A structured loop requires a positive step, got {step}.")
    return max(0, -(-(stop - start) // step))


def _post_loop_closes(events, trips: int):
    """Build one close event per trip-scoped writer reached inside the loop."""

    closes: list[dict[str, object]] = []
    seen: set[str] = set()

    def walk(items):
        for event in items or ():
            if event.get("kind") == "loop":
                walk(event.get("events"))
                continue
            if not event.get("trip_scoped_pipe"):
                continue
            commits = _stage_commits_per_trip(event)
            for writer in event.get("trip_scoped_writers", ()) or ():
                writer = str(writer)
                if not writer or writer in seen:
                    continue
                seen.add(writer)
                closes.append({
                    "kind": "pipe_close",
                    "endpoint": writer,
                    "iteration": trips * commits,
                })
    walk(events)
    return closes


def _stage_commits_per_trip(event) -> int:
    """Return how many pipe iterations one invocation of a stage consumes.

    A pipelined stage commits one slot per (n_tile, k_tile) pair, so that
    product is the stride a counted loop must advance the stage's iteration
    base by.  The stride must equal the commits actually issued: a larger
    stride leaves holes in the iteration stream, and `phase = (iter //
    capacity) % 2` then disagrees between the writer and the reader.
    """

    value = event.get("pipeline_commits_per_invocation")
    return value if isinstance(value, int) and value > 0 else 0


def _static_bound(value):
    """Return a structured loop bound as a plain integer."""
    for attribute in ("fixed_value", "value", "fixed"):
        candidate = getattr(value, attribute, None)
        if isinstance(candidate, int):
            return candidate
    if isinstance(value, int):
        return value
    raise CodegenError(f"A structured loop requires static bounds, got {value!r}.")


def _induction_formal(module, function_name):
    """Return an in-scope value that advances with the enclosing loop.

    A loop body has the induction value as its own first formal. A callee of
    that body does not, but it receives the per-iteration layer index, which
    advances identically and is already a scalar in its signature.
    """
    from flagmega.ir.core.region import is_region

    function = module.function_map.get(function_name)
    if function is None or not function.parameters:
        return None
    if is_region(function):
        return function.parameters[0]
    for parameter in function.parameters:
        node = module.node_map.get(parameter)
        if node is not None and str(node.attrs.get("name", "")) == "layer_id":
            return parameter
    return None
