# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Propose allocation lifetimes that include unfinished peer accesses.

The reference epochs contain only semantic dependencies, so incidental reuse
does not become a mandatory completion boundary. The selected physical plan
still goes through the ordinary, unfiltered synchronization analysis.
"""

from .call_accesses import CallAccessResolver, outlined_routed_stage
from .graph import function_nodes
from .synchronization import _node_accesses, _plan_memory_synchronization, _requires_device
from flagmega.ir.bufferization import MemorySharingScope
from flagmega.ir.bufferization.memory_pool import STAGE_SLOT_BYTES
from flagmega.errors import IRVerificationError
from flagmega.ir.program_order import program_ancestors


class CompletionCapacityUnavailable(Exception):
    """This optional proposal lacks a constructive capacity witness."""


def verify_completion_capacity(lifetimes_by_space, spaces):
    from .first_fit_allocator import first_fit_placement
    from .allocation import usable_capacity
    for name, lifetimes in lifetimes_by_space.items():
        space = spaces[name]
        _, peak = first_fit_placement(tuple(value for value in lifetimes if value.nbytes), space)
        if peak > usable_capacity(space):
            raise CompletionCapacityUnavailable(
                f"Completion-lifetime proposal has no first-fit capacity witness in {name!r}: {peak} bytes.")


def completion_lifetime_ends(module, plan, *, include_chip_local=False):
    leaf_functions = tuple(
        (function, function_nodes(module, function)) for function in module.functions
        if not plan.function_map[function.name].calls
    )
    resolver = CallAccessResolver(module, plan, _node_accesses)
    pending = []
    for function, nodes in leaf_functions:
        bindings = dict(plan.function_map[function.name].values)
        for index, node in enumerate(nodes):
            if node.op not in {"tir.call", "tir.kernel"}:
                continue
            for access in resolver.accesses(function.name, node, bindings):
                physical = plan.buffer_map[access.buffer].mem_span.buffer
                space = plan.memory_space_map[physical.memory_space]
                if (physical.function == function.name and physical.live_end is not None
                        and space.supports_lifetime_reuse
                        and space.sharing_scope is MemorySharingScope.CHIP
                        and (include_chip_local or _requires_device(access))):
                    pending.append((function.name, index, len(nodes), physical, _requires_device(access)))
    if not pending:
        return {}
    events = _plan_memory_synchronization(module, plan, semantic_dependencies_only=True).events
    indices = {function.name: {node.id: index for index, node in enumerate(nodes)}
               for function, nodes in leaf_functions}
    epochs = {}
    for event in events:
        if (event.function in indices and (event.scope == "device"
                or event.scope == "grid" and not event.axis_group_axes)):
            epochs.setdefault(event.function, []).append((indices[event.function][event.before], event.scope))
    result = {}
    for function, index, end, physical, needs_device in pending:
        completed = next((value for value, scope in epochs.get(function, ())
                          if value > index and (not needs_device or scope == "device")), end + 1)
        horizon = max(physical.live_end, completed - 1)
        if horizon > physical.live_end:
            result[physical.id] = max(result.get(physical.id, 0), horizon)
    return result


def expert_bank_epochs(module, plan):
    """Prove the fixed stage bank's byte users and inter-launch completion."""
    if plan.expert_bank.nvfp4 is not None:
        return _nvfp4_epochs(module, plan)
    from flagmega.artifacts.source_layout import expert_pack_layer_encodings

    programs = module.metadata.get("kernel_program_partition")
    ancestors = program_ancestors(programs)
    if ancestors is None:
        raise IRVerificationError("Expert bank requires an explicit entry program DAG.")
    program_for = {call: program for program in programs for call in program.get("calls", ())}
    entry = plan.function_map[module.entry]
    values = dict(entry.values)
    buffers = plan.buffer_map
    root_names = plan.expert_bank.roots
    resolver = CallAccessResolver(module, plan, _node_accesses)
    stages = {}
    producers = {}

    def require_edge(before, after):
        if program_for[before]["symbol"] not in ancestors[program_for[after]["symbol"]]:
            raise IRVerificationError(f"Expert bank requires completion from {before!r} to {after!r}.")

    for node in function_nodes(module, module.function_map[module.entry]):
        if node.op not in {"tir.call", "tir.kernel", "builtin.call", "control.for"}:
            continue
        call = plan.call_map.get(node.id)
        stage = None if call is None else outlined_routed_stage(module, plan.function_map[call.callee])
        accesses = resolver.accesses(module.entry, node, values)
        bank_accesses = {(a.buffer, a.storage, a.mode) for a in accesses if a.storage in root_names}
        if stage is None:
            binds_bank = call is not None and any(
                buffers[actual].storage in root_names for _, actual in (*call.arguments, *call.results))
            if bank_accesses or binds_bank:
                raise IRVerificationError(f"Only an outlined routed stage may access expert bank storage ({node.id!r}).")
            continue
        tag, body, dispatch = stage
        program = program_for.get(node.id)
        if program is None or tuple(program["calls"]) != (node.id,):
            raise IRVerificationError("Each routed stage requires its own entry program and completion.")
        local = dict(plan.function_map[call.callee].values)
        arguments = dict(call.arguments)
        operands = tuple(arguments.get(local[input_id][0]) for input_id in body.inputs)
        if any(value is None for value in operands) or len(call.results) != 1:
            raise IRVerificationError("An outlined routed stage must use its typed call formals and result.")
        formal, output = call.results[0]
        if local[body.id] != (formal,):
            raise IRVerificationError("An outlined routed stage must return its kernel result.")
        named_inputs = {
            "gather": ("cold_mapped_base", "layer_desc", "expert_offsets"),
            "gate_up": ("resident_base", "stage_base", "layer_desc", "expert_offsets", None, None, "iq3s_grid"),
            "down": ("resident_base", "stage_base", "layer_desc", "expert_offsets"),
        }.get(tag, ())
        expected = {(value, name, "read") for value, name in zip(operands, named_inputs) if name is not None}
        if tag == "gather":
            expected.add((output, "stage_base", "write"))
        if expected != bank_accesses:
            raise IRVerificationError(f"Routed stage {node.id!r} has invalid expert bank reads or writes.")
        attrs = dispatch.semantic_attrs
        layer_id = attrs.get("layer_id")
        if tag in {"gather", "gate_up", "down"}:
            if type(layer_id) is not int or not 0 <= layer_id < 40:
                raise IRVerificationError(f"Routed stage {node.id!r} requires a verified trunk layer ID.")
            gate, down = expert_pack_layer_encodings(layer_id)
            expected_attrs = {
                "gate_up": dict(gate_weight_encoding=gate, up_weight_encoding=gate, intermediate_dim=512),
                "down": dict(down_weight_encoding=down, hidden_dim=2048),
                "gather": dict(stage_slot_bytes=STAGE_SLOT_BYTES),
            }[tag]
            if tag == "gather" and attrs.get("gate_weight_encoding") is not None:
                expected_attrs.update(gate_weight_encoding=gate, down_weight_encoding=down,
                                      hidden_dim=2048, intermediate_dim=512)
            if any(attrs.get(key, value) != value for key, value in expected_attrs.items()):
                raise IRVerificationError(f"Routed stage {node.id!r} specialization disagrees with its C3 descriptor.")
        stages[node.id] = (tag, layer_id, operands, output)
        producers[output] = node.id

    def producer(value, tag, consumer):
        call = producers.get(value)
        if call is None or stages[call][0] != tag:
            raise IRVerificationError(f"Routed stage {consumer!r} requires a {tag} result.")
        require_edge(call, consumer)
        return call

    epochs = {}
    used = set()
    for combine, (tag, _, operands, _) in stages.items():
        if tag != "combine":
            continue
        down = producer(operands[0], "down", combine)
        _, layer, down_inputs, parts = stages[down]
        swiglu = producer(down_inputs[5], "swiglu_q8", down)
        gate = producer(stages[swiglu][2][0], "gate_up", swiglu)
        _, gate_layer, gate_inputs, _ = stages[gate]
        hidden = producer(gate_inputs[5], "hidden_q8", gate)
        gather = producer(gate_inputs[1], "gather", gate)
        require_edge(gather, down)
        _, gather_layer, gather_inputs, stage = stages[gather]
        if (gather in epochs or layer != gate_layer or layer != gather_layer
                or down_inputs[1] != stage or down_inputs[4] != gather_inputs[3]
                or gate_inputs[4] != gather_inputs[3]):
            raise IRVerificationError("A routed epoch requires one gather/gate-up/down chain for the same layer and IDs.")
        # The down result and the routed scores are separate live readers of
        # combine. A new gather can reuse stage immediately after down.
        spans = [buffers[value].physical_access_span for value in (stage, parts, operands[1])]
        if any(left.may_alias(right) for i, left in enumerate(spans) for right in spans[i + 1:]):
            raise IRVerificationError("Combine parts and scores must have separate storage from stage and each other.")
        epochs[gather] = (layer, gather, gate, down, combine)
        used.update((gather, gate, hidden, swiglu, down, combine))
    if not epochs or used != set(stages):
        raise IRVerificationError("Each expert bank stage must belong to a complete routed epoch.")
    ordered = tuple(epochs[call] for call in stages if call in epochs)
    for previous, following in zip(ordered, ordered[1:]):
        require_edge(previous[3], following[1])
    return ordered


def _nvfp4_epochs(module, plan):
    """Prove the shared slot's gather, projection and reuse ordering in the entry."""
    from flagmega.ir.program_execution import ProgramExecution, ProgramInvocation
    from flagmega.ir.tir.kernel_dispatch import kernel_dispatch_for_call

    execution = module.metadata.get("kernel_program_execution")
    if execution is None:
        raise IRVerificationError("ModelOpt expert bank requires structured execution.")
    schedule = ProgramExecution.from_data(execution)
    entry = next(function for function in schedule.functions if function.function == module.entry)
    order = {step.symbol: i for i, step in enumerate(entry.steps) if isinstance(step, ProgramInvocation)}
    programs = module.metadata["kernel_program_partition"]
    program_for = {program["calls"][0]: order[program["symbol"]] for program in programs
                   if program["symbol"] in order and len(program["calls"]) == 1}

    layout = plan.expert_bank.nvfp4
    roots = plan.expert_bank.roots
    values = dict(plan.function_map[module.entry].values)
    buffers = plan.buffer_map
    resolver = CallAccessResolver(module, plan, _node_accesses)
    contracts = {
        "gather": ("cold_mapped_base", "layer_desc", "expert_offsets"),
        "nvfp4_gate_up": ("resident_base", "stage_base", "layer_desc", "expert_offsets"),
        "nvfp4_down": ("resident_base", "stage_base", "layer_desc", "expert_offsets"),
        "combine": (),
    }
    stages, producers = {}, {}
    for node in function_nodes(module, module.function_map[module.entry]):
        if node.op not in {"tir.call", "tir.kernel", "builtin.call", "control.for"}:
            continue
        dispatch = kernel_dispatch_for_call(module, node)
        tag = None if dispatch is None else dispatch.semantic_op.removeprefix("nn.routed_experts_")
        fused_combine = tag == "nn.gated_residual_inject" and len(node.inputs) == 7
        if fused_combine:
            tag = "combine"
        accesses = {(a.buffer, a.storage, a.mode) for a in resolver.accesses(module.entry, node, values)
                    if a.storage in roots}
        if tag not in contracts:
            if accesses:
                raise IRVerificationError(f"Only ModelOpt routed stages may access expert storage ({node.id!r}).")
            continue
        if node.id not in program_for:
            raise IRVerificationError("ModelOpt routed stages require independent launches.")
        operands = tuple(values[value][0] for value in node.inputs)
        if fused_combine:
            # The typed injection consumes the exact same Parts and Scores.
            # Its other operands may not bind any of the expert bank roots.
            operands = (operands[4], operands[6])
        output, = values[node.id]
        expected = {(value, name, "read") for value, name in zip(operands, contracts[tag])}
        if tag == "gather":
            expected.add((output, "stage_base", "write"))
        if accesses != expected:
            raise IRVerificationError(f"Routed stage {node.id!r} differs from its expert bank access contract.")
        attrs = dispatch.semantic_attrs
        required = {
            "gather": dict(stage_slot_bytes=layout.slot_bytes, hidden_dim=layout.hidden_dim,
                           intermediate_dim=layout.intermediate_dim, gate_weight_encoding="NVFP4",
                           down_weight_encoding="NVFP4"),
            "nvfp4_gate_up": dict(intermediate_dim=layout.intermediate_dim),
            "nvfp4_down": dict(hidden_dim=layout.hidden_dim),
            "combine": {},
        }[tag]
        layer = attrs.get("layer_id")
        if (any(attrs.get(key) != value for key, value in required.items())
                or tag != "combine" and (type(layer) is not int or not 0 <= layer < layout.num_layers)):
            raise IRVerificationError(f"Routed stage {node.id!r} differs from its ModelOpt specialization.")
        stages[node.id] = (tag, layer, operands, output)
        producers[output] = node.id

    def require_edge(before, after):
        if program_for[before] >= program_for[after]:
            raise IRVerificationError("ModelOpt expert stages must complete in their dependency order.")

    def producer(value, tag, consumer):
        call = producers.get(value)
        if call is None or stages[call][0] != tag:
            raise IRVerificationError(f"Routed stage {consumer!r} requires a {tag} result.")
        require_edge(call, consumer)
        return call

    epochs, used = [], set()
    for combine, (tag, _, operands, _) in stages.items():
        if tag != "combine":
            continue
        down = producer(operands[0], "nvfp4_down", combine)
        _, layer, down_inputs, parts = stages[down]
        gate_up = producer(down_inputs[5], "nvfp4_gate_up", down)
        _, gate_layer, gate_inputs, _ = stages[gate_up]
        gather = producer(gate_inputs[1], "gather", gate_up)
        _, gather_layer, gather_inputs, stage = stages[gather]
        if (gather in used or layer != gate_layer or layer != gather_layer or down_inputs[1] != stage
                or down_inputs[4] != gather_inputs[3] or gate_inputs[4] != gather_inputs[3]):
            raise IRVerificationError("A ModelOpt epoch must share one gather, layer and set of route IDs.")
        spans = [buffers[value].physical_access_span for value in (stage, parts, operands[1])]
        if any(left.may_alias(right) for i, left in enumerate(spans) for right in spans[i + 1:]):
            raise IRVerificationError("Combine parts and scores must have separate storage from stage and each other.")
        epochs.append((layer, gather, gate_up, down, combine))
        used.update((gather, gate_up, down, combine))
    if not epochs or used != set(stages):
        raise IRVerificationError("Each ModelOpt expert stage must belong to a complete routed epoch.")
    epochs.sort(key=lambda epoch: program_for[epoch[1]])
    for previous, following in zip(epochs, epochs[1:]):
        require_edge(previous[3], following[1])
    return tuple(epochs)


__all__ = ["completion_lifetime_ends"]
