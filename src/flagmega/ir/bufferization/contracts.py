# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Structural contracts of a bufferized module."""

from __future__ import annotations

from itertools import pairwise

from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization.access_analysis import _node_accesses
from flagmega.ir.bufferization.call_accesses import CallAccessResolver, outlined_routed_stage
from flagmega.ir.bufferization.memory_pool import STAGE_SLOT_BYTES
from flagmega.ir.bufferization.plan import BufferPlan
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.core.model import IRModule
from flagmega.ir.schemas.program_order import program_ancestors


def shared_workspace_buffer_id(function_name: str, workspace_name: str) -> str:
    if not function_name or not workspace_name:
        raise ValueError("Shared workspace identity requires function and workspace names.")
    return f"@{function_name}.shared.{workspace_name}"


def expert_pack_layer_encodings(layer_id):
    """Encodings pinned by the existing C3 expert pack schema."""
    return ("IQ4_XS" if layer_id == 39 else "IQ3_S",
            "Q6_K" if layer_id in (34, 38, 39) else "IQ4_XS")


def expert_bank_epochs(module: IRModule, plan: BufferPlan) -> tuple[tuple[int, str, str, str, str], ...]:
    """Prove the fixed stage bank's byte users and inter-launch completion."""
    if plan.expert_bank.nvfp4 is not None:
        return _nvfp4_epochs(module, plan)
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
                raise IRVerificationError(
                    f"Only an outlined routed stage may access expert bank storage ({node.id!r})."
                )
            continue
        tag, layer_id, operands, output = _validate_routed_stage_contract(
            stage, program_for, node, plan, call, bank_accesses
        )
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
    _validate_bank_epoch_chains(stages, producer, require_edge, epochs, buffers, used)
    if not epochs or used != set(stages):
        raise IRVerificationError("Each expert bank stage must belong to a complete routed epoch.")
    ordered = tuple(epochs[call] for call in stages if call in epochs)
    for previous, following in pairwise(ordered):
        require_edge(previous[3], following[1])
    return ordered


def _validate_routed_stage_contract(stage, program_for, node, plan, call, bank_accesses):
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
    count = min(len(operands), len(named_inputs))
    expected = {
        (value, name, "read")
        for value, name in zip(operands[:count], named_inputs[:count], strict=True)
        if name is not None
    }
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
    return tag, layer_id, operands, output


def _validate_bank_epoch_chains(stages, producer, require_edge, epochs, buffers, used):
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
        if (
            gather in epochs
            or layer != gate_layer
            or layer != gather_layer
            or down_inputs[1] != stage
            or down_inputs[4] != gather_inputs[3]
            or gate_inputs[4] != gather_inputs[3]
        ):
            raise IRVerificationError(
                "A routed epoch requires one gather/gate-up/down chain for the same layer and IDs."
            )
        # The down result and the routed scores are separate live readers of
        # combine. A new gather can reuse stage immediately after down.
        spans = [buffers[value].physical_access_span for value in (stage, parts, operands[1])]
        if any(left.may_alias(right) for i, left in enumerate(spans) for right in spans[i + 1:]):
            raise IRVerificationError("Combine parts and scores must have separate storage from stage and each other.")
        epochs[gather] = (layer, gather, gate, down, combine)
        used.update((gather, gate, hidden, swiglu, down, combine))


def _nvfp4_epochs(module, plan):
    """Prove the shared slot's gather, projection and reuse ordering in the entry."""
    from flagmega.ir.schemas.program_execution import ProgramExecution, ProgramInvocation

    execution = module.metadata.get("kernel_program_execution")
    if execution is None:
        raise IRVerificationError("ModelOpt expert bank requires structured execution.")
    schedule = ProgramExecution.from_data(execution)
    entry = next(function for function in schedule.functions if function.function == module.entry)
    order = {step.symbol: i for i, step in enumerate(entry.steps) if isinstance(step, ProgramInvocation)}
    programs = module.metadata["kernel_program_partition"]
    program_for = {program["calls"][0]: order[program["symbol"]] for program in programs
                   if program["symbol"] in order and len(program["calls"]) == 1}

    isolated = {program["calls"][0] for program in programs if len(program["calls"]) == 1}
    stages, producers, grouped = _nvfp4_stages(module, plan, program_for, isolated)

    def require_edge(before, after):
        if program_for[before] >= program_for[after]:
            raise IRVerificationError("ModelOpt expert stages must complete in their dependency order.")

    def producer(value, tag, consumer):
        call = producers.get(value)
        if call is None or stages[call][0] != tag:
            raise IRVerificationError(f"Routed stage {consumer!r} requires a {tag} result.")
        require_edge(call, consumer)
        return call

    epochs, used = _nvfp4_epoch_chains(stages, producer, plan.buffer_map)
    if used != set(stages) or not any((epochs, grouped)):
        raise IRVerificationError("Each ModelOpt expert stage must belong to a complete routed epoch.")
    epochs.sort(key=lambda epoch: program_for[epoch[1]])
    for previous, following in pairwise(epochs):
        require_edge(previous[3], following[1])
    return tuple(epochs)


def _nvfp4_stages(module, plan, program_for, isolated):
    from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_for_call

    layout = plan.expert_bank.nvfp4
    roots = plan.expert_bank.roots
    values = dict(plan.function_map[module.entry].values)
    resolver = CallAccessResolver(module, plan, _node_accesses)
    contracts = {
        "gather": ("cold_mapped_base", "layer_desc", "expert_offsets"),
        "nvfp4_gate_up": ("resident_base", "stage_base", "layer_desc", "expert_offsets"),
        "nvfp4_down": ("resident_base", "stage_base", "layer_desc", "expert_offsets"),
        "combine": (),
    }
    stages, producers = {}, {}
    grouped = False
    grouped_parts = {}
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
        if tag == "nvfp4_grouped":
            _verify_grouped_expert_access(node, dispatch.semantic_attrs, values, accesses, plan, program_for)
            grouped = True
            if dispatch.semantic_attrs.get("return_parts"):
                grouped_parts[values[node.id][0]] = (node.id, values[node.inputs[5]][0])
            continue
        if accesses and node.id in plan.call_map and node.op != "control.for":
            _verify_grouped_expert_call(module, plan, resolver, node, isolated)
            grouped = True
            continue
        if tag not in contracts:
            if accesses:
                raise IRVerificationError(f"Only ModelOpt routed stages may access expert storage ({node.id!r}).")
            continue
        if node.id not in program_for:
            raise IRVerificationError("ModelOpt routed stages require independent launches.")
        if fused_combine:
            operands = tuple(values[node.inputs[index]][0] for index in (4, 6))
            parts, scores = operands
            if parts in grouped_parts:
                producer, expected_scores = grouped_parts[parts]
                if (accesses or scores != expected_scores or program_for[producer] >= program_for[node.id]
                        or plan.buffer_map[parts].physical_access_span.may_alias(
                            plan.buffer_map[scores].physical_access_span)):
                    raise IRVerificationError("Grouped NVFP4 combine requires the original, disjoint parts and scores.")
                continue
        else:
            operands = tuple(values[value][0] for value in node.inputs)
        output, = values[node.id]
        named_inputs = contracts[tag]
        expected = {(value, name, "read")
                    for value, name in zip(operands[:len(named_inputs)], named_inputs, strict=True)}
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

    return stages, producers, grouped


def _verify_grouped_expert_access(node, attrs, values, accesses, plan, isolated, *, actuals=None, layer=None):
    layout = plan.expert_bank.nvfp4
    ids = plan.buffer_map[values[node.inputs[4]][0]]
    hidden = plan.buffer_map[values[node.inputs[6]][0]]
    names = ("resident_base", "cold_mapped_base", "layer_desc", "expert_offsets")
    buffers = tuple(values[value][0] for value in node.inputs[:4])
    if actuals is not None:
        buffers = tuple(actuals.get(buffer, buffer) for buffer in buffers)
    expected = {(value, name, "read") for value, name in zip(buffers, names, strict=True)}
    layer = attrs.get("layer_id") if layer is None else layer
    if (accesses != expected or node.id not in isolated
            or ids.shape[-1] != layout.top_k or hidden.shape[-1] != layout.hidden_dim
            or attrs["intermediate_dim"] != layout.intermediate_dim
            or type(layer) is not int or not 0 <= layer < layout.num_layers):
        raise IRVerificationError("Grouped NVFP4 requires isolated readonly access to its typed expert bank.")


def _verify_grouped_expert_call(module, plan, resolver, node, isolated):
    from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_for_call

    call = plan.call_map[node.id]
    fn = module.function_map[call.callee]
    values = dict(plan.function_map[call.callee].values)
    actuals = dict(call.arguments)
    grouped = False
    for inner in function_nodes(module, fn):
        if inner.op not in {"tir.kernel", "tir.call", "control.for"}:
            continue
        accesses = {(a.buffer, a.storage, a.mode) for a in resolver.instantiate(
            call.caller, node, resolver.accesses(fn.name, inner, values),
        ) if a.storage in plan.expert_bank.roots}
        dispatch = kernel_dispatch_for_call(module, inner)
        if not accesses:
            continue
        if (grouped or dispatch is None or dispatch.semantic_op != "nn.routed_experts_nvfp4_grouped"):
            raise IRVerificationError("Only one isolated grouped projection may access a callee's expert bank.")
        layer = None
        if len(inner.inputs) == 8 and inner.inputs[-1] in fn.parameters:
            source = module.node_map[node.inputs[fn.parameters.index(inner.inputs[-1])]]
            while source.op in {"distributed.sharded_view", "tir.buffer_view"} and len(source.inputs) == 1:
                source = module.node_map[source.inputs[0]]
            if source.op in {"builtin.scalar_const", "tir.scalar_const"}:
                layer = source.attrs["value"]
        _verify_grouped_expert_access(inner, dispatch.semantic_attrs, values, accesses, plan, isolated,
                                      actuals=actuals, layer=layer)
        grouped = True
    if not grouped:
        raise IRVerificationError("An expert bank call must dispatch an isolated grouped projection.")


def _nvfp4_epoch_chains(stages, producer, buffers):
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
    return epochs, used
