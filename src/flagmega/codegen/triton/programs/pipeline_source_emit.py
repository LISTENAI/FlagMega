# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Assemble entry and device-function source schedules."""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping

from flagmega.abi.memory.descriptor_resources import DescriptorResources
from flagmega.abi.memory.function_pool_abi import (
    OFFSET_TABLE,
    ROW_INDEX,
    bank_row_strides,
    function_pool_aliases,
    function_pool_signature,
    plan_function_pool_abis,
)
from flagmega.codegen.triton.programs.pipeline_schedule_builder import (
    _PipelineSourceBuilder as _PipelineSourceBuilder,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    KernelEventFactory as KernelEventFactory,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _Context as _Context,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _elide_redundant_source_barriers as _elide_redundant_source_barriers,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _identifier as _identifier,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _induction_formal as _induction_formal,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _reuse_straight_line_resources as _reuse_straight_line_resources,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    _top_level_region as _top_level_region,
)
from flagmega.codegen.triton.programs.pipeline_transfer_emit import (
    source_signature_probe as source_signature_probe,
)
from flagmega.errors import CodegenError
from flagmega.ir import (
    IRModule,
    verify_buffer_plan,
)


def build_pipeline_source_schedule(
    module: IRModule,
    bindings: Mapping[str, Mapping[str, object]],
    encoded_calls: Mapping[str, list[dict[str, object]]],
    kernel_event_factory: KernelEventFactory,
    descriptor_instantiator: Callable,
    *,
    pool_function_arguments: bool = True,
    reuse_cta_pipes: bool = False,
) -> dict[str, object] | None:
    """Project the entry's explicit TIR region into producer/consumer source.

    This is intentionally a visitor over ``ProducerConsumerRegion`` rather
    than a scan for implementation names. Each ExecutionFunction has one
    formal role body; calls instantiate only its physical resource interface.

    ``pool_function_arguments`` selects the reusable-function calling
    convention. When set, a callee's buffer formals whose origin is provable
    at every call site are folded into a pool base plus a displacement read
    from a generated offset table. A consumer whose own device-function ABI
    passes one pointer per buffer -- the C++ backend -- clears it, because
    those formals would otherwise arrive as pool arithmetic it cannot type or
    emit. The default preserves the pooled convention.
    """

    execution = module.execution_function_map.get(module.entry)
    if execution is None:
        return None
    # Keyed by (function name, called-from-a-loop): a loop call site needs
    # its own definition because its handoffs release reusable slots.
    definitions: dict[tuple[str, bool], dict[str, object]] = {}
    active: list[str] = []
    row_strides = bank_row_strides(module, verify_buffer_plan(module))
    pool_abis, offset_tables = (
        plan_function_pool_abis(bindings, row_strides, entry=module.entry)
        if pool_function_arguments else ({}, [])
    )
    from flagmega.contracts.codegen import lower_native_program
    from flagmega.ir.tir.pipeline.transfer_pipeline_regions import program_host_functions
    host_functions = program_host_functions(module)

    def build_function(name, in_loop=False, incoming_readiness=None):
        # The entry is never a loop body, so keep it on one key: a second
        # copy would be emitted as an uncalled device function.
        key = (name, bool(in_loop) and name != module.entry)
        incoming_contract = None if incoming_readiness is None else (
            incoming_readiness.before_call_id, incoming_readiness.readonly_parameters)
        if key in definitions:
            if definitions[key].get("incoming_readiness_contract") != incoming_contract:
                raise CodegenError(
                    "One reusable function must have one incoming readiness ABI; "
                    "use distinct typed functions for ungated and gated invocations.")
            return definitions[key]
        if name in active:
            raise CodegenError("Recursive pipeline function: " + " -> ".join((*active, name)))
        active.append(name)
        signature = tuple(str(value) for value in bindings[name]["signature"])
        pool_abi = pool_abis.get(name)
        actuals = {value: value for value in signature}
        actuals.update(function_pool_aliases(pool_abi))
        if offset_tables:
            actuals[OFFSET_TABLE] = OFFSET_TABLE
        context = _Context(name, actuals,
                           {value: (value, 0) for value in signature}, {}, ())
        function = module.execution_function_map[name]
        body = _top_level_region(function.body, name) or function.body
        builder = _PipelineSourceBuilder(
            module, bindings, encoded_calls, kernel_event_factory,
            build_function, descriptor_instantiator, pool_abis, bool(offset_tables),
        )
        builder.descriptor_specs = DescriptorResources(formal_origins=name != module.entry)
        builder.row_index_formal = ROW_INDEX in source_signature_probe(
            signature, pool_abi, bool(offset_tables)
        )
        builder.in_loop = bool(in_loop)
        builder.incoming_readiness = incoming_readiness
        builder.loop_variable = _induction_formal(module, name) if in_loop else None
        builder.host_scope = name in host_functions
        schedule = builder.build(body, context)
        native_schedules = {}
        if name in host_functions:
            for request in module.metadata['kernel_program_partition']:
                if request.get('function', module.entry) != name:
                    continue
                local = lower_native_program(module, function, request)
                native = _PipelineSourceBuilder(module, bindings, encoded_calls, kernel_event_factory,
                    build_function, descriptor_instantiator, pool_abis, bool(offset_tables))
                native.descriptor_specs = builder.descriptor_specs
                native.row_index_formal = builder.row_index_formal
                native_schedules[request['symbol']] = native.build(
                    _top_level_region(local.body, name) or local.body, context)
        source_signature = function_pool_signature(
            (*signature, *builder.descriptor_specs.parameters()), pool_abi,
            has_tables=bool(offset_tables),
        )
        result = {
            "function": name,
            "symbol": f"_flagmega_function_{_identifier(name)}",
            "signature_arguments": source_signature,
            "logical_signature_arguments": list(signature),
            "typed_signature_arguments": list(source_signature),
            "function_pool_abi": pool_abi,
            **({"listenai_typed_pool_views": bindings[name]["listenai_typed_pool_views"]}
               if bindings[name].get("listenai_typed_pool_views") else {}),
            "host_tensor_descriptor_specs": builder.descriptor_specs,
            "schedule": schedule,
            **({'host_control_scope': True, 'native_program_schedules': native_schedules}
               if name in host_functions else {}),
        }
        if incoming_contract is not None:
            result["incoming_readiness_contract"] = incoming_contract
        definitions[key] = result
        active.pop()
        return result

    root = build_function(module.entry)
    _compact_duplicate_function_actuals(root["schedule"], tuple(definitions.values()))
    if reuse_cta_pipes and not host_functions:
        for (_, in_loop), definition in definitions.items():
            schedule = definition["schedule"]
            if not in_loop and not schedule["auxiliary_events"] and schedule["producer_warps"] == 1:
                _elide_redundant_source_barriers(schedule["consumer_events"], schedule["producer_events"])
        _reuse_straight_line_resources(root["schedule"], definitions, encoded_calls)
    return {
        **root["schedule"],
        "host_tensor_descriptor_specs": root["host_tensor_descriptor_specs"],
        "device_functions": [
            definition for (name, _in_loop), definition in definitions.items()
            if name != module.entry or name in host_functions
        ],
        "function_offset_tables": offset_tables,
    }


def _compact_duplicate_function_actuals(root_schedule, definitions):
    """Share formals whose direct SSA actual is equal at every role call.

    Tensor-map rebasing can reuse one descriptor for Q/K/V. Preserving three
    independent pointer formals would throw away that already-proven equality
    at the kernel-function boundary. Expressions with loads or calls are not
    SSA identity proofs and are deliberately excluded here.
    """
    schedules = tuple(
        {
            id(schedule): schedule
            for schedule in (
                root_schedule,
                *(definition["schedule"] for definition in definitions),
                *(
                    schedule
                    for definition in definitions
                    for schedule in definition.get("native_program_schedules", {}).values()
                ),
            )
        }.values()
    )
    events = [
        event
        for schedule in schedules
        for role in ("consumer", "producer", "auxiliary")
        for event in schedule[f"{role}_events"]
    ]
    for definition in definitions:
        if definition.get('host_control_scope'):
            continue
        calls = [event for event in events if event["kind"] == "function_call"
                 and event["callee"] == definition["function"]]
        if not calls:
            continue
        signature = list(definition["signature_arguments"])
        prefix = {id(call): len(call["argument_expressions"]) - len(signature) for call in calls}
        retained = []
        aliases = {}
        removed = set()
        for index, name in enumerate(signature):
            actuals = [call["argument_expressions"][prefix[id(call)] + index] for call in calls]
            if all(actual.isidentifier() for actual in actuals):
                anchor = next((other for other in retained if all(
                    call["argument_expressions"][prefix[id(call)] + other] == actual
                    for call, actual in zip(calls, actuals, strict=True)
                )), None)
                if anchor is not None:
                    aliases[name] = signature[anchor]
                    removed.add(index)
                    continue
            retained.append(index)
        if not aliases:
            continue
        definition["signature_arguments"] = [signature[index] for index in retained]
        definition["typed_signature_arguments"] = [
            definition["typed_signature_arguments"][index] for index in retained
        ]
        definition["duplicate_argument_aliases"] = aliases
        for call in calls:
            first = prefix[id(call)]
            arguments = tuple(value for index, value in enumerate(call["argument_expressions"])
                              if index < first or index - first not in removed)
            call["argument_expressions"] = arguments
            call["arguments"] = ", ".join(arguments)

        class Rename(ast.NodeTransformer):
            def __init__(self, names):
                self.names = names

            def visit_Name(self, node):
                return ast.copy_location(ast.Name(self.names.get(node.id, node.id), node.ctx), node)

        for role in ("consumer", "producer", "auxiliary"):
            for event in definition["schedule"][f"{role}_events"]:
                if "arguments" not in event:
                    continue
                parsed = Rename(aliases).visit(ast.parse(f"_call({event['arguments']})", mode="eval").body)
                arguments = tuple(ast.unparse(argument) for argument in parsed.args)
                event["arguments"] = ", ".join(arguments)
                if "argument_expressions" in event:
                    event["argument_expressions"] = arguments
