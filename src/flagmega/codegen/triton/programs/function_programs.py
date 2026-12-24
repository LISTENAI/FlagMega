# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Project root call bindings independently of reusable GPU entry definitions."""

from copy import deepcopy

from flagmega.abi.memory.function_pool_abi import typed_call_bindings
from flagmega.abi.package.runtime_binding import (
    DEVICE_CONTEXT_ARGUMENTS,
    DEVICE_CONTEXT_HANDLES,
    DEVICE_CONTEXT_MODE,
    describe_function_runtime_binding,
    runtime_dimension_arguments,
)
from flagmega.abi.programs.contracts import KERNEL_PROGRAM_FUNCTION_SCHEMA as KERNEL_PROGRAM_FUNCTION_SCHEMA
from flagmega.codegen.triton.layout.physical_access import emit_triton_scalar_type
from flagmega.errors import CodegenError
from flagmega.ir.schemas.execution_mesh import ExecutionMesh
from flagmega.ir.types.distributed_type import placement_from_data


def pipeline_entry_identity(pipeline):
    """Include every emitted resource/control property in entry reuse."""
    if pipeline is None:
        return None

    def freeze(value):
        if isinstance(value, dict):
            # These describe the invocation's physical binding or origin;
            # code uses the projected arguments, spans and canonical names.
            labels = {"call", "buffer_name", "physical_buffer", "descriptor_argument_bindings"}
            return tuple((key, freeze(item)) for key, item in sorted(value.items()) if key not in labels)
        if isinstance(value, (tuple, list)):
            return tuple(freeze(item) for item in value)
        return value

    keys = ("stages", "handoffs", "producer_events", "consumer_endpoints", "producer_endpoints",
            "auxiliary_endpoints", "auxiliary_events", "shared_arena_required_nbytes",
            "shared_arena_nbytes", "shared_arena_alignment_bytes", "consumer_warps",
            "producer_warps", "producer_registers")
    return freeze({key: pipeline.get(key) for key in keys})


def _canonical_pipeline(program, definition, call, names):
    """Rename a complete invocation's resources without changing its spans."""
    actual = program["pipeline_schedule"]
    formal = definition["schedule"]
    producer_calls = [e for e in actual["producer_events"] if e["kind"] == "function_call"]
    if len(producer_calls) != 1 or producer_calls[0]["call"] != call["call"]:
        raise CodegenError("Reusable pipeline entries require one complete producer/consumer invocation.")
    producer = producer_calls[0]
    bindings = {}
    for role, event in (("consumer", call), ("producer", producer)):
        bound = event.get("endpoint_bindings", {})
        if set(bound) != set(formal[role + "_endpoints"]) or set(bound.values()) != set(actual[role + "_endpoints"]):
            raise CodegenError("Reusable pipeline entry endpoints differ from the callee's complete ABI.")
        bindings.update(bound)
    if len(set(bindings.values())) != len(bindings):
        raise CodegenError("Reusable pipeline entry endpoint bindings must be one-to-one.")
    rename = {value: key for key, value in bindings.items()}
    if len(actual["stages"]) != len(formal["stages"]) or len(actual["handoffs"]) != len(formal["handoffs"]):
        raise CodegenError("Reusable pipeline entries require all callee resources.")
    _match_pipeline_stages(formal, bindings, actual, rename)
    for handoff in formal["handoffs"]:
        candidates = [h for h in actual["handoffs"] if h["reader_name"] == bindings[handoff["reader_name"]]]
        if len(candidates) != 1 or candidates[0]["writer_name"] != bindings[handoff["writer_name"]]:
            raise CodegenError("Reusable pipeline entry changes its handoff ownership.")
        bound = candidates[0]
        if any(bound.get(key) != handoff.get(key) for key in ("semantic", "repeated", "wrap_around")):
            raise CodegenError("Reusable pipeline entry changes its handoff lifetime.")
        rename[bound["id"]] = handoff["id"]
        rename[bound["pipe_name"]] = handoff["pipe_name"]

    def replace_names(value):
        if isinstance(value, str):
            return rename.get(value, value)
        if isinstance(value, dict):
            for key, item in value.items():
                value[key] = replace_names(item)
        elif isinstance(value, list):
            value[:] = [replace_names(item) for item in value]
        elif isinstance(value, tuple):
            return tuple(replace_names(item) for item in value)
        return value

    result = replace_names(deepcopy(actual))
    for role in ("consumer", "producer"):
        rewritten = []
        for event in result[role + "_events"]:
            if event["kind"] == "function_call":
                arguments = (*formal[role + "_endpoints"], *names)
                event = {**event, "arguments": ", ".join(arguments), "argument_expressions": arguments,
                         "endpoint_bindings": {name: name for name in formal[role + "_endpoints"]}}
            rewritten.append(event)
        result[role + "_events"] = rewritten
    return result


def _match_pipeline_stages(formal, bindings, actual, rename):
    matched = set()
    for stage in formal["stages"]:
        first = bindings[stage["channels"][0]["reader_name"]]
        candidates = [s for s in actual["stages"] if any(c["reader_name"] == first for c in s["channels"])]
        if len(candidates) != 1:
            raise CodegenError("Reusable pipeline entry has no unique bound stage.")
        instance = candidates[0]
        matched.add(instance["id"])
        rename[instance["id"]] = stage["id"]
        for key in ("producer_warps", "producer_registers", "auxiliary_consumer"):
            if instance.get(key) != stage.get(key):
                raise CodegenError("Reusable pipeline entry changes its selected role contract.")
        if len(instance["workspaces"]) != len(stage["workspaces"]) or len(instance["channels"]) != len(
            stage["channels"]
        ):
            raise CodegenError("Reusable pipeline entry changes its Shared workspace ABI.")
        for workspace, bound in zip(stage["workspaces"], instance["workspaces"], strict=True):
            for key in (
                "shape",
                "dtype",
                "element_type",
                "strides",
                "nbytes",
                "matrix_compatible",
                "pipe_owned",
                "consumer_owned",
            ):
                if bound.get(key) != workspace.get(key):
                    raise CodegenError("Reusable pipeline entry changes its Shared payload ABI.")
            rename[bound["variable"]] = workspace["variable"]
        for channel, bound in zip(stage["channels"], instance["channels"], strict=True):
            if (channel["name"] != bound["name"] or channel["capacity"] != bound["capacity"]
                    or [f["name"] for f in channel["fields"]] != [f["name"] for f in bound["fields"]]
                    or any(bindings[channel[key]] != bound[key] for key in ("reader_name", "writer_name"))):
                raise CodegenError("Reusable pipeline entry changes its channel ABI.")
            rename[bound["pipe_name"]] = channel["pipe_name"]
    if len(matched) != len(actual["stages"]):
        raise CodegenError("Reusable pipeline entry aliases distinct callee stages.")


def project_function_programs(module, descriptor, programs, launches):
    """Keep invocation IDs/DAGs; canonicalize code only by its complete ABI."""
    if not any(sum(e["kind"] not in {"barrier", "drain"} for e in p["entry_events"]) == 1
               and any(e["kind"] == "function_call" and (not e.get("endpoint_bindings") or p.get("pipeline_schedule"))
                       for e in p["entry_events"]) for p in programs):
        return False
    root = descriptor["runtime_binding"]
    signature = descriptor["signature_arguments"]
    indices = {name: i for i, name in enumerate(signature)}
    dynamic = set(descriptor["dynamic_argument_indices"])
    bank_roots = {pool["name"] for pool in root.get("pools", ()) if "expert_bank" in pool}
    entries = {}
    callees = {}
    physical_calls = {e["call"]: e for e in root["call_abi"]["events"] if e["kind"] == "function_call"}
    for program, launch in zip(programs, launches, strict=True):
        events = program["entry_events"]
        body = [e for e in events if e["kind"] not in {"barrier", "drain"}]
        function = (
            body[0]["callee"]
            if (
                len(body) == 1
                and body[0]["kind"] == "function_call"
                and (not body[0].get("endpoint_bindings") or program.get("pipeline_schedule"))
            )
            else None
        )
        launch["entry_function"] = function
        if function is None:
            launch["entry_symbol"] = program["symbol"]
            selected = [i for i, name in enumerate(signature) if name not in bank_roots]
            launch["argument_bindings"] = [dict(kind="argument", source=i) for i in selected]
            if bank_roots:
                # Routed calls must keep their typed stage wrappers. A
                # colocated ordinary program has no bank arguments at all.
                for event in body:
                    physical = physical_calls.get(event.get("call"), {})
                    if any(edge["actual_runtime_argument"] in bank_roots
                           for field in ("arguments", "results") for edge in physical.get(field, ())):
                        raise CodegenError("Expert bank calls require a projected function entry.")
                names = [signature[i] for i in selected]
                scalar_types = {
                    arg["name"]: emit_triton_scalar_type(arg["scalar_dtype"])
                    for arg in root["arguments"] if arg.get("runtime_value_kind") == "scalar"
                }
                typed = [f"{signature[i]}: {scalar_types[signature[i]]}" if signature[i] in scalar_types
                         else descriptor["typed_signature_arguments"][i] for i in selected]
                program.update(signature=",\n    ".join(typed), signature_arguments=names,
                               typed_signature_arguments=typed,
                               scalar_arguments=[name for name in names if name in descriptor["scalar_arguments"]])
                launch["dynamic_argument_indices"] = [i for i, root_index in enumerate(selected)
                                                       if root_index in dynamic]
            continue
        definition = next(d for d in program["device_functions"] if d["function"] == function)
        names = definition["signature_arguments"]
        pipeline = (
            _canonical_pipeline(program, definition, body[0], names) if program.get("pipeline_schedule") else None
        )
        if pipeline is not None:
            events = pipeline["consumer_events"]
            body = [e for e in events if e["kind"] not in {"barrier", "drain"}]
        if function not in callees:
            callees[function] = describe_function_runtime_binding(module, function_name=function)
        actuals = _actual_bindings(module, root, definition, body[0], names,
                                   callees[function], physical_calls[body[0]["call"]])
        actuals.update(body[0]["descriptor_argument_bindings"])
        bindings, parameters, typed, scalars, scoped = _bind_function_program_signature(
            names, descriptor, indices, actuals
        )
        # Fences can differ at the first use or after a peer completion.
        # Their executable scope/axis is part of entry identity, not call IDs.
        fences = tuple(
            ("call",)
            if e is body[0]
            else ("drain", tuple(e["endpoints"]))
            if e["kind"] == "drain"
            else ("barrier", e["scope"], e.get("barrier_axis_group_key"))
            for e in events
        )
        mesh = (
            (
                ExecutionMesh.from_data(launch["execution_mesh"]),
                placement_from_data(launch["data_placement"]),
                launch["program_kind"],
            )
            if "execution_mesh" in launch
            else None
        )
        key = (
            function,
            mesh,
            launch["num_warps"],
            tuple(launch["grid"]),
            fences,
            tuple((v["name"], v["stride"], v["dtype"]) for v in scoped),
            tuple(typed),
            body[0].get("participation_active", "True"),
            pipeline_entry_identity(pipeline),
        )
        canonical = entries.setdefault(key, program["symbol"])
        launch["entry_symbol"] = canonical
        launch["argument_bindings"] = bindings
        launch["dynamic_argument_indices"] = [i for i, v in enumerate(bindings)
                                               if v["kind"] != "immediate" and v["source"] in dynamic]
        if canonical != program["symbol"]:
            program["entry_alias"] = canonical
            continue
        program.update(signature=",\n    ".join(typed), signature_arguments=parameters,
                       typed_signature_arguments=typed, scalar_arguments=scalars,
                       scoped_entry_arguments=scoped, entry_inline_function=function)
        # This entry invokes the complete root once. Keeping another device
        # call here forces all invocation parameters into a fixed call ABI
        # before their first use. Inline this wrapper so constants can be
        # materialized where used; nested device-call boundaries stay intact.
        if pipeline is not None:
            program["pipeline_schedule"] = pipeline
        # Runtime preparation retains and validates the compiled pointer
        # alignment on every dynamic rebinding. Keep those facts at reusable
        # entries as well: losing them forces scalar state loads in a callee
        # that otherwise satisfies its register residency contract.
        program.pop("unspecialized_pointer_arguments", None)
        # Pass the existing function signature through unchanged. Each call
        # supplies its own values; no per-layer address becomes constexpr.
        arguments = (*pipeline["consumer_endpoints"], *names) if pipeline is not None else tuple(names)
        replacement = {**body[0], "arguments": ", ".join(arguments), "argument_expressions": tuple(arguments)}
        program["entry_events"] = [replacement if e is body[0] else e for e in events]
        if pipeline is not None:
            pipeline["consumer_events"] = program["entry_events"]
    return True


def _bind_function_program_signature(names, descriptor, indices, actuals):
    bindings, parameters, typed, scalars, scoped = [], [], [], [], []
    listenai_typed_roots = (
        {str(view["name"]) for view in descriptor.get("listenai_typed_pool_views", ())}
        if descriptor.get("platform") == "listenai" else set()
    )
    for name in names:
        if name == "device_dptr":
            context = (
                DEVICE_CONTEXT_ARGUMENTS
                if descriptor["device_context_abi"] == "runtime-handles/v2"
                else DEVICE_CONTEXT_HANDLES
            )
            for field in context:
                bindings.append(dict(kind="argument", source=indices[field]))
                parameters.append(field)
                typed.append(f"{field}: tl.constexpr" if field == DEVICE_CONTEXT_MODE else f"{field}: tl.int64")
                if field != DEVICE_CONTEXT_MODE:
                    scalars.append(field)
            continue
        value = dict(actuals[name])
        if value["kind"] != "immediate":
            typed_root = str(value["source"]) in listenai_typed_roots
            value["source"] = indices[value["source"]]
            if typed_root and value.get("linear_source") in indices:
                value["linear_source"] = indices[value["linear_source"]]
        bindings.append(value)
        parameters.append(name)
        scalar = value["kind"] in {"immediate", "scalar_argument"}
        dimension = name in runtime_dimension_arguments(descriptor["runtime_binding"]).values()
        typed.append(f"{name}: {emit_triton_scalar_type(value['dtype'])}" if scalar else name)
        if scalar or dimension:
            scalars.append(name)
        elif value["kind"] == "pointer":
            stride = value["scope_stride_bytes"]
            if stride:
                scoped.append(dict(name=name, stride=stride, dtype=emit_triton_scalar_type(value["dtype"])))
    return bindings, parameters, typed, scalars, scoped




def _actual_bindings(module, root, definition, call, signature, callee, physical):
    physical = {**physical, "call": physical.get("call", call.get("call"))}
    actuals = typed_call_bindings(module, root, signature, callee, physical,
                                  definition["function_pool_abi"])
    if definition.get("listenai_typed_pool_views"):
        from flagmega.abi.platforms.listenai.typed_pool_views import typed_view_call_binding

        actuals.update({
            str(view["name"]): typed_view_call_binding(root, view, physical)
            for view in definition["listenai_typed_pool_views"]
        })
    actuals.update({name: dict(kind="argument", source=name)
                    for name in runtime_dimension_arguments(callee).values() if name in signature})
    actuals.update(call["descriptor_argument_bindings"])
    return actuals
