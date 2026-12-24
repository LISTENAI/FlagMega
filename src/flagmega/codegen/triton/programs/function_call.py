# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Lower nested FunctionBufferPlan edges to Triton call expressions."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.abi.memory.pool_abi import emit_pool_scope_base
from flagmega.abi.package.runtime_binding import describe_function_runtime_binding, runtime_dimension_arguments
from flagmega.codegen.triton.layout.physical_access import (
    emit_scalar_immediate,
    emit_storage_pointer,
)
from flagmega.codegen.triton.templates import COUNTER_SLOT_ARGUMENT
from flagmega.errors import CodegenError
from flagmega.ir import IRModule


def _listenai_typed_pool_call_expressions(caller_binding, callee_binding, call_event):
    views = callee_binding.get("listenai_typed_pool_views", ())
    if not views:
        return {}
    from flagmega.abi.platforms.listenai.typed_pool_views import typed_view_call_expression

    return {
        str(view["name"]): typed_view_call_expression(caller_binding, view, call_event)
        for view in views
    }


def emit_function_call_arguments(
    module: IRModule,
    caller_binding: Mapping[str, object],
    call_event: Mapping[str, object],
    *,
    callee_binding: Mapping[str, object] | None = None,
) -> tuple[str, ...]:
    """Emit actuals in the callee's verified flattened signature order."""

    if call_event.get("kind") != "function_call":
        raise CodegenError("Triton function-call lowering requires a function event.")
    callee = str(call_event["callee"])
    if callee_binding is None:
        callee_binding = describe_function_runtime_binding(module, function_name=callee)
    elif callee_binding.get("function") != callee:
        raise CodegenError(f"Call {call_event['call']!r} has a binding for a different callee.")
    edges = {
        str(edge["formal"]): edge
        for edge in (*call_event["arguments"], *call_event["results"])
    }
    expressions: dict[str, str] = {}
    for argument in callee_binding["arguments"]:
        formal = str(argument["buffer"])
        try:
            edge = edges[formal]
        except KeyError as error:
            raise CodegenError(
                f"Call {call_event['call']!r} has no actual buffer for "
                f"@{callee} formal {formal!r}."
            ) from error
        actual = str(edge["actual_runtime_argument"])
        if edge["actual_runtime_value_kind"] == "immediate":
            expression = emit_scalar_immediate(edge["formal_abi"], actual)
        elif edge["actual_runtime_value_kind"] == "scalar":
            expression = actual
        else:
            expression = emit_storage_pointer(edge["actual_abi"], actual)
        expressions[str(argument["name"])] = expression

    caller_pools = {
        str(pool["storage"]): pool
        for pool in caller_binding["pools"]
    }
    frames = {
        str(frame["memory_space"]): frame
        for frame in call_event["memory_pools"]
    }
    for pool in callee_binding["pools"]:
        storage = str(pool["storage"])
        if any(str(view["storage"]) == storage for view in callee_binding.get("listenai_typed_pool_views", ())):
            continue
        try:
            caller_pool = caller_pools[storage]
        except KeyError as error:
            raise CodegenError(
                f"Call {call_event['call']!r} requires callee {storage!r} "
                "storage, but the caller has no such runtime pool."
            ) from error
        caller_pool_name = str(caller_pool["name"])
        frame = frames.get(storage)
        if frame is not None:
            offset = int(frame["offset"])
            scope_base = emit_pool_scope_base(caller_pool, caller_pool_name)
            expression = (
                scope_base if offset == 0 else f"({scope_base} + {offset})"
            )
        else:
            expression = caller_pool_name
        expressions[str(pool["name"])] = expression

    expressions.update(_listenai_typed_pool_call_expressions(caller_binding, callee_binding, call_event))

    callee_dims = runtime_dimension_arguments(callee_binding)
    try:
        source_signature = callee_binding.get("listenai_source_signature", callee_binding["signature"])
        result = tuple(
            expressions[str(name)] for name in source_signature
            if name not in {"device_dptr", COUNTER_SLOT_ARGUMENT} and name not in callee_dims.values()
        )
    except KeyError as error:
        raise CodegenError(
            f"Call {call_event['call']!r} did not bind callee signature "
            f"argument {error.args[0]!r}."
        ) from error
    # Chip/node coordinates are runtime context shared by every generated
    # helper.  It is deliberately outside the buffer ABI, so carry it
    # explicitly only when the caller's generated signature declares it.
    if "device_dptr" in caller_binding.get("signature", ()):
        result = (*result, "device_dptr")
    # Template counters reach only the functions that lead to their users.
    if COUNTER_SLOT_ARGUMENT in callee_binding["signature"]:
        result = (*result, COUNTER_SLOT_ARGUMENT)
    caller_dims = runtime_dimension_arguments(caller_binding)
    for symbol, name in callee_dims.items():
        if name in callee_binding["signature"]:
            if symbol not in caller_dims:
                raise CodegenError(f"Call {call_event['call']!r} has no source for runtime dimension {symbol!r}.")
            result = (*result, caller_dims[symbol])
    return result


__all__ = ["emit_function_call_arguments"]
