# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Query transfer regions and verify publication across program boundaries."""

from __future__ import annotations

from flagmega.errors import IRVerificationError
from flagmega.ir import verify_buffer_plan
from flagmega.ir.tir import Barrier, For, KernelDispatch, iter_tir_children, synchronization_scope_name


def program_host_functions(module):
    """Host control scopes cannot inherit a callee's CTA pipeline lifetime."""
    from flagmega.ir.schemas.program_execution import ProgramInvocation, verify_program_execution
    plan = verify_program_execution(module)
    if plan is None:
        return frozenset()
    return frozenset(function.function for function in plan.functions
        if len(function.steps) != 1 or not isinstance(function.steps[0], ProgramInvocation))


def verify_program_publication(module, host_functions):
    """Check frame effects and the scope of publication between native launches."""
    from flagmega.ir.bufferization.access_analysis import _conflicts, _node_accesses, _requires_device
    from flagmega.ir.bufferization.call_accesses import CallAccessResolver
    from flagmega.ir.schemas.program_execution import ProgramInvocation, verify_program_execution
    plan = verify_buffer_plan(module)
    execution = verify_program_execution(module)
    requests = {p['symbol']: p for p in module.metadata['kernel_program_partition']}
    if any('depends_on' in p for p in requests.values()):
        raise IRVerificationError('Host pipeline publication requires the verified sequential program stream.')
    resolver = CallAccessResolver(module, plan, _node_accesses)
    for function in execution.functions:
        if function.function not in host_functions:
            continue
        bindings = dict(plan.function_map[function.function].values)
        history = []
        order = module.execution_function_map[function.function].body.fields
        positions, last_device_barrier = {}, -1
        for position, statement in enumerate(order):
            if isinstance(statement, Barrier) and synchronization_scope_name(statement.scope) == "device":
                last_device_barrier = position
            call = getattr(statement, "call_id", None)
            if call is not None:
                positions[call] = position, last_device_barrier
            if isinstance(statement, For):
                positions[f'{function.function}.{statement.loop_var.name}'] = position, last_device_barrier
        peer_history = []
        for ordinal, step in enumerate(function.steps):
            identities = requests[step.symbol]['calls'] if isinstance(step, ProgramInvocation) else (step.call,)
            accesses = []
            for identity in identities:
                # A uniform native loop is an indivisible typed program item.
                node = module.node_map.get(identity)
                if node is None:
                    node = next((n for n in module.nodes if n.op == 'control.for'
                                 and identity == f'{function.function}.{n.id}_iv'), None)
                if node is None:
                    raise IRVerificationError('Program publication has no physical executable item.')
                entry_accesses = resolver.accesses(function.function, node, bindings)
                position, device_barrier = positions[identity]
                for access in entry_accesses:
                    for before, previous_position, previous in peer_history:
                        if (before != ordinal and previous_position > device_barrier
                                and (_requires_device(previous) or _requires_device(access))
                                and _conflicts(previous, access)):
                            raise IRVerificationError(
                                f'Chip-local launch completion cannot publish a peer-device dependency: '
                                f'@{function.function} {previous.node}/{previous.buffer} -> '
                                f'{access.node}/{access.buffer}.')
                peer_history.extend((ordinal, position, access) for access in entry_accesses)
                accesses.extend(entry_accesses)
            _verify_publication_accesses(accesses, history, function.function, ordinal, plan)
            history.extend((ordinal, access) for access in accesses)


def _verify_publication_accesses(accesses, history, function, ordinal, plan):
    """A retired physical frame is dead only after complete ordered writes."""
    from flagmega.ir.bufferization import MemorySharingScope
    from flagmega.ir.core.memory_effect import MemoryAccessMode
    initialized = []
    for access in accesses:
        for before, writer in history if access.effect.physical_mode & MemoryAccessMode.READ else ():
            if (
                before == ordinal
                or writer.physical_id != access.physical_id
                or not writer.effect.physical_mode & MemoryAccessMode.WRITE
                or max(writer.offset, access.offset)
                >= min(writer.offset + writer.nbytes, access.offset + access.nbytes)
            ):
                continue
            begin, end = (
                max(writer.offset, access.offset),
                min(writer.offset + writer.nbytes, access.offset + access.nbytes),
            )
            cursor = begin
            for lo, hi in sorted((value.offset, value.offset + value.nbytes) for value in initialized
                    if value.physical_id == access.physical_id):
                if lo > cursor:
                    break
                cursor = max(cursor, hi)
            if cursor >= end:
                # Earlier writes in this native invocation completely
                # initialize the reused byte span. A retired frame's
                # old value is no longer live at this read.
                continue
            if (
                access.sharing_scope is not MemorySharingScope.CHIP
                or writer.sharing_scope is not MemorySharingScope.CHIP
            ):
                raise IRVerificationError(
                    f"A Shared/BLOCK/private value crosses a native program publication boundary: "
                    f"@{function} step{before} {writer.node}/{writer.buffer} "
                    f"{writer.sharing_scope.value} [{writer.offset},{writer.offset + writer.nbytes}) -> "
                    f"step{ordinal} {access.node}/{access.buffer} {access.sharing_scope.value} "
                    f"[{access.offset},{access.offset + access.nbytes}), role={plan.buffer_map[access.buffer].role}."
                )
        if access.effect.physical_mode & MemoryAccessMode.WRITE:
            initialized.append(access)


def _call_has_direct_transfer_pipeline(call, module) -> bool:
    primitive = module.kernel_callable_map.get(call.callee)
    if primitive is None:
        return False
    dispatch = _single_kernel_dispatch(primitive)
    return dispatch is not None and _transfer_pipeline(dispatch) is not None


def _single_kernel_dispatch(function):
    dispatches = tuple(
        child
        for child in iter_tir_children(function.body)
        if isinstance(child, KernelDispatch)
    )
    if len(dispatches) == 1:
        return dispatches[0]
    # ``iter_tir_children`` does not yield the root field itself.
    direct = tuple(
        value for value in function.body.fields
        if isinstance(value, KernelDispatch)
    )
    return direct[0] if len(direct) == 1 else None


def _transfer_pipeline(dispatch: KernelDispatch):
    selection = dispatch.microkernel
    return None if selection is None else selection.transfer_pipeline
