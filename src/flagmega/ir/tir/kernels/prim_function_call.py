# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""A first-class call in a bufferized execution schedule."""

from __future__ import annotations

from dataclasses import dataclass

from flagmega.errors import IRSchemaError
from flagmega.ir.tir.kernels.prim_call_binding import PrimCallBinding
from flagmega.ir.tir.memory.memory_pool_frame import MemoryPoolFrame
from flagmega.ir.tir.nodes.base import TIRStmt, tir_node
from flagmega.ir.tir.nodes.buffer import Buffer


@tir_node("prim_function_call")
@dataclass(frozen=True)
class PrimFunctionCall(TIRStmt):
    """Invoke a kernel or another execution function with physical bindings.

    ``arguments/results/workspaces`` name BufferPlan objects rather than SSA
    expressions.  The call is therefore editable and executable after graph
    lowering without asking codegen to rediscover the ABI from a model graph.
    Shared buffers are caller-arena views and make interprocedural pipeline
    alias analysis independent of template or model names.
    """

    call_id: str
    callee: str
    arguments: tuple[PrimCallBinding, ...] = ()
    results: tuple[PrimCallBinding, ...] = ()
    workspaces: tuple[PrimCallBinding, ...] = ()
    shared_workspace_buffers: tuple[Buffer, ...] = ()
    transfer_sources: tuple[str, ...] = ()
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()
    effect_kind: str = "pure"
    effect_resource: str | None = None
    memory_pools: tuple[MemoryPoolFrame, ...] = ()
    dependencies: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "arguments", "results", "workspaces", "shared_workspace_buffers",
            "transfer_sources", "reads", "writes", "memory_pools", "dependencies",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        validate_physical_bindings(self)

    @property
    def memory_pool_map(self) -> dict[str, MemoryPoolFrame]:
        return {value.memory_space: value for value in self.memory_pools}

    @property
    def workspace_pool(self) -> MemoryPoolFrame | None:
        return self.memory_pool_map.get("workspace") or (
            self.memory_pools[0] if len(self.memory_pools) == 1 else None
        )

    @property
    def workspace_offset(self) -> int:
        pool = self.workspace_pool
        return 0 if pool is None else pool.offset

    @property
    def workspace_nbytes(self) -> int:
        pool = self.workspace_pool
        return 0 if pool is None else pool.nbytes


def validate_physical_bindings(operation):
    """Shared actual-buffer/effect contract; only function calls own frames."""
    object.__setattr__(operation, "arguments", tuple(operation.arguments))
    object.__setattr__(operation, "results", tuple(operation.results))
    object.__setattr__(operation, "workspaces", tuple(operation.workspaces))
    object.__setattr__(
        operation, "shared_workspace_buffers", tuple(operation.shared_workspace_buffers)
    )
    object.__setattr__(operation, "transfer_sources", tuple(operation.transfer_sources))
    object.__setattr__(operation, "reads", tuple(operation.reads))
    object.__setattr__(operation, "writes", tuple(operation.writes))
    object.__setattr__(operation, "dependencies", tuple(operation.dependencies))
    if not operation.call_id or not operation.callee:
        raise IRSchemaError("PrimFunctionCall requires non-empty call and callee names.")
    for name, bindings in (
        ("argument", operation.arguments),
        ("result", operation.results),
        ("workspace", operation.workspaces),
    ):
        if any(not isinstance(value, PrimCallBinding) for value in bindings):
            raise IRSchemaError(
                f"PrimFunctionCall {name} bindings must be PrimCallBinding values."
            )
        formals = tuple(value.formal for value in bindings)
        if len(set(formals)) != len(formals):
            raise IRSchemaError(
                f"PrimFunctionCall {operation.call_id!r} has duplicate {name} formals."
            )
    if any(
        not isinstance(value, Buffer) for value in operation.shared_workspace_buffers
    ):
        raise IRSchemaError(
            "PrimFunctionCall shared workspaces must be typed TIR Buffers."
        )
    actuals = {
        value.actual
        for value in (*operation.arguments, *operation.results, *operation.workspaces)
    }
    if not set(operation.transfer_sources).issubset(actuals):
        raise IRSchemaError(
            "PrimFunctionCall transfer sources must reference physical call bindings."
        )
    if not set(operation.reads).issubset(actuals) or not set(operation.writes).issubset(actuals):
        raise IRSchemaError(
            "PrimFunctionCall effects must reference physical call bindings."
        )
    if not operation.effect_kind:
        raise IRSchemaError("PrimFunctionCall requires a non-empty effect kind.")
    if any(not isinstance(value, MemoryPoolFrame) for value in operation.memory_pools):
        raise IRSchemaError(
            "PrimFunctionCall memory pools must be MemoryPoolFrame values."
        )
    if len({value.memory_space for value in operation.memory_pools}) != len(
        operation.memory_pools
    ):
        raise IRSchemaError(
            f"PrimFunctionCall {operation.call_id!r} has duplicate memory-pool frames."
        )
    if (
        any(not value for value in operation.dependencies)
        or len(set(operation.dependencies)) != len(operation.dependencies)
        or operation.call_id in operation.dependencies
    ):
        raise IRSchemaError(
            "PrimFunctionCall dependencies must be unique non-empty call ids "
            "and cannot contain the call itoperation."
        )


__all__ = ["PrimFunctionCall"]
