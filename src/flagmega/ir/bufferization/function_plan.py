# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical ABI records for TIR functions and calls."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from flagmega.errors import IRSchemaError
from flagmega.ir.bufferization.loop_carry import LoopCarryBinding
from flagmega.ir.bufferization.memory_pool import (
    CallMemoryPoolBinding,
    FunctionMemoryPool,
)

BufferBinding = tuple[tuple[str, tuple[str, ...]], ...]


def _bindings_to_data(values: BufferBinding) -> list[dict[str, object]]:
    return [{"node": node, "buffers": list(buffers)} for node, buffers in values]


def _bindings_from_data(values) -> BufferBinding:
    return tuple(
        (str(value["node"]), tuple(str(item) for item in value.get("buffers", ())))
        for value in values
    )


@dataclass(frozen=True)
class CallBufferBinding:
    call: str
    caller: str
    callee: str
    arguments: tuple[tuple[str, str], ...]
    results: tuple[tuple[str, str], ...]
    memory_pools: tuple[CallMemoryPoolBinding, ...]
    loop_carries: tuple[LoopCarryBinding, ...] = ()

    def __post_init__(self) -> None:
        for field in ("memory_pools", "arguments", "results", "loop_carries"):
            object.__setattr__(self, field, tuple(getattr(self, field)))
        if len({value.memory_space for value in self.memory_pools}) != len(self.memory_pools):
            raise IRSchemaError("Call memory-pool identities must be unique.")
        for name in ("call", "caller", "callee"):
            if not getattr(self, name):
                raise IRSchemaError(f"Call buffer binding requires non-empty {name}.")

    @cached_property
    def memory_pool_map(self) -> Mapping[str, CallMemoryPoolBinding]:
        return {value.memory_space: value for value in self.memory_pools}

    @property
    def workspace_pool(self) -> CallMemoryPoolBinding | None:
        return self.memory_pool_map.get("workspace") or (
            self.memory_pools[0] if len(self.memory_pools) == 1 else None
        )

    @property
    def workspace_allocation(self) -> str | None:
        pool = self.workspace_pool
        return None if pool is None else pool.allocation

    @property
    def workspace_offset(self) -> int:
        pool = self.workspace_pool
        return 0 if pool is None else pool.offset

    @property
    def workspace_bytes(self) -> int:
        pool = self.workspace_pool
        return 0 if pool is None else pool.scope_bytes

    def to_data(self) -> dict[str, object]:
        return {
            "call": self.call,
            "caller": self.caller,
            "callee": self.callee,
            "arguments": [
                {"formal": formal, "actual": actual} for formal, actual in self.arguments
            ],
            "results": [
                {"formal": formal, "actual": actual} for formal, actual in self.results
            ],
            "memory_pools": [value.to_data() for value in self.memory_pools],
            **({"loop_carries": [value.to_data() for value in self.loop_carries]} if self.loop_carries else {}),
        }

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> CallBufferBinding:
        if "memory_pools" not in data:
            raise IRSchemaError("CallBufferBinding requires memory_pools.")
        return cls(
            memory_pools=tuple(CallMemoryPoolBinding.from_data(value) for value in data["memory_pools"]),
            call=str(data["call"]),
            caller=str(data["caller"]),
            callee=str(data["callee"]),
            loop_carries=tuple(LoopCarryBinding.from_data(value) for value in data.get("loop_carries", ())),
            arguments=tuple(
                (str(value["formal"]), str(value["actual"]))
                for value in data.get("arguments", ())
            ),
            results=tuple(
                (str(value["formal"]), str(value["actual"]))
                for value in data.get("results", ())
            ),
        )



@dataclass(frozen=True)
class KernelCallBufferBinding:
    """Caller-owned scratch passed to one selected PrimFunction invocation."""

    call: str
    caller: str
    callee: str
    workspaces: tuple[tuple[str, str], ...]

    def to_data(self) -> dict[str, object]:
        return {
            "call": self.call,
            "caller": self.caller,
            "callee": self.callee,
            "workspaces": [
                {"formal": formal, "actual": actual}
                for formal, actual in self.workspaces
            ],
        }

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> KernelCallBufferBinding:
        return cls(
            call=str(data["call"]),
            caller=str(data["caller"]),
            callee=str(data["callee"]),
            workspaces=tuple(
                (str(value["formal"]), str(value["actual"]))
                for value in data.get("workspaces", ())
            ),
        )


@dataclass(frozen=True)
class FunctionBufferPlan:
    name: str
    parameters: BufferBinding
    outputs: BufferBinding
    memory_pools: tuple[FunctionMemoryPool, ...]
    calls: tuple[CallBufferBinding, ...] = ()
    kernel_calls: tuple[KernelCallBufferBinding, ...] = ()
    result_aliases: tuple[tuple[str, str], ...] = ()
    values: BufferBinding = ()

    def __post_init__(self) -> None:
        for field in ("memory_pools", "parameters", "outputs", "calls", "kernel_calls", "result_aliases", "values"):
            object.__setattr__(self, field, tuple(getattr(self, field)))
        if len({value.memory_space for value in self.memory_pools}) != len(self.memory_pools):
            raise IRSchemaError("Function memory-pool identities must be unique.")
        if not self.name:
            raise IRSchemaError("Function buffer plan requires a non-empty name.")

    @cached_property
    def memory_pool_map(self) -> Mapping[str, FunctionMemoryPool]:
        return {value.memory_space: value for value in self.memory_pools}

    @property
    def workspace_pool(self) -> FunctionMemoryPool:
        pool = self.memory_pool_map.get("workspace")
        if pool is not None:
            return pool
        if len(self.memory_pools) != 1:
            raise IRSchemaError(
                f"@{self.name} has multiple pools and no 'workspace' pool."
            )
        return self.memory_pools[0]

    @property
    def workspace_bytes(self) -> int:
        return self.workspace_pool.scope_bytes

    @property
    def workspace_alignment(self) -> int:
        return self.workspace_pool.alignment

    @property
    def allocations(self) -> tuple[str, ...]:
        return tuple(
            allocation
            for pool in self.memory_pools
            for allocation in pool.allocations
        )

    def to_data(self) -> dict[str, object]:
        return {
            "name": self.name,
            "parameters": _bindings_to_data(self.parameters),
            "outputs": _bindings_to_data(self.outputs),
            "memory_pools": [value.to_data() for value in self.memory_pools],
            "calls": [value.to_data() for value in self.calls],
            "kernel_calls": [value.to_data() for value in self.kernel_calls],
            "result_aliases": [
                {"result": result, "parameter": parameter}
                for result, parameter in self.result_aliases
            ],
            "values": _bindings_to_data(self.values),
        }

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> FunctionBufferPlan:
        if "memory_pools" not in data:
            raise IRSchemaError("FunctionBufferPlan requires memory_pools.")
        return cls(
            memory_pools=tuple(FunctionMemoryPool.from_data(value) for value in data["memory_pools"]),
            name=str(data["name"]),
            parameters=_bindings_from_data(data.get("parameters", ())),
            outputs=_bindings_from_data(data.get("outputs", ())),
            calls=tuple(
                CallBufferBinding.from_data(value)
                for value in data.get("calls", ())
            ),
            kernel_calls=tuple(
                KernelCallBufferBinding.from_data(value)
                for value in data.get("kernel_calls", ())
            ),
            result_aliases=tuple(
                (str(value["result"]), str(value["parameter"]))
                for value in data.get("result_aliases", ())
            ),
            values=_bindings_from_data(data.get("values", ())),
        )



__all__ = [
    "BufferBinding",
    "CallBufferBinding",
    "CallMemoryPoolBinding",
    "FunctionBufferPlan",
    "FunctionMemoryPool",
    "KernelCallBufferBinding",
]
