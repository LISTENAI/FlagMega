# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Selected kernel workspace requirement."""

from dataclasses import dataclass
from enum import Enum

from flagmega.errors import IRSchemaError
from flagmega.ir.bufferization.memory import MemorySpace
from flagmega.ir.core.model import TensorType
from flagmega.ir.tir.nodes.base import TIRNode, tir_node

_AUXILIARY_WORKSPACE_MEMORY_SPACES: dict[str, MemorySpace] = {}


def register_auxiliary_workspace_memory_space(space: MemorySpace) -> MemorySpace:
    """Register a function-scoped auxiliary device memory space declared by an op."""
    if not isinstance(space, MemorySpace):
        raise IRSchemaError("Auxiliary workspace memory space must be a MemorySpace.")
    existing = _AUXILIARY_WORKSPACE_MEMORY_SPACES.get(space.name)
    if existing is not None and existing != space:
        raise IRSchemaError(
            f"Auxiliary workspace memory space {space.name!r} is already registered with a different contract."
        )
    _AUXILIARY_WORKSPACE_MEMORY_SPACES[space.name] = space
    return space


def auxiliary_workspace_memory_space(name: str) -> MemorySpace | None:
    return _AUXILIARY_WORKSPACE_MEMORY_SPACES.get(name)


class WorkspaceLifetime(str, Enum):
    """How long caller-owned scratch contents must remain unaliased."""

    INVOCATION = "invocation"
    FUNCTION = "function"
    PERSISTENT_ZEROED = "persistent_zeroed"

    @property
    def buffer_role(self) -> str:
        return ("kernel_workspace_zeroed" if self is WorkspaceLifetime.PERSISTENT_ZEROED
                else "kernel_workspace")


@tir_node("workspace_requirement")
@dataclass(frozen=True)
class WorkspaceRequirement(TIRNode):
    name: str
    type: TensorType
    memory_space: str = "workspace"
    alignment: int = 256
    lifetime: WorkspaceLifetime = WorkspaceLifetime.INVOCATION

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.type, TensorType) or not self.memory_space:
            raise IRSchemaError("WorkspaceRequirement requires a name, TensorType and memory space.")
        if (
            isinstance(self.alignment, bool)
            or self.alignment <= 0
            or self.alignment & (self.alignment - 1)
        ):
            raise IRSchemaError("WorkspaceRequirement alignment must be a positive power of two.")
        object.__setattr__(self, "lifetime", WorkspaceLifetime(self.lifetime))


__all__ = [
    "WorkspaceLifetime",
    "WorkspaceRequirement",
    "auxiliary_workspace_memory_space",
    "register_auxiliary_workspace_memory_space",
]
