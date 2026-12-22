# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.ir.bufferization.alias import AliasInfo, AliasKind
from flagmega.ir.bufferization.allocation_record import AllocationRecord
from flagmega.ir.bufferization.descriptor import BufferDescriptor
from flagmega.ir.bufferization.function_plan import (
    CallBufferBinding,
    FunctionBufferPlan,
    KernelCallBufferBinding,
)
from flagmega.ir.bufferization.mem_span import MemSpan
from flagmega.ir.bufferization.memory import (
    AllocationPolicy,
    AllocationStrategy,
    MemoryAllocationScope,
    MemorySharingScope,
    MemorySpace,
)
from flagmega.ir.bufferization.memory_pool import (
    AffinePoolSize,
    CallMemoryPoolBinding,
    FunctionMemoryPool,
)
from flagmega.ir.bufferization.physical_buffer import AffinePlacement, PhysicalAllocation, PhysicalBuffer
from flagmega.ir.bufferization.plan import (
    BUFFER_PLAN_SCHEMA,
    BufferPlan,
)
from flagmega.ir.bufferization.synchronization import (
    SYNCHRONIZATION_SCHEMA,
    MemoryRange,
    MemorySynchronizationPlan,
    SynchronizationEvent,
)

__all__ = [
    "AffinePlacement",
    "AffinePoolSize",
    "AllocationPolicy",
    "AllocationRecord",
    "AllocationStrategy",
    "AliasInfo",
    "AliasKind",
    "BUFFER_PLAN_SCHEMA",
    "BufferDescriptor",
    "BufferPlan",
    "CallBufferBinding",
    "CallMemoryPoolBinding",
    "FunctionBufferPlan",
    "FunctionMemoryPool",
    "KernelCallBufferBinding",
    "MemoryAllocationScope",
    "MemorySharingScope",
    "MemorySpace",
    "MemSpan",
    "MemoryRange",
    "MemorySynchronizationPlan",
    "PhysicalAllocation",
    "PhysicalBuffer",
    "SYNCHRONIZATION_SCHEMA",
    "SynchronizationEvent",
]
