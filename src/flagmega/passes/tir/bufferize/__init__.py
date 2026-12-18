# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical bufferization analyses and transformations."""

from flagmega.ir.tir import register_buffer_planner
from flagmega.passes.tir.bufferize.allocation import AllocationResult, BufferAllocator, BufferLifetime
from flagmega.passes.tir.bufferize.allocators.first_fit import FirstFitBufferAllocator
from flagmega.passes.tir.bufferize.allocators.sat import SATAllocationResult, SATBufferAllocator
from flagmega.passes.tir.bufferize.analysis.alias_analysis import AliasAnalysis, AliasKind, PhysicalView
from flagmega.passes.tir.bufferize.planner import (
    BufferizationOptions,
    BufferPlanner,
    plan_buffers,
)
from flagmega.passes.tir.bufferize.policy import FttBufferizationPolicy
from flagmega.passes.tir.bufferize.synchronization import plan_memory_synchronization

make_buffer_plan = plan_buffers
register_buffer_planner(plan_buffers)

__all__ = [
    "BufferLifetime",
    "BufferAllocator",
    "AllocationResult",
    "FirstFitBufferAllocator",
    "BufferPlanner",
    "BufferizationOptions",
    "AliasAnalysis",
    "AliasKind",
    "PhysicalView",
    "FttBufferizationPolicy",
    "SATAllocationResult",
    "SATBufferAllocator",
    "plan_buffers",
    "make_buffer_plan",
    "plan_memory_synchronization",
]
