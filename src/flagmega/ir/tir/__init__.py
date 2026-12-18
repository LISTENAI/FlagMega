# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""First-class tensor IR plus physical bufferization compatibility APIs."""

from flagmega.ir.bufferization import (
    AliasInfo,
    AliasKind,
    BufferDescriptor,
    BufferPlan,
    CallMemoryPoolBinding,
    FunctionMemoryPool,
    MemSpan,
    PhysicalAllocation,
    PhysicalBuffer,
)
from flagmega.ir.bufferization.verify import verify_buffer_plan
from flagmega.ir.tir.execution.execution import execution_calls_of, execution_items_of, verify_execution_functions
from flagmega.ir.tir.execution.execution_function import ExecutionFunction
from flagmega.ir.tir.execution.execution_kind import (
    KernelExecutionKind,
    kernel_execution_kind,
    kernel_execution_kind_for_call,
)
from flagmega.ir.tir.functional import T
from flagmega.ir.tir.kernels.kernel_definition import KernelDefinition
from flagmega.ir.tir.kernels.kernel_dispatch import KernelDispatch, kernel_dispatch_for_call, kernel_dispatch_of
from flagmega.ir.tir.kernels.kernel_invoke import KernelInvoke
from flagmega.ir.tir.kernels.microkernel_selection import TIRMicroKernelSelection
from flagmega.ir.tir.kernels.prim_call_binding import PrimCallBinding
from flagmega.ir.tir.kernels.prim_function import PrimFunction, PrimParameter, PrimParameterRole
from flagmega.ir.tir.kernels.prim_function_call import PrimFunctionCall
from flagmega.ir.tir.memory.inplace_alias_candidate import InplaceAliasCandidate
from flagmega.ir.tir.memory.inplace_transfer_partition import TIRInplaceTransferPartition
from flagmega.ir.tir.memory.memory_pool_frame import MemoryPoolFrame
from flagmega.ir.tir.memory.shared_workspace_descriptor import TIRSharedWorkspaceDescriptor
from flagmega.ir.tir.memory.synchronization_range import SynchronizationRange
from flagmega.ir.tir.memory.workspace_requirement import (
    WorkspaceLifetime,
    WorkspaceRequirement,
    auxiliary_workspace_memory_space,
    register_auxiliary_workspace_memory_space,
)
from flagmega.ir.tir.nodes.barrier import Barrier, BarrierScope, synchronization_scope_name
from flagmega.ir.tir.nodes.base import TIRCost, TIRNode, TIRStmt, TIRValue
from flagmega.ir.tir.nodes.binary import Binary
from flagmega.ir.tir.nodes.block import Block
from flagmega.ir.tir.nodes.buffer import Buffer, DistributedBufferStorageKind
from flagmega.ir.tir.nodes.buffer_load import BufferLoad
from flagmega.ir.tir.nodes.buffer_region import BufferRegion
from flagmega.ir.tir.nodes.buffer_store import BufferStore
from flagmega.ir.tir.nodes.buffer_tuple import BufferTuple
from flagmega.ir.tir.nodes.evaluate import Evaluate
from flagmega.ir.tir.nodes.for_loop import For, LoopMode, LoopPartition
from flagmega.ir.tir.nodes.if_then_else import IfThenElse
from flagmega.ir.tir.nodes.immediate import Immediate
from flagmega.ir.tir.nodes.let import Let
from flagmega.ir.tir.nodes.producer_consumer_region import ProducerConsumerRegion
from flagmega.ir.tir.nodes.range import Range
from flagmega.ir.tir.nodes.return_stmt import Return, ReturnBinding
from flagmega.ir.tir.nodes.scalar_var import ScalarVar
from flagmega.ir.tir.nodes.sequential import Sequential
from flagmega.ir.tir.nodes.value_ref import ValueRef
from flagmega.ir.tir.pipeline.auxiliary_consumer_contract import TIRAuxiliaryConsumerContract
from flagmega.ir.tir.pipeline.loop_carry import LoopCarry as LoopCarry
from flagmega.ir.tir.pipeline.pipeline_drain import PipelineDrain
from flagmega.ir.tir.pipeline.pipeline_handoff import PipelineHandoff
from flagmega.ir.tir.pipeline.pipeline_readiness import PipelineReadiness
from flagmega.ir.tir.pipeline.pipeline_stage import PipelineStage
from flagmega.ir.tir.pipeline.transfer_pipeline_channel import TIRTransferPipelineChannel
from flagmega.ir.tir.pipeline.transfer_pipeline_contract import TIRTransferPipelineContract
from flagmega.ir.tir.serde_verify.serialization import tir_from_data, tir_to_data
from flagmega.ir.tir.serde_verify.verify import verify_prim_function
from flagmega.ir.tir.serde_verify.visitor import TIRRewriter, TIRVisitor, estimate_tir_cost, iter_tir_children

_BUFFER_PLANNER_HOOK = None


def register_buffer_planner(planner) -> None:
    global _BUFFER_PLANNER_HOOK
    _BUFFER_PLANNER_HOOK = planner


def make_buffer_plan(module, *, alignment: int = 256, options=None, allocation_session=None) -> BufferPlan:
    """Compatibility entry point for a registered buffer planner."""
    if _BUFFER_PLANNER_HOOK is None:
        raise RuntimeError("Load flagmega.passes.tir.bufferize to register the buffer planner.")
    return _BUFFER_PLANNER_HOOK(
        module, alignment=alignment, options=options, allocation_session=allocation_session,
    )


__all__ = [
    "TIRInplaceTransferPartition",
    "KernelDefinition",
    "KernelInvoke",
    "AliasInfo",
    "AliasKind",
    "Barrier",
    "BarrierScope",
    "Binary",
    "Block",
    "Buffer",
    "BufferDescriptor",
    "BufferTuple",
    "BufferLoad",
    "BufferPlan",
    "BufferRegion",
    "BufferStore",
    "CallMemoryPoolBinding",
    "Evaluate",
    "ExecutionFunction",
    "For",
    "FunctionMemoryPool",
    "DistributedBufferStorageKind",
    "IfThenElse",
    "Immediate",
    "InplaceAliasCandidate",
    "KernelDispatch",
    "KernelExecutionKind",
    "Let",
    "LoopMode",
    "LoopPartition",
    "MemSpan",
    "MemoryPoolFrame",
    "PhysicalAllocation",
    "PhysicalBuffer",
    "PipelineDrain",
    "PipelineHandoff",
    "PipelineReadiness",
    "PipelineStage",
    "PrimCallBinding",
    "PrimFunction",
    "PrimFunctionCall",
    "PrimParameter",
    "ProducerConsumerRegion",
    "PrimParameterRole",
    "Range",
    "Return",
    "ReturnBinding",
    "ScalarVar",
    "Sequential",
    "T",
    "TIRAuxiliaryConsumerContract",
    "TIRCost",
    "TIRMicroKernelSelection",
    "TIRNode",
    "TIRRewriter",
    "TIRSharedWorkspaceDescriptor",
    "TIRStmt",
    "TIRTransferPipelineChannel",
    "TIRTransferPipelineContract",
    "TIRValue",
    "TIRVisitor",
    "estimate_tir_cost",
    "execution_calls_of",
    "execution_items_of",
    "iter_tir_children",
    "make_buffer_plan",
    "tir_from_data",
    "tir_to_data",
    "auxiliary_workspace_memory_space",
    "register_auxiliary_workspace_memory_space",
    "SynchronizationRange",
    "ValueRef",
    "WorkspaceLifetime",
    "WorkspaceRequirement",
    "kernel_dispatch_for_call",
    "kernel_dispatch_of",
    "kernel_execution_kind",
    "kernel_execution_kind_for_call",
    "verify_buffer_plan",
    "verify_execution_functions",
    "verify_prim_function",
    "synchronization_scope_name",
]
