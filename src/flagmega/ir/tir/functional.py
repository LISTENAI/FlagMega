# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Statically declared, snake-case TIR construction namespace."""

from flagmega.ir.bufferization import MemSpan, PhysicalBuffer
from flagmega.ir.tir.execution.execution_function import ExecutionFunction
from flagmega.ir.tir.kernels.kernel_definition import KernelDefinition
from flagmega.ir.tir.kernels.kernel_dispatch import KernelDispatch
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
from flagmega.ir.tir.memory.workspace_requirement import WorkspaceLifetime, WorkspaceRequirement
from flagmega.ir.tir.nodes.barrier import Barrier, BarrierScope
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
from flagmega.ir.tir.pipeline.loop_carry import LoopCarry
from flagmega.ir.tir.pipeline.pipeline_drain import PipelineDrain
from flagmega.ir.tir.pipeline.pipeline_handoff import PipelineHandoff
from flagmega.ir.tir.pipeline.pipeline_readiness import PipelineReadiness
from flagmega.ir.tir.pipeline.pipeline_stage import PipelineStage
from flagmega.ir.tir.pipeline.transfer_pipeline_channel import TIRTransferPipelineChannel
from flagmega.ir.tir.pipeline.transfer_pipeline_contract import TIRTransferPipelineContract


class T:
    """Typed aliases retain constructor signatures and IDE completion."""

    physical_buffer = PhysicalBuffer
    kernel_definition = KernelDefinition
    kernel_invoke = KernelInvoke
    barrier = Barrier
    mem_span = MemSpan
    scalar_var = ScalarVar
    immediate = Immediate
    binary = Binary
    range = Range
    buffer = Buffer
    buffer_tuple = BufferTuple
    buffer_region = BufferRegion
    buffer_load = BufferLoad
    buffer_store = BufferStore
    value_ref = ValueRef
    inplace_alias_candidate = InplaceAliasCandidate
    kernel_dispatch = KernelDispatch
    microkernel_selection = TIRMicroKernelSelection
    memory_pool_frame = MemoryPoolFrame
    shared_workspace_descriptor = TIRSharedWorkspaceDescriptor
    synchronization_range = SynchronizationRange
    transfer_pipeline_channel = TIRTransferPipelineChannel
    inplace_transfer_partition = TIRInplaceTransferPartition
    auxiliary_consumer_contract = TIRAuxiliaryConsumerContract
    transfer_pipeline_contract = TIRTransferPipelineContract
    workspace_requirement = WorkspaceRequirement
    evaluate = Evaluate
    execution_function = ExecutionFunction
    sequential = Sequential
    for_loop = For
    loop_carry = LoopCarry
    let = Let
    if_then_else = IfThenElse
    block = Block
    return_binding = ReturnBinding
    return_ = Return
    prim_parameter = PrimParameter
    prim_function = PrimFunction
    prim_call_binding = PrimCallBinding
    prim_function_call = PrimFunctionCall
    pipeline_stage = PipelineStage
    pipeline_drain = PipelineDrain
    pipeline_handoff = PipelineHandoff
    pipeline_readiness = PipelineReadiness
    producer_consumer_region = ProducerConsumerRegion

    LoopMode = LoopMode
    BarrierScope = BarrierScope
    LoopPartition = LoopPartition
    PrimParameterRole = PrimParameterRole
    DistributedBufferStorageKind = DistributedBufferStorageKind
    WorkspaceLifetime = WorkspaceLifetime


__all__ = ["T"]
