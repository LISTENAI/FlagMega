# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Allocate physical spans, memory arenas, and kernel workspace."""

from __future__ import annotations

from collections import (
    Counter,
    defaultdict,
)
from collections.abc import Sequence
from itertools import pairwise
from math import (
    gcd,
    prod,
)

from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization import (
    AliasInfo,
    AliasKind,
    AllocationStrategy,
    BufferDescriptor,
    KernelCallBufferBinding,
    MemoryAllocationScope,
    MemSpan,
    PhysicalBuffer,
)
from flagmega.ir.bufferization.allocation_record import AllocationRecord
from flagmega.ir.core.model import DistributedType, Function, TensorType, logical_type
from flagmega.ir.types.dim_expr import dim
from flagmega.ir.types.distributed_storage import DistributedBufferStorageKind
from flagmega.ir.types.distributed_type import block_owner_count, local_shape, placement_owner_count
from flagmega.passes.tir.analysis.shared_workspace import shared_workspace_buffer_id
from flagmega.passes.tir.bufferize.allocation import (
    BufferLifetime,
    usable_capacity,
)
from flagmega.passes.tir.bufferize.analysis.alignment import effective_alignment
from flagmega.passes.tir.bufferize.analysis.graph import callee_first_functions, function_nodes
from flagmega.passes.tir.bufferize.analysis.liveness import _distributed_storage_kind as _distributed_storage_kind
from flagmega.passes.tir.bufferize.analysis.liveness import _dynamic_logical_shape
from flagmega.passes.tir.bufferize.analysis.liveness import _finite_dimension as _finite_dimension
from flagmega.passes.tir.bufferize.analysis.liveness import _tensor_type as _tensor_type


class ArenaAllocator:
    def _plan_prim_function_shared_workspaces(self) -> None:
        """Lay out each kernel's workspaces, then separate neighboring stages."""

        from flagmega.ir.tir import kernel_dispatch_of

        functions = {}
        for function in self.module.kernel_callable_map.values():
            dispatch = kernel_dispatch_of(function)
            if dispatch is not None and dispatch.shared_workspace_buffers:
                functions[function.name] = dispatch
        if not functions:
            return
        if self.shared_space is None:
            raise IRVerificationError(
                "Selected microkernel shared workspaces have no 'shared' memory space."
            )
        if not self.shared_space.supports_lifetime_reuse:
            raise IRVerificationError("Shared memory must support lifetime allocation.")

        allocations = {}
        for name, dispatch in functions.items():
            buffers = dispatch.shared_workspace_buffers
            lifetimes = tuple(
                BufferLifetime(
                    value.mem_span.buffer.id,
                    _finite_dimension(
                        value.mem_span.size,
                        f"@{name} shared workspace {value.name!r} size",
                    ),
                    value.mem_span.buffer.alignment,
                    0,
                    0,
                    "microkernel_shared_workspace",
                )
                for value in buffers
            )
            allocated = self.allocator.allocate(lifetimes, self.shared_space)
            self._record_allocation(name, self.shared_space.name, allocated)
            allocations[name] = (lifetimes, allocated)

        bases = self._shared_pipeline_bases(functions, allocations)
        for name, dispatch in functions.items():
            lifetimes, allocated = allocations[name]
            offsets = allocated.offset_map
            for value, lifetime in zip(dispatch.shared_workspace_buffers, lifetimes, strict=True):
                physical = PhysicalBuffer(
                    lifetime.id,
                    self.shared_space.name,
                    lifetime.nbytes,
                    max(self.shared_space.granularity, lifetime.alignment),
                    bases.get(name, 0) + offsets[lifetime.id],
                    name,
                    lifetime.live_start,
                    lifetime.live_end,
                    lifetime.role,
                )
                if physical.id in self.physical_buffers:
                    raise IRVerificationError(
                        f"Duplicate shared PhysicalBuffer {physical.id!r}."
                    )
                self.physical_buffers[physical.id] = physical
                shape = tuple(
                    _finite_dimension(
                        dimension,
                        f"@{name} shared workspace {value.name!r} dimension",
                    )
                    for dimension in value.dimensions
                )
                descriptor_id = shared_workspace_buffer_id(name, value.name)
                descriptor = BufferDescriptor(
                    id=descriptor_id,
                    dtype=value.elem_type,
                    shape=shape,
                    logical_shape=(tuple(value.dimensions) if any(not axis.is_fixed for axis in value.dimensions)
                                   else None),
                    strides=_dense_strides(shape),
                    storage="shared",
                    alignment=physical.alignment,
                    mem_span=MemSpan(physical, 0, lifetime.nbytes),
                    source_node=name,
                    function=name,
                    live_start=0,
                    live_end=0,
                    role="microkernel_shared_workspace",
                )
                self.descriptors[descriptor_id] = descriptor
                self.alias_analysis.define_span(descriptor_id, descriptor.mem_span)

    def _shared_pipeline_bases(self, dispatches, allocations):
        if self.concurrent_programs or self.module.entry not in self.module.function_map:
            return {}
        # Keep one aligned layout per callable. Inline the call order for
        # adjacency only, so a reusable function keeps the same device ABI.
        orders = {}
        for function in callee_first_functions(self.module):
            order = []
            for node in function_nodes(self.module, function):
                if node.op == "control.for":
                    return {}
                if node.op not in {"tir.call", "builtin.call"}:
                    continue
                callee = str(node.attrs.get("callee", ""))
                if callee in dispatches:
                    order.append(callee)
                else:
                    order.extend(orders.get(callee, ()))
            orders[function.name] = order
        sequence = orders[self.module.entry]
        sizes = {}
        for name in dict.fromkeys(sequence):
            dispatch = dispatches[name]
            pipeline = None if dispatch.microkernel is None else dispatch.microkernel.transfer_pipeline
            if pipeline is None or pipeline.auxiliary_consumer is not None:
                return {}
            lifetimes, allocation = allocations[name]
            alignment = max(self.shared_space.granularity, *(value.alignment for value in lifetimes))
            sizes[name] = (allocation.pool_bytes, alignment)
        # Reserve space for the target's pipe state and CTA handoffs.
        reserve = 8192 + 96 * len(sequence)
        return _place_shared_pipeline_workspaces(
            sizes, pairwise(sequence), usable_capacity(self.shared_space) - reserve,
            uses=Counter(sequence),
        )

    def _plan_kernel_workspaces(
        self,
        function: Function,
        node,
        index: int,
        function_end: int,
        *,
        call_end: int | None = None,
    ) -> KernelCallBufferBinding | None:
        from flagmega.ir.tir import WorkspaceLifetime, kernel_dispatch_for_call

        dispatch = kernel_dispatch_for_call(self.module, node)
        if dispatch is None:
            return None
        bindings = []
        for requirement in dispatch.workspaces:
            if requirement.memory_space not in self.function_pool_spaces:
                raise IRVerificationError(
                    f"Kernel call {node.id!r} requests unsupported caller scratch space "
                    f"{requirement.memory_space!r}.",
                    stage=self.module.stage,
                    node_id=node.id,
                )
            persistent = requirement.lifetime is WorkspaceLifetime.PERSISTENT_ZEROED
            if persistent:
                self.persistent_workspace_spaces.setdefault(function.name, set()).add(requirement.memory_space)
            actuals = self._plan_value(
                function,
                node.id,
                requirement.type,
                0 if persistent else index,
                (
                    index if call_end is None else call_end
                ) if requirement.lifetime is WorkspaceLifetime.INVOCATION else function_end,
                set(),
                prefix=f"{node.id}.workspace.{requirement.name}",
                alignment=requirement.alignment,
                role=requirement.lifetime.buffer_role,
                memory_space=self.function_pool_spaces[requirement.memory_space],
            )
            if len(actuals) != 1:
                raise IRVerificationError(
                    f"Kernel call {node.id!r} workspace {requirement.name!r} "
                    "must lower to one physical buffer."
                )
            bindings.append((requirement.name, actuals[0]))
        return KernelCallBufferBinding(
            node.id,
            function.name,
            str(node.attrs["callee"]),
            tuple(bindings),
        )

    def _add_descriptor(
        self, buffer_id, value_type, shape, storage, source_node, *, field=None,
        alias_of=None, physical_id=None, byte_offset=0, offset=0, weight_key=None,
        rdata_group=None, group_index=None, group_count=None, live_start=None,
        live_end=None, function=None, role="value",
        alignment=None, distributed_storage_kind=None, fused_weight_keys=(),
        offset_bindings=(),
        distributed_backing_type=None, alias_kind=None,
        owner_stride_bytes=None,
    ):
        if buffer_id in self.descriptors:
            raise IRVerificationError(f"Duplicate logical buffer id {buffer_id!r}.")
        if physical_id is None:
            raise IRVerificationError(f"Logical buffer {buffer_id!r} has no PhysicalBuffer identity.")
        tensor = _tensor_type(value_type)
        distributed = value_type if isinstance(value_type, DistributedType) else None
        storage_space = self.options.memory_space_map.get(storage)
        if storage in self.bank_roots:
            storage_space = next(space for space in self.bank_spaces if space.name == storage)
        storage_kind = (
            DistributedBufferStorageKind.CANONICAL_GLOBAL
            if distributed_storage_kind is None
            and (source_node in self.canonical_global_values or buffer_id in self.canonical_global_values)
            and isinstance(value_type, DistributedType)
            else (
                _distributed_storage_kind(
                    value_type,
                    storage,
                    role,
                    function_pool_sharing_scope=(
                        None if storage_space is None else storage_space.sharing_scope
                    ),
                    function_pool=(storage in self.function_pool_spaces),
                    rdata_chip_sharding=self.rdata_chip_sharding,
                )
                if distributed_storage_kind is None
                else DistributedBufferStorageKind(distributed_storage_kind)
            )
        )
        component_shape = _component_shape(
            value_type,
            shape,
            storage_kind,
            distributed_backing_type=distributed_backing_type,
        )
        nbytes = _component_nbytes(
            value_type,
            shape,
            storage_kind,
            distributed_backing_type=distributed_backing_type,
        )
        physical_nbytes = _physical_nbytes(
            value_type,
            shape,
            storage,
            role,
            storage_kind=storage_kind,
            distributed_backing_type=distributed_backing_type,
        )
        if storage_kind in {
            DistributedBufferStorageKind.COMPACT_PER_OWNER,
            DistributedBufferStorageKind.COMPACT_PER_CHIP,
        }:
            required_alignment = int(alignment or 1)
            if alias_of is None and owner_stride_bytes is None:
                stride = _align_up(nbytes, required_alignment)
                if stride != nbytes:
                    owner_stride_bytes = stride
            stride = nbytes if owner_stride_bytes is None else owner_stride_bytes
            if stride % required_alignment:
                raise IRVerificationError(f"Buffer {buffer_id!r} owner stride violates its alignment contract.")
            storage_type = distributed_backing_type or distributed
            owner_count = (
                placement_owner_count(storage_type)
                if storage_kind is DistributedBufferStorageKind.COMPACT_PER_OWNER
                else block_owner_count(storage_type)
            )
            physical_nbytes = max(physical_nbytes, stride * (owner_count - 1) + nbytes)
        physical_id = str(physical_id)
        if alias_of is not None:
            source = self.descriptors[str(alias_of)]
            physical = source.mem_span.buffer
            symbolic_start = not getattr(byte_offset, "is_fixed", True) or \
                not source.mem_span.start.is_fixed
            if symbolic_start:
                # A runtime-selected parameter-bank row moves in whole-member
                # strides, so every row keeps the member's own alignment.
                descriptor_alignment = source.alignment
            else:
                descriptor_alignment = gcd(source.alignment, byte_offset - source.byte_offset)
            if descriptor_alignment < int(alignment or 1):
                raise IRVerificationError(f"Alias {buffer_id!r} does not satisfy its required alignment.")
            resolved_alias_kind = (
                AliasKind(alias_kind)
                if alias_kind is not None
                else AliasKind.VIEW
                if symbolic_start or byte_offset != source.mem_span.byte_offset
                else AliasKind.INPLACE
            )
            alias = AliasInfo(source.id, resolved_alias_kind)
        else:
            descriptor_alignment = max(
                storage_space.granularity if storage_space is not None else self.workspace_space.granularity,
                int(alignment or 1),
            )
            physical = self.physical_buffers.get(physical_id)
            if physical is None:
                memory_space = (
                    storage if storage in self.function_pool_spaces
                    else self.rdata_space.name if storage == "rdata"
                    else "external"
                )
                source = self.module.node_map.get(source_node)
                requested = None if source is None else source.metadata.get("bufferization.external_memory_space")
                if requested is not None:
                    requested_space = self.options.memory_space_map.get(str(requested))
                    if (memory_space != "external" or storage not in {"input", "parameter", "state"}
                            or requested_space is None or requested_space.strategy is not AllocationStrategy.EXTERNAL
                            or requested_space.allocation_scope is not MemoryAllocationScope.EXTERNAL):
                        raise IRVerificationError("External memory placement requires an external parameter space.")
                    memory_space = requested_space.name
                physical_space = self.options.memory_space_map[memory_space]
                required_alignment = max(
                    physical_space.granularity,
                    int(alignment or 1),
                )
                physical = PhysicalBuffer(
                    physical_id,
                    memory_space,
                    max(physical_nbytes + byte_offset, 0),
                    required_alignment,
                    offset,
                    function,
                    live_start,
                    live_end,
                    role,
                )
                self.physical_buffers[physical_id] = physical
            alias = None
        descriptor = BufferDescriptor(
            id=buffer_id,
            dtype=tensor.dtype,
            shape=shape,
            logical_shape=_dynamic_logical_shape(value_type),
            strides=_dense_strides(component_shape),
            storage=storage,
            alignment=(gcd(descriptor_alignment, nbytes if owner_stride_bytes is None else owner_stride_bytes)
                       if storage_kind in {
                           DistributedBufferStorageKind.COMPACT_PER_OWNER,
                           DistributedBufferStorageKind.COMPACT_PER_CHIP,
                       } and nbytes
                       else descriptor_alignment),
            mem_span=MemSpan(physical, byte_offset, nbytes),
            offset_bindings=tuple(offset_bindings),
            source_node=source_node,
            field=field,
            alias=alias,
            # A zero-copy view of readonly data denotes the same stored bytes,
            # so it names the same checkpoint tensor as its source. Without
            # this the packer sees an rdata buffer with no tensor behind it.
            weight_key=(
                weight_key
                if weight_key is not None or alias_of is None
                else self.descriptors[alias_of].weight_key
            ),
            fused_weight_keys=(
                tuple(fused_weight_keys)
                if fused_weight_keys or alias_of is None
                else self.descriptors[alias_of].fused_weight_keys
            ),
            rdata_group=(
                rdata_group
                if rdata_group is not None or alias_of is None
                else self.descriptors[alias_of].rdata_group
            ),
            group_index=(
                group_index
                if group_index is not None or alias_of is None
                else self.descriptors[alias_of].group_index
            ),
            group_count=(
                group_count
                if group_count is not None or alias_of is None
                else self.descriptors[alias_of].group_count
            ),
            live_start=live_start,
            live_end=live_end,
            function=function,
            role=role,
            distributed_type=distributed,
            distributed_storage_kind=storage_kind,
            distributed_backing_type=distributed_backing_type,
            owner_stride_bytes=owner_stride_bytes,
        )
        if alias_of is None:
            self.alias_analysis.define_span(buffer_id, descriptor.mem_span)
        else:
            parent = self.alias_analysis.view(alias_of)
            # A runtime-indexed parent carries a symbolic start, so the child's
            # offset relative to it is what matters; the absolute address is
            # resolved at run time from the same binding.
            relative = (
                dim(0)
                if not parent.mem_span.start.is_fixed
                else byte_offset - parent.byte_offset
            )
            view = self.alias_analysis.add_alias(
                buffer_id,
                alias_of,
                byte_offset=relative,
                nbytes=descriptor.nbytes,
                kind=descriptor.alias.kind,
            )
            if not view.mem_span.must_alias(descriptor.mem_span):
                raise IRVerificationError(
                    f"Alias {buffer_id!r} was assigned an inconsistent MemSpan."
                )
        self.descriptors[buffer_id] = descriptor
        return buffer_id

    def _allocate_rdata_physical(self, physical_id, nbytes, *, alignment=None):
        alignment = max(self.rdata_space.granularity, int(alignment or 1))
        self.rdata_offset = _align_up(self.rdata_offset, alignment)
        allocation = PhysicalBuffer(
            physical_id,
            self.rdata_space.name,
            nbytes,
            alignment,
            self.rdata_offset,
            None,
            None,
            None,
            "readonly_data",
        )
        self.physical_buffers[physical_id] = allocation
        self.rdata_offset += nbytes

    def _required_alignment(self, node_id, *, leaf: str | None = None) -> int:
        """Declared contract for a value, or for one of its buffer leaves."""
        return effective_alignment(self.required_alignments, node_id, leaf)

    def _allocation(self, physical_id):
        return self.physical_buffers[physical_id]

    def _new_physical(self, prefix):
        value = f"{prefix}:{self._physical_serial}"
        self._physical_serial += 1
        return value

    def _record_allocation(self, function, space, result):
        self.allocation_records.append(AllocationRecord(
            function, space, self.allocator.name, result.status,
            tuple((objective.name, objective.status, objective.value, objective.best_bound)
                  for objective in result.objectives),
        ))


def _place_shared_pipeline_workspaces(sizes, transitions, capacity, *, uses=None):
    """Place neighboring stages in disjoint aligned byte intervals when they fit."""
    neighbors = defaultdict(set)
    for left, right in transitions:
        if left != right:
            neighbors[left].add(right)
            neighbors[right].add(left)
    offsets = {}
    uses = uses or {}
    for name in sorted(sizes, key=lambda value: (-uses.get(value, 1), -sizes[value][0])):
        size, alignment = sizes[name]
        occupied = sorted(
            (offsets[other], offsets[other] + sizes[other][0])
            for other in neighbors[name] if other in offsets
        )
        offset = 0
        for start, end in occupied:
            if offset + size <= start:
                break
            offset = _align_up(max(offset, end), alignment)
        offsets[name] = offset if offset + size <= capacity else 0
    return offsets


def _component_shape(
    value_type,
    global_shape,
    storage_kind,
    *,
    distributed_backing_type=None,
):
    if (
        isinstance(value_type, DistributedType)
        and not storage_kind.exposes_logical_coordinates
    ):
        storage_type = distributed_backing_type or value_type
        result = []
        for dimension in local_shape(storage_type):
            extent = dimension.fixed_value if dimension.is_fixed else dimension.maximum
            if extent is None:
                raise IRVerificationError("Distributed buffer component shape requires finite bounds.")
            result.append(int(extent))
        return tuple(result)
    return tuple(global_shape)


def _component_nbytes(
    value_type,
    global_shape,
    storage_kind,
    *,
    distributed_backing_type=None,
):
    shape = _component_shape(
        value_type,
        global_shape,
        storage_kind,
        distributed_backing_type=distributed_backing_type,
    )
    return prod(shape, start=1) * _tensor_type(value_type).dtype.itemsize


def _physical_nbytes(
    value_type,
    global_shape,
    storage,
    role,
    *,
    storage_kind=None,
    distributed_backing_type=None,
):
    kind = (
        _distributed_storage_kind(value_type, storage, role)
        if storage_kind is None
        else DistributedBufferStorageKind(storage_kind)
    )
    component = _component_nbytes(
        value_type,
        global_shape,
        kind,
        distributed_backing_type=distributed_backing_type,
    )
    if isinstance(value_type, DistributedType):
        storage_type = distributed_backing_type or value_type
        if kind is DistributedBufferStorageKind.COMPACT_PER_OWNER:
            return component * placement_owner_count(storage_type)
        if kind is DistributedBufferStorageKind.COMPACT_PER_CHIP:
            return component * block_owner_count(storage_type)
    return component


def _dense_strides(shape: Sequence[int]):
    result = []
    running = 1
    for value in reversed(shape):
        result.append(running)
        running *= value
    return tuple(reversed(result))


def _is_scalar_constant(op, value_type):
    """Whether a value is a rank-zero scalar carried as an immediate.

    A dimension/logical expression is computed where it is used, exactly like
    a scalar constant, so it needs no storage and no pointer formal.
    """
    value_type = logical_type(value_type)
    return op in {
        "builtin.scalar_const", "tir.scalar_const", "shapes.dim_as_tensor",
    } and (isinstance(value_type, TensorType) and value_type.rank == 0)


def _align_up(value, alignment):
    return (value + alignment - 1) // alignment * alignment
