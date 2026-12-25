# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Solve physical view aliases, ownership, and in-place reuse."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from math import (
    prod,
)

from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization import (
    AliasKind,
    BufferDescriptor,
    MemoryAllocationScope,
    MemorySharingScope,
    MemSpan,
    PhysicalBuffer,
)
from flagmega.ir.core.model import DistributedType, Function, RefType, TensorType, logical_type
from flagmega.ir.schemas.states.speculative_verify import is_transactional_verify
from flagmega.ir.types.distributed_storage import DistributedBufferStorageKind
from flagmega.ir.types.distributed_type import (
    block_owner_count,
    chip_shared_backing_type,
    is_component_shard_subview,
    is_fully_replicated,
    is_local_shard_subview,
)
from flagmega.passes.tir.bufferize.allocators.arena import _component_shape as _component_shape
from flagmega.passes.tir.bufferize.allocators.arena import _dense_strides as _dense_strides
from flagmega.passes.tir.bufferize.analysis.liveness import _descriptor_matches_type as _descriptor_matches_type
from flagmega.passes.tir.bufferize.analysis.liveness import _dynamic_logical_shape
from flagmega.passes.tir.bufferize.analysis.liveness import _leaf_types as _leaf_types
from flagmega.passes.tir.bufferize.analysis.liveness import _maximum_shape as _maximum_shape
from flagmega.passes.tir.bufferize.analysis.liveness import _tensor_type as _tensor_type


class AliasSolver:
    def _ensure_sharded_view_backing(
        self,
        source_id: str,
        view_node_id: str,
    ) -> tuple[DistributedBufferStorageKind, DistributedType | None]:
        """Select or materialize the coordinate backing for a shard view.

        PyFTT's semantic ``ShardedView`` may reassign physical block axes
        because every owner writes its disjoint canonical coordinates (or an
        idempotent broadcast replica).  A compact-per-owner descriptor cannot
        represent that contract: its MemSpan exposes only one dense local
        component.  Promote the entire physical alias group to canonical
        logical spans, matching nncase ``EnsureChipLocalShardedBacking``, only
        for complete non-partial values. An unresolved device partial instead
        retains its exact compact component and requires a real chip-shared
        parent backing for a different local mesh.

        A fully broadcast value in a block-scoped pool is different: every
        block already owns a complete logical replica. Preserve that physical
        placement and expose canonical coordinates only inside the replica.
        """

        source = self.descriptors[source_id]
        if source.distributed_type is None:
            # Tensor constants and scalar immediates already expose their
            # complete logical allocation.  Only the distributed view needs
            # the canonical-global annotation.
            return DistributedBufferStorageKind.CANONICAL_GLOBAL, None
        if source.distributed_storage_kind.exposes_logical_coordinates:
            # A previous narrowing/reshape can already expose the complete
            # image inside each block's private replica. Changing its semantic
            # owners does not turn those independent images into shared
            # storage or authorize electing just one block to populate them.
            return source.distributed_storage_kind, None
        view = self.module.node_map[view_node_id]
        target_type = view.type
        source_space = self.options.memory_space_map.get(
            source.mem_span.buffer.memory_space
        )
        if (
            source_space is not None
            and source_space.sharing_scope is MemorySharingScope.BLOCK
            and source_space.allocation_scope is MemoryAllocationScope.FUNCTION
            and source_space.kind != "shared"
            and is_fully_replicated(source.distributed_type)
            and isinstance(target_type, DistributedType)
            and is_local_shard_subview(source.distributed_type, target_type)
        ):
            return DistributedBufferStorageKind.REPLICATED_LOCAL, None
        if isinstance(target_type, DistributedType) and source.distributed_storage_kind in {
            DistributedBufferStorageKind.COMPACT_LOCAL,
            DistributedBufferStorageKind.COMPACT_PER_OWNER,
            DistributedBufferStorageKind.COMPACT_PER_CHIP,
        }:
            storage_type = source.storage_distributed_type
            if (source.distributed_storage_kind is DistributedBufferStorageKind.COMPACT_PER_CHIP
                    and storage_type is not None and source_space is not None
                    and source_space.sharing_scope is MemorySharingScope.CHIP
                    and source_space.kind != 'shared'):
                chip_backing = chip_shared_backing_type(storage_type, target_type.placement)
                if chip_backing is not None and is_component_shard_subview(chip_backing, target_type):
                    # The same complete chip component and MemSpan are read
                    # under the consumer mesh. Only block-B storage coordinates
                    # change; device ownership/reduction and physical strides
                    # remain explicit in the parent backing ABI.
                    return source.distributed_storage_kind, chip_backing
            if (
                storage_type is not None
                and is_component_shard_subview(storage_type, target_type)
            ):
                # Preserve the dense component of the coarser source shard.
                # The target ABI maps its local coordinates relative to this
                # explicit parent origin instead of pretending that the
                # smaller target shard begins at byte zero.
                return source.distributed_storage_kind, storage_type
        if source.distributed_type.partial is not None:
            raise IRVerificationError(
                'Partial view requires the same owner compact backing or a complete chip-shared component.',
                node_id=view_node_id, stage=self.module.stage)
        self._promote_alias_group_to_canonical(source_id, view_node_id)
        return DistributedBufferStorageKind.CANONICAL_GLOBAL, None

    def _promote_alias_group_to_canonical(self, source_id: str, use_node_id: str) -> None:
        """Constrain every producer/view in a MemSpan group before codegen."""
        source = self.descriptors[source_id]
        physical_id = source.physical_id
        aliases = [
            (buffer_id, descriptor)
            for buffer_id, descriptor in self.descriptors.items()
            if descriptor.physical_id == physical_id
        ]
        if not aliases:
            raise IRVerificationError(
                f"Canonical backing source {source_id!r} has no physical alias group.",
                stage=self.module.stage,
                node_id=use_node_id,
            )
        for buffer_id, descriptor in aliases:
            if descriptor.distributed_type is None:
                raise IRVerificationError(
                    f"Canonical backing cannot promote storage shared with non-distributed "
                    f"buffer {buffer_id!r}.",
                    stage=self.module.stage,
                    node_id=use_node_id,
                )

        old_physical = source.mem_span.buffer
        aliases_by_id = dict(aliases)
        canonical_offsets = {}

        def canonical_offset(buffer_id):
            if buffer_id in canonical_offsets:
                return canonical_offsets[buffer_id]
            descriptor = aliases_by_id[buffer_id]
            parent_id = descriptor.alias_of
            if parent_id in aliases_by_id:
                offset = canonical_offset(parent_id)
                node = self.module.node_map.get(descriptor.source_node)
                if node is not None and node.op == "tir.buffer_subspan":
                    from flagmega.ir.ops.tir.buffer_subspan import dense_subspan_offset
                    offset += dense_subspan_offset(aliases_by_id[parent_id].shape, descriptor.shape,
                                                    node.attrs["offsets"], descriptor.dtype.itemsize)
                elif descriptor.mem_span.start != aliases_by_id[parent_id].mem_span.start:
                    raise IRVerificationError(
                        "Canonical promotion requires a typed subspan offset.", node_id=use_node_id
                    )
            else:
                offset = descriptor.byte_offset
            canonical_offsets[buffer_id] = offset
            return offset

        required_size = max(
            canonical_offset(buffer_id)
            + prod(descriptor.shape, start=1) * descriptor.dtype.itemsize
            for buffer_id, descriptor in aliases
        )
        promoted_physical = replace(
            old_physical,
            size=max(old_physical.nbytes, required_size),
        )
        self.physical_buffers[physical_id] = promoted_physical
        for buffer_id, descriptor in aliases:
            logical_nbytes = (
                prod(descriptor.shape, start=1) * descriptor.dtype.itemsize
            )
            promoted_span = MemSpan(
                promoted_physical,
                canonical_offsets[buffer_id],
                logical_nbytes,
            )
            promoted = replace(
                descriptor,
                strides=_dense_strides(descriptor.shape),
                mem_span=promoted_span,
                distributed_storage_kind=(
                    DistributedBufferStorageKind.CANONICAL_GLOBAL
                ),
                distributed_backing_type=None,
                owner_stride_bytes=None,
            )
            self.descriptors[buffer_id] = promoted
            self.alias_analysis.replace_span(buffer_id, promoted_span)

    def _readonly_view_path(self, result: str, parameter: str) -> bool:
        """Reuse a callee's verified full-span view proof at the call boundary."""
        current, visited = result, set()
        while current != parameter:
            if current in visited:
                return False
            visited.add(current)
            alias = self.descriptors[current].alias
            if alias is None or alias.kind not in {AliasKind.VIEW, AliasKind.IDENTITY}:
                return False
            current = alias.source
        return self.descriptors[result].mem_span.must_alias(self.descriptors[parameter].mem_span)

    def _reconcile_call_argument_storage_abi(
        self,
        formal_id: str,
        actual_id: str,
    ) -> None:
        """Promote a chip-local boundary value when the callee needs global coordinates.

        A callee parameter can become canonical after its body exposes a
        sharded view that changes the physical owner axes.  The caller's
        boundary reshard is planned before the call itself and would
        otherwise retain the compact chip-local component selected from its
        role.  Promote that caller alias group before ABI verification so the
        boundary allocation and the finalized formal use one physical
        representation.  This is driven by the formal storage contract and
        applies to every reusable function, independent of model names or
        layer indices.
        """
        formal = self.descriptors[formal_id]
        actual = self.descriptors[actual_id]
        if (
            formal.distributed_storage_kind
            is not DistributedBufferStorageKind.CANONICAL_GLOBAL
            or actual.distributed_storage_kind
            not in {
                DistributedBufferStorageKind.COMPACT_PER_OWNER,
                DistributedBufferStorageKind.COMPACT_PER_CHIP,
            }
            or formal.distributed_type != actual.distributed_type
        ):
            return
        self._promote_alias_group_to_canonical(actual.id, actual.source_node)

    def _promote_workspace_alias_group_to_result(
        self,
        function: Function,
        source: BufferDescriptor,
        result_buffer_id: str,
    ) -> None:
        """Make a view-valued function result caller-owned storage.

        A result can be a zero-copy ``ShardedView``/``BufferView`` of a value
        that was allocated before the planner knew the alias would escape the
        function.  Leaving the physical root in the SAT workspace makes the
        runtime bind the result to the workspace pool and silently ignore the
        caller's output pointer.  Result ownership is a constraint on the
        complete MemSpan alias group: promote every descriptor to one external
        physical root so the producer writes directly into caller storage.
        """

        if (
            source.distributed_type is not None
            and source.distributed_type.partial is None
            and source.distributed_storage_kind
            is not DistributedBufferStorageKind.CANONICAL_GLOBAL
        ):
            # Escaping a function constrains both ownership and coordinates.
            # A local alias may have dense per-owner strides; retaining those
            # after making the allocation caller-owned disagrees with formal
            # parameter ABIs. Refine the complete group so earlier producers
            # write canonical coordinates directly, without a runtime copy or
            # abandoning their in-place alias. Partial components stay distinct.
            self._promote_alias_group_to_canonical(source.id, source.source_node)
            source = self.descriptors[source.id]
        old_physical = source.mem_span.buffer
        if old_physical.memory_space not in self.function_pool_spaces:
            raise IRVerificationError(
                f"Result alias {result_buffer_id!r} cannot promote non-pool "
                f"storage {old_physical.memory_space!r}.",
                stage=self.module.stage,
                node_id=source.source_node,
            )
        aliases = [
            (buffer_id, descriptor)
            for buffer_id, descriptor in self.descriptors.items()
            if descriptor.function == function.name
            and descriptor.physical_id == old_physical.id
        ]
        if not aliases:
            raise IRVerificationError(
                f"Result alias {result_buffer_id!r} has no physical alias group.",
                stage=self.module.stage,
                node_id=source.source_node,
            )
        storage = "output" if function.name == self.module.entry else "return"
        physical = PhysicalBuffer(
            id=f"external:{function.name}:result:{result_buffer_id}",
            memory_space="external",
            size=old_physical.size,
            alignment=old_physical.alignment,
            function=function.name,
            role="function_result",
        )
        if physical.id in self.physical_buffers:
            raise IRVerificationError(
                f"Duplicate result PhysicalBuffer {physical.id!r}.",
                stage=self.module.stage,
                node_id=source.source_node,
            )
        self.physical_buffers.pop(old_physical.id)
        self.physical_buffers[physical.id] = physical
        for buffer_id, descriptor in aliases:
            span = MemSpan(
                physical,
                descriptor.mem_span.byte_offset,
                descriptor.mem_span.size,
            )
            promoted = replace(
                descriptor,
                storage=storage,
                mem_span=span,
                live_start=None,
                live_end=None,
            )
            self.descriptors[buffer_id] = promoted
            self.alias_analysis.replace_span(buffer_id, span)

    def _named_inplace_alias(
        self,
        function,
        node,
        index,
        last_use,
        output_leaf_ids,
        *,
        result_index=None,
    ):
        if (
            function.name == self.module.entry
            and (
                node.id in output_leaf_ids
                or (
                    result_index is not None
                    and f"{node.id}.{result_index}" in output_leaf_ids
                )
            )
        ):
            return None
        if result_index is None and not isinstance(logical_type(node.type), TensorType):
            return None
        requested_space = self._temporary_memory_space(node)
        semantic_op = self._semantic_op(node)
        if semantic_op == "nn.hyper_inject":
            rows = logical_type(node.type).shape[0]
            if rows.minimum is None or rows.minimum < 2:
                return None
        for input_id in self._named_inplace_inputs(node, result_index):
            values = self.bindings.get(input_id, ())
            if last_use.get(input_id) == index and len(values) == 1:
                source = self.descriptors[values[0]]
                result_type = (node.type.fields[result_index]
                               if result_index is not None else node.type)
                # Named aliases are opportunities, not a promise that every
                # dtype/shape specialization can overwrite this input. A
                # fused output conversion must allocate its own representation.
                if not _descriptor_matches_type(source, result_type):
                    continue
                if self._shares_residual_across_stats_owners(node, source):
                    continue
                if semantic_op in {"nn.hc_pre_norm", "nn.hyper_inject", "nn.ple_gated_short_conv"} and any(
                    self.descriptors[other].mem_span.may_alias(source.mem_span)
                    for value in self._cross_tile_alias_reads(node, semantic_op)
                    for other in self.bindings.get(value, ())
                ):
                    # Other CTAs may still be reading these operands.
                    continue
                if (node.id in output_leaf_ids or (result_index is not None
                                                   and f"{node.id}.{result_index}" in output_leaf_ids)) and any(
                    other.physical_id == source.physical_id and not other.mem_span.must_alias(source.mem_span)
                    for other in self.descriptors.values()
                ):
                    # A borrowed interval cannot become an owning result by
                    # promoting its larger parent allocation to a small ABI.
                    continue
                if (
                    requested_space is not None
                    and source.storage != requested_space.name
                ):
                    continue
                source_space = self.function_pool_spaces.get(source.storage)
                # An unannotated result still requires the default pool's
                # physical domain. Optional in-place reuse cannot inherit
                # a private operand's scope: later ShardedViews may expose
                # this result to other owners. Equal-domain pools remain
                # reusable; parameter ownership is proved independently.
                if (requested_space is None and source_space is not None) and (
                    source_space.kind != self.workspace_space.kind
                    or source_space.sharing_scope is not self.workspace_space.sharing_scope
                ):
                    continue
                writable = self._is_function_pool_storage(source.storage) or (
                    function.name != self.module.entry
                    and source.storage == "parameter"
                    and source.mem_span.buffer.id not in self.non_consumable_physical_buffers
                )
                if writable and self._alias_group_is_dead_after(
                    function.name, source, index, last_use,
                    projected_tuple_fields=semantic_op == "nn.gdn_convolution",
                ):
                    return source.id
        return None

    def _dead_parameter_result_alias(self, function, node, index, last_use, output_leaf_ids, result_index=None):
        """Donate a dead caller-owned tensor to a reusable function's result."""
        # Transactional execution can launch dependent kernels before an
        # earlier CTA has finished reading a parameter. SSA order alone does
        # not prove those readers have retired.
        output_id, value_type = ((node.id, node.type) if result_index is None
                                 else (f"{node.id}.{result_index}", node.type.fields[result_index]))
        result_type = logical_type(value_type)
        if (function.name == self.module.entry or output_id not in output_leaf_ids
                or is_transactional_verify(self.module.metadata)
                or not isinstance(result_type, TensorType) or result_type.rank != 2
                or result_type.shape[0].is_fixed or self._temporary_memory_space(node) is not None
                or not node.effect.is_pure):
            return None
        for parameter in function.parameters:
            bindings = self.bindings.get(parameter, ())
            if len(bindings) != 1 or last_use.get(parameter, index) >= index:
                continue
            source = self.descriptors[bindings[0]]
            if (source.storage == "parameter"
                    and source.physical_id not in self.non_consumable_physical_buffers
                    and _descriptor_matches_type(source, value_type)
                    and self._alias_group_is_dead_after(function.name, source, index - 1, last_use)):
                return source.id
        return None

    @staticmethod
    def _cross_tile_alias_reads(node, semantic_op):
        if semantic_op == "nn.ple_gated_short_conv":
            return node.inputs[:-1]
        return node.inputs[1:]

    def _shares_residual_across_stats_owners(self, node, source):
        if self._semantic_op(node) not in {"ftt.matmul_norm_stats", "ftt.add_norm_stats"}:
            return False
        kind = source.distributed_type
        if kind is None or source.distributed_storage_kind != DistributedBufferStorageKind.CANONICAL_GLOBAL:
            return False
        # Multiple CTAs can read the same residual to produce owner-local
        # statistics. The canonical writer must not overwrite those reads.
        placement = kind.placement
        block_count = prod(extent for extent, level in zip(placement.hierarchy, placement.hierarchy_levels, strict=True)
                           if level == "b")
        return block_owner_count(kind) < block_count

    def _named_inplace_inputs(self, node, result_index) -> tuple[str, ...]:
        """Resolve TIR-owned aliases, with a legacy graph-definition fallback."""

        dispatch = None
        if node.op == "tir.call":
            from flagmega.ir.tir import kernel_dispatch_of

            function = self.module.kernel_callable_map.get(
                str(node.attrs.get("callee", ""))
            )
            dispatch = None if function is None else kernel_dispatch_of(function)
        if dispatch is not None and dispatch.inplace_alias_candidates is not None:
            output_index = 0 if result_index is None else int(result_index)
            if output_index >= len(dispatch.outputs):
                return ()
            output_name = dispatch.outputs[output_index]
            argument_indices = {
                name: index for index, name in enumerate(dispatch.arguments)
            }
            return tuple(
                node.inputs[argument_indices[value.input]]
                for value in dispatch.inplace_alias_candidates
                if value.output == output_name
            )

        semantic_op = self._semantic_op(node)
        if not semantic_op:
            return ()
        from flagmega.ir.ops.core import get_definition

        try:
            definition = get_definition(semantic_op)
        except KeyError:
            return ()
        if result_index is None:
            parameters = definition.inplace_input_parameters
        else:
            output_parameters = definition.inplace_output_parameters
            parameters = (
                ()
                if result_index >= len(output_parameters)
                or output_parameters[result_index] is None
                else (output_parameters[result_index],)
            )
        return tuple(str(parameter.read(node.inputs)) for parameter in parameters)

    def _alias_group_is_dead_after(
        self,
        function_name: str,
        source: BufferDescriptor,
        index: int,
        last_use: Mapping[str, int],
        *,
        projected_tuple_fields: bool = False,
    ) -> bool:
        """Return whether a destructive write can consume ``source``.

        The direct SSA operand may be a short-lived BufferView while another
        logical value backed by the same MemSpan remains live.  In-place
        eligibility therefore belongs to the complete physical alias group,
        not only to ``last_use[input_id]``.  Existing aliases are sufficient:
        any future value has not been defined yet and cannot preserve the old
        contents across this write.
        """

        for descriptor in self.descriptors.values():
            if (
                descriptor.function != function_name
                or not descriptor.mem_span.may_alias(source.mem_span)
            ):
                continue
            live_end = descriptor.live_end
            if live_end is None:
                live_end = last_use.get(descriptor.source_node, index)
            if int(live_end) > index:
                return False
        # Identity-forwarding nodes such as builtin.get_item, tuple assembly,
        # Ref results, and nested-call aliases intentionally reuse an existing
        # buffer id instead of manufacturing another descriptor.  Their SSA
        # liveness is therefore visible only in value->buffer bindings.  A
        # destructive consumer must preserve all of those names as well.
        for value_id, buffer_ids in self.bindings.items():
            if int(last_use.get(value_id, index)) <= index:
                continue
            if projected_tuple_fields and len(buffer_ids) > 1 and value_id not in self.full_value_reads:
                # A projected-only tuple keeps each field live through its own
                # bindings. The tuple's aggregate endpoint is not a read.
                continue
            for buffer_id in buffer_ids:
                descriptor = self.descriptors[buffer_id]
                if (
                    descriptor.function == function_name
                    and descriptor.mem_span.may_alias(source.mem_span)
                ):
                    return False
        return True

    def _token_states(self, node):
        attrs = node.attrs.get("semantic_attrs") or {}
        if node.op == "tir.call":
            from flagmega.ir.tir import kernel_dispatch_of

            function = self.module.kernel_callable_map.get(str(node.attrs.get("callee", "")))
            dispatch = None if function is None else kernel_dispatch_of(function)
            attrs = getattr(dispatch, "semantic_attrs", None) or attrs
        attrs = dict(attrs)
        return any(node.attrs.get(name) or attrs.get(name) for name in ("token_states", "deferred_updates"))

    def _ref_alias(self, node, field_type):
        if not isinstance(logical_type(field_type), RefType):
            return None
        candidates = [
            input_id
            for input_id in node.inputs
            if isinstance(logical_type(self.module.node_map[input_id].type), RefType)
        ]
        gdn = self._semantic_op(node) in {
            "nn.gdn_convolution", "nn.gdn_recurrent_core", "nn.gdn_fused_q8",
        }
        if gdn and self._token_states(node):
            candidates = candidates[:1]
        elif len(candidates) == 2 and gdn:
            candidates = [node.inputs[-1]]
        if len(candidates) > 1:
            # A loop may capture readonly parameter-bank storage alongside the
            # state it carries. Only a Ref of the same kind can be the identity
            # source, so a captured bank never competes with the carried state.
            matching = [
                input_id for input_id in candidates
                if logical_type(self.module.node_map[input_id].type) == logical_type(field_type)
            ]
            if len(matching) == 1:
                candidates = matching
        if len(candidates) != 1:
            raise IRVerificationError("A Ref result requires exactly one Ref operand.")
        source = candidates[0]
        if logical_type(self.module.node_map[source].type) != logical_type(field_type):
            raise IRVerificationError(
                "A Ref identity result must preserve its input type; use an explicit reference view.")
        return self.bindings[source]

    def _plan_ref_slice(self, function, node):
        from math import gcd

        from flagmega.ir.types.dim_expr import DimVar, dim

        source_id, index_id = node.inputs
        source_type = self.module.node_map[source_id].type
        index = self.module.node_map[index_id]
        length = int(node.attrs["length"])
        passthrough = set(node.attrs.get("passthrough_fields", ()))
        extent = next(field.shape[0].fixed_value for name, field in source_type.fields if name not in passthrough)
        offset_bindings = ()
        if index.op in {"builtin.scalar_const", "tir.scalar_const"}:
            coordinate = dim(int(index.attrs["value"]))
        else:
            bound = self.bindings[index_id]
            if len(bound) != 1 or self.descriptors[bound[0]].storage != "scalar":
                raise IRVerificationError("RefSlice index requires a scalar buffer binding.", node_id=node.id)
            if extent == length:
                # A full-length slice starts at zero, so its offset has no runtime symbol.
                coordinate = dim(0)
            else:
                symbol = "ref_index_" + bound[0].encode("utf-8").hex()
                coordinate = DimVar(symbol, 0, extent - length)
                offset_bindings = ((symbol, bound[0]), )
        views = []
        leaves = _leaf_types(node.id, node.type)
        for source_buffer_id, (buffer_id, value_type, field) in zip(self.bindings[source_id], leaves, strict=True):
            if buffer_id.rsplit(".", 1)[-1] in passthrough:
                views.append(source_buffer_id)
                continue
            source = self.descriptors[source_buffer_id]
            shape = _maximum_shape(value_type, self.module.stage, node.id)
            row_bytes = source.strides[0] * source.dtype.itemsize
            view = source.subview(buffer_id, dtype=source.dtype, shape=shape, strides=source.strides,
                                  byte_offset=coordinate * row_bytes, byte_size=length * row_bytes,
                                  alignment=gcd(source.alignment, row_bytes), source_node=node.id, field=field,
                                  role="reference_view", offset_bindings=offset_bindings,
                                  logical_shape=_dynamic_logical_shape(value_type))
            self.descriptors[buffer_id] = view
            self.alias_analysis.add_alias(buffer_id, source_buffer_id, byte_offset=coordinate * row_bytes,
                                          nbytes=length * row_bytes, kind=AliasKind.VIEW)
            views.append(buffer_id)
        self.bindings[node.id] = tuple(views)

    def _plan_tensor_subspan(self, function, node, index, live_end):
        from math import gcd

        from flagmega.ir.ops.tir.buffer_subspan import dense_subspan_offset

        [source_id] = self.bindings[node.inputs[0]]
        source = self.descriptors[source_id]
        shape = _maximum_shape(node.type, self.module.stage, node.id)
        backing = source.distributed_backing_type
        if backing is not None:
            backing = replace(backing, tensor=_tensor_type(node.type))
        component = _component_shape(node.type, shape, source.distributed_storage_kind,
                                     distributed_backing_type=backing)
        if source.strides != _dense_strides(source.component_shape):
            raise IRVerificationError("Tensor subspan requires contiguous source storage.", node_id=node.id)
        offset = dense_subspan_offset(source.component_shape, component, node.attrs["offsets"], source.dtype.itemsize)
        size = prod(component) * source.dtype.itemsize
        alignment = gcd(source.alignment, offset)
        if alignment < self._required_alignment(node.id):
            raise IRVerificationError("Tensor subspan does not satisfy consumer alignment.", node_id=node.id)
        view = source.subview(node.id, dtype=source.dtype, shape=shape, strides=_dense_strides(component),
                              byte_offset=offset, byte_size=size, alignment=alignment, source_node=node.id,
                              role="tensor_subspan")
        view = replace(view, distributed_type=node.type if isinstance(node.type, DistributedType) else None,
                       logical_shape=_dynamic_logical_shape(node.type),
                       distributed_storage_kind=source.distributed_storage_kind, distributed_backing_type=backing,
                       owner_stride_bytes=(source.component_stride_bytes if source.distributed_storage_kind
                                           in {
                                               DistributedBufferStorageKind.COMPACT_PER_OWNER,
                                               DistributedBufferStorageKind.COMPACT_PER_CHIP,
                                           } else None),
                       live_start=index if self._is_function_pool_storage(source.storage) else None,
                       live_end=live_end if self._is_function_pool_storage(source.storage) else None)
        self.descriptors[node.id] = view
        self.alias_analysis.add_alias(node.id, source_id, byte_offset=offset, nbytes=size, kind=AliasKind.VIEW)
        self.bindings[node.id] = (node.id,)
