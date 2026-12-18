# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for distributed operators."""

from __future__ import annotations

from itertools import product

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DistributedType
from flagmega.ir.types.distributed_type import local_shape
from flagmega.ir.types.local_shard import local_shard_descriptor


def evaluate_boxing(cls, node, arguments, context):
    return cls.value.read(arguments)


def evaluate_materialize_local_shards(cls, node, arguments, context):
    source_type = context.types[cls.value.read(node.inputs)]
    if not isinstance(source_type, DistributedType):  # pragma: no cover
        raise IRSchemaError("MaterializeLocalShards input lost its DistributedType.")
    value = cls.value.read(arguments)
    outer_shape = source_type.tensor.shape
    local = local_shape(source_type)
    if any(not dimension.is_fixed for dimension in (*outer_shape, *local)):
        raise IRSchemaError(
            "MaterializeLocalShards reference evaluation requires fixed dimensions."
        )
    target_outer = tuple(dimension.fixed_value for dimension in local)
    owner_coordinates = product(*(
        range(extent) for extent in source_type.placement.hierarchy
    ))
    shards = []
    for coordinates in owner_coordinates:
        descriptor = local_shard_descriptor(source_type, coordinates)
        shard = value
        selected_shape = []
        for tensor_axis, axis in enumerate(descriptor.axes):
            if not axis.active_extent.is_fixed:
                raise IRSchemaError(
                    "MaterializeLocalShards reference evaluation requires a "
                    "fixed per-owner active extent."
                )
            active_extent = axis.active_extent.fixed_value
            selected_shape.append(active_extent)
            window = axis.local_slice
            if window is not None:
                # Strided selection is a view; only a non-affine axis needs
                # a per-element index tensor.
                shard = shard[(slice(None), ) * tensor_axis + (window, )]
                continue
            indices = tuple(
                axis.map_local_to_global(index).fixed_value
                for index in range(active_extent)
            )
            index = context.torch.tensor(
                indices,
                dtype=context.torch.int64,
                device=value.device,
            )
            shard = context.torch.index_select(shard, tensor_axis, index)
        if tuple(selected_shape) != target_outer:
            physical_shape = (*target_outer, *tuple(value.shape[len(outer_shape):]))
            padded = context.torch.zeros(
                physical_shape,
                dtype=value.dtype,
                device=value.device,
            )
            padded[tuple(slice(0, extent) for extent in selected_shape)] = shard
            shard = padded
        shards.append(shard)
    return context.torch.stack(tuple(shards), dim=0).contiguous()


def evaluate_sharded_view(cls, node, arguments, context):
    return cls.value.read(arguments)


HANDLERS = {
    "distributed.boxing": evaluate_boxing,
    "distributed.materialize_local_shards": evaluate_materialize_local_shards,
    "distributed.sharded_view": evaluate_sharded_view,
}
