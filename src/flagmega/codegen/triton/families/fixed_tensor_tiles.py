# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent scalar tiles within a fixed, one-owner tensor program."""

from math import prod

from flagmega.ir import DistributedType, TensorType
from flagmega.ir.ops.core import tensor_nbytes
from flagmega.ir.ops.tensors.pack import axis_lane_products
from flagmega.ir.schemas.execution_mesh import effective_execution_mesh
from flagmega.ir.types.distributed_inference import tensor_of


def uses_fixed_tensor_tiles(node, context):
    mesh = effective_execution_mesh(context.module, node)
    if (getattr(context.target, "codegen_architecture", None) != "sm120" or mesh is None
            or mesh.shape != (1,) or mesh.mapping != "row_major"):
        return False
    sizes = (tensor_nbytes(tensor_of(context.module.node_map[value].type))
             for value in (node.id, *node.inputs)
             if isinstance(context.module.node_map[value].type, (TensorType, DistributedType)))
    return any(size is not None and size >= 1_000_000 for size in sizes)


def fixed_tensor_tile_count(value, tile, schedule=None):
    tensor = tensor_of(value)
    shape = [dim.fixed_value for dim in tensor.shape]
    if any(extent is None for extent in shape):
        return 0
    lanes = getattr(tensor.dtype, "lane_count", 1)
    if schedule and lanes == 1:
        contract = schedule["contract"]
        for axis, lane in axis_lane_products(contract.get("lanes", ()), contract.get("axes", ())).items():
            shape[axis] = -(-shape[axis] // lane) * lane
    return -(-(prod(shape) * lanes) // tile)


def fixed_tensor_partition(capacity, tile):
    tasks = -(-capacity // tile)
    return {"tasks_per_owner": tasks, "disjoint_writes": True,
            "owner_extent": tasks * tile, "task_extent": tile}
