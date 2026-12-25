# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Which FP32 products a prefill chunk may compute as independent split-operand tiles."""

from flagmega.ir.core.model import DistributedType, DType, TensorType, logical_type
from flagmega.ir.types.distributed_type import SBPBroadCast


def split_wmma_shape(node, module):
    """(rows, columns, depth) of a prefill product eligible for AMD FP16-operand WMMA tiles."""
    if module.metadata.get("floating_point_contract") == "strict":
        return None
    types = (node.type, *(module.node_map[value].type for value in node.inputs[:2]))
    if any(isinstance(item, DistributedType) and (item.partial is not None or any(
            not isinstance(policy, SBPBroadCast) for policy in item.axis_policies)) for item in types):
        return None
    types = tuple(logical_type(item) for item in types)
    if (node.op != "math.matmul" or not node.attrs.get("transpose_b") or node.attrs.get("transpose_a")
            or node.attrs.get("round_product") or node.attrs.get("post_ops")
            or any(not isinstance(item, TensorType) or item.dtype != DType.FLOAT32 or item.rank != 2
                   or any(not dim.is_fixed for dim in item.shape) for item in types)):
        return None
    rows, columns, depth = (*(dim.fixed_value for dim in types[0].shape), types[1].shape[1].fixed_value)
    return (rows, columns, depth) if rows >= 16 and columns % 32 == 0 and depth % 64 == 0 else None
