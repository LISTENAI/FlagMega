# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Additive normalization statistics, aligned with nncase ``NN.NormStats``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import prod

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DistributedType, IRType, Node, VectorType
from flagmega.ir.ops.core import (
    OpCost,
    OpCostFactors,
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_elements,
    tensor_nbytes,
)
from flagmega.ir.ops.nn.norm.norm_common import normalize_axis, stats_tensor_type
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.distributed_type import SBP, SBPBroadCast, SBPPartial, SBPSplit
from flagmega.ir.types.type_pattern import is_tensor


@op_definition(
    "nn.norm_stats",
    namespace="nn",
    functional_name="norm_stats",
    display_name="NN.NormStats",
)
class NormStats(OpDefinition):
    """Additive default statistics or explicit ggml F32 mean-square statistics.

    ``ggml_f32_v1`` squares in F32, sums and divides internally in F64,
    then stores one F32 mean square per row. It is not a partial reduction.
    """

    value = input_parameter(is_tensor(), name="input")
    axis = attribute_parameter()
    use_mean = attribute_parameter()
    reduction_group_size = attribute_parameter(default=1)
    reduction_order = attribute_parameter(default="unspecified")
    reduction_block_size = attribute_parameter(default=None)
    reduction_block_traversal = attribute_parameter(default="forward")
    reduction_tree_group_size = attribute_parameter(default=None)
    reduction_group_seed_index = attribute_parameter(default=0)
    compute_profile = attribute_parameter(default="default")

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        from flagmega.ir.ops.compute_profile import normalize_compute_profile
        profile = normalize_compute_profile(attrs, "NormStats", supported="ggml_f32_v1")
        axis = attrs["axis"]
        if isinstance(axis, bool) or not isinstance(axis, int):
            raise IRSchemaError("NormStats axis must be an integer.")
        group = attrs["reduction_group_size"]
        if type(group) is not int or group <= 0 or group & (group - 1):
            raise IRSchemaError("NormStats reduction_group_size must be a positive power of two.")
        order = attrs["reduction_order"]
        if not isinstance(order, str) or order not in {"unspecified", "tree", "tile_fma", "group_fma"}:
            raise IRSchemaError("NormStats reduction_order must be unspecified, tree, tile_fma or group_fma.")
        seed = attrs["reduction_group_seed_index"]
        if type(seed) is not int or not 0 <= seed < group or (seed != 0 and order != "group_fma"):
            raise IRSchemaError(
                "NormStats reduction_group_seed_index must name a group element, and nonzero seeds require group_fma."
            )
        block = attrs["reduction_block_size"]
        if block is not None and (type(block) is not int or block < group or block & (block - 1)):
            raise IRSchemaError("NormStats reduction_block_size must be a power of two at least as large as its group.")
        if (order == "tile_fma") != (block is not None):
            raise IRSchemaError("NormStats tile_fma requires an explicit reduction_block_size.")
        traversal = attrs["reduction_block_traversal"]
        if (
            not isinstance(traversal, str)
            or traversal not in {"forward", "reverse"}
            or (traversal != "forward" and order != "tile_fma")
        ):
            raise IRSchemaError("NormStats reduction_block_traversal must be forward, or reverse for tile_fma.")
        tree_group = attrs["reduction_tree_group_size"]
        if tree_group is not None and (type(tree_group) is not int or tree_group <= 0 or tree_group & (tree_group - 1)):
            raise IRSchemaError("NormStats reduction_tree_group_size must be a positive power of two.")
        if tree_group is not None and order == "unspecified":
            raise IRSchemaError("NormStats reduction_tree_group_size requires an explicit reduction_order.")
        if profile and (attrs["use_mean"] or group != 1 or order != "unspecified" or tree_group is not None):
            raise IRSchemaError(
                "NormStats ggml_f32_v1 requires RMS mean-square statistics without GPU reduction overrides."
            )
        return {
            "axis": axis,
            "use_mean": bool(attrs["use_mean"]),
            **profile,
            **({"reduction_block_size": block} if block is not None else {}),
            **({"reduction_block_traversal": traversal} if traversal != "forward" else {}),
            **({"reduction_tree_group_size": tree_group} if tree_group is not None else {}),
            **({"reduction_group_seed_index": seed} if seed != 0 else {}),
            **({"reduction_order": order} if order != "unspecified" else {}),
            **({"reduction_group_size": group} if group > 1 else {}),
        }

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        value_type = cls.value.type_of(inputs)
        value = tensor_of(value_type)
        axis = normalize_axis(int(attrs["axis"]), value.rank)
        if attrs.get("compute_profile", "default") != "default":
            from flagmega.ir.ops.compute_profile import verify_complete_f32
            verify_complete_f32(value_type, "NormStats")
            if axis != value.rank - 1:
                raise IRSchemaError("NormStats ggml_f32_v1 reduces the final axis.")
        group = attrs.get("reduction_group_size", 1)
        if group > 1 or attrs.get("reduction_order", "unspecified") != "unspecified":
            suffix = value.shape[axis:]
            lanes = prod(value.dtype.lanes) if isinstance(value.dtype, VectorType) else 1
            if any(not dimension.is_fixed for dimension in suffix) or prod(
                    dimension.fixed_value for dimension in suffix) * lanes % group:
                raise IRSchemaError("NormStats reduction_group_size must divide the fixed scalar reduction capacity.")
            capacity = prod(d.fixed_value for d in suffix) * lanes
            tree_capacity = min(capacity, attrs.get("reduction_block_size") or capacity) // group
            tree_capacity = 1 << (tree_capacity - 1).bit_length()
            tree_group = attrs.get("reduction_tree_group_size")
            if tree_group is not None and (tree_group > tree_capacity or tree_capacity % tree_group):
                raise IRSchemaError("NormStats reduction_tree_group_size must divide the grouped reduction capacity.")
            if isinstance(value_type, DistributedType) and any(
                    not isinstance(policy, SBPBroadCast) for policy in value_type.axis_policies[axis:]):
                raise IRSchemaError("Ordered NormStats requires broadcast reduction axes.")
        stats = stats_tensor_type(value, axis, bool(attrs["use_mean"]))
        if not isinstance(value_type, DistributedType):
            return stats
        if value_type.partial is not None or any(
            isinstance(policy, SBPPartial) for policy in value_type.axis_policies
        ):
            raise IRSchemaError("NormStats input must not be partial.")
        policies = [SBP.broadcast() for _ in range(value.rank + 1)]
        preserved: set[int] = set()
        reduced: set[int] = set()
        for index, policy in enumerate(value_type.axis_policies):
            if index < axis:
                policies[index + 1] = policy
                if isinstance(policy, SBPSplit):
                    preserved.update(policy.hierarchy_axes)
            elif isinstance(policy, SBPSplit):
                reduced.update(policy.hierarchy_axes)
            elif not isinstance(policy, SBPBroadCast):
                raise IRSchemaError(
                    f"NormStats does not support policy {policy} on normalized axis {index}.")
        if preserved.intersection(reduced):
            raise IRSchemaError("NormStats cannot preserve and reduce the same placement axis.")
        partial = None if not reduced else SBP.partial(tuple(sorted(reduced)))
        return DistributedType(
            stats, tuple(policies), value_type.placement, partial,
            value_type.exclusive,
        )

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        output = tensor_of(node.type)
        elements = tensor_elements(output)
        return OpCost(
            flops=None if elements is None else elements * (3 if node.attrs["use_mean"] else 2),
            bytes_read=None,
            bytes_written=tensor_nbytes(output),
            notes=("additive-normalization-statistics",),
        )

    @classmethod
    def cost_factors(
        cls,
        inputs: Sequence[Node],
        attrs: Mapping[str, object],
        return_type: IRType,
    ) -> OpCostFactors | None:
        input_tensor = _local_cost_tensor(cls.value.type_of(inputs))
        output_tensor = _local_cost_tensor(return_type)
        if any(
            not dimension.is_fixed
            for tensor in (input_tensor, output_tensor)
            for dimension in tensor.shape
        ):
            return None
        input_elements = tensor_elements(input_tensor)
        outer_elements = prod(dimension.fixed_value for dimension in input_tensor.shape)
        reduction_work = 3 if attrs["use_mean"] else 2
        # Packed lanes are scalarized by the reduction kernel. Each lane
        # needs an outer coordinate, a lane coordinate, an offset and a mask.
        packed_index_work = 4 * input_elements if isinstance(input_tensor.dtype, VectorType) else 0
        return OpCostFactors(
            cpu_cycles=outer_elements * reduction_work,
            elementwise_operations=input_elements * reduction_work + packed_index_work,
            block_local_memory_load_bytes=_fixed_tensor_nbytes(input_tensor),
            block_local_memory_store_bytes=_fixed_tensor_nbytes(output_tensor),
            block_synchronizations=1,
        )


def _local_cost_tensor(value: IRType):
    from flagmega.ir.types.distributed_type import local_tensor_type

    return local_tensor_type(value) if isinstance(value, DistributedType) else tensor_of(value)


def _fixed_tensor_nbytes(value) -> int:
    return prod(dimension.fixed_value for dimension in value.shape) * value.dtype.itemsize


__all__ = ["NormStats"]
