# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Routes of a prefill chunk grouped by expert and cut into tiles of equal work."""

from flagmega.errors import IRSchemaError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import DType, tensor_type
from flagmega.ir.ops.core import OpDefinition, PythonCall, attribute_parameter, input_parameter, op_definition
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.type_pattern import has_rank, is_tensor


def group_layout(routes, experts, rows):
    """(first index of the tile table, first index of the route order, length, most tiles)."""
    tiles = routes // rows + experts
    return experts + 2, experts + 2 + tiles, experts + 2 + tiles + routes, tiles


def grouped_routes(length, experts, rows):
    """Routes of a grouped index of ``length`` entries, or None when the length does not fit."""
    routes = (length - 2 * experts - 2) * rows // (rows + 1)
    return routes if routes > 0 and routes % rows == 0 and group_layout(routes, experts, rows)[2] == length else None


def ungroup(grouped, experts, rows):
    """The expert of every route."""
    flat = grouped.reshape(-1).long()
    routes = grouped_routes(flat.numel(), experts, rows)
    order = flat[group_layout(routes, experts, rows)[1]:]
    result = flat.new_empty(routes)
    for expert in range(experts):
        result[order[flat[expert]:flat[expert + 1]]] = expert
    return result


@op_definition("nn.group_routes")
class GroupRoutes(OpDefinition):
    """INT32 [first position of each expert and the end; tile count; tiles; route order].

    A tile is expert << 16 | part and covers ``rows`` positions of its expert's routes. The order of the
    routes inside one expert is unspecified: readers address every result row by its route.
    """

    router_expert_ids = input_parameter(is_tensor() & has_rank(2), memory_effect=MemoryEffect.CHIP_READ)
    experts = attribute_parameter()
    rows = attribute_parameter()
    result_memory_effects = (MemoryEffect.CHIP_WRITE,)
    supports_broadcast_lifting = False
    const_evaluable = False

    @classmethod
    def python_call(cls, node):
        call = super().python_call(node)
        return PythonCall(f"fm.get_definition({cls.op_name!r}).construct", call.positional, call.keywords)

    @classmethod
    def infer_type(cls, inputs, attrs):
        from flagmega.ir.ops.nn.residual.hc_pre import _broadcast_result

        ids = tensor_of(inputs[0].type)
        experts, rows = int(attrs["experts"]), int(attrs["rows"])
        if (not all(dim.is_fixed for dim in ids.shape) or ids.shape[0].fixed_value != 1
                or ids.shape[1].fixed_value <= 0
                or ids.dtype not in (DType.INT32, DType.INT64) or not 0 < experts <= 256 or rows not in (64, 128)
                or ids.shape[1].fixed_value % rows):
            raise IRSchemaError("Grouped routes need one row of whole tiles of route IDs and at most 256 experts.")
        length = group_layout(ids.shape[1].fixed_value, experts, rows)[2]
        return _broadcast_result(inputs, tensor_type("int32", (1, length)))
