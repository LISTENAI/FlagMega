# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense buffers of the route grouping kernel."""

from flagmega.codegen.triton.renderers.common import _buffer, _pointer, _static_shape
from flagmega.errors import CodegenError
from flagmega.ir.ops.nn.moe.group_routes import group_layout


def group_routes_call(raw):
    ids, result = _buffer(raw, "inputs", "router_expert_ids"), _buffer(raw, "outputs", "result")
    experts, rows = (int(raw["semantic_attrs"][name]) for name in ("experts", "rows"))
    (_, routes), shape = (_static_shape(item["abi"], "logical_shape") for item in (ids, result))
    table, order, length, _ = group_layout(routes, experts, rows)
    for item in (ids, result):
        abi = item["abi"]
        if (_static_shape(abi, "local_capacity_shape") != _static_shape(abi, "logical_shape")
                or abi["scalar_storage_strides"][-1] != 1 or abi["owner_count"] != 1):
            raise CodegenError("Route grouping needs dense storage with one owner.")
    if shape != (1, length) or result["abi"]["scalar_dtype"] != "int32":
        raise CodegenError("Route grouping result has the wrong layout.")
    return {
        "ids": _pointer(ids), "result": _pointer(result), "routes": routes, "experts": experts,
        "group_rows": rows, "tile_table": table, "route_order": order, "cpp_task_mapping": "independent-cta",
    }
