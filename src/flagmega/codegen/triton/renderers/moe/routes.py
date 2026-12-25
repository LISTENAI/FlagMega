# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Standalone owner-local dispatch and route reduction."""

from math import prod

from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_local_scalar_offset,
    emit_triton_scalar_type,
)
from flagmega.codegen.triton.renderers.moe.sparse_common import ROUTE_TILE, corex_route_task_recipe, last_axis_offset
from flagmega.codegen.triton.renderers.tensor.tensor_transform import _tensor_type
from flagmega.errors import CodegenError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import Node, type_from_data
from flagmega.ir.ops.core import get_definition
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types import VectorType, data_type


def _corex_route_launch(raw, inputs, operands, output, result_type):
    if "task_mapping" not in raw["parameters"]:
        return {"tiled": False}
    recipe = corex_route_task_recipe(raw["semantic_op"], raw["semantic_attrs"], *inputs, result_type)
    if (raw.get("platform") != "iluvatar" or raw["variant"] != "simt" or recipe is None
            or TaskLaunchRecipe.from_data(raw["parameters"]["task_mapping"]) != recipe):
        raise CodegenError("CoreX route tiles require the complete ordinary route task mapping.")
    for abi in (*(binding["abi"] for binding in operands.values()), output):
        tensor = _tensor_type(abi).tensor
        shape = tuple(axis.maximum for axis in tensor.shape)
        dtype = tensor.dtype
        lanes = dtype.lanes if isinstance(dtype, VectorType) else ()
        scalar_dtype = dtype.elem_type if lanes else dtype
        lane_count = prod(lanes)
        strides = tuple(lane_count * prod(shape[i + 1:]) for i in range(len(shape)))
        coordinates = tuple(f"local_coord_{i}" for i in range(len(shape)))
        if (tuple(abi["local_capacity_shape"]) != shape or abi["scalar_dtype"] != scalar_dtype.value
                or tuple(abi["scalar_lane_shape"]) != lanes or abi["scalar_lane_count"] != lane_count
                or tuple(abi["scalar_storage_strides"]) != strides
                or tuple(abi["storage_coordinate_expressions"]) != coordinates):
            raise CodegenError("CoreX route tiles require a complete dense physical view.")
    return {"tiled": True, "task_launch_recipe": recipe.to_data(), "requires_task_launch": True}


def sparse_experts_routes_call(raw):
    from flagmega.codegen.triton.renderers.common import _buffer, _parameter, _pointer, _scalar_local_domain
    from flagmega.codegen.triton.renderers.distributed.boxing import _canonical_writer_active

    definition = get_definition(raw["semantic_op"])
    operands = {
        p.name: _buffer(raw, "inputs", p.name)
        for p in definition.input_parameters
        if p.memory_effect != MemoryEffect.NONE
    }
    inputs = tuple(
        Node(
            p.name,
            "builtin.var",
            (),
            _tensor_type(operands[p.name]["abi"])
            if p.name in operands
            else type_from_data(_parameter(raw, "inputs", p.name)["type"]),
        )
        for p in definition.input_parameters
    )
    result = _buffer(raw, "outputs", "result")
    output = result["abi"]
    result_type = _tensor_type(output)
    if definition.prepare(inputs, raw["semantic_attrs"]).result_type != result_type:
        raise CodegenError("Expert route stage ABI disagrees with its owner contract")
    domain = _scalar_local_domain(output, "_fm_offsets")
    coords = domain["local_coordinates"]
    common = {
        "pointers": {name: _pointer(binding) for name, binding in operands.items()},
        "result": _pointer(result), "capacity": domain["capacity"], "active": domain["active"],
        "writer_active": _canonical_writer_active(output), "tile": ROUTE_TILE,
        "result_offset": emit_local_scalar_offset(output, coords, lane_coordinate=domain["lane_coordinate"]),
        **_corex_route_launch(raw, tuple(value.type for value in inputs), operands, output, result_type),
    }
    if raw["semantic_op"] == "nn.sparse_experts_dispatch":
        return {
            **common,
            "source_offset": emit_local_scalar_offset(
                operands["value"]["abi"], (coords[0], coords[2]), lane_coordinate=domain["lane_coordinate"]
            ),
        }
    source = operands["projections"]["abi"]
    scalar = f"(({coords[-1]}) * {output['scalar_lane_count']} + ({domain['lane_coordinate'] or '0'}))"
    dtype = raw["semantic_attrs"]["output_dtype"]
    dtype = data_type(dtype) if dtype is not None else data_type(source["scalar_dtype"])
    dtype = dtype.elem_type if isinstance(dtype, VectorType) else dtype
    return {
        **common,
        "routes": int(source["local_capacity_shape"][1]),
        "route_active": f"(_fm_route < ({emit_active_extent(source, 1)}))",
        "source_offset": last_axis_offset(source, (coords[0], "_fm_route"), scalar),
        "coefficient_offset": emit_local_scalar_offset(
            operands["router_expert_weights"]["abi"], (coords[0], "_fm_route")
        ),
        "round_weighted": raw["semantic_attrs"]["round_weighted_output"],
        "weighted_dtype": emit_triton_scalar_type(dtype.value),
    }
