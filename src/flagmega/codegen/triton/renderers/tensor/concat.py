# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Variadic local-shard Concat, with explicit offsets for each input."""

from math import prod

from flagmega.codegen.triton.layout.physical_access import emit_local_scalar_offset
from flagmega.codegen.triton.renderers.tensor.tensor_transform import _tensor_type
from flagmega.errors import CodegenError
from flagmega.ir import Node
from flagmega.ir.ops.tensors.concat import Concat
from flagmega.ir.types.axis import normalize_axis
from flagmega.ir.types.distributed_inference import tensor_of


def concat_call(raw):
    from flagmega.codegen.triton.renderers.common import _buffer, _pointer, _scalar_local_domain
    from flagmega.codegen.triton.renderers.distributed.boxing import _canonical_writer_active

    sources = tuple(parameter["buffers"][0] for parameter in raw["inputs"])
    result = _buffer(raw, "outputs", "result")
    result_type = _tensor_type(result["abi"])
    input_types = tuple(_tensor_type(source["abi"]) for source in sources)
    inputs = tuple(Node(str(index), "builtin.var", (), value) for index, value in enumerate(input_types))
    if Concat.infer_type(inputs, raw["semantic_attrs"]) != result_type:
        raise CodegenError("Concat call ABI does not match its inferred local-shard contract.")
    axis = normalize_axis(raw["semantic_attrs"]["axis"], tensor_of(result_type).rank)
    tile = raw["parameters"].get("task_mapping", {}).get(
        "tile_size", int(raw["parameters"]["elements_per_program"]),
    )
    entries = []
    output_start = 0
    running_tiles = 0
    for source, value_type in zip(sources, input_types, strict=True):
        abi = source["abi"]
        extent = tensor_of(value_type).shape[axis].fixed_value
        if prod(abi["local_capacity_shape"]):
            domain = _scalar_local_domain(abi, "_fm_offsets", bounded=True)
            output_coordinates = list(domain["local_coordinates"])
            output_coordinates[axis] = f"(({output_coordinates[axis]}) + {output_start})"
            tile_end = running_tiles + -(-domain["capacity"] // tile)
            entries.append({
                "source":
                _pointer(source),
                "capacity":
                domain["capacity"],
                "active":
                domain["active"],
                "tile_start": running_tiles,
                "tile_end": tile_end,
                "input_offset":
                emit_local_scalar_offset(abi, domain["local_coordinates"], lane_coordinate=domain["lane_coordinate"],
                                         bounded_vars=domain.get("bounded_vars")),
                "output_offset":
                emit_local_scalar_offset(result["abi"], output_coordinates, lane_coordinate=domain["lane_coordinate"],
                                         bounded_vars=domain.get("bounded_vars")),
            })
            running_tiles = tile_end
        output_start += extent
    return {
        **({"tile_task": True} if "task_mapping" in raw["parameters"] else {}),
        **({"requires_task_launch": True} if raw["parameters"].get("corex_tensor_tiles") is True else {}),
        "entries": entries, "result": _pointer(result), "tile": tile, "total_tiles": running_tiles,
        "writer_active": _canonical_writer_active(result["abi"])
    }
