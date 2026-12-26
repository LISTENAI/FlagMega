# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pad/Slice address transforms over local tensor shards, including vector lanes.

As in FTT Pad/Slice, these kernels transform local coordinates only.
Axes whose index range changes must be broadcast; any inter-owner data
movement is represented by an explicit Boxing in the input graph.
"""

from collections.abc import Mapping
from math import prod

from flagmega.codegen.triton.layout.physical_access import emit_active_extent, emit_local_scalar_offset
from flagmega.codegen.triton.renderers.common import _active_prefix_size
from flagmega.codegen.triton.renderers.common import _tensor_type as _tensor_type
from flagmega.errors import CodegenError, IRSchemaError
from flagmega.ir import SBP, DistributedType, Node, TaskLaunchRecipe, get_definition
from flagmega.ir.ops.tensors.pack import normalize_axes
from flagmega.ir.ops.tensors.slice import Slice
from flagmega.ir.types.axis import normalize_axis
from flagmega.ir.types.distributed_inference import tensor_of


def tensor_transform_call(raw):
    # The shared call-binding/domain helpers do not depend on an op's indexing
    # semantics. Import lazily because the family registry owns this encoder.
    from flagmega.codegen.triton.renderers.common import _buffer, _pointer, _scalar_local_domain

    source = _buffer(raw, "inputs", "value")
    result = _buffer(raw, "outputs", "result")
    input_abi, output_abi = source["abi"], result["abi"]
    source_type = _tensor_type(input_abi)
    result_type = _tensor_type(output_abi)
    input_tensor, output_tensor = tensor_of(source_type), tensor_of(result_type)
    if input_tensor.dtype != output_tensor.dtype or input_tensor.rank != output_tensor.rank:
        raise CodegenError("Pad/Slice require matching scalar/vector dtype and rank.")
    domain = _scalar_local_domain(output_abi, "offsets", bounded=True)
    coordinates = list(domain["local_coordinates"])
    attrs = raw["semantic_attrs"]
    starts, steps = [0] * input_tensor.rank, [1] * input_tensor.rank
    if raw["semantic_op"] == "tensors.slice":
        for axis, indices in Slice.ranges(input_tensor, attrs):
            starts[axis], steps[axis] = indices.start, indices.step
        for axis in Slice.dynamic_last_axes(input_tensor, attrs):
            starts[axis] = f"({emit_active_extent(input_abi, axis)} - 1)"
    forward_slice = (raw["semantic_op"] in {"tensors.slice", "tensors.slice_to_shape"}
                     and all(step >= 1 for step in steps))
    masks = []
    for axis, (start, step) in enumerate(zip(starts, steps, strict=True)):
        changed = input_tensor.shape[axis] != output_tensor.shape[axis] or start != 0 or step != 1
        if isinstance(source_type, DistributedType) or isinstance(result_type, DistributedType):
            if not isinstance(source_type, DistributedType) or not isinstance(result_type, DistributedType):
                raise CodegenError("Pad/Slice require one explicit distribution on both operands.")
            if (source_type.placement != result_type.placement or source_type.partial != result_type.partial
                    or source_type.axis_policies[axis] != result_type.axis_policies[axis]):
                raise CodegenError("Pad/Slice owner mappings differ; insert explicit Boxing.")
            if changed and source_type.axis_policies[axis] != SBP.broadcast():
                raise CodegenError("Pad/Slice changed axes must be broadcast; insert explicit Boxing.")
        if changed:
            coordinate = f"({start} + ({coordinates[axis]}) * {step})"
            source_dim = input_tensor.shape[axis]
            bound = source_dim.fixed_value if source_dim.is_fixed else emit_active_extent(input_abi, axis)
            extent = output_abi["local_capacity_shape"][axis]
            if forward_slice and isinstance(bound, int) and start >= 0 and start + (extent - 1) * step < bound:
                coordinates[axis] = coordinate
                continue
            mask = f"(({coordinate}) >= 0) & (({coordinate}) < {bound})"
            masks.append(f"({mask})")
            coordinates[axis] = f"tl.where({mask}, {coordinate}, 0)"
    from flagmega.codegen.triton.families.fixed_tensor_tiles import fixed_tensor_partition

    fixed_tile = raw["parameters"].get("fixed_tensor_tile")
    tile = int(raw["parameters"]["elements_per_program"])
    corex_fields = (
        _validate_corex_slice_tiles(raw, source_type, result_type, input_abi, output_abi, tile, fixed_tile)
        if raw["parameters"].get("corex_tensor_tiles") is True
        else {}
    )
    return {
        **({"tile_task": True} if "task_mapping" in raw["parameters"] else {}),
        **corex_fields,
        **({"task_partition": fixed_tensor_partition(domain["capacity"], fixed_tile)} if fixed_tile else {}),

        "source":
        _pointer(source),
        "result":
        _pointer(result),
        "capacity":
        domain["capacity"],
        **({"active_elements": _active_prefix_size(output_abi, None, scale=output_abi["scalar_lane_count"])}
           if output_abi.get("active_shape_data") else {}),
        "active":
        domain["active"],
        "input_active":
        " & ".join(masks) or "True",
        "source_offset":
        emit_local_scalar_offset(input_abi, coordinates, lane_coordinate=domain["lane_coordinate"],
                                 bounded_vars=domain.get("bounded_vars")),
        "result_offset":
        emit_local_scalar_offset(output_abi, domain["local_coordinates"], lane_coordinate=domain["lane_coordinate"],
                                 bounded_vars=domain.get("bounded_vars")),
        "pad_value":
        _transform_fill(input_abi, attrs.get("pad_value", 0)),
        "tile":
        fixed_tile or raw["parameters"].get("task_mapping", {}).get("tile_size", tile),
    }


def _validate_corex_slice_tiles(raw, source_type, result_type, input_abi, output_abi, tile, fixed_tile):
    from flagmega.codegen.triton.layout.single_owner import corex_slice_recipe

    task_mapping = raw["parameters"].get("task_mapping")
    if (
        raw.get("platform") != "iluvatar"
        or raw.get("family") != "slice"
        or raw.get("variant") != "local"
        or fixed_tile is not None
        or input_abi.get("owner_count") != 1
        or output_abi.get("owner_count") != 1
        or int(input_abi.get("pool_scope_stride_bytes", 0)) != 0
        or int(output_abi.get("pool_scope_stride_bytes", 0)) != 0
        or not isinstance(task_mapping, Mapping)
        or "work_size" not in task_mapping
    ):
        raise CodegenError("CoreX slice tiles require a complete ordinary task mapping.")
    try:
        recipe = TaskLaunchRecipe.from_data(task_mapping)
    except IRSchemaError as error:
        raise CodegenError("CoreX slice tiles require a complete ordinary task mapping.") from error
    expected = corex_slice_recipe(raw["semantic_op"], source_type, result_type, tile)
    if (
        recipe.program_kind.value != "ordinary"
        or recipe.tile_size != tile
        or expected is None
        or expected != recipe
    ):
        raise CodegenError("CoreX slice tiles require a complete ordinary task mapping.")
    return {
        "corex_tensor_tiles": True,
        "tile_task": True,
        "requires_task_launch": True,
        "task_launch_recipe": recipe.to_data(),
    }


def _transform_fill(abi, value):
    # Triton has no integer-to-FP8 cast for a masked load's fill. Floating
    # literals take its supported FP32-to-FP8 conversion; integer buffers keep
    # their exact integral fill, including values beyond FP32's mantissa.
    return float(value) if abi["scalar_dtype"] == "float8_e4m3fn" else value


def vector_relayout_call(raw):
    """Realize non-byte-preserving Pack/Unpack as explicit lane permutation.

    Zero-copy cases are removed by TIR lowering before candidate dispatch.
    Repeated axes and existing vector lanes follow Pack/Unpack's type contract,
    including scaled split units; the kernel needs no particular mesh shape.
    """
    from flagmega.codegen.triton.renderers.common import _buffer, _pointer, _scalar_local_domain

    if raw["parameters"].get("corex_tensor_tiles") is True:
        raise CodegenError("CoreX tensor tiles are not supported for Pack/Unpack.")
    source, result = _buffer(raw, "inputs", "value"), _buffer(raw, "outputs", "result")
    input_abi, output_abi = source["abi"], result["abi"]
    source_type, result_type = _tensor_type(input_abi), _tensor_type(output_abi)
    definition = get_definition(raw["semantic_op"])
    attrs = definition.normalize_attrs(raw["semantic_attrs"])
    actual_type = definition.infer_type((Node("source", "builtin.var", (), source_type), ), attrs)
    if actual_type != result_type:
        raise CodegenError("Pack/Unpack call ABI disagrees with its inferred vector/layout contract.")
    packing = raw["semantic_op"] == "tensors.pack"
    input_lanes = tuple(input_abi["scalar_lane_shape"])
    output_lanes = tuple(output_abi["scalar_lane_shape"])
    lane_count = len(attrs["lanes"]) if packing else len(input_lanes)
    axes = normalize_axes(attrs.get("axes", (attrs.get("axis", -1), ) * lane_count), tensor_of(source_type).rank)
    lanes = tuple(attrs["lanes"]) if packing else input_lanes[:len(axes)]
    domain = _scalar_local_domain(output_abi, "offsets", bounded=True)
    coordinates = list(domain["local_coordinates"])
    output_lane = domain["lane_coordinate"] or "0"
    if packing:
        for index, (axis, lane) in enumerate(zip(axes, lanes, strict=True)):
            stride = prod(output_lanes[index + 1:])
            digit = f"((({output_lane}) // {stride}) % {lane})"
            coordinates[axis] = f"(({coordinates[axis]}) * {lane} + {digit})"
        source_lane = f"(({output_lane}) % {prod(input_lanes)})" if input_lanes else None
    else:
        digits = [""] * len(lanes)
        for index in reversed(range(len(lanes))):
            axis, lane = axes[index], lanes[index]
            digits[index] = f"(({coordinates[axis]}) % {lane})"
            coordinates[axis] = f"(({coordinates[axis]}) // {lane})"
        source_lane = "0"
        for digit, lane in zip(digits, lanes, strict=True):
            source_lane = f"(({source_lane}) * {lane} + ({digit}))"
        source_lane = f"(({source_lane}) * {prod(output_lanes)} + ({output_lane}))"
    return {
        "source":
        _pointer(source),
        "result":
        _pointer(result),
        "capacity":
        domain["capacity"],
        **({"active_elements": _active_prefix_size(output_abi, None, scale=output_abi["scalar_lane_count"])}
           if output_abi.get("active_shape_data") else {}),
        "active":
        domain["active"],
        "input_active":
        "True",
        "source_offset":
        emit_local_scalar_offset(input_abi, coordinates, lane_coordinate=source_lane,
                                 bounded_vars=domain.get("bounded_vars")),
        "result_offset":
        emit_local_scalar_offset(output_abi, domain["local_coordinates"], lane_coordinate=domain["lane_coordinate"],
                                 bounded_vars=domain.get("bounded_vars")),
        "pad_value":
        _transform_fill(input_abi, 0),
        "tile":
        int(raw["parameters"]["elements_per_program"]),
    }


def gather_call(raw):
    """Realize a runtime-index gather over owner-local scalar elements.

    Per output element the kernel loads one index on the gather axis and one
    value at the indexed source coordinate; both operands must be broadcast
    across owners (Gather's type contract), so all addresses are local.
    """
    from flagmega.codegen.triton.renderers.common import _buffer, _pointer, _scalar_local_domain
    from flagmega.codegen.triton.renderers.distributed.boxing import _canonical_writer_active

    source = _buffer(raw, "inputs", "value")
    index_buffer = _buffer(raw, "inputs", "indices")
    result = _buffer(raw, "outputs", "result")
    for abi in (source["abi"], index_buffer["abi"], result["abi"]):
        if abi.get("scalar_lane_shape"):
            raise CodegenError("Gather's local implementation gathers scalar (unpacked) elements only.")
    source_type = _tensor_type(source["abi"])
    index_type = _tensor_type(index_buffer["abi"])
    result_type = _tensor_type(result["abi"])
    definition = get_definition("tensors.gather")
    attrs = definition.normalize_attrs(raw["semantic_attrs"])
    actual_type = definition.infer_type(
        (
            Node("value", "builtin.var", (), source_type),
            Node("indices", "builtin.var", (), index_type),
        ), attrs)
    if actual_type != result_type:
        raise CodegenError("Gather call ABI disagrees with its inferred gather contract.")
    domain = _scalar_local_domain(result["abi"], "_fm_offsets", bounded=True)
    axis = normalize_axis(attrs["axis"], tensor_of(source_type).rank)
    index_coordinates = list(domain["local_coordinates"])
    value_coordinates = list(domain["local_coordinates"])
    value_coordinates[axis] = "_fm_source_index"
    return {
        "source":
        _pointer(source),
        "indices":
        _pointer(index_buffer),
        "result":
        _pointer(result),
        "capacity":
        domain["capacity"],
        "active":
        domain["active"],
        **({"active_elements": _active_prefix_size(result["abi"], None)}
           if result["abi"].get("active_shape_data") else {}),
        **({"source_extent": emit_active_extent(source["abi"], axis)}
           if not tensor_of(source_type).shape[axis].is_fixed else {}),
        "index_offset":
        emit_local_scalar_offset(
            index_buffer["abi"], index_coordinates, lane_coordinate=domain["lane_coordinate"],
            bounded_vars=domain.get("bounded_vars")),
        "source_offset":
        emit_local_scalar_offset(source["abi"], value_coordinates, lane_coordinate=domain["lane_coordinate"],
                                 bounded_vars=domain.get("bounded_vars")),
        "result_offset":
        emit_local_scalar_offset(
            result["abi"], domain["local_coordinates"], lane_coordinate=domain["lane_coordinate"],
            bounded_vars=domain.get("bounded_vars")),
        "writer_active":
        _canonical_writer_active(result["abi"]),
        "tile":
        int(raw["parameters"]["elements_per_program"]),
    }


def gather_rows_call(raw):
    from math import prod

    from flagmega.codegen.triton.renderers.common import _buffer, _next_power_of_two, _pointer, _static_shape

    source = _buffer(raw, "inputs", "value")
    indices = _buffer(raw, "inputs", "indices")
    result = _buffer(raw, "outputs", "result")
    width = prod(_static_shape(result["abi"], "local_capacity_shape")[1:])
    return {
        "source": _pointer(source), "indices": _pointer(indices), "result": _pointer(result),
        "width": width, "tile": min(256, _next_power_of_two(width)), "tokens": emit_active_extent(source["abi"], 0),
    }
