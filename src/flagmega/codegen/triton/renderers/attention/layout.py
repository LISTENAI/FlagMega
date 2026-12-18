# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Layout."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_global_scalar_offset,
    emit_local_scalar_offset,
    emit_logical_coordinate,
)
from flagmega.codegen.triton.renderers.common import (
    _bounded_vector_tile,
    _norm_apply_stats_offsets,
    _pointer,
    _static_shape,
    _triton_dtype,
    _unflattened_coordinates,
)
from flagmega.codegen.triton.renderers.distributed.boxing import (
    _canonical_writer_active,
    _owner_local_operand_offset,
)
from flagmega.errors import CodegenError


def _attention_layout(attrs, name: str) -> tuple[str, str, str]:
    raw = attrs.get(name) if isinstance(attrs, Mapping) else None
    if not isinstance(raw, (tuple, list)):
        raise CodegenError(f"QKVRoPEWithCache requires {name} metadata.")
    layout = tuple(str(value) for value in raw)
    if len(layout) != 3 or set(layout) != {"seq", "head", "dim"}:
        raise CodegenError(
            f"QKVRoPEWithCache has invalid {name} {layout!r}."
        )
    return layout


def _normalized_axis(attrs, name: str, rank: int) -> int:
    value = attrs.get(name) if isinstance(attrs, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, int):
        raise CodegenError(f"QKVRoPEWithCache {name} must be an integer.")
    result = value + rank if value < 0 else value
    if result < 0 or result >= rank:
        raise CodegenError(
            f"QKVRoPEWithCache {name} {value} is outside rank {rank}."
        )
    return result


def _qkv_norm_rope_context(
    source,
    stats,
    scale,
    bias,
    cosine,
    sine,
    result,
    *,
    input_layout,
    output_layout,
    axis,
    epsilon,
    use_mean,
    prefix,
    tile,
    round_before_scale=False,
    rotary_dim=None,
) -> dict[str, object]:
    source_abi = source["abi"]
    scalar_shape = _attention_scalar_shape(source_abi, input_layout)
    outer_shape = scalar_shape[:axis]
    reduction_shape = scalar_shape[axis:]
    outer_coordinates = _unflattened_coordinates(
        outer_shape, f"{prefix}_outer_index"
    )
    apply_coordinates = _unflattened_coordinates(
        reduction_shape, f"{prefix}_element_offsets"
    )
    apply_domain = _attention_scalar_coordinates(
        source_abi,
        input_layout,
        (*outer_coordinates, *apply_coordinates),
    )
    stats_offsets = None if stats is None else _norm_apply_stats_offsets(
        stats["abi"], source_abi, axis,
        apply_domain["physical_local_coordinates"],
        tuple(apply_domain["global_by_kind"][kind] for kind in input_layout),
        use_mean,
    )
    dimension = apply_domain["global_by_kind"]["dim"]
    head_dim = apply_domain["global_extents"]["dim"]
    rotary_dim = head_dim if rotary_dim is None else rotary_dim
    if (
        isinstance(rotary_dim, bool)
        or not isinstance(rotary_dim, int)
        or not 0 < rotary_dim <= head_dim
        or rotary_dim % 2
    ):
        raise CodegenError("QKVRoPEWithCache rotary_dim must be a positive even scalar extent within the head.")
    partner = (
        f"tl.where(({dimension}) >= {rotary_dim}, ({dimension}), "
        f"tl.where(({dimension}) < {rotary_dim} // 2, "
        f"({dimension}) + {rotary_dim} // 2, "
        f"({dimension}) - {rotary_dim} // 2))"
    )
    partner_coordinates = dict(apply_domain["global_by_kind"])
    partner_coordinates["dim"] = partner
    partner_offset = _owner_local_attention_offset(
        source_abi, input_layout, partner_coordinates,
    )
    partner_domain = {**apply_domain, "global_by_kind": partner_coordinates,
                      "offset": partner_offset}
    scale_offset = _aligned_parameter_offset(
        scale["abi"], apply_domain, input_layout, start_axis=axis,
        owner=f"{prefix} scale",
    )
    bias_offset = _aligned_parameter_offset(
        bias["abi"], apply_domain, input_layout, start_axis=axis,
        owner=f"{prefix} bias",
    )
    cos_offset = _aligned_parameter_offset(
        cosine["abi"], apply_domain, input_layout,
        start_axis=len(input_layout) - len(_static_shape(cosine["abi"], "logical_shape")),
        owner=f"{prefix} cosine",
    )
    sin_offset = _aligned_parameter_offset(
        sine["abi"], apply_domain, input_layout,
        start_axis=len(input_layout) - len(_static_shape(sine["abi"], "logical_shape")),
        owner=f"{prefix} sine",
    )
    partner_scale_offset = _aligned_parameter_offset(
        scale["abi"], partner_domain, input_layout, start_axis=axis,
        owner=f"{prefix} partner scale",
    )
    partner_bias_offset = _aligned_parameter_offset(
        bias["abi"], partner_domain, input_layout, start_axis=axis,
        owner=f"{prefix} partner bias",
    )
    capacity = prod(reduction_shape, start=1)
    try:
        epsilon_value = float(epsilon)
    except (TypeError, ValueError) as error:
        raise CodegenError(f"QKVRoPEWithCache {prefix} epsilon must be numeric.") from error
    if epsilon_value <= 0 or not isinstance(use_mean, bool):
        raise CodegenError(
            f"QKVRoPEWithCache {prefix} requires positive epsilon and boolean use_mean."
        )
    context = {
        "input": _pointer(source),
        **({"stats": _pointer(stats),
            "stats_sum_offset": stats_offsets[0] if use_mean else None,
            "stats_square_sum_offset": stats_offsets[-1]} if stats is not None else {}),
        "stats_active": " & ".join(
            f"(({coordinate}) < ({emit_active_extent(source_abi, index)}))"
            for index, coordinate in enumerate(outer_coordinates)
        ) or "True",
        "scale": _pointer(scale),
        "bias": _pointer(bias),
        "cosine": _pointer(cosine),
        "sine": _pointer(sine),
        "outer_capacity": prod(outer_shape, start=1),
        "apply_capacity": capacity,
        "reduction_capacity": capacity,
        "normalization_size": prod(
            apply_domain["global_extents"][input_layout[index]]
            for index in range(axis, len(input_layout))
        ),
        "apply_active": apply_domain["active"],
        "input_offset": apply_domain["offset"],
        "partner_offset": partner_domain["offset"],
        "scale_offset": scale_offset,
        "bias_offset": bias_offset,
        "partner_scale_offset": partner_scale_offset,
        "partner_bias_offset": partner_bias_offset,
        "cosine_offset": cos_offset,
        "sine_offset": sin_offset,
        "dimension": dimension,
        "head_dim": head_dim,
        "rotary_dim": rotary_dim,
        "epsilon": repr(epsilon_value),
        "round_before_scale": round_before_scale,
        "input_type": _triton_dtype(str(source_abi["scalar_dtype"])),
        "use_mean": use_mean,
        "apply_domain": apply_domain,
        "partner_domain": partner_domain,
        "tile": _bounded_vector_tile(
            tile,
            capacity,
            name=f"QKVRoPEWithCache {prefix} apply tile",
        ),
    }
    if stats is None:
        reduce_coordinates = _unflattened_coordinates(reduction_shape, f"{prefix}_reduce_offsets")
        reduce_domain = _attention_scalar_coordinates(
            source_abi, input_layout, (*outer_coordinates, *reduce_coordinates))
        context.update({"reduce_domain": reduce_domain, "reduce_active": reduce_domain["active"],
                        "reduce_input_offset": reduce_domain["offset"]})
    if result is not None:
        output_offset, output_active = _attention_result_access(
            result["abi"], output_layout, apply_domain
        )
        context.update({
            "output": _pointer(result),
            "output_offset": output_offset,
            "output_active": output_active,
            "writer_active": _canonical_writer_active(result["abi"]),
        })
    return context


def _attention_scalar_domain(abi, layout, flat_coordinate):
    scalar_shape = _attention_scalar_shape(abi, layout)
    coordinates = _unflattened_coordinates(scalar_shape, flat_coordinate)
    result = _attention_scalar_coordinates(abi, layout, coordinates)
    return {**result, "capacity": prod(scalar_shape), "scalar_shape": scalar_shape}


def _attention_scalar_shape(abi, layout):
    shape = list(_static_shape(abi, "local_capacity_shape"))
    logical = _static_shape(abi, "logical_shape")
    if len(shape) != len(layout) or len(logical) != len(layout):
        raise CodegenError(
            "QKVRoPEWithCache attention operands must match their rank-three layout."
        )
    lanes = int(abi.get("scalar_lane_count", 1))
    if lanes <= 0:
        raise CodegenError("QKVRoPEWithCache vector lane count must be positive.")
    shape[layout.index("dim")] *= lanes
    return tuple(shape)


def _attention_scalar_coordinates(abi, layout, scalar_coordinates):
    return _attention_scalar_coordinates_from_kinds(
        abi,
        layout,
        {kind: scalar_coordinates[index] for index, kind in enumerate(layout)},
    )


def _attention_scalar_coordinates_from_kinds(abi, layout, local_by_kind):
    lanes = int(abi.get("scalar_lane_count", 1))
    dimension_axis = layout.index("dim")
    physical_local = []
    lane_coordinate = None
    for axis, kind in enumerate(layout):
        coordinate = str(local_by_kind[kind])
        if axis == dimension_axis and lanes != 1:
            physical_local.append(f"(({coordinate}) // {lanes})")
            lane_coordinate = f"(({coordinate}) % {lanes})"
        else:
            physical_local.append(coordinate)
    global_by_kind = {}
    for axis, kind in enumerate(layout):
        coordinate = emit_logical_coordinate(abi, axis, physical_local)
        if axis == dimension_axis and lanes != 1:
            coordinate = f"(({coordinate}) * {lanes} + ({lane_coordinate}))"
        global_by_kind[kind] = coordinate
    local_shape = _static_shape(abi, "local_capacity_shape")
    logical_shape = _static_shape(abi, "logical_shape")
    active_parts = []
    global_extents = {}
    for axis, kind in enumerate(layout):
        lane_factor = lanes if axis == dimension_axis else 1
        active_parts.append(
            f"(({local_by_kind[kind]}) < ({emit_active_extent(abi, axis)}) * {lane_factor})"
        )
        global_extents[kind] = logical_shape[axis] * lane_factor
    return {
        "local_by_kind": dict(local_by_kind),
        "global_by_kind": global_by_kind,
        "global_extents": global_extents,
        "physical_local_coordinates": tuple(physical_local),
        "lane_coordinate": lane_coordinate,
        "active": " & ".join(active_parts) or "True",
        "offset": emit_local_scalar_offset(
            abi, physical_local, lane_coordinate=lane_coordinate
        ),
        "local_capacity_shape": local_shape,
    }


def _owner_local_attention_offset(abi, layout, global_by_kind):
    lanes = int(abi.get("scalar_lane_count", 1))
    coordinates = [str(global_by_kind[kind]) for kind in layout]
    dim_axis = layout.index("dim")
    lane = None
    if lanes != 1:
        lane = f"(({coordinates[dim_axis]}) % {lanes})"
        coordinates[dim_axis] = f"(({coordinates[dim_axis]}) // {lanes})"
    return _owner_local_operand_offset(abi, coordinates, lane)


def _aligned_parameter_offset(
    abi,
    source_domain,
    source_layout,
    *,
    start_axis,
    owner,
):
    shape = _static_shape(abi, "logical_shape")
    if start_axis < 0 or start_axis + len(shape) != len(source_layout):
        raise CodegenError(
            f"QKVRoPEWithCache {owner} rank does not align with its source suffix."
        )
    lanes = int(abi.get("scalar_lane_count", 1))
    dimension_parameter_axis = None
    local_coordinates = []
    global_coordinates = []
    for parameter_axis, extent in enumerate(shape):
        source_kind = source_layout[start_axis + parameter_axis]
        local_coordinate = source_domain["local_by_kind"][source_kind]
        global_coordinate = source_domain["global_by_kind"][source_kind]
        scalar_extent = extent
        if source_kind == "dim" and lanes != 1:
            dimension_parameter_axis = parameter_axis
            scalar_extent *= lanes
        if scalar_extent == 1:
            local_coordinate = global_coordinate = "0"
        if source_kind == "dim" and lanes != 1:
            local_coordinates.append(f"(({local_coordinate}) // {lanes})")
            global_coordinates.append(f"(({global_coordinate}) // {lanes})")
        else:
            local_coordinates.append(str(local_coordinate))
            global_coordinates.append(str(global_coordinate))
    lane_coordinate = None
    if lanes != 1:
        if dimension_parameter_axis is None:
            raise CodegenError(
                f"QKVRoPEWithCache {owner} vector lanes do not map to dimension."
            )
        dimension = source_domain["global_by_kind"]["dim"]
        lane_coordinate = f"(({dimension}) % {lanes})"
    return _owner_local_operand_offset(abi, global_coordinates, lane_coordinate)


def _attention_result_access(abi, layout, source_domain):
    shape = _static_shape(abi, "logical_shape")
    if len(shape) != len(layout):
        raise CodegenError("QKVRoPEWithCache Q output rank/layout mismatch.")
    lanes = int(abi.get("scalar_lane_count", 1))
    local_coordinates = []
    global_coordinates = []
    lane_coordinate = None
    active = []
    for axis, kind in enumerate(layout):
        local = source_domain["local_by_kind"][kind]
        global_value = source_domain["global_by_kind"][kind]
        lane_factor = lanes if kind == "dim" else 1
        expected = shape[axis] * lane_factor
        if expected != source_domain["global_extents"][kind]:
            raise CodegenError(
                "QKVRoPEWithCache Q output logical shape differs from Q input."
            )
        if kind == "dim" and lanes != 1:
            local_coordinates.append(f"(({local}) // {lanes})")
            global_coordinates.append(f"(({global_value}) // {lanes})")
            lane_coordinate = f"(({local}) % {lanes})"
        else:
            local_coordinates.append(str(local))
            global_coordinates.append(str(global_value))
        active.append(
            f"(({local}) < ({emit_active_extent(abi, axis)}) * {lane_factor})"
        )
    offset = (
        emit_global_scalar_offset(
            abi, global_coordinates, lane_coordinate=lane_coordinate
        )
        if str(abi.get("coordinate_space")) == "canonical_global"
        else emit_local_scalar_offset(
            abi, local_coordinates, lane_coordinate=lane_coordinate
        )
    )
    return offset, " & ".join(active) or "True"


def _paged_cache_scalar_offset(
    abi,
    source_domain,
    *,
    cache_index,
    layer,
    physical_block,
    block_offset,
):
    lanes = int(abi.get("scalar_lane_count", 1))
    dimension = source_domain["global_by_kind"]["dim"]
    coordinates = (
        physical_block,
        layer,
        str(cache_index),
        block_offset,
        source_domain["global_by_kind"]["head"],
        dimension if lanes == 1 else f"(({dimension}) // {lanes})",
    )
    lane_coordinate = None if lanes == 1 else f"(({dimension}) % {lanes})"
    return emit_local_scalar_offset(
        abi, coordinates, lane_coordinate=lane_coordinate
    )


def _owner_slices(abi, capacity, requested):
    """Use replica CTAs for disjoint slices of a shared destination."""
    distributed = abi["distributed_type"]
    hierarchy = distributed["placement"]["hierarchy"]
    split = {
        axis
        for policy in distributed["axis_policies"]
        if policy["kind"] == "split"
        for stage in policy["stages"]
        for axis in stage["hierarchy_axes"]
    }
    ordinal, replicas = "0", 1
    for axis, extent in enumerate(hierarchy):
        if axis not in split:
            ordinal = f"({ordinal} * {extent} + shard_coord{axis})"
            replicas *= extent
    slices = min(replicas, requested, capacity)
    return (capacity + slices - 1) // slices, ordinal, slices
