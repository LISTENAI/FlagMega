# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Norm call rendering for bufferized Triton."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_global_scalar_offset,
    emit_local_scalar_offset,
    emit_logical_coordinate,
    emit_storage_pointer,
    simplify_affine_index,
)
from flagmega.codegen.triton.renderers.common import (
    _access_in_result_domain,
    _active_prefix_size,
    _bounded_vector_tile,
    _buffer,
    _checked_native_views,
    _contiguous_local_offset_in_domain,
    _flatten_leading_logical_row,
    _logical_dimensions,
    _norm_apply_stats_offsets,
    _pointer,
    _same_axis_mapping,
    _scalar_local_domain,
    _static_shape,
    _tensor_type,
    _triton_dtype,
    _unflattened_coordinates,
)
from flagmega.codegen.triton.renderers.distributed.boxing import (
    _canonical_writer_active,
    _chip_local_owner_group,
    _cross_chip_partial_source,
    _distributed_unique_writer_active,
    _distributed_unique_writer_index,
    _group_owner_expression_for_axes,
    _mesh_group_member_expression_for_axes,
    _partial_group_axis_split,
    _partial_group_owner_expression_for_axes,
    _placement_abi,
    _split_hierarchy_axes,
)
from flagmega.errors import CodegenError


def _rms_norm_call(raw) -> dict[str, object]:
    value = _buffer(raw, "inputs", "value")
    weight = _buffer(raw, "inputs", "weight")
    result = _buffer(raw, "outputs", "result")
    value_abi = value["abi"]
    weight_abi = weight["abi"]
    result_abi = result["abi"]
    logical_shape = _logical_dimensions(result_abi)
    value_logical_shape = _logical_dimensions(value_abi)
    weight_logical_shape = _logical_dimensions(weight_abi)
    if not logical_shape or value_logical_shape != logical_shape:
        raise CodegenError(
            "TIR RMSNorm value and result must have one identical, non-empty "
            "logical shape."
        )
    if not logical_shape[-1].is_fixed or weight_logical_shape != (logical_shape[-1],):
        raise CodegenError(
            "TIR RMSNorm weight must exactly match the normalized last axis: "
            f"expected {(logical_shape[-1],)}, got {weight_logical_shape}."
        )

    local_shape = _static_shape(result_abi, "local_capacity_shape")
    value_local_shape = _static_shape(value_abi, "local_capacity_shape")
    if value_local_shape != local_shape:
        raise CodegenError(
            "TIR RMSNorm value and result must expose the same local shard "
            "capacity; insert explicit Boxing before code generation."
        )
    lane_count = int(result_abi.get("scalar_lane_count", 1))
    lane_shape = tuple(result_abi.get("scalar_lane_shape", ()))
    if lane_count <= 0:
        raise CodegenError("TIR RMSNorm requires a positive scalar lane count.")
    for name, abi in (("value", value_abi), ("weight", weight_abi)):
        if (
            int(abi.get("scalar_lane_count", 1)) != lane_count
            or tuple(abi.get("scalar_lane_shape", ())) != lane_shape
        ):
            raise CodegenError(
                "TIR RMSNorm value/weight/result vector lanes must match; "
                f"{name} differs from the result."
            )

    outer_shape = local_shape[:-1]
    outer_coordinates = _unflattened_coordinates(
        outer_shape, "rms_outer_index"
    )
    physical_inner = (
        "rms_reduction_offsets"
        if lane_count == 1
        else f"((rms_reduction_offsets) // {lane_count})"
    )
    lane_coordinate = (
        None
        if lane_count == 1
        else f"((rms_reduction_offsets) % {lane_count})"
    )
    local_coordinates = (*outer_coordinates, physical_inner)
    logical_coordinates = tuple(
        emit_logical_coordinate(result_abi, axis, local_coordinates)
        for axis in range(len(local_shape))
    )
    source_active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(value_abi, axis)}))"
        for axis, coordinate in enumerate(local_coordinates)
    ) or "True"
    result_active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(result_abi, axis)}))"
        for axis, coordinate in enumerate(local_coordinates)
    ) or "True"
    domain = {
        "local_coordinates": local_coordinates,
        "logical_coordinates": logical_coordinates,
    }
    reduction_capacity = local_shape[-1] * lane_count
    return {
        "value": _pointer(value),
        "weight": _pointer(weight),
        "result": _pointer(result),
        "partial_stats": None,
        "lane_coordinate": lane_coordinate,
        "outer_capacity": prod(outer_shape, start=1),
        "reduction_capacity": reduction_capacity,
        "normalization_size": logical_shape[-1].fixed_value * lane_count,
        **({"active_outer": _active_prefix_size(result_abi, -1)} if result_abi.get("active_shape_data") else {}),
        "active": f"({source_active}) & ({result_active})",
        "writer_active": _canonical_writer_active(result_abi),
        "value_offset": _access_in_result_domain(
            value_abi,
            result_abi,
            domain,
            lane_coordinate=lane_coordinate,
        ),
        "weight_offset": _norm_apply_parameter_offset(
            weight_abi,
            result_abi,
            len(logical_shape) - 1,
            local_coordinates,
            logical_coordinates,
            lane_coordinate,
            "weight",
        ),
        "result_offset": emit_local_scalar_offset(
            result_abi,
            local_coordinates,
            lane_coordinate=lane_coordinate,
        ),
        "epsilon": repr(float(raw.get("semantic_attrs", {}).get("epsilon", 0.0))),
        "weight_bias": repr(float(raw.get("semantic_attrs", {}).get("weight_bias", 0.0))),
        "tile": _bounded_vector_tile(
            raw["parameters"]["block_size"],
            reduction_capacity,
            name="RMSNorm block_size",
        ),
        "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
    }


def _add_norm_stats_call(raw) -> dict[str, object]:
    if raw.get("variant") == "sm120_fast":
        return _sm120_norm_q8_call(raw)
    source = _buffer(raw, "inputs", "input")
    residual = _buffer(raw, "inputs", "addend")
    result = _buffer(raw, "outputs", "result_0")
    stats = _buffer(raw, "outputs", "result_1")
    workspaces = raw.get("workspaces", ())
    partials = (
        _buffer(raw, "workspaces", "norm_stats_partials")
        if workspaces
        else None
    )
    source_abi = source["abi"]
    residual_abi = residual["abi"]
    result_abi = result["abi"]
    stats_abi = stats["abi"]
    shape = tuple(axis.maximum for axis in _logical_dimensions(result_abi))
    lane_count = int(result_abi.get("scalar_lane_count", 1))
    lane_shape = tuple(result_abi.get("scalar_lane_shape", ()))
    if lane_count <= 0:
        raise CodegenError("AddNormStats requires a positive scalar lane count.")
    for name, abi in (("input", source_abi), ("addend", residual_abi)):
        if (
            int(abi.get("scalar_lane_count", 1)) != lane_count
            or tuple(abi.get("scalar_lane_shape", ())) != lane_shape
        ):
            raise CodegenError(
                "AddNormStats input/addend/result vector lanes must match; "
                f"{name} differs from the result."
            )
    if int(stats_abi.get("scalar_lane_count", 1)) != 1:
        raise CodegenError("AddNormStats statistics must use scalar elements.")
    variant = str(raw["parameters"].get("variant", ""))
    owner_count = int(raw["parameters"].get("owner_count", 1))
    if variant == "local_rows_rms":
        attrs = raw.get("semantic_attrs", {})
        axis = int(attrs.get("axis", -1)) % len(shape)
        if axis != len(shape) - 1 or bool(attrs.get("use_mean", False)):
            raise CodegenError("AddNormStats local_rows_rms requires last-axis RMS statistics.")
        local_shape = _static_shape(result_abi, "local_capacity_shape")
        stats_shape = _static_shape(stats_abi, "local_capacity_shape")
        if stats_shape != (1, *local_shape[:-1], 1):
            raise CodegenError("AddNormStats row statistics must preserve every local outer coordinate.")
        columns = local_shape[-1] * lane_count
        domain = _scalar_local_domain(result_abi, f"(add_stats_row * {columns} + add_stats_local_offsets)")
        rows = _unflattened_coordinates(local_shape[:-1], "add_stats_row")
        return {
            "source": _pointer(source), "residual": _pointer(residual),
            "result": _pointer(result), "stats": _pointer(stats), "partials": None,
            "rows": _active_prefix_size(result_abi, -1), "columns": columns, "mode": "local_rows_rms",
            "active": domain["active"],
            "source_offset": _access_in_result_domain(source_abi, result_abi, domain,
                                                       lane_coordinate=domain["lane_coordinate"]),
            "residual_offset": _access_in_result_domain(residual_abi, result_abi, domain,
                                                         lane_coordinate=domain["lane_coordinate"]),
            "result_offset": emit_local_scalar_offset(result_abi, domain["local_coordinates"],
                                                        lane_coordinate=domain["lane_coordinate"]),
            "stats_offset": emit_local_scalar_offset(stats_abi, ("0", *rows, "0")),
            "row_active": _canonical_writer_active(result_abi),
            "stats_writer_active": " & ".join((_canonical_writer_active(stats_abi), *(
                f"(({coordinate}) < ({emit_active_extent(result_abi, axis)}))"
                for axis, coordinate in enumerate(rows)))),
            "tile": _bounded_vector_tile(raw["parameters"]["tile"], columns, name="AddNormStats row tile"),
            "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
        }
    if variant == "local_partial_rms":
        attrs = raw.get("semantic_attrs", {})
        axis = int(attrs.get("axis", -1))
        axis = axis + len(shape) if axis < 0 else axis
        if axis != len(shape) - 1 or bool(attrs.get("use_mean", False)):
            raise CodegenError(
                "AddNormStats local_partial_rms requires an RMS reduction over "
                "the last logical axis."
            )
        if int(stats_abi.get("scalar_lane_count", 1)) != 1:
            raise CodegenError(
                "AddNormStats local partial statistics must use scalar elements."
            )
        stats_distributed = stats_abi.get("distributed_type")
        stats_partial = (
            stats_distributed.get("partial")
            if isinstance(stats_distributed, Mapping)
            else None
        )
        # The owner-local square sum is a Sum-partial only when the RMS reduction
        # axis is split across owners. When the whole normalized feature axis is
        # owner-local, NormStats materializes the statistics (partial is None):
        # the same local square sum is then already the complete per-token
        # statistic and is written straight to the output's own (token-sharded)
        # slot. Reject only a non-Sum partial, which this kernel cannot combine.
        if isinstance(stats_partial, Mapping) and stats_partial.get("reduce_op") != "sum":
            raise CodegenError(
                "AddNormStats local_partial_rms can only combine a Sum-partial "
                "statistics result."
            )
        # M==1 (decode) flattens one owner-local row; M>1 (prefill) iterates an
        # explicit row loop (add_stats_row) with one RMS partial statistic per
        # leading row.
        result_local_shape = _static_shape(result_abi, "local_capacity_shape")
        local_m = prod(result_local_shape[:-1], start=1)
        row_coordinate = "add_stats_row" if local_m != 1 else None
        domain = _scalar_local_domain(
            result_abi, "add_stats_local_offsets", row_coordinate=row_coordinate
        )
        local_capacity = int(domain["capacity"])
        # A token-sharded result pads its owner-local rows: a non-divisible token
        # count leaves inactive rows on some owners, and -- with fewer tokens than
        # token owners -- a single-capacity shard (local_m == 1) may own no token
        # at all. The per-element value stores are masked, but the once-per-row
        # statistics store is not, so an inactive row would publish its zero
        # square sum past the canonical statistics buffer. Gate that store on the
        # row's active extent too, indexing the loop row for M>1 and local row 0
        # for the single-capacity case.
        stats_row_active = " & ".join(
            f"(({coordinate}) < ({emit_active_extent(result_abi, index)}))"
            for index, coordinate in enumerate(
                _unflattened_coordinates(
                    result_local_shape[:-1],
                    "add_stats_row" if local_m != 1 else "0",
                )
            )
        ) or "True"
        for name, abi in (("input", source_abi), ("addend", residual_abi)):
            if (
                int(abi.get("scalar_lane_count", 1)) != lane_count
                or tuple(abi.get("scalar_lane_shape", ()))
                != tuple(result_abi.get("scalar_lane_shape", ()))
            ):
                raise CodegenError(
                    f"AddNormStats local partial {name} vector lanes differ "
                    "from its result."
                )
        lane_coordinate = domain["lane_coordinate"]
        stats_shape = _static_shape(stats_abi, "local_capacity_shape")
        if prod(stats_shape, start=1) != local_m:
            raise CodegenError(
                "AddNormStats local_partial_rms requires one local statistics "
                "element per result row."
            )
        stats_coordinates = (
            _unflattened_coordinates(stats_shape, "add_stats_row")
            if local_m != 1
            else ("0",) * len(stats_shape)
        )
        return {
            "source": _pointer(source),
            "residual": _pointer(residual),
            "result": _pointer(result),
            "stats": _pointer(stats),
            "partials": None,
            "mode": "local_partial_rms",
            "local_m": local_m,
            "active_m": _active_prefix_size(result_abi, -1),
            "local_capacity": local_capacity,
            "active": domain["active"],
            "source_offset": _access_in_result_domain(
                source_abi, result_abi, domain,
                lane_coordinate=lane_coordinate,
            ),
            "residual_offset": _access_in_result_domain(
                residual_abi, result_abi, domain,
                lane_coordinate=lane_coordinate,
            ),
            "result_offset": emit_local_scalar_offset(
                result_abi,
                domain["local_coordinates"],
                lane_coordinate=lane_coordinate,
            ),
            "stats_offset": emit_local_scalar_offset(
                stats_abi, stats_coordinates
            ),
            "stats_writer_active": _canonical_writer_active(stats_abi),
            "stats_row_active": stats_row_active,
            "tile": _bounded_vector_tile(
                raw["parameters"]["tile"],
                local_capacity,
                name="AddNormStats local partial tile",
            ),
            "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
            "elements": prod(shape),
            "owner_count": owner_count,
        }
    facts = raw.get("facts", {})
    if not isinstance(facts, Mapping):
        raise CodegenError("AddNormStats implementation facts must be a mapping.")
    participant_scope = str(facts.get("participant_scope", "all_programs"))
    if participant_scope not in {"all_programs", "single_program"}:
        raise CodegenError(
            "AddNormStats participant_scope must be all_programs or single_program."
        )
    attrs = raw.get("semantic_attrs", {})
    axis = int(attrs.get("axis", -1))
    axis = axis + len(shape) if axis < 0 else axis
    # One RMS statistic per OUTER row: the dimensions before `axis` are
    # independent normalization groups (tokens), while the suffix shape[axis:]
    # is reduced per row. elements // norm_size is the owner-local outer-row
    # count; a single-outer-row input keeps norm_size == elements.
    norm_size = prod(shape[axis:], start=1) * lane_count
    owner_index, local_owner_count = _chip_local_owner_group(result_abi, owner_count)
    return {
        "source": _pointer(source),
        "residual": _pointer(residual),
        "result": _pointer(result),
        "stats": _pointer(stats),
        "partials": None if partials is None else _pointer(partials),
        "elements": prod(shape) * lane_count,
        "norm_size": norm_size,
        "tile": int(raw["parameters"]["tile"]),
        "owner_count": local_owner_count,
        "owner_index": owner_index,
        "mode": "global_rms",
        "participant_active": (
            f"({owner_index} == 0)"
            if participant_scope == "single_program"
            else "True"
        ),
    }


def _gather_reduce_add_norm_stats_call(raw) -> dict[str, object]:
    partial = _buffer(raw, "inputs", "input")
    residual = _buffer(raw, "inputs", "addend")
    result = _buffer(raw, "outputs", "result_0")
    stats = _buffer(raw, "outputs", "result_1")
    collective = _buffer(raw, "workspaces", "collective")
    stats_partials = _buffer(raw, "workspaces", "norm_stats_partials")
    partial_abi = partial["abi"]
    residual_abi = residual["abi"]
    result_abi = result["abi"]
    stats_abi = stats["abi"]
    # M==1 (decode) reduces one owner-local row; M>1 (prefill) iterates an
    # explicit row loop (gather_row), one RMS partial per (owner, row).
    partial_local_shape = _static_shape(partial_abi, "local_capacity_shape")
    local_m = prod(partial_local_shape[:-1], start=1)
    row_coordinate = "gather_row" if local_m != 1 else None
    # The partials workspace holds one RMS partial per (owner, global token):
    # the partial input is token-replicated, so its local_m rows span the full
    # token axis. The statistics OUTPUT, however, is token-sharded, with only
    # stats_local_m local tokens per owner. The finalize must therefore iterate
    # the OUTPUT's local tokens and, for each, read the partial at that token's
    # global index -- not reuse the partial's row count (which would wrap).
    stats_local_shape = _static_shape(stats_abi, "local_capacity_shape")
    stats_local_m = prod(stats_local_shape[:-1], start=1)
    # The finalize reads the partial for each OUTPUT token at its global index.
    # With multiple output rows the token comes from the gather_stats_row loop;
    # with a single-row (token-sharded) output there is no loop, so the one row
    # is local row 0 -- its logical coordinate still names the owned token.
    stats_finalize_row = "gather_stats_row" if stats_local_m != 1 else "0"
    stats_finalize_domain = _scalar_local_domain(
        stats_abi, "0", row_coordinate=stats_finalize_row
    )
    stats_partial_token = _flatten_leading_logical_row(
        tuple(axis.maximum for axis in _logical_dimensions(stats_abi)),
        stats_finalize_domain["logical_coordinates"],
    )
    if bool(raw.get("semantic_attrs", {}).get("use_mean", False)):
        raise CodegenError("GatherReduceAddNormStats sum_rms does not implement mean.")
    if str(partial_abi.get("storage_kind")) != "compact_per_owner":
        raise CodegenError(
            "GatherReduceAddNormStats requires its partial input to retain one "
            "compact component per placement owner."
        )
    owner_stride = int(partial_abi.get("component_stride_scalar_elements", 0))
    if owner_stride <= 0:
        raise CodegenError(
            "GatherReduceAddNormStats partial input has no owner component stride."
        )
    lane_count = int(partial_abi.get("scalar_lane_count", 1))
    lane_shape = tuple(partial_abi.get("scalar_lane_shape", ()))
    for name, abi in (("addend", residual_abi), ("result", result_abi)):
        if (
            int(abi.get("scalar_lane_count", 1)) != lane_count
            or tuple(abi.get("scalar_lane_shape", ())) != lane_shape
        ):
            raise CodegenError(
                "GatherReduceAddNormStats partial/addend/result vector lanes "
                f"must match; {name} differs from the partial input."
            )
    if int(stats_abi.get("scalar_lane_count", 1)) != 1:
        raise CodegenError(
            "GatherReduceAddNormStats statistics result must be scalar-valued."
        )
    # With row_coordinate the domain's capacity is one owner-local row; the row
    # loop (gather_row) supplies the leading coordinate. M==1 keeps the flat
    # whole-tensor domain (scalar_capacity == the single row).
    gather_domain = _scalar_local_domain(
        partial_abi, "gather_local_offsets", row_coordinate=row_coordinate
    )
    scalar_capacity = int(gather_domain["capacity"])
    lane_coordinate = gather_domain["lane_coordinate"]
    local_coordinates = gather_domain["local_coordinates"]
    logical_coordinates = gather_domain["logical_coordinates"]
    active = gather_domain["active"]
    domain = {
        "local_coordinates": local_coordinates,
        "logical_coordinates": logical_coordinates,
    }
    partial_axes = tuple(int(value) for value in raw["parameters"]["partial_axes"])
    partial_owner_count = int(raw["parameters"]["partial_owner_count"])
    placement_owner_count = int(raw["parameters"]["owner_count"])
    work_partition_index, work_partition_count = (
        _mesh_group_member_expression_for_axes(partial_abi, partial_axes)
    )
    if work_partition_count != partial_owner_count:
        raise CodegenError(
            "GatherReduceAddNormStats partial owner count disagrees with its "
            "placement axes."
        )
    stats_distributed = stats_abi.get("distributed_type")
    if not isinstance(stats_distributed, Mapping):
        raise CodegenError(
            "GatherReduceAddNormStats statistics result has no DistributedType ABI."
        )
    stats_placement = stats_distributed.get("placement")
    partial_distributed = partial_abi.get("distributed_type")
    partial_placement = (
        None
        if not isinstance(partial_distributed, Mapping)
        else partial_distributed.get("placement")
    )
    if not isinstance(stats_placement, Mapping) or stats_placement != partial_placement:
        raise CodegenError(
            "GatherReduceAddNormStats value and statistics placements disagree."
        )
    hierarchy = tuple(int(value) for value in stats_placement.get("hierarchy", ()))
    stats_partial = stats_distributed.get("partial")
    stats_preserved_axes = (
        ()
        if not isinstance(stats_partial, Mapping)
        else tuple(int(value) for value in stats_partial.get("axes", ()))
    )
    stats_reduction_axes = tuple(
        axis for axis in range(len(hierarchy))
        if axis not in stats_preserved_axes and axis not in _split_hierarchy_axes(stats_distributed)
    )
    stats_reduction_count = prod(
        (hierarchy[axis] for axis in stats_reduction_axes), start=1
    )
    work_tile = _bounded_vector_tile(
        raw["parameters"]["tile"],
        (scalar_capacity + work_partition_count - 1) // work_partition_count,
        name="GatherReduceAddNormStats tile",
    )
    private_result = str(result_abi.get("storage_kind")) != "canonical_global"
    private_context = {}
    if private_result:
        result_domain = _scalar_local_domain(result_abi, "gather_result_offsets")
        result_lane = result_domain["lane_coordinate"]
        private_context = {
            "result_capacity": result_domain["capacity"],
            "result_active": result_domain["active"],
            "result_tile": _bounded_vector_tile(
                raw["parameters"]["tile"], result_domain["capacity"],
                name="GatherReduceAddNormStats private result tile",
            ),
            "finalize_collective_offset": emit_global_scalar_offset(
                collective["abi"], result_domain["logical_coordinates"], lane_coordinate=result_lane,
            ),
            "finalize_residual_offset": _access_in_result_domain(
                residual_abi, result_abi, result_domain, lane_coordinate=result_lane,
            ),
            "finalize_result_offset": emit_local_scalar_offset(
                result_abi, result_domain["local_coordinates"], lane_coordinate=result_lane,
            ),
        }
    return {
        "private_result": private_result,
        **private_context,
        "partial": emit_storage_pointer(
            partial_abi, str(partial["runtime_argument"])
        ),
        "residual": _pointer(residual),
        "result": _pointer(result),
        "collective": _pointer(collective),
        "stats_partials": _pointer(stats_partials),
        "stats": _pointer(stats),
        "owner_stride": owner_stride,
        "owner_count": placement_owner_count,
        "partial_owner_count": partial_owner_count,
        "placement_owner_count": placement_owner_count,
        "partial_owner": _partial_group_owner_expression_for_axes(
            partial_abi, partial_axes, "gather_partial_lane"
        ),
        "stats_source_owner": _partial_group_owner_expression_for_axes(
            partial_abi, partial_axes, "0"
        ),
        "stats_partial_owner": _group_owner_expression_for_axes(
            stats_abi, stats_reduction_axes, "gather_stats_lane", allow_empty=True
        ),
        "stats_reduction_count": stats_reduction_count,
        "stats_reduction_width": _bounded_vector_tile(
            raw["parameters"].get("partial_reduction_width"),
            stats_reduction_count,
            name="GatherReduceAddNormStats statistics reduction_width",
        ),
        "stats_store_active": _canonical_writer_active(stats_abi),
        "participant_active": _distributed_unique_writer_active(
            partial_abi, allow_redundant_axes=partial_axes
        ),
        "work_partition_index": work_partition_index,
        "work_partition_count": work_partition_count,
        "local_capacity": scalar_capacity,
        "local_m": local_m,
        "stats_local_m": stats_local_m,
        "active_m": _active_prefix_size(partial_abi, -1),
        "stats_active_m": _active_prefix_size(stats_abi, -1),
        "stats_partial_token": stats_partial_token,
        "stats_partials_store_offset": (
            "shard_index" if local_m == 1
            else f"shard_index * {local_m} + gather_row"
        ),
        "stats_partials_owner_stride": local_m,
        "active": active,
        "partial_offset": emit_local_scalar_offset(
            partial_abi,
            local_coordinates,
            lane_coordinate=lane_coordinate,
        ),
        "residual_offset": _access_in_result_domain(
            residual_abi,
            partial_abi,
            domain,
            lane_coordinate=lane_coordinate,
        ),
        "result_offset": None if private_result else _access_in_result_domain(
            result_abi, partial_abi, domain, lane_coordinate=lane_coordinate,
        ),
        "collective_offset": emit_global_scalar_offset(
            collective["abi"],
            logical_coordinates,
            lane_coordinate=lane_coordinate,
        ),
        # Write each statistics row into the OUTPUT's own (token-sharded) local
        # slot via its local-to-physical mapping. For stats_local_m==1 the single
        # local row 0 still belongs to a different global token on each owner, so
        # a global (0,0,0) destination would make every owner clobber stats[0]
        # and leave the other tokens unwritten -- stats_finalize_domain already
        # names local row 0 for that case (row_coordinate "0").
        "stats_offset": emit_local_scalar_offset(
            stats_abi,
            stats_finalize_domain["local_coordinates"],
            lane_coordinate=stats_finalize_domain["lane_coordinate"],
        ),
        "tile": work_tile,
        "partial_reduction_width": _bounded_vector_tile(
            raw["parameters"].get("partial_reduction_width"),
            int(raw["parameters"]["partial_owner_count"]),
            name="GatherReduceAddNormStats partial_reduction_width",
        ),
        "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
    }


def _gather_reduce_add_norm_apply_call(raw) -> dict[str, object]:
    partial = _buffer(raw, "inputs", "input")
    addend = _buffer(raw, "inputs", "addend")
    scale = _buffer(raw, "inputs", "scale")
    bias = _buffer(raw, "inputs", "bias")
    value_result = _buffer(raw, "outputs", "result_0")
    norm_result = _buffer(raw, "outputs", "result_1")
    stats_partials = _buffer(raw, "workspaces", "norm_stats_partials")
    partial_abi = partial["abi"]
    addend_abi = addend["abi"]
    scale_abi = scale["abi"]
    bias_abi = bias["abi"]
    value_abi = value_result["abi"]
    norm_abi = norm_result["abi"]
    stats_abi = stats_partials["abi"]
    if any(
        str(abi.get("coordinate_space")) != "canonical_global"
        for abi in (value_abi, norm_abi)
    ):
        raise CodegenError(
            "GatherReduceAddNormApply publishes canonical-global results; "
            "private output copies violate its CHIP_WRITE effect contract."
        )
    attrs = raw.get("semantic_attrs", {})
    parameters = raw.get("parameters", {})
    logical_shape = _static_shape(value_abi, "logical_shape")
    axis = int(attrs.get("axis", 0))
    axis = axis + len(logical_shape) if axis < 0 else axis
    if axis < 0 or axis >= len(logical_shape):
        raise CodegenError(
            f"GatherReduceAddNormApply axis {attrs.get('axis')!r} is outside "
            f"rank {len(logical_shape)}."
        )
    if str(partial_abi.get("storage_kind")) != "compact_per_owner":
        raise CodegenError(
            "GatherReduceAddNormApply requires compact per-owner partial input."
        )
    owner_stride = int(partial_abi.get("component_stride_scalar_elements", 0))
    if owner_stride <= 0:
        raise CodegenError(
            "GatherReduceAddNormApply partial input has no owner component stride."
        )
    distributed = partial_abi.get("distributed_type")
    if not isinstance(distributed, Mapping):
        raise CodegenError(
            "GatherReduceAddNormApply partial input has no distributed ABI."
        )
    partial_description = distributed.get("partial")
    placement = distributed.get("placement")
    if not isinstance(partial_description, Mapping) or not isinstance(placement, Mapping):
        raise CodegenError(
            "GatherReduceAddNormApply requires a partial distribution and placement."
        )
    if str(partial_description.get("reduce_op")) != "sum":
        raise CodegenError("GatherReduceAddNormApply only supports additive partials.")
    partial_axes = tuple(int(value) for value in parameters.get("partial_axes", ()))
    hierarchy = tuple(int(value) for value in placement.get("hierarchy", ()))
    if (
        partial_axes != tuple(int(value) for value in partial_description.get("axes", ()))
        or not partial_axes
        or tuple(sorted(set(partial_axes))) != partial_axes
        or any(index < 0 or index >= len(hierarchy) for index in partial_axes)
    ):
        raise CodegenError(
            "GatherReduceAddNormApply has inconsistent partial placement axes."
        )
    owner_count = int(parameters.get("owner_count", 0))
    partial_owner_count = int(parameters.get("partial_owner_count", 0))
    if owner_count != prod(hierarchy, start=1) or partial_owner_count != prod(
        (hierarchy[index] for index in partial_axes), start=1
    ):
        raise CodegenError(
            "GatherReduceAddNormApply owner counts disagree with its placement."
        )
    use_mean = bool(attrs.get("use_mean", False))
    stats_components = 2 if use_mean else 1
    # The statistics workspace carries one (components, owner) slab per leading
    # token: a flat (components, owner) buffer for M==1 (decode), or a prepended
    # row axis for M>1 (prefill), matching the kernel's apply_row loop. Both
    # phases loop over the FINER of the partial-input / value-output local
    # domains (by scalar capacity, selected below); equal total capacity need
    # not mean equal outer-row count (a split-input / split-output reduce
    # scatter), so size and validate the workspace from that selected domain,
    # not the output, or the row-indexed store runs off the workspace.
    _partial_local = _static_shape(partial_abi, "local_capacity_shape")
    _value_local = _static_shape(value_abi, "local_capacity_shape")
    _domain_local = (
        _partial_local
        if prod(_partial_local, start=1) <= prod(_value_local, start=1)
        else _value_local
    )
    workspace_rows = prod(_domain_local[:axis], start=1)
    expected_stats_shape = (
        (stats_components, owner_count)
        if workspace_rows == 1
        else (workspace_rows, stats_components, owner_count)
    )
    if (
        _static_shape(stats_abi, "logical_shape") != expected_stats_shape
        or str(stats_abi.get("scalar_dtype")) != "float32"
        or int(stats_abi.get("scalar_lane_count", 1)) != 1
    ):
        raise CodegenError(
            "GatherReduceAddNormApply statistics workspace must be float32 "
            f"{list(expected_stats_shape)}."
        )
    lane_count = int(partial_abi.get("scalar_lane_count", 1))
    lane_shape = tuple(partial_abi.get("scalar_lane_shape", ()))
    for name, abi in (
        ("addend", addend_abi),
        ("value result", value_abi),
        ("norm result", norm_abi),
    ):
        if (
            int(abi.get("scalar_lane_count", 1)) != lane_count
            or tuple(abi.get("scalar_lane_shape", ())) != lane_shape
        ):
            raise CodegenError(
                "GatherReduceAddNormApply partial/addend/results vector lanes "
                f"must match; {name} differs from the partial input."
            )
    for name, abi in (("scale", scale_abi), ("bias", bias_abi)):
        if (
            int(abi.get("scalar_lane_count", 1)) != lane_count
            or tuple(abi.get("scalar_lane_shape", ())) != lane_shape
        ):
            raise CodegenError(
                "GatherReduceAddNormApply scale/bias vector lanes must match "
                f"the result; {name} differs."
            )

    partial_local_shape = _static_shape(partial_abi, "local_capacity_shape")
    value_local_shape = _static_shape(value_abi, "local_capacity_shape")
    partial_scalar_capacity = prod(partial_local_shape, start=1) * lane_count
    value_scalar_capacity = prod(value_local_shape, start=1) * lane_count
    # A materialization may either gather a non-partial source split into a
    # broader result (attention projection), or scatter a fully partial source
    # into a sharded result (MLP down projection).  Assign work using the finer
    # of the two reviewed local domains; addressing below proves that every
    # other buffer can be represented in that domain.
    domain_abi = (
        partial_abi
        if partial_scalar_capacity <= value_scalar_capacity
        else value_abi
    )
    local_shape = _static_shape(domain_abi, "local_capacity_shape")
    # Normalization is over the suffix shape[axis:]; the dimensions before axis
    # are independent statistics rows (tokens). M==1 (decode) is one owner-local
    # row; M>1 (prefill) iterates an explicit token loop (apply_row), one RMS per
    # outer row, each reducing the WHOLE owner-local suffix (not just the last
    # axis). The row-aware domain splits leading rows from the flattened suffix.
    local_rows = prod(local_shape[:axis], start=1)
    row_coordinate = "apply_row" if local_rows != 1 else None
    gather_domain = _scalar_local_domain(
        domain_abi, "gather_local_offsets",
        row_coordinate=row_coordinate, reduction_axis=axis,
    )
    scalar_capacity = int(gather_domain["capacity"])
    lane_coordinate = gather_domain["lane_coordinate"]
    local_coordinates = gather_domain["local_coordinates"]
    logical_coordinates = gather_domain["logical_coordinates"]
    active = gather_domain["active"]
    domain = {
        "local_coordinates": local_coordinates,
        "logical_coordinates": logical_coordinates,
    }
    # These checks also prove that local output coordinates can be addressed
    # from the partial input iteration domain.
    addend_offset = _access_in_result_domain(
        addend_abi, domain_abi, domain, lane_coordinate=lane_coordinate
    )
    value_offset = _access_in_result_domain(
        value_abi, domain_abi, domain, lane_coordinate=lane_coordinate
    )
    norm_offset = _access_in_result_domain(
        norm_abi, domain_abi, domain, lane_coordinate=lane_coordinate
    )
    partial_offset = (
        emit_local_scalar_offset(
            partial_abi,
            local_coordinates,
            lane_coordinate=lane_coordinate,
        )
        if domain_abi is partial_abi
        else _contiguous_local_offset_in_domain(
            partial_abi,
            domain,
            lane_coordinate=lane_coordinate,
        )
    )
    domain_distributed = domain_abi["distributed_type"]
    domain_split_axes = {
        int(axis)
        for policy in domain_distributed["axis_policies"]
        if policy.get("kind") == "split"
        for stage in policy["stages"]
        for axis in stage["hierarchy_axes"]
    }
    # Divide distinct canonical element writes among otherwise redundant
    # partial owners. Axes already splitting the domain are excluded.
    partition_axes = tuple(
        axis for axis in partial_axes if axis not in domain_split_axes
    )
    work_partition_index, work_partition_count = (
        _mesh_group_member_expression_for_axes(domain_abi, partition_axes)
        if partition_axes else ("0", 1)
    )
    stats_writer_index, stats_owner_count = _distributed_unique_writer_index(
        domain_abi, allow_redundant_axes=partition_axes,
    )
    # A token's RMS reduces the square sums of every owner holding a DISTINCT
    # piece of that token's normalized suffix -- the work-partitioned gather
    # axes and any axes splitting the suffix shape[axis:] -- but NOT the axes
    # that split the OUTER (token) rows, whose owners hold different tokens, nor
    # the broadcast axes that merely replicate the same piece. A partial axis can
    # itself become the output token split (a reduce-scatter result); that axis
    # splits the domain, so it is excluded from partition_axes and must stay
    # preserved. Using partition_axes (partial axes NOT splitting the domain)
    # rather than every partial axis keeps that case correct. Each owner
    # publishes its square sum at its own full-mesh slot; the finalize reduces
    # the group sharing this CTA's token (outer) coordinate (mirrors the sibling
    # stats kernel's preserved/reduction-axis reduction).
    suffix_split_axes = {
        int(mesh_axis)
        for policy in domain_distributed["axis_policies"][axis:]
        if isinstance(policy, Mapping) and policy.get("kind") == "split"
        for stage in policy.get("stages", ())
        for mesh_axis in stage.get("hierarchy_axes", ())
    }
    stats_reduction_axes = tuple(
        sorted(set(partition_axes) | suffix_split_axes)
    )
    stats_reduction_count = prod(
        (hierarchy[index] for index in stats_reduction_axes), start=1
    )
    stats_partial_owner = _group_owner_expression_for_axes(
        domain_abi, stats_reduction_axes, "norm_owner_offsets", allow_empty=True,
    )
    return {
        "partial": emit_storage_pointer(
            partial_abi, str(partial["runtime_argument"])
        ),
        "addend": _pointer(addend),
        "scale": _pointer(scale),
        "bias": _pointer(bias),
        "value_result": _pointer(value_result),
        "norm_result": _pointer(norm_result),
        "stats_partials": _pointer(stats_partials),
        "owner_stride": owner_stride,
        "owner_count": owner_count,
        "partial_owner_count": partial_owner_count,
        "placement_owner_count": owner_count,
        "partial_owner": _partial_group_owner_expression_for_axes(
            partial_abi, partial_axes, "gather_partial_lane"
        ),
        "participant_active": _distributed_unique_writer_active(
            domain_abi, allow_redundant_axes=partition_axes,
        ),
        "work_partition_index": work_partition_index,
        "work_partition_count": work_partition_count,
        "stats_writer_index": stats_writer_index,
        "stats_owner_count": stats_reduction_count,
        "stats_partial_owner": stats_partial_owner,
        "local_capacity": scalar_capacity,
        "active": active,
        "partial_offset": partial_offset,
        "addend_offset": addend_offset,
        "value_offset": value_offset,
        "norm_offset": norm_offset,
        "scale_offset": _norm_apply_parameter_offset(
            scale_abi,
            value_abi,
            axis,
            local_coordinates,
            logical_coordinates,
            lane_coordinate,
            "scale",
        ),
        "bias_offset": _norm_apply_parameter_offset(
            bias_abi,
            value_abi,
            axis,
            local_coordinates,
            logical_coordinates,
            lane_coordinate,
            "bias",
        ),
        "normalization_size": prod(logical_shape[axis:], start=1) * lane_count,
        "tile": _bounded_vector_tile(
            parameters.get("tile"),
            (scalar_capacity + work_partition_count - 1) // work_partition_count,
            name="GatherReduceAddNormApply tile",
        ),
        "reduction_width": _bounded_vector_tile(
            parameters.get("reduction_width"),
            stats_owner_count,
            name="GatherReduceAddNormApply reduction_width",
        ),
        "partial_reduction_width": _bounded_vector_tile(
            parameters.get("partial_reduction_width"),
            partial_owner_count,
            name="GatherReduceAddNormApply partial_reduction_width",
        ),
        "epsilon": repr(float(attrs.get("epsilon", 0.0))),
        "use_mean": use_mean,
        "has_bias": bool(attrs.get("has_bias", True)),
        "local_m": local_rows,
        # Per-row block of the statistics workspace: one (components, owner_count)
        # slab per leading token. M==1 keeps the flat single-row layout.
        "row_stats_stride": (2 if use_mean else 1) * owner_count,
        "stats_square_base": owner_count if use_mean else 0,
        "round_before_scale": bool(attrs.get("round_before_scale", False)),
        "output_type": _triton_dtype(str(value_abi["scalar_dtype"])),
        "norm_output_type": _triton_dtype(str(norm_abi["scalar_dtype"])),
        "norm_input_type": _triton_dtype(str(attrs.get("input_dtype", value_abi["scalar_dtype"]))),
        "input_conversion_type": (_triton_dtype(str(attrs["input_dtype"])) if attrs.get("input_dtype") else None),
    }


def _norm_apply_call(raw) -> dict[str, object]:
    if raw.get("variant") == "sm120_fast":
        return _sm120_norm_q8_call(raw)
    return _norm_apply_context(raw, stats_formal="stats")


def _gated_norm_apply_call(raw) -> dict[str, object]:
    """Reuse the norm_apply access plan and add the gate in the result domain."""
    algorithm = raw["parameters"].get("inverse_std_algorithm", "rsqrt")
    if not isinstance(algorithm, str) or algorithm not in {"rsqrt", "sqrt_div"}:
        raise CodegenError(
            "TIR GatedNormApply inverse_std_algorithm must be rsqrt or sqrt_div; "
            f"got {algorithm!r}."
        )
    return {
        **_norm_apply_context(raw, stats_formal="stats", gate_formal="gate"),
        "inverse_std_algorithm": algorithm,
    }


def _norm_apply_context(
    raw, *, stats_formal: str, gate_formal: str | None = None
) -> dict[str, object]:
    source = _buffer(raw, "inputs", "input")
    stats = _buffer(raw, "inputs", stats_formal)
    scale = _buffer(raw, "inputs", "scale")
    bias = _buffer(raw, "inputs", "bias")
    result = _buffer(raw, "outputs", "result")
    source_abi = source["abi"]
    stats_abi = stats["abi"]
    scale_abi = scale["abi"]
    bias_abi = bias["abi"]
    result_abi = result["abi"]
    logical_shape = _logical_dimensions(result_abi)
    attrs = raw.get("semantic_attrs", {})
    axis = int(attrs.get("axis", 0))
    axis = axis + len(logical_shape) if axis < 0 else axis
    if axis < 0 or axis >= len(logical_shape):
        raise CodegenError(
            f"TIR NormApply axis {attrs.get('axis')!r} is outside rank "
            f"{len(logical_shape)}."
        )
    if any(not extent.is_fixed for extent in logical_shape[axis:]):
        raise CodegenError("NormApply requires fixed reduction axes.")
    use_mean = bool(attrs.get("use_mean", False))
    lane_count = int(result_abi.get("scalar_lane_count", 1))
    lane_shape = tuple(result_abi.get("scalar_lane_shape", ()))
    for name, abi in (
        ("input", source_abi), ("scale", scale_abi), ("bias", bias_abi),
    ):
        if (
            int(abi.get("scalar_lane_count", 1)) != lane_count
            or tuple(abi.get("scalar_lane_shape", ())) != lane_shape
        ):
            raise CodegenError(
                "TIR NormApply input/scale/bias/result vector lanes must "
                f"match; {name} differs from the result."
            )
    if int(stats_abi.get("scalar_lane_count", 1)) != 1:
        raise CodegenError("TIR NormApply statistics must use scalar elements.")

    local_shape = _static_shape(result_abi, "local_capacity_shape")
    scalar_capacity = prod(local_shape, start=1) * lane_count
    flat = "norm_apply_local_offsets"
    physical_flat = flat if lane_count == 1 else f"(({flat}) // {lane_count})"
    lane_coordinate = None if lane_count == 1 else f"(({flat}) % {lane_count})"
    local_coordinates = _unflattened_coordinates(local_shape, physical_flat)
    logical_coordinates = tuple(
        emit_logical_coordinate(result_abi, index, local_coordinates)
        for index in range(len(local_shape))
    )
    active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(result_abi, index)}))"
        for index, coordinate in enumerate(local_coordinates)
    ) or "True"
    active_extents = tuple(emit_active_extent(result_abi, index) for index in range(len(local_shape)))
    active_fully_covers_capacity = (
        lane_count == 1
        and active_extents == tuple(str(extent) for extent in local_shape)
    )
    domain = {
        "local_coordinates": local_coordinates,
        "logical_coordinates": logical_coordinates,
    }
    stats_offsets = _norm_apply_stats_offsets(
        stats_abi,
        result_abi,
        axis,
        local_coordinates,
        logical_coordinates,
        use_mean,
    )
    simplify_scalar_offsets = raw["parameters"].get("simplify_scalar_offsets") is True
    def norm_offset(expression):
        if simplify_scalar_offsets and lane_count == 1:
            return simplify_affine_index(
                expression,
                bounded_vars={flat: scalar_capacity},
                _truncating=True,
            )
        return expression

    stats_offsets = tuple(norm_offset(value) for value in stats_offsets)
    gate_context: dict[str, object] = {}
    if gate_formal is not None:
        gate = _buffer(raw, "inputs", gate_formal)
        gate_abi = gate["abi"]
        if (
            int(gate_abi.get("scalar_lane_count", 1)) != lane_count
            or tuple(gate_abi.get("scalar_lane_shape", ())) != lane_shape
        ):
            raise CodegenError(
                "TIR GatedNormApply gate vector lanes must match the result."
            )
        if _logical_dimensions(gate_abi) != logical_shape:
            raise CodegenError(
                "TIR GatedNormApply gate shape must equal the result shape."
            )
        activation = str(attrs.get("activation", "sigmoid"))
        if activation not in ("sigmoid", "silu", "swish"):
            raise CodegenError(
                f"TIR GatedNormApply activation {activation!r} is not supported."
            )
        gate_context = {
            "gate": _pointer(gate),
            "gate_offset": _access_in_result_domain(
                gate_abi, result_abi, domain, lane_coordinate=lane_coordinate,
            ),
            "gate_type": _triton_dtype(str(gate_abi["scalar_dtype"])),
            "activation": activation,
        }
    source_offset = _access_in_result_domain(
        source_abi, result_abi, domain,
        lane_coordinate=lane_coordinate,
    )
    result_offset = emit_local_scalar_offset(
        result_abi,
        local_coordinates,
        lane_coordinate=lane_coordinate,
    )
    tile = _bounded_vector_tile(
        raw["parameters"]["block_size"],
        scalar_capacity,
        name="NormApply block_size",
    )
    corex_fields = (
        _validate_corex_norm_apply_tiles(
            raw, gate_formal, source, stats, scale, bias, result, source_offset, result_offset, tile,
        )
        if (
            raw["parameters"].get("corex_norm_apply_tiles") is True
            or (gate_formal is None and raw.get("variant") == "local" and "task_mapping" in raw["parameters"])
        )
        else {}
    )
    return {
        **gate_context,
        **corex_fields,
        "source": _pointer(source),
        "stats": _pointer(stats),
        "scale": _pointer(scale),
        "bias": _pointer(bias),
        "result": _pointer(result),
        "axis": axis,
        "use_mean": use_mean,
        "lane_coordinate": lane_coordinate,
        "round_before_scale": bool(attrs.get("round_before_scale", False)),
        "local_capacity": scalar_capacity,
        "accurate_math": attrs.get("math_mode", "fast") == "accurate",
        "active": active,
        "active_fully_covers_capacity": active_fully_covers_capacity,
        "result_single_writer": int(result_abi.get("owner_count", 1)) == 1,
        "writer_active": _canonical_writer_active(result_abi),
        "source_offset": source_offset,
        "stats_sum_offset": stats_offsets[0] if use_mean else None,
        "stats_square_sum_offset": stats_offsets[-1],
        "scale_offset": norm_offset(_norm_apply_parameter_offset(
            scale_abi,
            result_abi,
            axis,
            local_coordinates,
            logical_coordinates,
            lane_coordinate,
            "scale",
        )),
        "bias_broadcast_scalar": lane_count == 1 and all(
            extent == 1 for extent in _static_shape(bias_abi, "local_capacity_shape")),
        "bias_offset": norm_offset(_norm_apply_parameter_offset(
            bias_abi,
            result_abi,
            axis,
            local_coordinates,
            logical_coordinates,
            lane_coordinate,
            "bias",
        )),
        "result_offset": result_offset,
        "normalization_size": prod(extent.fixed_value for extent in logical_shape[axis:]) * lane_count,
        "normalization_reciprocal": repr(1.0 / (prod(
            extent.fixed_value for extent in logical_shape[axis:]
        ) * lane_count)),
        **({"active_elements": _active_prefix_size(result_abi, None, scale=lane_count)}
           if result_abi.get("active_shape_data") else {}),
        "tile": tile,
        "epsilon": repr(float(attrs.get("epsilon", 0.0))),
        "input_type": _triton_dtype(str(attrs.get("input_dtype", source_abi["scalar_dtype"]))),
        "input_conversion_type": (_triton_dtype(str(attrs["input_dtype"])) if attrs.get("input_dtype") else None),
        "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
    }


def _validate_corex_norm_apply_tiles(
    raw, gate_formal, source, stats, scale, bias, result, source_offset, result_offset, tile,
) -> dict[str, object]:
    from flagmega.codegen.triton.layout.single_owner import corex_norm_apply_recipe
    from flagmega.errors import IRSchemaError
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

    source_abi = source["abi"]
    stats_abi = stats["abi"]
    scale_abi = scale["abi"]
    bias_abi = bias["abi"]
    result_abi = result["abi"]
    abis = (source_abi, stats_abi, scale_abi, bias_abi, result_abi)
    task_mapping = raw["parameters"].get("task_mapping")
    result_physical = result_abi.get("physical_buffer")
    if (
        raw.get("platform") != "iluvatar"
        or gate_formal is not None
        or raw.get("family") != "norm_apply"
        or raw.get("variant") != "local"
        or raw["parameters"].get("corex_norm_apply_tiles") is not True
        or any(abi.get("owner_count") != 1 for abi in abis)
        or any(int(abi.get("pool_scope_stride_bytes", 0)) != 0 for abi in abis)
        or not isinstance(result_physical, str)
        or not result_physical
        or any(not isinstance(abi.get("physical_buffer"), str) or not abi.get("physical_buffer") for abi in abis)
        or result_physical in {
            stats_abi["physical_buffer"],
            scale_abi["physical_buffer"],
            bias_abi["physical_buffer"],
        }
        or (
            source_abi["physical_buffer"] == result_physical
            and (source_offset != result_offset or _pointer(source) != _pointer(result))
        )
        or not isinstance(task_mapping, Mapping)
        or "work_size" not in task_mapping
    ):
        raise CodegenError("CoreX norm_apply tiles require a complete ordinary task mapping.")
    try:
        recipe = TaskLaunchRecipe.from_data(task_mapping)
    except IRSchemaError as error:
        raise CodegenError("CoreX norm_apply tiles require a complete ordinary task mapping.") from error
    expected = corex_norm_apply_recipe(
        _tensor_type(source_abi),
        _tensor_type(stats_abi),
        _tensor_type(scale_abi),
        _tensor_type(bias_abi),
        _tensor_type(result_abi),
        tile,
    )
    if (
        recipe.program_kind.value != "ordinary"
        or recipe.tile_size != tile
        or expected is None
        or expected != recipe
    ):
        raise CodegenError("CoreX norm_apply tiles require a complete ordinary task mapping.")
    return {
        "corex_norm_apply_tiles": True,
        "requires_task_launch": True,
        "task_launch_recipe": recipe.to_data(),
    }


def _gather_reduce_norm_apply_call(raw) -> dict[str, object]:
    partial_reduction = raw["parameters"].get("partial_reduction", "peer_sum")
    if not isinstance(partial_reduction, str) or partial_reduction not in {"peer_sum", "global_tree"}:
        raise CodegenError("GatherReduceNormApply partial_reduction must be peer_sum or global_tree.")
    partial = _buffer(raw, "inputs", "partial_stats")
    source = _buffer(raw, "inputs", "input")
    scale = _buffer(raw, "inputs", "scale")
    bias = _buffer(raw, "inputs", "bias")
    result = _buffer(raw, "outputs", "result")
    partial_abi = partial["abi"]
    source_abi = source["abi"]
    scale_abi = scale["abi"]
    bias_abi = bias["abi"]
    result_abi = result["abi"]
    if str(partial_abi.get("storage_kind")) != "compact_per_owner":
        raise CodegenError(
            "GatherReduceNormApply requires compact per-owner partial statistics."
        )
    if int(partial_abi.get("scalar_lane_count", 1)) != 1:
        raise CodegenError(
            "GatherReduceNormApply partial statistics must use scalar elements."
        )
    owner_stride = int(
        partial_abi.get("component_stride_scalar_elements", 0)
    )
    if owner_stride <= 0:
        raise CodegenError(
            "GatherReduceNormApply partial statistics require distinct owner storage."
        )
    distributed = partial_abi.get("distributed_type")
    if not isinstance(distributed, Mapping):
        raise CodegenError(
            "GatherReduceNormApply partial statistics have no distributed ABI."
        )
    partial_description = distributed.get("partial")
    placement = distributed.get("placement")
    if not isinstance(partial_description, Mapping) or not isinstance(
        placement, Mapping
    ):
        raise CodegenError(
            "GatherReduceNormApply requires a partial distribution and placement."
        )
    if str(partial_description.get("reduce_op")) != "sum":
        raise CodegenError(
            "GatherReduceNormApply only supports additive partial statistics."
        )
    partial_axes = tuple(
        int(value) for value in partial_description.get("axes", ())
    )
    hierarchy = tuple(int(value) for value in placement.get("hierarchy", ()))
    if (
        not partial_axes
        or len(set(partial_axes)) != len(partial_axes)
        or any(axis < 0 or axis >= len(hierarchy) for axis in partial_axes)
    ):
        raise CodegenError(
            "GatherReduceNormApply has invalid partial placement axes."
        )
    parameters = raw.get("parameters", {})
    reduction_width = int(parameters.get("reduction_width", 0))
    if reduction_width <= 0:
        raise CodegenError(
            "GatherReduceNormApply reduction_width must be positive."
        )
    attrs = raw.get("semantic_attrs", {})
    logical_shape = _static_shape(result_abi, "logical_shape")
    axis = int(attrs.get("axis", 0))
    axis = axis + len(logical_shape) if axis < 0 else axis
    if axis < 0 or axis >= len(logical_shape):
        raise CodegenError(
            f"GatherReduceNormApply axis {attrs.get('axis')!r} is outside "
            f"rank {len(logical_shape)}."
        )
    use_mean = bool(attrs.get("use_mean", False))
    lane_count = int(result_abi.get("scalar_lane_count", 1))
    lane_shape = tuple(result_abi.get("scalar_lane_shape", ()))
    for name, abi in (
        ("input", source_abi), ("scale", scale_abi), ("bias", bias_abi),
    ):
        if (
            int(abi.get("scalar_lane_count", 1)) != lane_count
            or tuple(abi.get("scalar_lane_shape", ())) != lane_shape
        ):
            raise CodegenError(
                "GatherReduceNormApply input/scale/bias/result vector lanes "
                f"must match; {name} differs from the result."
            )

    local_shape = _static_shape(result_abi, "local_capacity_shape")
    outer_shape = local_shape[:axis]
    inner_shape = local_shape[axis:]
    outer_coordinates = _unflattened_coordinates(
        outer_shape, "norm_outer_index"
    )
    physical_inner = (
        "norm_apply_inner_offsets"
        if lane_count == 1
        else f"((norm_apply_inner_offsets) // {lane_count})"
    )
    lane_coordinate = (
        None
        if lane_count == 1
        else f"((norm_apply_inner_offsets) % {lane_count})"
    )
    inner_coordinates = _unflattened_coordinates(inner_shape, physical_inner)
    local_coordinates = (*outer_coordinates, *inner_coordinates)
    logical_coordinates = tuple(
        emit_logical_coordinate(result_abi, index, local_coordinates)
        for index in range(len(local_shape))
    )
    outer_active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(result_abi, index)}))"
        for index, coordinate in enumerate(outer_coordinates)
    ) or "True"
    inner_active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(result_abi, axis + index)}))"
        for index, coordinate in enumerate(inner_coordinates)
    ) or "True"
    domain = {
        "local_coordinates": local_coordinates,
        "logical_coordinates": logical_coordinates,
    }
    stats_local_coordinates = (
        *outer_coordinates,
        *("0" for _ in inner_shape),
    )
    stats_logical_coordinates = tuple(
        emit_logical_coordinate(
            result_abi, index, stats_local_coordinates
        )
        for index in range(len(local_shape))
    )
    stats_offsets = _norm_apply_stats_offsets(
        partial_abi,
        result_abi,
        axis,
        stats_local_coordinates,
        stats_logical_coordinates,
        use_mean,
    )
    scalar_inner_capacity = prod(inner_shape, start=1) * lane_count
    _, levels = _placement_abi(partial_abi)
    chip_axes, local_axes = _partial_group_axis_split(hierarchy, levels, partial_axes)
    remote = {}
    if chip_axes:
        remote, local_axes, owners = _cross_chip_partial_source(
            partial_abi, chip_axes, axes=partial_axes, routed=False,
            logical_coordinates=stats_logical_coordinates,
            member_variable="norm_partial_lane", peer_variable="norm_partial_peer",
            window_byte_offset="norm_partial_byte_offset",
        )
        assert owners is not None
        partial_owner = f"(({owners[0]}) + ({owners[1]}))"
        remote["remote_local_base"] = emit_storage_pointer(
            partial_abi, str(partial["runtime_argument"])
        )
    else:
        partial_owner = _partial_group_owner_expression_for_axes(
            partial_abi, partial_axes, "norm_partial_lane"
        )
    call = {
        "norm_partial_reduction": partial_reduction,
        "global_reduction_width": 1 << (max(1, prod(
            (hierarchy[index] for index in partial_axes), start=1)) - 1).bit_length(),
        "source": _pointer(source),
        "scale": _pointer(scale),
        "bias": _pointer(bias),
        "result": _pointer(result),
        "partial_stats": emit_storage_pointer(
            partial_abi, str(partial["runtime_argument"])
        ),
        "partial_owner": partial_owner,
        "partial_owner_count": prod(
            (hierarchy[index] for index in local_axes), start=1
        ),
        "placement_owner_count": prod(hierarchy, start=1),
        "owner_stride": owner_stride,
        "reduction_width": reduction_width,
        "has_bias": bool(attrs.get("has_bias", True)),
        "axis": axis,
        "use_mean": use_mean,
        "local_outer_capacity": (_active_prefix_size(result_abi, axis) if raw.get("corex_dynamic")
                                 else prod(outer_shape, start=1)),
        "round_before_scale": bool(attrs.get("round_before_scale", False)),
        "local_inner_capacity": scalar_inner_capacity,
        "outer_active": outer_active,
        "active": inner_active,
        "writer_active": _canonical_writer_active(result_abi),
        "partial_stats_sum_offset": stats_offsets[0] if use_mean else None,
        "partial_stats_square_sum_offset": stats_offsets[-1],
        "source_offset": _access_in_result_domain(
            source_abi,
            result_abi,
            domain,
            lane_coordinate=lane_coordinate,
        ),
        "scale_offset": _norm_apply_parameter_offset(
            scale_abi,
            result_abi,
            axis,
            local_coordinates,
            logical_coordinates,
            lane_coordinate,
            "scale",
        ),
        "bias_offset": _norm_apply_parameter_offset(
            bias_abi,
            result_abi,
            axis,
            local_coordinates,
            logical_coordinates,
            lane_coordinate,
            "bias",
        ),
        "result_offset": emit_local_scalar_offset(
            result_abi,
            local_coordinates,
            lane_coordinate=lane_coordinate,
        ),
        "normalization_size": (
            prod(logical_shape[axis:], start=1) * lane_count
        ),
        "tile": _bounded_vector_tile(
            parameters["block_size"],
            scalar_inner_capacity,
            name="GatherReduceNormApply block_size",
        ),
        "epsilon": repr(float(attrs.get("epsilon", 0.0))),
        "input_type": _triton_dtype(str(attrs.get("input_dtype", source_abi["scalar_dtype"]))),
        "input_conversion_type": (_triton_dtype(str(attrs["input_dtype"])) if attrs.get("input_dtype") else None),
        "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
        **remote,
    }
    return call


def _norm_apply_parameter_offset(
    parameter_abi,
    result_abi,
    axis,
    local_coordinates,
    logical_coordinates,
    lane_coordinate,
    name,
) -> str:
    result_shape = _static_shape(result_abi, "logical_shape")
    parameter_shape = _static_shape(parameter_abi, "logical_shape")
    # Parameters are end-aligned on the result shape. Rank-equal parameters cover the
    # normalized suffix exactly (start == axis, coordinates identical to the suffix form);
    # opt-in wider_parameters nodes may cover axes before the suffix, broadcasting
    # through unit dimensions.
    start = len(result_shape) - len(parameter_shape)
    if start < 0 or start > axis or any(
        actual not in {1, expected}
        for actual, expected in zip(parameter_shape, result_shape[start:], strict=True)
    ):
        raise CodegenError(
            f"TIR NormApply {name} is not broadcastable to normalized suffix "
            f"{result_shape[axis:]}: got {parameter_shape}."
        )
    global_parameter_coordinates = tuple(
        "0" if extent == 1 else logical_coordinates[start + index]
        for index, extent in enumerate(parameter_shape)
    )
    if str(parameter_abi["coordinate_space"]) == "canonical_global":
        return emit_global_scalar_offset(
            parameter_abi,
            global_parameter_coordinates,
            lane_coordinate=lane_coordinate,
        )
    parameter_local = _static_shape(parameter_abi, "local_capacity_shape")
    result_local = _static_shape(result_abi, "local_capacity_shape")
    local_parameter_coordinates = tuple(
        "0" if extent == 1 else local_coordinates[start + index]
        for index, extent in enumerate(parameter_shape)
    )
    for index, extent in enumerate(parameter_shape):
        if extent == 1:
            if parameter_local[index] != 1:
                raise CodegenError(
                    f"TIR NormApply broadcast {name} axis {index} has a "
                    "non-unit local extent."
                )
            continue
        result_axis = start + index
        if (
            parameter_local[index] != result_local[result_axis]
            or not _same_axis_mapping(
                parameter_abi, result_abi, (index,), (result_axis,)
            )
        ):
            raise CodegenError(
                f"NormApply {name} axis {index} is not locally aligned with "
                "the result; insert an explicit Boxing before code generation."
            )
    return emit_local_scalar_offset(
        parameter_abi,
        local_parameter_coordinates,
        lane_coordinate=lane_coordinate,
    )


def _canonical_norm_stats_execution_active(raw, call) -> str | None:
    """Elect computation only when the existing writer sees a complete replica.

    Logical B distribution alone does not prove physical sharing. Operation
    scratch, partial/private storage and internal synchronization keep their
    original participants; pooled input/result storage is not operation scratch.
    """
    if (raw.get("family") != "norm_stats" or raw.get("variant") != "local"
            or raw.get("semantic_op") != "nn.norm_stats"
            or raw.get("implementation") != "tir.norm_stats.local"
            or raw.get("execution_kind") != "local_shard"):
        return None
    facts = raw.get("facts", {})
    if (facts.get("internal_grid_barriers", 0) or raw.get("workspaces")
            or raw.get("shared_workspaces")
            or any(value for fields in (raw, facts) for name, value in fields.items()
                   if name.startswith("pipeline_") or name in {"effects", "side_effects", "side_effecting"})):
        return None
    if len(raw.get("inputs", ())) != 1 or len(raw.get("outputs", ())) != 1:
        return None
    parameters = (raw["inputs"][0], raw["outputs"][0])
    if any(len(parameter.get("buffers", ())) != 1 for parameter in parameters):
        return None
    abis = (_buffer(raw, "inputs", "input")["abi"],
            _buffer(raw, "outputs", "result")["abi"])
    if any(abi.get("storage_kind") != "canonical_global"
           or abi.get("coordinate_space") != "canonical_global"
           or abi.get("memory_sharing_scope") != "chip" for abi in abis):
        return None
    placements = []
    for index, abi in enumerate(abis):
        placement = _complete_norm_stats_placement(abi, index)
        if placement is None:
            return None
        placements.append(placement)
    if placements[0] != placements[1]:
        return None
    return call["writer_active"]


def _complete_norm_stats_placement(abi, index):
    distributed = abi.get("distributed_type")
    if distributed is None:
        return None
    if not isinstance(distributed, Mapping):
        raise CodegenError("Complete NormStats requires a valid distributed ABI.")
    placement = distributed.get("placement")
    if not isinstance(placement, Mapping):
        raise CodegenError("Complete NormStats has no placement ABI.")
    hierarchy = placement.get("hierarchy")
    if (not isinstance(hierarchy, (tuple, list)) or not hierarchy
            or any(type(extent) is not int or extent <= 0 for extent in hierarchy)):
        raise CodegenError("Complete NormStats placement extents must be positive integers.")
    levels = placement.get("hierarchy_levels", "") or "b" * len(hierarchy)
    if (not isinstance(levels, str) or len(levels) != len(hierarchy)
            or any(level not in "bcd" for level in levels)):
        raise CodegenError("Complete NormStats placement levels must match its rank.")
    policies = distributed.get("axis_policies")
    shape = _static_shape(abi, "local_capacity_shape")
    if (not isinstance(policies, (tuple, list)) or len(policies) != len(shape)
            or any(not isinstance(policy, Mapping)
                   or policy.get("kind") not in {"broadcast", "split"} for policy in policies)):
        raise CodegenError("Complete NormStats has invalid axis policies.")
    if distributed.get("partial") is not None or any(
            policy["kind"] != "broadcast" for policy in policies):
        return None
    if tuple(abi.get("logical_shape", ())) != shape:
        return None
    exclusive = distributed.get("exclusive")
    if exclusive is not None:
        if not isinstance(exclusive, Mapping):
            raise CodegenError("Complete NormStats has an invalid E domain.")
        axes = exclusive.get("axes", ())
        owners = exclusive.get("owner_coordinates")
        owners = (0,) * len(axes) if owners is None else owners
        if (not isinstance(axes, (tuple, list)) or not isinstance(owners, (tuple, list))
                or not axes or len(axes) != len(owners)
                or any(type(axis) is not int or not 0 <= axis < len(hierarchy) for axis in axes)
                or len(set(axes)) != len(axes)
                or any(type(owner) is not int or not 0 <= owner < hierarchy[axis]
                       for axis, owner in zip(axes, owners, strict=True))):
            raise CodegenError("Complete NormStats has invalid E owner coordinates.")
        # The unchanged canonical writer elects block coordinate zero for
        # complete B storage. An output domain excluding it proves no owner.
        if index == 1 and any(levels[axis] == "b" and owner != 0
                              for axis, owner in zip(axes, owners, strict=True)):
            return None
    return placement


def _norm_stats_call(raw) -> dict[str, object]:
    if raw.get("variant") == "sm120_fast":
        return _sm120_norm_q8_call(raw)
    reduction_layout = raw["parameters"].get("reduction_layout", "default")
    if not isinstance(reduction_layout, str) or reduction_layout not in {"default", "contiguous_8"}:
        raise CodegenError("TIR NormStats reduction_layout must be default or contiguous_8.")
    reduction_algorithm = raw["parameters"].get("reduction_algorithm", "tree")
    if not isinstance(reduction_algorithm, str) or reduction_algorithm not in {"tree", "fma_1024"}:
        raise CodegenError("TIR NormStats reduction_algorithm must be tree or fma_1024.")
    if reduction_algorithm != "tree" and reduction_layout != "default":
        raise CodegenError("TIR NormStats contiguous_8 requires the tree reduction algorithm.")
    source = _buffer(raw, "inputs", "input")
    result = _buffer(raw, "outputs", "result")
    source_abi = source["abi"]
    result_abi = result["abi"]
    source_shape = _static_shape(source_abi, "local_capacity_shape")
    result_shape = _static_shape(result_abi, "local_capacity_shape")
    attrs = raw.get("semantic_attrs", {})
    axis = int(attrs.get("axis", 0))
    axis = axis + len(source_shape) if axis < 0 else axis
    if axis < 0 or axis >= len(source_shape):
        raise CodegenError(
            f"TIR NormStats axis {attrs.get('axis')!r} is outside rank "
            f"{len(source_shape)}."
        )
    if any(not extent.is_fixed for extent in _logical_dimensions(source_abi)[axis:]):
        raise CodegenError("NormStats requires fixed reduction axes.")
    use_mean = bool(attrs.get("use_mean", False))
    if reduction_algorithm == "fma_1024" and use_mean:
        raise CodegenError("TIR NormStats fma_1024 supports RMS statistics only.")
    if reduction_algorithm == "fma_1024":
        distributed = source_abi.get("distributed_type") or {}
        if any(policy["kind"] != "broadcast" for policy in distributed.get("axis_policies", ())[axis:]):
            raise CodegenError("TIR NormStats fma_1024 requires complete reduction axes.")
    stats_count = 2 if use_mean else 1
    expected_result_shape = (
        stats_count, *source_shape[:axis],
        *(1 for _ in source_shape[axis:]),
    )
    if result_shape != expected_result_shape:
        raise CodegenError(
            "TIR NormStats result local shape does not preserve the input "
            f"prefix: expected {expected_result_shape}, got {result_shape}."
        )
    lane_count = int(source_abi.get("scalar_lane_count", 1))
    if lane_count <= 0:
        raise CodegenError("TIR NormStats requires a positive scalar lane count.")
    if int(result_abi.get("scalar_lane_count", 1)) != 1:
        raise CodegenError("TIR NormStats result must have a scalar element type.")

    outer_shape = source_shape[:axis]
    reduction_shape = source_shape[axis:]
    outer_coordinates = _unflattened_coordinates(
        outer_shape, "norm_outer_index"
    )
    physical_reduction = (
        "norm_reduction_offsets"
        if lane_count == 1
        else f"((norm_reduction_offsets) // {lane_count})"
    )
    reduction_coordinates = _unflattened_coordinates(
        reduction_shape, physical_reduction
    )
    source_coordinates = (*outer_coordinates, *reduction_coordinates)
    source_active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(source_abi, index)}))"
        for index, coordinate in enumerate(source_coordinates)
    ) or "True"
    outer_active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(source_abi, index)}))"
        for index, coordinate in enumerate(outer_coordinates)
    ) or "True"
    lane_coordinate = (
        None
        if lane_count == 1
        else f"((norm_reduction_offsets) % {lane_count})"
    )
    suffix_zeros = ("0",) * (len(source_shape) - axis)
    result_offsets = tuple(
        emit_local_scalar_offset(
            result_abi,
            (str(component), *outer_coordinates, *suffix_zeros),
        )
        for component in range(stats_count)
    )
    reduction_capacity = prod(reduction_shape, start=1) * lane_count
    group = int(attrs.get("reduction_group_size", 1))
    ordered_tree = group > 1 or attrs.get("reduction_order", "unspecified") != "unspecified"
    if ordered_tree and (reduction_layout != "default" or reduction_algorithm != "tree"):
        raise CodegenError("Grouped NormStats requires its declared tree, without an alternative reduction algorithm.")
    corex_fields = (
        _validate_corex_norm_stats_tiles(
            raw, source_abi, result_abi, axis, reduction_algorithm, reduction_layout,
        )
        if (
            raw["parameters"].get("corex_norm_stats_tiles") is True
            or (raw.get("variant") == "local" and "task_mapping" in raw["parameters"])
        )
        else {}
    )
    return {
        **corex_fields,
        "reduction_group_size": group,
        "ordered_tree": ordered_tree,
        "tiled_fma": attrs.get("reduction_order") == "tile_fma",
        "group_fma": attrs.get("reduction_order") == "group_fma",
        "reduction_group_seed_index": attrs.get("reduction_group_seed_index", 0),
        "reduction_block_traversal": attrs.get("reduction_block_traversal", "forward"),
        "reduction_tree_group_size": attrs.get("reduction_tree_group_size"),
        "reduction_block_size": attrs.get("reduction_block_size", reduction_capacity),
        "group_tile": 1 << (max(attrs.get("reduction_block_size", reduction_capacity) // group, 1) - 1).bit_length(),
        "norm_stats_reduction_layout": reduction_layout,
        "norm_stats_reduction_algorithm": reduction_algorithm,
        "source": _pointer(source),
        "result": _pointer(result),
        "partial_stats": None,
        "axis": axis,
        "use_mean": use_mean,
        "lane_count": lane_count,
        "outer_capacity": prod(outer_shape, start=1),
        **({"active_outer": _active_prefix_size(source_abi, axis)} if source_abi.get("active_shape_data") else {}),
        "reduction_capacity": reduction_capacity,
        "source_active": source_active,
        "outer_active": outer_active,
        "writer_active": _canonical_writer_active(result_abi),
        "source_offset": emit_local_scalar_offset(
            source_abi,
            source_coordinates,
            lane_coordinate=lane_coordinate,
        ),
        "result_offsets": result_offsets,
        "tile": _bounded_vector_tile(
            raw["parameters"]["block_size"],
            reduction_capacity,
            name="NormStats block_size",
        ),
    }


def _validate_corex_norm_stats_tiles(
    raw, source_abi, result_abi, axis, reduction_algorithm, reduction_layout,
) -> dict[str, object]:
    from flagmega.codegen.triton.layout.single_owner import corex_norm_stats_recipe
    from flagmega.errors import IRSchemaError
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

    task_mapping = raw["parameters"].get("task_mapping")
    source_physical = source_abi.get("physical_buffer")
    result_physical = result_abi.get("physical_buffer")
    if (
        raw.get("platform") != "iluvatar"
        or raw.get("family") != "norm_stats"
        or raw.get("variant") != "local"
        or raw["parameters"].get("corex_norm_stats_tiles") is not True
        or reduction_algorithm != "tree"
        or reduction_layout != "default"
        or source_abi.get("owner_count") != 1
        or result_abi.get("owner_count") != 1
        or int(source_abi.get("pool_scope_stride_bytes", 0)) != 0
        or int(result_abi.get("pool_scope_stride_bytes", 0)) != 0
        or not isinstance(source_physical, str)
        or not source_physical
        or not isinstance(result_physical, str)
        or not result_physical
        or source_physical == result_physical
        or not isinstance(task_mapping, Mapping)
        or "work_size" not in task_mapping
    ):
        raise CodegenError("CoreX norm_stats tiles require a complete ordinary task mapping.")
    try:
        recipe = TaskLaunchRecipe.from_data(task_mapping)
    except IRSchemaError as error:
        raise CodegenError("CoreX norm_stats tiles require a complete ordinary task mapping.") from error
    expected = corex_norm_stats_recipe(_tensor_type(source_abi), _tensor_type(result_abi), axis)
    if (
        recipe.program_kind.value != "ordinary"
        or recipe.tile_size != 1
        or expected is None
        or expected != recipe
    ):
        raise CodegenError("CoreX norm_stats tiles require a complete ordinary task mapping.")
    return {
        "corex_norm_stats_tiles": True,
        "requires_task_launch": True,
        "task_launch_recipe": recipe.to_data(),
    }


def _sm120_norm_q8_call(raw):
    from math import isfinite

    from flagmega.dialects.quantized.iq4_xs_q8_1.ops.add_rms_norm_q8_prepare import (
        activation_types,
        q8_type,
        scale_types,
        stats_type,
    )
    from flagmega.dialects.quantized.iq4_xs_q8_1.ops.dual_rms_norm_q8_prepare import dual_q8_type
    from flagmega.ir import VectorType

    params = raw["parameters"]
    attrs = raw["semantic_attrs"]
    family = raw["family"]
    warps = params["num_warps"]
    source_formal = {"add_rms_norm_q8": "source", "norm_apply_q8": "value", "dual_rms_norm_q8": "left"}.get(
        family, "input"
    )
    activation_shape = _static_shape(_buffer(raw, "inputs", source_formal)["abi"], "logical_shape")
    width = params["hidden_size"]
    if len(activation_shape) != 2 or activation_shape[0] < 1 or width <= 0 or width % 32:
        raise CodegenError("SM120 norm kernels require positive static rows and complete K32 groups.")
    rows = activation_shape[0]
    activations, stats, q8 = activation_types(rows, width), (stats_type(rows),), (q8_type(rows, width),)
    scales = scale_types(width)
    groups_per_warp = params.get("groups_per_warp", 1)
    col_share = params.get("col_share", False)
    num_stages = params.get("num_stages", 3)
    if num_stages not in (1, 3):
        raise CodegenError("SM120 norm kernels require one or three pipeline stages.")

    def view(group, formal, accepted):
        binding = _buffer(raw, group, formal)
        abi = binding["abi"]
        spec = next(
            (
                t
                for t in accepted
                if tuple(d.fixed_value for d in t.shape) == _static_shape(abi, "logical_shape")
                and (t.dtype.elem_type if isinstance(t.dtype, VectorType) else t.dtype).value == abi["scalar_dtype"]
            ),
            None,
        )
        if spec is None:
            raise CodegenError(f"SM120 norm kernel has an unsupported view for {formal!r}.")
        return binding, (spec.dtype, tuple(dim.fixed_value for dim in spec.shape))

    epsilon = attrs.get("epsilon")
    dual = attrs.get("dual_output", False)
    if family == "dual_rms_norm_q8":
        if warps not in (8, 16, 32) or width % (warps * 32) or type(params["keep_in_regs"]) is not bool:
            raise CodegenError("Invalid SM120 dual RMSNorm Q8 geometry.")
        inputs = {name: view("inputs", name, accepted)
                  for name, accepted in (("left", activations), ("left_scale", scales),
                                         ("right", activations), ("right_scale", scales))}
        outputs = {"q8": view("outputs", "result", (dual_q8_type(rows, width),))}
        aliases = ()
    elif family in {"norm_apply_q8", "norm_apply"}:
        inputs = {"value": view("inputs", source_formal, activations),
                  "stats": view("inputs", "stats", stats),
                  "scale": view("inputs", "scale", scales)}
        if family == "norm_apply_q8":
            if (type(dual) is not bool or type(col_share) is not bool
                    or warps not in ((2, 4, 8) if col_share else (4, 8, 16))
                    or groups_per_warp not in ((1, 2) if col_share else (1, 2, 4))
                    or width % (warps * 32 * groups_per_warp)):
                raise CodegenError("Invalid SM120 norm apply Q8 geometry or dual output.")
            outputs = {"q8": view("outputs", "result_1" if dual else "result", q8)}
            if dual:
                outputs["bf16"] = view("outputs", "result_0", activations)
        else:
            inputs["bias"] = view("inputs", "bias", scales)
            outputs = {"bf16": view("outputs", "result", activations)}
        aliases = (("bf16", "value"),)
    elif family == "norm_stats":
        inputs = {"source": view("inputs", source_formal, activations)}
        outputs = {"stats": view("outputs", "result", stats)}
        aliases = ()
    else:
        inputs = {"source": view("inputs", source_formal, activations),
                  "addend": view("inputs", "addend", activations)}
        outputs = {"residual": view("outputs", "result_0", activations)}
        aliases = (("residual", "source"), ("residual", "addend"))
        if family == "add_rms_norm_q8":
            if warps not in (8, 16, 32) or width % (warps * 32) or type(params["keep_in_regs"]) is not bool:
                raise CodegenError("Invalid SM120 residual RMSNorm Q8 geometry.")
            inputs["scale"] = view("inputs", "scale", scales)
            outputs["q8"] = view("outputs", "result_1", q8)
        else:
            outputs["stats"] = view("outputs", "result_1", stats)
    if raw["variant"] == "sm120_fast" and (warps not in (4, 8, 16, 32) or params["vec"] not in (2, 4, 8)
            or params["tile"] != warps * 32 * params["vec"]
            or attrs["use_mean"] or attrs["axis"] not in (1, -1) or attrs.get("round_before_scale")):
        raise CodegenError("SM120 fast norms require full-row RMS semantics and a valid tile.")
    if ("q8" in outputs or family == "norm_apply") and (epsilon is None or not isfinite(epsilon) or epsilon <= 0):
        raise CodegenError("SM120 norm apply requires finite positive epsilon.")
    if "q8" in outputs:
        q8_abi = outputs["q8"][0]["abi"]
        if q8_abi["pool_byte_offset"] % 4 or q8_abi["alignment_bytes"] % 4:
            raise CodegenError("SM120 Q8 headers require 4-byte alignment.")
    return {
        **_checked_native_views(raw, {**inputs, **outputs}, writable=outputs, label="SM120 norm",
                                alignment=1, exact_aliases=aliases, state_aliases=False),
        "epsilon": epsilon, "dual_output": dual, "rows": rows,
        "groups_per_warp": groups_per_warp, "col_share": col_share, "num_stages": num_stages,
    }
