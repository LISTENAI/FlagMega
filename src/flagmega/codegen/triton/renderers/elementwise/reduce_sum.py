# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FP32 sum over local axes, retaining distributed partial components."""

from math import prod

from flagmega.codegen.triton.layout.fusion import decode_fusion_attrs, emit_body, raw_semantics, triton_type
from flagmega.codegen.triton.layout.physical_access import emit_local_scalar_offset, emit_scalar_immediate
from flagmega.codegen.triton.layout.reduction_domain import local_reduction_domain
from flagmega.codegen.triton.layout.single_owner import corex_complete_view, corex_token_rows
from flagmega.codegen.triton.renderers.common import _checked_native_views, _tensor_type
from flagmega.errors import CodegenError
from flagmega.ir import Dimension, DType, Node
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.ops.math.reduce_sum import ReduceSum
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types import VectorType
from flagmega.ir.types.axis import normalize_axis
from flagmega.ir.types.dim_expr import dim
from flagmega.ir.types.distributed_inference import tensor_of


def corex_hc_recipe(source, result, attrs):
    if not (corex_complete_view(source) and corex_complete_view(result)):
        return None
    source, result = source.tensor, result.tensor
    if (
        source.rank not in (2, 3)
        or source.dtype not in (DType.BFLOAT16, DType.FLOAT32)
        or result.dtype not in (DType.BFLOAT16, DType.FLOAT32)
        or attrs.get("output_lanes", ())
        or not isinstance(attrs.get("keep_dims"), bool)
        or not corex_token_rows(source.shape[0])
        or not all(axis.is_fixed and axis.fixed_value > 0 for axis in source.shape[1:])
    ):
        return None
    raw_axes = attrs.get("axes", ())
    if (
        not raw_axes
        or any(type(axis) is not int or not -source.rank <= axis < source.rank for axis in raw_axes)
    ):
        return None
    axes = tuple(normalize_axis(axis, source.rank) for axis in raw_axes)
    if len(set(axes)) != len(axes) or 0 in axes:
        return None
    keep_dims = attrs["keep_dims"]
    expected_result_shape = tuple(
        dim(1) if axis in axes else extent
        for axis, extent in enumerate(source.shape)
        if keep_dims or axis not in axes
    )
    if result.shape != expected_result_shape:
        return None
    if (
        source.rank == 3
        and tuple(axis.fixed_value for axis in source.shape[1:]) == (4, 2048)
        and axes == (1,)
        and not keep_dims
    ):
        row_tile = 128
    elif axes == (source.rank - 1,) and source.shape[-1].fixed_value >= 128:
        row_tile = 1
    else:
        return None
    outer_factor = prod(
        (source.shape[axis].fixed_value for axis in range(1, source.rank) if axis not in axes),
        start=1,
    )
    work = source.shape[0] if outer_factor == 1 else source.shape[0] * outer_factor
    upper = work.maximum if isinstance(work, Dimension) else work
    if upper is None or upper <= row_tile:
        return None
    return TaskLaunchRecipe(work, row_tile, "ordinary")


def reduce_sum_call(raw):
    from flagmega.codegen.triton.renderers.common import _buffer, _pointer
    from flagmega.codegen.triton.renderers.distributed.boxing import _canonical_writer_active

    source = _buffer(raw, "inputs", "value")
    result = _buffer(raw, "outputs", "result")
    input_type = _tensor_type(source["abi"])
    attrs = decode_fusion_attrs(raw["semantic_attrs"])
    if ReduceSum.infer_call_type((Node("source", "builtin.var", (), input_type),), attrs) != _tensor_type(
        result["abi"]
    ):
        raise CodegenError("ReduceSum result ABI disagrees with its local/partial reduction contract.")
    rank = len(source["abi"]["local_capacity_shape"])
    axes = tuple(normalize_axis(axis, rank) for axis in attrs["axes"])
    maximum_tile = int(raw["parameters"]["elements_per_program"])
    tiled = {}
    if "corex_hc_tiles" in raw["parameters"] or (
        raw["variant"] == "local" and "task_mapping" in raw["parameters"]
    ):
        result_type = _tensor_type(result["abi"])
        recipe = corex_hc_recipe(input_type, result_type, attrs)
        if (
            raw.get("platform") != "iluvatar"
            or raw["variant"] != "local"
            or raw["parameters"].get("corex_hc_tiles") is not True
            or recipe is None
            or raw["parameters"].get("task_mapping") != recipe.to_data()
            or maximum_tile < 4
        ):
            raise CodegenError("CoreX HC requires its complete ordinary launch.")
        source_tensor = input_type.tensor
        result_tensor = result_type.tensor
        _checked_native_views(raw, {
            "source": (source, (source_tensor.dtype, (
                source_tensor.shape[0], *(axis.fixed_value for axis in source_tensor.shape[1:])
            ))),
            "result": (result, (result_tensor.dtype, (
                result_tensor.shape[0], *(axis.fixed_value for axis in result_tensor.shape[1:])
            ))),
        }, writable={"result"}, label="CoreX HC", alignment=1, state_aliases=False)
        tiled = {"corex_hc_tile": recipe.tile_size, "task_launch_recipe": recipe.to_data(),
                 "requires_task_launch": True}
    domain = local_reduction_domain(source["abi"], axes, maximum_tile, lane_wise=True,
                                    dynamic_rows=bool(axes) and raw["variant"] == "local"
                                    and raw.get("corex_dynamic", False))
    if raw["variant"] == "tiled_rows":
        row_tile = int(raw["parameters"]["row_tile"])
        if row_tile <= 0 or row_tile & (row_tile - 1):
            raise CodegenError("A reduction row tile must be a positive power of two.")
        # Spend the existing element budget on independent rows when K is short.
        # Large K retains the original one-row reduction and register footprint.
        row_tile = min(row_tile, 1 << (max(domain["rows"], 1) - 1).bit_length(),
                       int(raw["parameters"]["elements_per_program"]) // domain["tile"])
        tiled_domain = local_reduction_domain(
            source["abi"], axes, int(raw["parameters"]["elements_per_program"]),
            row_index="_fm_row[:, None]", reduction_index="_fm_offsets[None, :]", lane_wise=True)
        tiled = {"row_tile": row_tile, "tiled_active": tiled_domain["active"],
                 "tiled_source_offset": emit_local_scalar_offset(source["abi"], tiled_domain["coordinates"],
                                                                  lane_coordinate=tiled_domain.get("lane_coordinate"))}
    output_coordinates = (tuple("0" if axis in axes else coordinate
                                for axis, coordinate in enumerate(domain["coordinates"]))
                          if attrs["keep_dims"] else domain["outer_coordinates"])
    output_type = tensor_of(_tensor_type(result["abi"]))
    lane_coordinate = domain.get("lane_coordinate")
    if isinstance(output_type.dtype, VectorType) and lane_coordinate is not None and output_coordinates:
        lanes = output_type.dtype.lane_count
        source_lanes = int(source["abi"].get("scalar_lane_count", 1))
        scalar_column = f"(({output_coordinates[-1]}) * {source_lanes} + ({lane_coordinate}))"
        output_coordinates = (*output_coordinates[:-1], f"(({scalar_column}) // {lanes})")
        lane_coordinate = f"(({scalar_column}) % {lanes})"
    elif isinstance(output_type.dtype, VectorType) and lane_coordinate is None:
        lanes = output_type.dtype.lane_count
        scalar_column = output_coordinates[-1]
        output_coordinates = (*output_coordinates[:-1], f"(({scalar_column}) // {lanes})")
        if lanes > 1:
            lane_coordinate = f"(({scalar_column}) % {lanes})"
    scalar = source["abi"]["storage"] == "scalar"
    scalar_value = None
    if scalar:
        scalar_value = (emit_scalar_immediate(source["abi"], source["runtime_argument"])
                        if source["runtime_value_kind"] == "immediate" else source["runtime_argument"])
    program = {}
    if has_ops(attrs):
        _, base, _ = raw_semantics(raw)
        body = attrs.get("pre_ops", {}).get("value")
        pre, value = emit_body(body, "_fm_values", "_fm_sum_pre")
        identity, identity_value = emit_body(body, "_fm_accumulator", "_fm_sum_identity_pre")
        post, post_value = emit_body(next(iter(attrs.get("post_ops", ())), None),
                                    f"(_fm_accumulator).to({triton_type(base.type)})", "_fm_sum_post")
        program = {"fusion_pre_lines": pre, "fusion_pre_value": value,
                   "fusion_identity_lines": identity, "fusion_identity_value": identity_value,
                   "fusion_post_lines": post, "fusion_post_value": post_value}
    return {
        **program,
        **domain,
        **tiled,
        "identity": not axes,
        "identity_tile": min(maximum_tile, 1 << (max(domain["rows"], 1) - 1).bit_length()) if not axes else 1,
        "scalar_value": scalar_value,
        "source": None if scalar else _pointer(source),
        "source_offset": emit_local_scalar_offset(source["abi"], domain["coordinates"],
                                                   lane_coordinate=domain.get("lane_coordinate")),
        "result": _pointer(result),
        "result_offset": emit_local_scalar_offset(result["abi"], output_coordinates, lane_coordinate=lane_coordinate),
        "writer_active": _canonical_writer_active(result["abi"]),
    }
