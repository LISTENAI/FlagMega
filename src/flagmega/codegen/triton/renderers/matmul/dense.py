# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.codegen.triton.descriptors.tensor_descriptor_planner import packed_distributed_tensor_map_table_request
from flagmega.codegen.triton.layout.physical_access import (
    emit_local_scalar_offset,
    emit_storage_pointer,
)
from flagmega.codegen.triton.layout.single_owner import corex_complete_view, corex_token_rows
from flagmega.codegen.triton.renderers.common import (
    _active_prefix_size,
    _bounded_vector_tile,
    _buffer,
    _buffer_from_formals,
    _pointer,
    _scalar_last_axis_domain,
    _scalar_logical_axis_extent,
    _static_shape,
    _tensor_type,
    _triton_dtype,
)
from flagmega.codegen.triton.renderers.distributed.boxing import _partial_group_owner_expression_for_axes
from flagmega.codegen.triton.renderers.matmul.gemv import (
    _configure_dense_lhs_staging as _configure_dense_lhs_staging,
)
from flagmega.codegen.triton.renderers.matmul.gemv import (
    _dense_matmul_mma_call as _dense_matmul_mma_call,
)
from flagmega.codegen.triton.renderers.matmul.gemv import (
    _split_n_gemv_call as _split_n_gemv_call,
)
from flagmega.codegen.triton.renderers.matmul.gemv import (
    _split_wmma_call as _split_wmma_call,
)
from flagmega.codegen.triton.renderers.matmul.gemv import (
    _warp_gemv_call as _warp_gemv_call,
)
from flagmega.codegen.triton.renderers.matmul.weight_access import (
    _dense_weight_access as _dense_weight_access,
)
from flagmega.codegen.triton.renderers.matmul.weight_access import (
    _k_major_n8_k16_k_contiguity as _k_major_n8_k16_k_contiguity,
)
from flagmega.codegen.triton.renderers.matmul.weight_access import (
    _verify_k_major_n8_k16_weight as _verify_k_major_n8_k16_weight,
)
from flagmega.errors import CodegenError, IRSchemaError
from flagmega.ir import DistributedType, DType, Placement, VectorType, is_fully_replicated, tensor_type
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.dim_expr import DimVar, ceil_div

_COREX_BF16_DOT_SHAPES = {(2048, 12288), (4096, 2048), (2048, 8192)}
_COREX_PACKED_PROJECTION_SHAPES = _COREX_BF16_DOT_SHAPES | {
    (8192, 256), (8192, 264), (256, 8192), (2048, 128), (2048, 512), (2048, 2048), (2048, 248320),
}
# Numerical A/B control for the x=1/b diagnostic. Set False to restore dot.
_COREX_PREFILL_ROW_GEMV_DIAGNOSTIC = True
_COREX_PREFILL_GEMV_SHAPES = frozenset({
    (2048, 12288), (4096, 2048), (2048, 8192), (256, 8192),
})
# Tunable M-tile for CoreX x=1/b dynamic prefill packed row-GEMV (1 disables M-tiling).
_COREX_PREFILL_GEMV_BM = 2
_COREX_ROUTER_TILES = 16


def _corex_prefill_gemv_bm(k, n, rows, tile_n):
    if (
        not _COREX_PREFILL_ROW_GEMV_DIAGNOSTIC
        or rows.is_fixed
        or rows.maximum is None
        or rows.maximum < 2
        or tile_n != 64
        or (k, n) not in _COREX_PREFILL_GEMV_SHAPES
    ):
        return 1
    bm = _COREX_PREFILL_GEMV_BM
    if type(bm) is not int or bm < 1:
        raise CodegenError("CoreX prefill row-GEMV M tile must be a positive integer.")
    return bm


def corex_router_recipe(source, weight, result, attrs, parameters):
    """Compute the independent GEMV tasks for a complete router."""
    if not all(corex_complete_view(value) for value in (source, weight, result)):
        return None
    source, weight, result = (value.tensor for value in (source, weight, result))
    if (source.rank != 2 or attrs.get("transpose_a") or attrs.get("transpose_b") is not True
            or attrs.get("post_ops") or attrs.get("pre_ops") or attrs.get("fused_reduce")
            or attrs.get("round_product")
            or tuple(attrs.get("lhs_axes", ())) or tuple(attrs.get("rhs_axes", ())) != (0,)
            or tuple(attrs.get("output_axes", ())) != (1, 1)
            or tuple(attrs.get("output_lanes", ())) != (2, 4)
            or parameters.get("tile_n") != 16 or parameters.get("block_k") != 128):
        return None
    rows = source.shape[0]
    if (not corex_token_rows(rows)
            or source != tensor_type(DType.BFLOAT16, (rows, 2048))
            or weight != tensor_type(VectorType(DType.BFLOAT16, (8,)), (32, 2048))
            or result != tensor_type(VectorType(DType.FLOAT32, (2, 4)), (rows, 32))):
        return None
    tasks = _COREX_ROUTER_TILES if rows.is_fixed else rows * _COREX_ROUTER_TILES
    return TaskLaunchRecipe(tasks, 1, "ordinary")


def corex_packed_projection_tiles(source, weight, result, tile_n):
    """Compute the launch domain of a complete packed projection."""
    owner = Placement((1,), "x", "b")
    if any(not isinstance(value, DistributedType) or value.placement != owner or not is_fully_replicated(value)
           for value in (source, weight, result)):
        return None
    source, weight, result = (value.tensor for value in (source, weight, result))
    if (any(value.rank != 2 for value in (source, weight, result))
            or source.dtype != DType.BFLOAT16
            or not isinstance(weight.dtype, VectorType)
            or weight.dtype.elem_type != DType.BFLOAT16 or weight.dtype.lanes != (8, 2, 8)):
        return None
    rows, k_dim = source.shape
    output_rows, n_dim = result.shape
    result_dtype = result.dtype
    lanes = result_dtype.lane_count if isinstance(result_dtype, VectorType) else 1
    dtype = result_dtype.elem_type if isinstance(result_dtype, VectorType) else result_dtype
    if (rows != output_rows or not k_dim.is_fixed or not n_dim.is_fixed
            or not (rows.value == 1 or isinstance(rows, DimVar) and rows.name == "tokens"
                    and rows.minimum is not None and rows.maximum is not None
                    and 1 <= rows.minimum <= rows.maximum <= 2048)):
        return None
    k, n = k_dim.fixed_value, n_dim.fixed_value * lanes
    if ((k, n) not in _COREX_PACKED_PROJECTION_SHAPES
            or tuple(axis.value for axis in weight.shape) != (k // 16, n // 8)
            or dtype != (DType.FLOAT32 if n == 248320 else DType.BFLOAT16)
            or n == 248320 and rows.value != 1):
        return None
    use_dot = (
        not rows.is_fixed and rows.maximum >= 32 and (k, n) in _COREX_BF16_DOT_SHAPES
        and not (_COREX_PREFILL_ROW_GEMV_DIAGNOSTIC and tile_n == 64)
    )
    bm = 32 if use_dot else _corex_prefill_gemv_bm(k, n, rows, tile_n)
    bn = 64 if use_dot else _bounded_vector_tile(tile_n, n, name="DenseMatMul output tile")
    n_tiles = (n + bn - 1) // bn
    work = n_tiles if rows.is_fixed else ceil_div(rows, bm) * n_tiles
    return TaskLaunchRecipe(work, 1, "ordinary"), bm, n_tiles


def _dense_matmul_core(raw) -> dict[str, object]:
    if raw["variant"] == "warp_gemv":
        return _warp_gemv_call(raw)
    if raw["variant"] == "split_wmma":
        return _split_wmma_call(raw)
    from flagmega.codegen.triton.layout.fusion import producer_post_program

    # A split carry is a different mathematical order, never an implementation
    # choice for relaxed or complete-K MMA semantics (including direct TIR).
    split_order = "split_k4_k32_mma_k16_pairtree"
    split_mode = raw.get("parameters", {}).get("accumulation_mode") == "split_k4_mma"
    if (
        split_mode
        or raw.get("semantic_attrs", {}).get("reduction_order") == split_order
        or raw.get("facts", {}).get("split_k4_ordered_mma_accumulation") is True
    ) and (
        not split_mode
        or raw.get("semantic_attrs", {}).get("reduction_order") != split_order
        or raw.get("variant") != "packed_tensor_descriptor_smem_pipeline_gemv"
        or raw.get("semantic_op") != "ftt.packed_matmul"
        or raw.get("facts", {}).get("split_k4_ordered_mma_accumulation") is not True
        or raw.get("facts", {}).get("ordered_mma_accumulation", False)
    ):
        raise CodegenError("Split-K4 descriptor MMA requires its exact semantic order, variant, and unique fact.")
    variant = str(raw["variant"])
    if variant == "split_n_gemv":
        return _split_n_gemv_call(raw)
    if "mma_rhs_load" in raw.get("parameters", {}) and variant != "packed_tensor_descriptor_smem_pipeline_gemv":
        raise CodegenError("Direct MMA RHS load requires the packed descriptor pipeline.")
    if (
        raw.get("semantic_attrs", {}).get("post_ops")
        and raw["semantic_attrs"].get("output_data_type") == "bfloat16"
        and variant not in {"packed_k_major_gemv", "packed_tensor_descriptor_smem_pipeline_gemv"}
    ):
        raise CodegenError(f"DenseMatMul variant {variant!r} has no BF16 projection widening epilogue.")
    if str(raw["variant"]) == "mma":
        return _dense_matmul_mma_call(raw)
    greedy_epilogue = raw["parameters"].get("epilogue") == "cast_logits_argmax"
    source = _buffer(raw, "inputs", "lhs")
    weight = _buffer_from_formals(raw, "inputs", ("rhs", "weight"))
    result = _buffer(raw, "outputs", "result_0" if greedy_epilogue else "result")
    source_abi = source["abi"]
    weight_abi = weight["abi"]
    result_abi = result["abi"]
    source_rows = _static_shape(source_abi, "local_capacity_shape")[:-1]
    if source_rows != _static_shape(result_abi, "local_capacity_shape")[:-1]:
        raise CodegenError("DenseMatMul lhs/result owner-local row domains must match.")
    local_m = prod(source_rows, start=1)
    row_coordinate = "dense_local_m" if local_m != 1 else None
    source_domain = _scalar_last_axis_domain(
        source_abi, "dense_local_k_offsets", owner="DenseMatMul lhs", row_coordinate=row_coordinate
    )
    result_domain = _scalar_last_axis_domain(
        result_abi, "dense_local_n_offsets", owner="DenseMatMul result", row_coordinate=row_coordinate
    )
    global_k = _scalar_logical_axis_extent(source_abi, -1)
    global_n = _scalar_logical_axis_extent(result_abi, -1)
    packed_layout = raw["parameters"].get("packed_layout")
    _validate_dense_weight_layout(raw, packed_layout, weight_abi, global_k, global_n)

    weight_pointer, weight_offset = _dense_weight_access(
        weight,
        packed_layout=None if packed_layout is None else str(packed_layout),
        transpose_b=bool(raw.get("semantic_attrs", {}).get("transpose_b", False)),
        local_n="dense_local_n_offsets[:, None]",
        local_k="dense_local_k_offsets[None, :]",
        global_n="dense_global_n[:, None]",
        global_k="dense_global_k[None, :]",
    )
    listenai_scalar_access = None
    if raw.get("platform") == "listenai" and variant == "gemv":
        scalar_source = _scalar_last_axis_domain(
            source_abi, "dense_local_k_scalar", owner="DenseMatMul lhs", row_coordinate=row_coordinate,
        )
        scalar_result = _scalar_last_axis_domain(
            result_abi, "dense_local_n_scalar", owner="DenseMatMul result", row_coordinate=row_coordinate,
        )
        _, scalar_weight_offset = _dense_weight_access(
            weight,
            packed_layout=None if packed_layout is None else str(packed_layout),
            transpose_b=bool(raw.get("semantic_attrs", {}).get("transpose_b", False)),
            local_n="dense_local_n_scalar",
            local_k="dense_local_k_scalar",
            global_n="dense_global_n_scalar",
            global_k="dense_global_k_scalar",
        )
        listenai_scalar_access = {
            "source_offset_scalar": scalar_source["offset"],
            "weight_offset_scalar": scalar_weight_offset,
            "result_offset_scalar": scalar_result["offset"],
            "global_n_scalar": scalar_result["global_scalar"],
            "global_k_scalar": scalar_source["global_scalar"],
        }
    helper_by_variant = {
        "gemv": "_flagmega_dense_matmul_gemv_accumulate",
        "tensor_descriptor_gemv": ("_flagmega_dense_matmul_tensor_descriptor_gemv_accumulate"),
        "tensor_descriptor_smem_pipeline_gemv": ("_flagmega_dense_matmul_tensor_descriptor_gemv_accumulate"),
        "tensor_descriptor_smem_pipeline_aux_gemv": ("_flagmega_dense_matmul_tensor_descriptor_gemv_accumulate"),
        "packed_k_major_gemv": ("_flagmega_dense_matmul_packed_k_major_gemv_accumulate"),
        "packed_k_major_mma": None,
        "packed_k_major_mma_accumulator": None,
        "packed_k_major_mma_prefetch": None,
        "packed_k_major_threaded_fma": None,
        "packed_tensor_descriptor_smem_pipeline_gemv": (
            "_flagmega_dense_matmul_packed_tensor_descriptor_smem_pipeline_accumulate"
        ),
        "split_k_gemv": "_flagmega_dense_matmul_split_k_gemv_accumulate",
        "split_k_packed_k_major_gemv": ("_flagmega_dense_matmul_split_k_packed_k_major_gemv_accumulate"),
        "split_k_n_packed_k_major_gemv": ("_flagmega_dense_matmul_split_k_n_packed_k_major_gemv_accumulate"),
    }
    reduction_tile = raw["parameters"]["split_k_block_k" if variant.startswith("split_k") else "block_k"]
    try:
        accumulate_helper = helper_by_variant[variant]
    except KeyError as error:
        raise CodegenError(f"TIR DenseMatMul variant {variant!r} has no local-shard template ABI.") from error
    block_k = _bounded_vector_tile(
        reduction_tile,
        source_domain["capacity"],
        name="DenseMatMul reduction tile",
    )
    tile_n = _bounded_vector_tile(
        raw["parameters"]["tile_n"],
        result_domain["capacity"],
        name="DenseMatMul output tile",
    )
    if variant in {"packed_k_major_mma", "packed_k_major_mma_prefetch", "packed_k_major_mma_accumulator"}:
        expected_output = {"float32", "bfloat16"} if variant == "packed_k_major_mma_accumulator" else {"bfloat16"}
        if (
            source_abi["scalar_dtype"] != "bfloat16"
            or weight_abi["scalar_dtype"] != "bfloat16"
            or result_abi["scalar_dtype"] not in expected_output
        ):
            raise CodegenError(f"Packed BF16 MMA requires BF16 operands and {expected_output} result.")
        if source_domain["capacity"] != global_k:
            raise CodegenError("Packed BF16 MMA requires the complete logical reduction on each owner.")
        # Tensor Core dimensions stay legal even for smaller owner tails.
        block_k = max(32, block_k)
        tile_n = max(16, tile_n)
    descriptor_requests, weight_pointer, descriptor_geometry = _dense_weight_descriptors(
        raw, variant, weight, weight_abi, weight_pointer, block_k, tile_n, global_k, global_n, packed_layout
    )

    result = {
        **(listenai_scalar_access or {}),
        **producer_post_program(
            raw, "dense_accumulator" if variant == "packed_tensor_descriptor_smem_pipeline_gemv" else "dense_result"
        ),
        "source": _pointer(source),
        "weight": weight_pointer,
        "result": _pointer(result),
        "local_k_capacity": source_domain["capacity"],
        "local_n_capacity": result_domain["capacity"],
        "local_m_capacity": local_m,
        **({"active_m": _active_prefix_size(result_abi, -1)} if result_abi.get("active_shape_data") else {}),
        "source_active": source_domain["active"],
        "source_owner_active": source_domain["owner_active"],
        "source_active_extent": source_domain["physical_active_extent"],
        "source_lane_count": source_domain["lane_count"],
        "source_owner_offset": source_domain["owner_base_offset"],
        "source_local_offset": source_domain["local_offset"],
        "result_active": result_domain["active"],
        "source_offset": source_domain["offset"],
        "result_offset": result_domain["offset"],
        "global_k": source_domain["global_scalar"],
        "global_n": result_domain["global_scalar"],
        "global_k_size": global_k,
        "global_n_size": global_n,
        "weight_offset": weight_offset,
        "weight_k_contiguity": (
            _k_major_n8_k16_k_contiguity(
                weight_abi,
                source_abi,
                local_k_capacity=source_domain["capacity"],
                block_k=block_k,
            )
            if packed_layout == "k_major_n8_k16"
            else 1
        ),
        "packed_layout": None if packed_layout is None else str(packed_layout),
        # weight_offset counts scalar elements, also for typed-vector storage.
        "weight_itemsize": (int(weight_abi["scalar_itemsize"]) if "scalar_itemsize" in weight_abi else None),
        "accumulate_helper": accumulate_helper,
        "block_k": block_k,
        "tile_n": tile_n,
        "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
        "host_tensor_descriptor_requests": descriptor_requests,
    }
    _configure_dense_variant(
        raw,
        variant,
        result,
        descriptor_requests,
        weight_abi,
        block_k,
        tile_n,
        global_k,
        local_m,
        source_abi,
        result_abi,
        source_domain,
        row_coordinate,
        descriptor_geometry,
        packed_layout,
    )

    _configure_dense_lhs_staging(raw, result)
    # Only the dynamic CoreX prompt path can use the 2-D tile. Decode uses
    # its existing GEMV, with the exact same packed weight allocation.
    if (
        raw.get("corex_dynamic") and variant == "packed_k_major_gemv"
        and not (_COREX_PREFILL_ROW_GEMV_DIAGNOSTIC and tile_n == 64 and "task_mapping" in raw["parameters"])
        and len(source_rows) == 1 and local_m >= 32 and result.get("active_m") == "dim_tokens"
        and (global_k, global_n) in _COREX_BF16_DOT_SHAPES
        and source_domain["capacity"] == global_k and result_domain["capacity"] >= 64
        and all(abi["scalar_dtype"] == "bfloat16" for abi in (source_abi, weight_abi, result_abi))
        and not (greedy_epilogue or result.get("fusion_post_lines") or descriptor_requests)
    ):
        result["corex_prefill_bf16"] = True
    if (raw.get("platform") == "iluvatar" and variant == "packed_k_major_gemv"
            and "task_mapping" in raw["parameters"]):
        _configure_corex_packed_launch(raw, result, source_abi, weight_abi, result_abi)
    if variant == "gemv" and "task_mapping" in raw["parameters"]:
        _configure_corex_router_launch(raw, result, source_abi, weight_abi, result_abi)
    if greedy_epilogue:
        _configure_projection_argmax(raw, result, source_abi, result_abi)
    return result


def _configure_corex_router_launch(raw, call, source, weight, result):
    parameters = raw["parameters"]
    operands = tuple(_tensor_type(abi) for abi in (source, weight, result))
    recipe = corex_router_recipe(*operands, raw["semantic_attrs"], parameters)
    if (raw.get("platform") != "iluvatar" or raw.get("semantic_op") != "math.vectorized_matmul"
            or parameters.get("epilogue", "none") != "none" or call["packed_layout"] is not None
            or call["fusion_post_lines"] or call["host_tensor_descriptor_requests"]
            or recipe is None or parameters["task_mapping"] != recipe.to_data()):
        raise CodegenError("CoreX router tiles require the complete ordinary router task mapping.")
    for abi, operand in zip((source, weight, result), operands, strict=True):
        tensor = operand.tensor
        shape = tuple(axis.maximum for axis in tensor.shape)
        dtype = tensor.dtype
        lanes = dtype.lanes if isinstance(dtype, VectorType) else ()
        scalar_dtype = dtype.elem_type if lanes else dtype
        lane_count = prod(lanes)
        if (tuple(abi["local_capacity_shape"]) != shape or tuple(abi["logical_shape"]) != shape
                or abi["scalar_dtype"] != scalar_dtype.value
                or tuple(abi["scalar_lane_shape"]) != lanes or abi["scalar_lane_count"] != lane_count
                or tuple(abi["scalar_storage_strides"]) != (shape[1] * lane_count, lane_count)
                or tuple(abi["storage_coordinate_expressions"]) != ("local_coord_0", "local_coord_1")):
            raise CodegenError("CoreX router tiles require complete dense physical views.")
    if (call["local_k_capacity"] != 2048 or call["local_n_capacity"] != 256
            or call["local_m_capacity"] != 1 and call.get("active_m") != "dim_tokens"):
        raise CodegenError("CoreX router tiles require complete dense token rows.")
    call.update(
        corex_projection_n_tiles=_COREX_ROUTER_TILES,
        task_launch_recipe=recipe.to_data(),
        requires_task_launch=True,
    )


def _configure_corex_packed_launch(raw, call, source, weight, result):
    tiles = corex_packed_projection_tiles(
        _tensor_type(source), _tensor_type(weight), _tensor_type(result), call["tile_n"],
    )
    if (raw.get("platform") != "iluvatar" or raw.get("semantic_op") != "ftt.packed_matmul"
            or raw["parameters"].get("packed_layout") != "k_major_n8_k16"
            or raw["parameters"].get("epilogue", "none") != "none"
            or raw["semantic_attrs"].get("fused_reduce") or raw["semantic_attrs"].get("post_ops")
            or call.get("fusion_post_lines") or call["host_tensor_descriptor_requests"]
            or tiles is None):
        raise CodegenError("CoreX packed projection tasks require complete, unfused BF16 projections.")
    recipe, bm, n_tiles = tiles
    mapping = raw["parameters"].get("task_mapping")
    try:
        selected_recipe = TaskLaunchRecipe.from_data(mapping)
    except IRSchemaError as error:
        raise CodegenError("CoreX packed projection tasks require a valid ordinary task mapping.") from error
    prefill_bf16 = bool(call.get("corex_prefill_bf16"))
    use_gemv_m_tiled = (
        not prefill_bf16
        and bm > 1
        and _COREX_PREFILL_ROW_GEMV_DIAGNOSTIC
        and call["tile_n"] == 64
        and (call["global_k_size"], call["global_n_size"]) in _COREX_PREFILL_GEMV_SHAPES
        and bool(raw.get("corex_dynamic"))
        and call.get("active_m") == "dim_tokens"
        and call["local_m_capacity"] >= 2
        and all(abi["scalar_dtype"] == "bfloat16" for abi in (source, weight, result))
    )
    if (
        selected_recipe != recipe
        or (prefill_bf16 and (bm != 32 or (_COREX_PREFILL_ROW_GEMV_DIAGNOSTIC and call["tile_n"] == 64)))
        or (not prefill_bf16 and bm > 1 and not use_gemv_m_tiled)
        or (call["local_m_capacity"] != 1 and call.get("active_m") != "dim_tokens")
        or call["local_k_capacity"] != call["global_k_size"]
        or call["local_n_capacity"] != call["global_n_size"]
        or any(
            tuple(abi["storage_coordinate_expressions"]) != ("local_coord_0", "local_coord_1")
            or tuple(abi["scalar_storage_strides"]) != (
                abi["local_capacity_shape"][1] * abi["scalar_lane_count"], abi["scalar_lane_count"]
            )
            for abi in (source, weight, result)
        )
    ):
        raise CodegenError("CoreX packed projection tasks require dense CHIP-local rows and matching tile geometry.")
    if use_gemv_m_tiled:
        if (
            any(
                tuple(abi["logical_coordinate_expressions"]) != ("local_coord_0", "local_coord_1")
                for abi in (source, weight, result)
            )
            or any(
                "dense_local_m" in str(call[key])
                for key in ("global_n", "global_k", "weight_offset")
            )
        ):
            raise CodegenError("CoreX M-tiled packed GEMV requires row-independent weight and feature coordinates.")
        rows = []
        for row in range(bm):
            coordinate = f"dense_local_m_{row}"
            row_source = _scalar_last_axis_domain(
                source, "dense_local_k_offsets", owner="DenseMatMul lhs", row_coordinate=coordinate,
            )
            row_result = _scalar_last_axis_domain(
                result, "dense_local_n_offsets", owner="DenseMatMul result", row_coordinate=coordinate,
            )
            rows.append({
                "index": row,
                "source_offset": row_source["offset"],
                "source_active": row_source["active"],
                "result_offset": row_result["offset"],
                "result_active": row_result["active"],
            })
        call["corex_prefill_gemv_bm"] = bm
        call["corex_prefill_gemv_rows"] = tuple(rows)
    call.update(
        corex_projection_n_tiles=n_tiles,
        task_launch_recipe=recipe.to_data(),
        requires_task_launch=True,
    )


def _configure_dense_variant(
    raw,
    variant,
    result,
    descriptor_requests,
    weight_abi,
    block_k,
    tile_n,
    global_k,
    local_m,
    source_abi,
    result_abi,
    source_domain,
    row_coordinate,
    descriptor_geometry,
    packed_layout,
):
    if variant == "packed_k_major_mma_accumulator":
        splits = raw["parameters"].get("accumulation_splits", 1)
        if (
            type(splits) is not int
            or splits <= 0
            or splits & (splits - 1)
            or (splits > 1 and global_k % (splits * block_k))
        ):
            raise CodegenError("MMA accumulator splits require a positive power of two and complete K tiles.")
        load_layout = raw["parameters"].get("weight_load_layout", "mma")
        if load_layout not in ("mma", "coalesced"):
            raise CodegenError("MMA accumulator weight_load_layout must be 'mma' or 'coalesced'.")
        result.update(
            accumulation_splits=splits, partition_k=global_k // splits, coalesced_weight_load=load_layout == "coalesced"
        )
    if variant == "packed_k_major_mma_prefetch":
        from flagmega.codegen.triton.renderers.matmul.dense_matmul import mma_prefetch_context

        result.update(mma_prefetch_context(raw["parameters"], result))
    if variant == "packed_k_major_threaded_fma":
        dot_lanes = int(raw["parameters"]["dot_lanes"])
        values_per_lane = int(raw["parameters"]["values_per_lane"])
        if (
            source_abi["scalar_dtype"] != "bfloat16"
            or weight_abi["scalar_dtype"] != "bfloat16"
            or result_abi["scalar_dtype"] != "float32"
            or source_domain["capacity"] != global_k
            or dot_lanes < 32
            or dot_lanes & (dot_lanes - 1)
            or values_per_lane <= 0
            or block_k != dot_lanes * values_per_lane
            or global_k % block_k
        ):
            raise CodegenError("Threaded FMA requires BF16 operands, FP32 output and complete reduction chunks.")
        result.update(dot_lanes=dot_lanes, dot_warps=dot_lanes // 32, values_per_lane=values_per_lane)
        load_layout = raw["parameters"].get("weight_load_layout", "scalar")
        if load_layout not in ("scalar", "register8"):
            raise CodegenError("Threaded FMA weight_load_layout must be scalar or register8.")
        if load_layout == "register8" and (dot_lanes != 128 or values_per_lane != 8):
            raise CodegenError("Register8 FMA requires 128 lanes with eight ordered values per lane.")
        result["threaded_register8"] = load_layout == "register8"
        subtile = raw["parameters"].get("scalar_store_subtile_n", tile_n)
        if type(subtile) is not int or subtile <= 0 or subtile > tile_n or tile_n % subtile:
            raise CodegenError("Threaded FMA scalar store subtile must divide the logical vector tile.")
        if subtile != tile_n and load_layout != "register8":
            raise CodegenError("Threaded FMA subvector cooperation requires register8 loads.")
        result.update(threaded_work_n=subtile, threaded_subtasks=tile_n // subtile)

    if descriptor_requests:
        descriptor_kind, packed_descriptor, descriptor_block_shape = descriptor_geometry
        descriptor_n_offset = _scalar_last_axis_domain(
            result_abi,
            "dense_local_n_start",
            owner="DenseMatMul descriptor result",
            row_coordinate=row_coordinate,
        )["global_scalar"]
        descriptor_k_offset = _scalar_last_axis_domain(
            source_abi,
            "dense_local_k_start",
            owner="DenseMatMul descriptor lhs",
            row_coordinate=row_coordinate,
        )["global_scalar"]
        result.update(
            {
                "weight_descriptor": "weight_descriptor",
                "descriptor_kind": descriptor_kind,
                "descriptor_n_offset": (
                    "tl.full((), (dense_local_n_start), tl.int32)"
                    if descriptor_kind == "table"
                    else f"tl.full((), ({descriptor_n_offset}), tl.int32)"
                ),
                "descriptor_k_offset": (
                    "tl.full((), (dense_local_k_start), tl.int32)"
                    if descriptor_kind == "table"
                    else f"tl.full((), ({descriptor_k_offset}), tl.int32)"
                ),
                "transpose_b": bool(raw.get("semantic_attrs", {}).get("transpose_b", False)),
            }
        )
        if packed_descriptor:
            packed_k_offset = "dense_local_k_start" if descriptor_kind == "table" else descriptor_k_offset
            packed_n_offset = "dense_local_n_start" if descriptor_kind == "table" else descriptor_n_offset
            result.update(
                {
                    "descriptor_offsets": (
                        f"tl.full((), (({packed_k_offset}) // 16), tl.int32)",
                        f"tl.full((), (({packed_n_offset}) // 8), tl.int32)",
                        "tl.full((), 0, tl.int32)",
                        "tl.full((), 0, tl.int32)",
                    ),
                    "descriptor_block_shape": descriptor_block_shape,
                }
            )
    _configure_dense_shared_pipeline(raw, variant, result, source_abi, weight_abi, block_k, tile_n, packed_layout)


def _configure_dense_shared_pipeline(raw, variant, result, source_abi, weight_abi, block_k, tile_n, packed_layout):
    if variant in {
        "tensor_descriptor_smem_pipeline_gemv",
        "tensor_descriptor_smem_pipeline_aux_gemv",
        "packed_tensor_descriptor_smem_pipeline_gemv",
    }:
        pipeline = raw.get("transfer_pipeline")
        workspaces = raw.get("shared_workspaces")
        if not isinstance(pipeline, Mapping) or not isinstance(workspaces, (tuple, list)):
            raise CodegenError(
                "Shared-pipeline DenseMatMul requires typed transfer-pipeline and Shared workspace ABI metadata."
            )
        result["pipeline_contract"] = dict(pipeline)
        result["shared_workspaces"] = tuple(workspaces)
        result["num_stages"] = int(raw["parameters"]["num_stages"])
        result["producer_warps"] = int(raw["parameters"]["producer_warps"])
        result["producer_registers"] = int(raw["parameters"]["producer_registers"])
        if variant == "packed_tensor_descriptor_smem_pipeline_gemv":
            parameters = raw["parameters"]
            accumulation_mode = parameters.get("accumulation_mode", "simt")
            if accumulation_mode not in {"simt", "ordered_mma", "split_k4_mma"}:
                raise CodegenError("Packed descriptor accumulation must be simt, ordered_mma, or split_k4_mma.")
            mma_block_k = parameters.get("mma_block_k", 128)
            if accumulation_mode == "split_k4_mma" and (
                type(mma_block_k) is not int
                or mma_block_k != 128
                or type(parameters.get("accumulation_splits", 1)) is not int
                or parameters.get("accumulation_splits", 1) != 1
                or block_k != 1024
                or tile_n != 16
                or parameters.get("block_k") != 1024
                or parameters.get("tile_n") != 16
                or result["local_k_capacity"] != 6144
                or int(parameters["consumer_warps"]) != 8
                or int(parameters["worker_width"]) != 32
                or pipeline.get("capacity") != 4
                or parameters.get("lhs_stage_extent") != 8192
                or parameters.get("lhs_copy_tile") != 1024
                or parameters.get("lhs_copy_kind") != "async"
                or "mma_rhs_load" in parameters
                or source_abi["scalar_dtype"] != "bfloat16"
                or weight_abi["scalar_dtype"] != "bfloat16"
                or int(source_abi.get("scalar_lane_count", 1)) != 1
                or packed_layout != "k_major_n8_k16"
            ):
                raise CodegenError(
                    "Split-K4 descriptor MMA requires the fixed BF16 K6144/K128/N16, eight-warp, four-slot staged-LHS "
                    "contract."
                )
            if accumulation_mode == "ordered_mma" and (
                type(mma_block_k) is not int
                or mma_block_k < 16
                or mma_block_k % 16
                or block_k % mma_block_k
                or tile_n % 8
                or source_abi["scalar_dtype"] != "bfloat16"
            ):
                raise CodegenError("Ordered descriptor MMA requires complete BF16 K16/N8 tiles.")
            result.update(accumulation_mode=accumulation_mode, mma_block_k=mma_block_k)
            if "mma_rhs_load" in parameters:
                if (
                    parameters["mma_rhs_load"] != "direct_dot"
                    or accumulation_mode != "ordered_mma"
                    or source_abi["scalar_dtype"] != "bfloat16"
                    or weight_abi["scalar_dtype"] != "bfloat16"
                    or packed_layout != "k_major_n8_k16"
                ):
                    raise CodegenError("MMA RHS load must be direct_dot with ordered BF16 packed descriptor tiles.")
                result["mma_rhs_load"] = "direct_dot"
            reduction_group = int(parameters["reduction_group"])
            consumer_warps = int(parameters["consumer_warps"])
            worker_width = int(parameters["worker_width"])
            if (
                reduction_group <= 0
                or reduction_group & (reduction_group - 1)
                or block_k % reduction_group
                or consumer_warps <= 0
                or tile_n % consumer_warps
            ):
                raise CodegenError("Packed descriptor DenseMatMul has an invalid reduction/consumer partition.")
            threads_per_warp_n = tile_n // consumer_warps
            if threads_per_warp_n <= 0 or worker_width % threads_per_warp_n:
                raise CodegenError("Packed descriptor DenseMatMul cannot partition a warp across its output tile.")
            threads_per_warp_k = worker_width // threads_per_warp_n
            if reduction_group % threads_per_warp_k:
                raise CodegenError(
                    "Packed descriptor DenseMatMul reduction group cannot be partitioned exactly across a warp."
                )
            reduction_groups = block_k // reduction_group
            reduction_unroll = parameters.get("reduction_unroll", reduction_groups)
            if (
                not isinstance(reduction_unroll, int)
                or isinstance(reduction_unroll, bool)
                or reduction_unroll <= 0
                or reduction_groups % reduction_unroll
            ):
                raise CodegenError("Packed descriptor DenseMatMul reduction unroll must divide its stage group count.")
            result.update(
                {
                    "reduction_group": reduction_group,
                    "reduction_groups_per_stage": reduction_groups,
                    "reduction_unroll": reduction_unroll,
                    "consumer_size_per_thread": (
                        1,
                        reduction_group // threads_per_warp_k,
                    ),
                    "consumer_threads_per_warp": (
                        threads_per_warp_n,
                        threads_per_warp_k,
                    ),
                    "consumer_warps_per_cta": (consumer_warps, 1),
                    "consumer_warps": consumer_warps,
                    "worker_width": worker_width,
                }
            )


def _dense_weight_descriptors(
    raw, variant, weight, weight_abi, weight_pointer, block_k, tile_n, global_k, global_n, packed_layout
):
    descriptor_requests = ()
    geometry = None
    descriptor_variants = {
        "tensor_descriptor_gemv",
        "tensor_descriptor_smem_pipeline_gemv",
        "tensor_descriptor_smem_pipeline_aux_gemv",
        "packed_tensor_descriptor_smem_pipeline_gemv",
    }
    if variant in descriptor_variants:
        descriptor_kind = str(raw["parameters"].get("descriptor_kind", "single"))
        # A descriptor table names one resident owner component per entry, so it
        # describes the local shape of whatever storage the weight has. A single
        # map spans the canonical tensor and therefore needs canonical storage.
        chip_local_table = descriptor_kind == "table" and str(weight_abi.get("storage_kind")) in {
            "compact_per_chip",
            "compact_per_owner",
        }
        if not chip_local_table and str(weight_abi.get("coordinate_space")) != "canonical_global":
            raise CodegenError("Tensor-descriptor DenseMatMul requires canonical-global RHS storage.")
        weight_shape = _static_shape(
            weight_abi,
            "local_capacity_shape" if chip_local_table else "logical_shape",
        )
        weight_strides = _static_shape(weight_abi, "scalar_storage_strides")
        transpose_b = bool(raw.get("semantic_attrs", {}).get("transpose_b", False))
        packed_descriptor = variant == "packed_tensor_descriptor_smem_pipeline_gemv"
        if packed_descriptor:
            if packed_layout != "k_major_n8_k16":
                raise CodegenError("Packed tensor-descriptor DenseMatMul requires k_major_n8_k16 RHS storage.")
            if tuple(weight_abi.get("scalar_lane_shape", ())) != (8, 2, 8):
                raise CodegenError(
                    "Packed tensor-descriptor DenseMatMul requires typed VectorType(N8,KPack2,KVector8) storage."
                )
            expected_strides = (weight_shape[1] * 128, 128)
            if len(weight_shape) != 2 or weight_strides != expected_strides:
                raise CodegenError(
                    "Packed tensor-descriptor DenseMatMul requires a contiguous [K/16,N/8] vector backing."
                )
            if tile_n % 8 or block_k % 16:
                raise CodegenError("Packed tensor-descriptor DenseMatMul tile does not preserve its N8/K16 atoms.")
            # Preserve the vector backing byte order while exposing a
            # 128-byte contiguous TMA axis, matching [N, KPack, KVector]
            # flattened as [KPack, N*KVector].
            descriptor_shape = (*weight_shape, 2, 64)
            descriptor_strides = (*weight_strides, 64, 1)
            descriptor_block_shape = (block_k // 16, tile_n // 8, 2, 64)
        else:
            if packed_layout is not None:
                raise CodegenError("Logical tensor-descriptor DenseMatMul requires an unpacked RHS.")
            if int(weight_abi.get("scalar_lane_count", 1)) != 1:
                raise CodegenError("Logical tensor-descriptor DenseMatMul requires a scalar RHS dtype.")
            if weight_strides[-1] != 1:
                raise CodegenError("Logical tensor-descriptor DenseMatMul requires a contiguous RHS inner axis.")
            if (
                variant
                in {
                    "tensor_descriptor_smem_pipeline_gemv",
                    "tensor_descriptor_smem_pipeline_aux_gemv",
                }
                and not transpose_b
            ):
                raise CodegenError(
                    "Tensor-descriptor Shared pipeline DenseMatMul requires "
                    "transpose_b=True so each TMA tile is contiguous N x K."
                )
            descriptor_shape = weight_shape
            descriptor_strides = weight_strides
            descriptor_block_shape = (tile_n, block_k) if transpose_b else (block_k, tile_n)
        descriptor_offset_bytes = (
            int(weight_abi["pool_byte_offset"]) if str(weight_abi.get("storage")) in {"rdata", "workspace"} else 0
        )
        if descriptor_kind == "table":
            if not packed_descriptor:
                raise CodegenError("DenseMatMul tensor-map tables currently require packed RHS storage.")
            descriptor_requests = (
                packed_distributed_tensor_map_table_request(
                    weight_abi,
                    parameter="weight_descriptor",
                    source=str(weight["runtime_argument"]),
                    offset_bytes=descriptor_offset_bytes,
                    descriptor_shape=descriptor_shape,
                    descriptor_strides=descriptor_strides,
                    block_shape=descriptor_block_shape,
                ),
            )
        elif descriptor_kind == "single":
            descriptor_requests = (
                {
                    "parameter": "weight_descriptor",
                    "source": str(weight["runtime_argument"]),
                    "kind": "single",
                    "offset_bytes": descriptor_offset_bytes,
                    "dtype": str(weight_abi["scalar_dtype"]),
                    "shape": descriptor_shape,
                    "strides": descriptor_strides,
                    "block_shape": descriptor_block_shape,
                    "source_shape_axes": tuple(() for _ in descriptor_shape),
                    "padding": "zero",
                },
            )
        else:
            raise CodegenError(f"DenseMatMul has unsupported descriptor kind {descriptor_kind!r}.")
        geometry = descriptor_kind, packed_descriptor, descriptor_block_shape
    return descriptor_requests, weight_pointer, geometry


def _validate_dense_weight_layout(raw, packed_layout, weight_abi, global_k, global_n):
    if packed_layout is not None:
        if str(packed_layout) != "k_major_n8_k16":
            raise CodegenError(f"TIR DenseMatMul has unsupported packed layout {packed_layout!r}.")
        _verify_k_major_n8_k16_weight(weight_abi, global_n, global_k)
    else:
        weight_shape = _static_shape(weight_abi, "logical_shape")
        if len(weight_shape) != 2:
            raise CodegenError("TIR DenseMatMul logical RHS must be rank two.")
        attrs = raw.get("semantic_attrs", {})
        transpose_b = bool(attrs.get("transpose_b", False))
        # A VectorizedMatMul RHS is the zero-copy N-major lane view of the
        # logical weight: its ABI keeps the packed extents plus the lane
        # count of the packed axis, which is axis zero under transpose_b and
        # axis one otherwise.
        weight_lanes = int(weight_abi.get("scalar_lane_count", 1))
        if weight_lanes != 1:
            if str(raw.get("semantic_op", "")) != "math.vectorized_matmul":
                raise CodegenError(
                    "A typed-vector DenseMatMul RHS requires the semantic math.vectorized_matmul contract."
                )
            rhs_axes = tuple(int(axis) for axis in attrs.get("rhs_axes", ()))
            n_axis = 0 if transpose_b else 1
            if rhs_axes != (n_axis,) or len(weight_abi.get("scalar_lane_shape", ())) != 1:
                raise CodegenError("TIR DenseMatMul generic vector RHS must pack only its logical N axis.")
            packed_n = weight_shape[0] if transpose_b else weight_shape[1]
            if global_n != packed_n * weight_lanes:
                raise CodegenError(
                    "TIR DenseMatMul RHS shape disagrees with its logical MxK @ KxN "
                    f"contract: {weight_shape} (lanes {weight_lanes}) != N {global_n}, K {global_k}."
                )
        else:
            expected = (global_n, global_k) if transpose_b else (global_k, global_n)
            if weight_shape != expected:
                raise CodegenError(
                    "TIR DenseMatMul RHS shape disagrees with its logical MxK @ KxN "
                    f"contract: {weight_shape} != {expected}."
                )


def _configure_projection_argmax(raw, call, source_abi, logits_abi):
    if (
        raw["variant"] != "packed_tensor_descriptor_smem_pipeline_gemv"
        or call.get("lhs_stage_extent") != call["local_k_capacity"]
        or call["local_m_capacity"] != 1
        or logits_abi["scalar_dtype"] != "float32"
    ):
        raise CodegenError("Packed projection argmax requires FP32 logits and one fully staged BF16 row.")
    attrs = raw["semantic_attrs"]
    token = _buffer(raw, "outputs", "result_1")
    partial_max = _buffer(raw, "workspaces", "partial_max")
    partial_index = _buffer(raw, "workspaces", "partial_index")
    scratch_shape = _static_shape(partial_max["abi"], "logical_shape")
    owners = scratch_shape[-1]
    if (
        scratch_shape != (1, owners)
        or _static_shape(partial_index["abi"], "logical_shape") != scratch_shape
        or owners != logits_abi["placement_owner_count"]
        or token["abi"]["scalar_dtype"] != "int32"
        or _static_shape(token["abi"], "logical_shape") != (1,)
    ):
        raise CodegenError("Packed projection argmax requires one maximum and index per mesh owner.")
    call["greedy_epilogue"] = {
        "round_logits": attrs["round_logits"],
        "owners": owners,
        "partial_max": _pointer(partial_max),
        "partial_index": _pointer(partial_index),
        "token": _pointer(token),
        "token_offset": emit_local_scalar_offset(token["abi"], ("0",)),
    }

    norm = attrs["norm"]
    if not norm:
        return
    extent = call["lhs_stage_extent"]
    domain = _scalar_last_axis_domain(source_abi, "norm_k", owner="Packed projection RMS input")
    stage = {**norm, "source_offset": domain["offset"], "extent": extent}
    for role in ("scale", "bias") if norm.get("has_bias") else ("scale",):
        binding = _buffer(raw, "inputs", role)
        affine = _scalar_last_axis_domain(binding["abi"], "norm_k", owner=f"Packed projection RMS {role}")
        if affine["capacity"] != extent:
            raise CodegenError(f"Packed projection RMS {role} must cover the staged row.")
        stage[role] = _pointer(binding)
        stage[f"{role}_offset"] = affine["offset"]
    if norm["kind"] == "partial":
        partial = _buffer(raw, "inputs", "partial_stats")
        abi = partial["abi"]
        if (
            abi["scalar_dtype"] != "float32"
            or abi["storage_kind"] != "compact_per_owner"
            or abi["placement_owner_count"] != owners
            or _static_shape(abi, "local_capacity_shape") != (1, 1, 1)
        ):
            raise CodegenError("Packed projection RMS requires one compact FP32 statistic per mesh owner.")
        axes = tuple(abi["distributed_type"]["partial"]["axes"])
        stage.update(
            partial_stats=emit_storage_pointer(abi, str(partial["runtime_argument"])),
            partial_owner=_partial_group_owner_expression_for_axes(abi, axes, "norm_owner"),
            partial_offset=emit_local_scalar_offset(abi, ("0", "0", "0")),
            partial_stride=abi["component_stride_scalar_elements"],
            owners=owners,
        )
    call["projection_norm_stage"] = stage
