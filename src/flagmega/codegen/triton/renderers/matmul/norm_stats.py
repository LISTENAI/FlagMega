# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Norm stats."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_local_scalar_offset,
)
from flagmega.codegen.triton.renderers.common import (
    _buffer,
    _parameter,
    _pointer,
    _scalar_last_axis_domain,
    _static_shape,
    _triton_dtype,
    _unflattened_coordinates,
)
from flagmega.codegen.triton.renderers.distributed.boxing import _canonical_writer_active
from flagmega.codegen.triton.renderers.matmul.dense import (
    _dense_matmul_core as _dense_matmul_core,
)
from flagmega.errors import CodegenError


def _dense_matmul_norm_stats_call(raw) -> dict[str, object]:
    """Encode the packed projection epilogue as an explicit two-result ABI."""

    variant = str(raw.get("variant", ""))
    base_variants = {
        "packed_k_major_gemv_norm_stats": "packed_k_major_gemv",
        "packed_k_major_mma_norm_stats": "packed_k_major_mma_accumulator",
        "packed_tensor_descriptor_smem_pipeline_gemv_norm_stats": (
            "packed_tensor_descriptor_smem_pipeline_gemv"
        ),
    }
    try:
        base_variant = base_variants[variant]
    except KeyError as error:
        raise CodegenError(
            f"TIR MatMulNormStats has no dense_matmul renderer for {variant!r}."
        ) from error
    attrs = raw.get("semantic_attrs", {})
    if (
        not isinstance(attrs, Mapping)
        or attrs.get("rhs_layout") != "k_major"
        or bool(attrs.get("transpose_a", False))
        or bool(attrs.get("transpose_b", False))
        or bool(attrs.get("use_mean", False))
    ):
        raise CodegenError(
            "Packed MatMulNormStats requires K-major RHS, fixed transpose "
            "semantics, and RMS statistics."
        )
    result_parameter = _parameter(raw, "outputs", "result_0")
    base_raw = {
        **dict(raw),
        "semantic_op": "ftt.packed_matmul",
        "variant": base_variant,
        "outputs": ({**dict(result_parameter), "formal": "result"},),
        "parameters": {
            **dict(raw["parameters"]),
            "variant": base_variant,
        },
    }
    result = _dense_matmul_core(base_raw)
    residual = _buffer(raw, "inputs", "addend")
    value = _buffer(raw, "outputs", "result_0")
    stats = _buffer(raw, "outputs", "result_1")
    residual_abi = residual["abi"]
    value_abi = value["abi"]
    stats_abi = stats["abi"]
    if (
        _static_shape(residual_abi, "logical_shape")
        != _static_shape(value_abi, "logical_shape")
        or tuple(residual_abi.get("scalar_lane_shape", ()))
        != tuple(value_abi.get("scalar_lane_shape", ()))
        or str(residual_abi.get("scalar_dtype")) not in {"bfloat16", "float32"}
        or str(value_abi.get("scalar_dtype")) != str(residual_abi.get("scalar_dtype"))
    ):
        raise CodegenError(
            "Packed MatMulNormStats residual and value must have one identical "
            "BF16 or F32 vector ABI."
        )
    value_shape = _static_shape(value_abi, "logical_shape")
    value_lane_count = int(value_abi.get("scalar_lane_count", 1))
    value_scalar_strides = _static_shape(
        value_abi, "scalar_storage_strides"
    )
    if not value_scalar_strides or value_scalar_strides[-1] != value_lane_count:
        raise CodegenError(
            "Packed MatMulNormStats statistics reduction requires a contiguous "
            "result backing."
        )
    # M>1 (prefill) iterates the matmul's own row loop (dense_local_m); each row
    # addresses its residual slice and writes its own statistic. The statistics
    # are one-per-OWNER-LOCAL row, so they must match the matmul's local row
    # count (not the logical M, which can be larger when rows are sharded).
    local_m = int(result.get("local_m_capacity", 1))
    stats_shape = _static_shape(stats_abi, "local_capacity_shape")
    if (
        int(stats_abi.get("scalar_lane_count", 1)) != 1
        or prod(stats_shape, start=1) != local_m
        or str(stats_abi.get("scalar_dtype")) != "float32"
    ):
        raise CodegenError(
            "Packed MatMulNormStats requires one scalar F32 statistic per "
            "owner-local result row."
        )
    row_coordinate = "dense_local_m" if local_m != 1 else None
    residual_domain = _scalar_last_axis_domain(
        residual_abi,
        "dense_local_n_offsets",
        owner="MatMulNormStats residual",
        row_coordinate=row_coordinate,
    )
    stats_coordinates = (
        _unflattened_coordinates(stats_shape, "dense_local_m")
        if local_m != 1
        else ("0",) * len(stats_shape)
    )
    result.update({
        "residual": _pointer(residual),
        # Projection precision belongs to the matmul, not the epilogue ABI.
        # Missing attributes retain the BF16 contract of old checkpoints.
        "projection_type": _triton_dtype(str(attrs.get("output_data_type", "bfloat16"))),
        "addend_cast_types": tuple(_triton_dtype(dtype) for dtype in attrs.get("addend_cast_dtypes", ())),
        "residual_offset": residual_domain["offset"],
        "stats": _pointer(stats),
        "stats_offset": emit_local_scalar_offset(stats_abi, stats_coordinates),
        "result_writer_active": _canonical_writer_active(value_abi),
        "stats_writer_active": _canonical_writer_active(stats_abi),
    })
    if variant == "packed_k_major_mma_norm_stats":
        if len(stats_shape) != len(value_shape) + 1 or stats_shape[0] != 1 or stats_shape[-1] != 1:
            raise CodegenError("Ordered MatMulNormStats requires one RMS component per local row.")
        coordinates = ("0", *_unflattened_coordinates(stats_shape[1:-1], "dense_local_m"), "0")
        result["stats_offset"] = emit_local_scalar_offset(stats_abi, coordinates)
        result["stats_writer_active"] = (result["stats_writer_active"] + " & " + " & ".join(
            f"(({coordinate}) < ({emit_active_extent(stats_abi, axis)}))"
            for axis, coordinate in enumerate(coordinates)))
        return result
    if variant == "packed_k_major_gemv_norm_stats":
        # This fused variant owns a variant-local helper in its template.
        # Do not retain the helper symbol inherited from the unfused base
        # encoder: the package renderer is free to omit that base template.
        result["accumulate_helper"] = (
            "_flagmega_dense_matmul_packed_k_major_gemv_norm_stats_accumulate"
        )
        return result

    if str(value_abi.get("coordinate_space")) not in {
        "canonical_global",
        "local",
        "parent_shard_local",
    }:
        raise CodegenError(
            "Packed descriptor MatMulNormStats has an unsupported result "
            "coordinate space."
        )
    stats_distributed = stats_abi.get("distributed_type")
    stats_partial = (
        stats_distributed.get("partial")
        if isinstance(stats_distributed, Mapping)
        else None
    )
    placement = (
        stats_distributed.get("placement")
        if isinstance(stats_distributed, Mapping)
        else None
    )
    hierarchy = (
        tuple(int(value) for value in placement.get("hierarchy", ()))
        if isinstance(placement, Mapping)
        else ()
    )
    if (
        str(stats_abi.get("storage_kind")) != "compact_per_owner"
        or str(stats_abi.get("coordinate_space")) != "local"
        or not isinstance(stats_partial, Mapping)
        or str(stats_partial.get("reduce_op")) != "sum"
        or tuple(int(value) for value in stats_partial.get("axes", ()))
        != tuple(range(len(hierarchy)))
    ):
        raise CodegenError(
            "Packed MatMulNormStats requires one compact Sum-partial "
            "statistics component per placement owner."
        )
    owner_count = int(raw["parameters"].get("owner_count", 0))
    tile_n = int(result["tile_n"])
    global_n = int(result["global_n_size"])
    if (
        owner_count <= 0
        or global_n % (owner_count * tile_n)
        or owner_count != int(value_abi.get("owner_count", 0))
    ):
        raise CodegenError(
            "Packed MatMulNormStats output cannot be partitioned into equal "
            "full N tiles across its owners."
        )
    result.update({
        "owner_count": owner_count,
        "tiles_per_owner": global_n // (owner_count * tile_n),
        "retain_activations": raw["parameters"].get("retain_activations", False),
    })
    local_k = result["local_k_capacity"]
    if local_k % result["block_k"] == 0:
        static_extent = str(local_k // result["source_lane_count"])
        if result["source_active_extent"] == static_extent:
            result["source_active"] = result["source_owner_active"]
    return result


def _dense_matmul_call(raw) -> dict[str, object]:
    if raw["variant"] != "warp_gemv" and raw.get("semantic_op") == "ftt.matmul_norm_stats":
        return _dense_matmul_norm_stats_call(raw)
    return _dense_matmul_core(raw)
