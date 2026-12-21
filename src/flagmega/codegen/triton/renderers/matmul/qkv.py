# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qkv."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.codegen.triton.descriptors.tensor_descriptor_planner import packed_owner_prefix_tensor_map_table_request
from flagmega.codegen.triton.layout.physical_access import emit_active_extent, emit_storage_pointer
from flagmega.codegen.triton.renderers.common import (
    _bounded_vector_tile,
    _buffer,
    _next_power_of_two,
    _pointer,
    _scalar_last_axis_domain,
    _scalar_logical_axis_extent,
    _static_shape,
    _triton_dtype,
)
from flagmega.errors import CodegenError


def _qkv_parallel_linear_call(raw) -> dict[str, object]:
    variant = str(raw["variant"])
    source = _buffer(raw, "inputs", "input")
    weight = _buffer(raw, "inputs", "q_weight_qkv_fused")
    outputs = tuple(
        _buffer(raw, "outputs", f"result_{index}") for index in range(3)
    )
    source_abi = source["abi"]
    weight_abi = weight["abi"]
    # M==1 is decode; M>1 (prefill) wraps the fused gemv in a token-row loop
    # (qkv_local_m), each row reading its own input slice and writing its q/k/v.
    source_local_shape = _static_shape(source_abi, "local_capacity_shape")
    local_m = (emit_active_extent(source_abi, 0) if source_abi.get("active_shape_data")
               else prod(source_local_shape[:-1], start=1))
    row_coordinate = "qkv_local_m" if local_m != 1 else None
    source_domain = _scalar_last_axis_domain(
        source_abi, "qkv_local_k_offsets", owner="PackedQKV input",
        row_coordinate=row_coordinate,
    )
    output_domains = tuple(
        _scalar_last_axis_domain(
            output["abi"], "qkv_local_n_offsets", owner=f"PackedQKV output {index}",
            row_coordinate=row_coordinate,
        )
        for index, output in enumerate(outputs)
    )
    lane_shape = tuple(int(value) for value in weight_abi["scalar_lane_shape"])
    if len(lane_shape) != 3:
        raise CodegenError(
            "Canonical fused PackedQKV weight requires VectorType(N,KPack,KVector)."
        )
    n_lane, k_pack, k_vector = lane_shape
    k_lane = k_pack * k_vector
    weight_shape = _static_shape(weight_abi, "logical_shape")
    weight_strides = tuple(int(value) for value in weight_abi["scalar_storage_strides"])
    if len(weight_shape) != 3 or len(weight_strides) != 3:
        raise CodegenError("Canonical fused PackedQKV weight must be rank three.")
    if source_domain["capacity"] != weight_shape[1] * k_lane:
        raise CodegenError(
            "Canonical fused PackedQKV owner-local K capacity disagrees with its input."
        )
    group_capacities = tuple(
        domain["capacity"] // n_lane for domain in output_domains
    )
    if (
        any(domain["capacity"] % n_lane for domain in output_domains)
        or sum(group_capacities) != weight_shape[2]
    ):
        raise CodegenError(
            "Canonical fused PackedQKV output capacities disagree with its fused RHS."
        )
    projection_capacities = tuple(
        int(value)
        for value in raw.get("semantic_attrs", {}).get(
            "projection_n_capacities", ()
        )
    )
    if projection_capacities and projection_capacities != tuple(
        _scalar_logical_axis_extent(output["abi"], -1) for output in outputs
    ):
        raise CodegenError(
            "Canonical fused PackedQKV projection capacities disagree with its outputs."
        )
    group_start = 0
    output_calls = []
    for output, domain, group_capacity in zip(
        outputs, output_domains, group_capacities, strict=True
    ):
        output_calls.append({
            "result": _pointer(output),
            "local_n_capacity": domain["capacity"],
            "active": domain["active"],
            "result_offset": domain["offset"],
            "weight_group_start": group_start,
            "projection_start": group_start * n_lane,
        })
        group_start += group_capacity
    result = {
        "rows": local_m,
        "ordered_mma": raw.get("semantic_attrs", {}).get("reduction_order", "relaxed") == "mma_k16",
        "source": _pointer(source),
        "local_m": local_m,
        "source_offset": source_domain["offset"],
        "source_active": source_domain["active"],
        "local_k_capacity": source_domain["capacity"],
        "weight": emit_storage_pointer(
            weight_abi, str(weight["runtime_argument"])
        ),
        "weight_owner_stride": weight_strides[0],
        "weight_k_group_stride": weight_strides[1],
        "weight_n_group_stride": weight_strides[2],
        "n_lane": n_lane,
        "k_lane": k_lane,
        "k_vector": k_vector,
        "outputs": tuple(output_calls),
        "output_type": _triton_dtype(str(outputs[0]["abi"]["scalar_dtype"])),
    }
    if variant in {"packed_fused_gemv", "packed_ordered_mma"}:
        result.update({
            "preserve_packed_layout": bool(raw["parameters"].get("preserve_packed_layout")) and k_lane == 16,
            "consumer_warps": raw["parameters"].get("compute_num_warps", 8),
            "block_k": _bounded_vector_tile(
                raw["parameters"]["block_k"],
                source_domain["capacity"],
                name="PackedQKV reduction tile",
            ),
            "tile_n": _bounded_vector_tile(
                raw["parameters"]["tile_n"],
                max(domain["capacity"] for domain in output_domains),
                name="PackedQKV output tile",
            ),
        })
        return result
    # `packed_pointer_smem_pipeline` shares this ABI: it reads a strict subset
    # of the fields computed below, taking the weight as a plain pointer rather
    # than a descriptor, which is what its target registration asks for
    # (`descriptor_kind: "pointer"`). It is registered by the BI-V150 target
    # and has a template, so omitting it here rejected a variant the catalog
    # offers.
    if variant not in {
        "packed_mma_smem_pipeline",
        "packed_gemv_smem_pipeline",
        "packed_pointer_smem_pipeline",
    }:
        raise CodegenError(
            f"PackedQKV variant {variant!r} has no local-shard template ABI."
        )

    (
        parameters,
        pipeline,
        workspaces,
        direct_lhs,
        block_n,
        block_k,
        num_stages,
        consumer_warps,
        worker_width,
        local_n,
    ) = _resolve_qkv_pipeline_tiles(raw, output_domains, source_domain)
    if variant == "packed_pointer_smem_pipeline":
        if weight_abi["scalar_dtype"] != "bfloat16" or any(
                output["abi"]["scalar_dtype"] not in {"bfloat16", "float32"} for output in outputs):
            raise CodegenError("PackedQKV pointer staging requires BF16 weights and BF16 or FP32 outputs.")
        # Everything below describes the MMA operand path: an (8,2,8) lane
        # shape, an owner-major [owner,K/16,N/8] backing, and a host tensor
        # map whose Shared box reshapes to an MMA [N,K] operand. This variant
        # has no `tl.dot` -- it multiplies elementwise and folds with
        # `tl.sum` -- and takes the weight as a plain pointer, so none of
        # those contracts apply to it. It needs the pipeline fields only.
        result.update({
            "pipeline_contract": dict(pipeline),
            "shared_workspaces": tuple(workspaces),
            "pipeline_channel_field_names": {"weight": ("weight",)},
            "block_n": block_n,
            "block_k": block_k,
            "num_stages": num_stages,
            "direct_lhs": direct_lhs,
            "num_k_tiles": (source_domain["capacity"] + block_k - 1) // block_k,
            "num_n_tiles": (local_n + block_n - 1) // block_n,
            "consumer_warps": consumer_warps,
            "worker_width": worker_width,
            "producer_warps": int(parameters["producer_warps"]),
            "producer_registers": int(parameters["producer_registers"]),
        })
        return result
    (
        descriptor_shape,
        descriptor_strides,
        descriptor_block_shape,
        descriptor_kind,
        rendered_block_shape,
        descriptor_offset_bytes,
    ) = _plan_qkv_weight_descriptor(
        lane_shape,
        outputs,
        source_domain,
        local_n,
        weight_shape,
        weight_strides,
        weight_abi,
        block_n,
        block_k,
        parameters,
        num_stages,
        direct_lhs,
        workspaces,
    )
    if descriptor_kind == "table":
        descriptor_request = packed_owner_prefix_tensor_map_table_request(
            weight_abi,
            parameter="weight_descriptor",
            source=str(weight["runtime_argument"]),
            offset_bytes=descriptor_offset_bytes,
            owner_count=weight_shape[0],
            descriptor_shape=descriptor_shape,
            descriptor_strides=descriptor_strides,
            block_shape=descriptor_block_shape,
        )
        descriptor_offsets = (
            f"tl.full((), qkv_n_tile * {block_n // 8}, tl.int32)",
            f"tl.full((), qkv_k_tile * {block_k // 16}, tl.int32)",
            "tl.full((), 0, tl.int32)",
            "tl.full((), 0, tl.int32)",
        )
    elif descriptor_kind == "single":
        descriptor_request = {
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
        }
        descriptor_offsets = (
            "tl.full((), shard_index, tl.int32)",
            f"tl.full((), qkv_n_tile * {block_n // 8}, tl.int32)",
            f"tl.full((), qkv_k_tile * {block_k // 16}, tl.int32)",
            "tl.full((), 0, tl.int32)",
            "tl.full((), 0, tl.int32)",
        )
    result.update({
        "host_tensor_descriptor_requests": (descriptor_request,),
        "weight_descriptor": "weight_descriptor",
        "descriptor_kind": descriptor_kind,
        "descriptor_block_shape": rendered_block_shape,
        "descriptor_offsets": descriptor_offsets,
        "pipeline_contract": dict(pipeline),
        "shared_workspaces": tuple(workspaces),
        "pipeline_channel_field_names": {"weight": ("weight",)},
        "block_n": block_n,
        "block_k": block_k,
        "num_stages": num_stages,
        "direct_lhs": direct_lhs,
        "num_k_tiles": (source_domain["capacity"] + block_k - 1) // block_k,
        "num_n_tiles": (local_n + block_n - 1) // block_n,
        "consumer_warps": consumer_warps,
        "worker_width": worker_width,
        "producer_warps": int(parameters["producer_warps"]),
        "producer_registers": int(parameters["producer_registers"]),
    })
    if parameters.get("stage_rms"):
        _configure_qkv_staged_rms(raw, source_abi, result, variant, direct_lhs, source_domain, source)
    if variant == "packed_gemv_smem_pipeline":
        reduction_group = parameters.get("reduction_group")
        threads_n = block_n // consumer_warps
        if (
            not isinstance(reduction_group, int) or isinstance(reduction_group, bool)
            or reduction_group <= 0 or reduction_group & (reduction_group - 1)
            or block_k % reduction_group or block_n % consumer_warps
            or threads_n <= 0 or worker_width % threads_n
            or reduction_group % (worker_width // threads_n)
        ):
            raise CodegenError("PackedQKV SIMT has an invalid reduction/worker partition.")
        result.update({
            "reduction_group": reduction_group,
            "reduction_groups_per_stage": block_k // reduction_group,
            "consumer_size_per_thread": (1, reduction_group // (worker_width // threads_n)),
            "consumer_threads_per_warp": (threads_n, worker_width // threads_n),
            "consumer_warps_per_cta": (consumer_warps, 1),
        })
    return result


def _resolve_qkv_pipeline_tiles(raw, output_domains, source_domain):
    parameters = raw.get("parameters", {})
    pipeline = raw.get("transfer_pipeline")
    workspaces = raw.get("shared_workspaces")
    direct_lhs = parameters.get("direct_lhs", False) if isinstance(parameters, Mapping) else False
    if type(direct_lhs) is not bool:
        raise CodegenError("PackedQKV direct_lhs must be boolean.")
    if (
        not isinstance(parameters, Mapping)
        or not isinstance(pipeline, Mapping)
        or not isinstance(workspaces, (tuple, list))
        or len(workspaces) != (1 if direct_lhs else 2)
    ):
        raise CodegenError(
            "PackedQKV requires a typed transfer-pipeline, a weight stage and "
            "an LHS stage unless direct_lhs is declared."
        )
    block_n = int(parameters["block_n"])
    block_k = int(parameters["block_k"])
    num_stages = int(parameters["num_stages"])
    consumer_warps = int(parameters["consumer_warps"])
    worker_width = int(parameters["worker_width"])
    local_n = sum(domain["capacity"] for domain in output_domains)
    masked_n_tail = parameters.get("masked_n_tail", False)
    n_tiling = parameters.get("n_tiling", False)
    if type(masked_n_tail) is not bool or type(n_tiling) is not bool:
        raise CodegenError("PackedQKV masked_n_tail and n_tiling must be boolean.")
    n_tile_matches = block_n == local_n or (masked_n_tail and 0 < local_n < block_n) or (n_tiling and local_n > 0)
    if (
        not n_tile_matches
        or block_n <= 0 or block_n & (block_n - 1)
        or block_k <= 0
        or (not direct_lhs and source_domain["capacity"] % block_k)
        or block_k & (block_k - 1)
        or block_n % 8
        or block_k % 16
        or num_stages <= 0
        or consumer_warps <= 0
        or worker_width <= 0
        # The consumer partition must divide, but its literal width is the
        # target's warp geometry, not a constant: BI-V150 warps are 64 lanes
        # and that target registers 16 consumer warps of width 64 where sm90
        # registers 8 of width 32. Pinning 8x32 here rejected a variant the
        # catalog offers, and the sibling dense paths above validate the same
        # partition by divisibility alone.
        or worker_width & (worker_width - 1)
    ):
        raise CodegenError(
            "PackedQKV pipeline requires a full owner-local N tile, declared masked tail or N tiling, complete K16 "
            "tiles (or declared direct LHS tails), and a consumer partition that divides its payload."
        )
    return (
        parameters,
        pipeline,
        workspaces,
        direct_lhs,
        block_n,
        block_k,
        num_stages,
        consumer_warps,
        worker_width,
        local_n,
    )


def _plan_qkv_weight_descriptor(
    lane_shape,
    outputs,
    source_domain,
    local_n,
    weight_shape,
    weight_strides,
    weight_abi,
    block_n,
    block_k,
    parameters,
    num_stages,
    direct_lhs,
    workspaces,
):
    if lane_shape != (8, 2, 8):
        raise CodegenError(
            "PackedQKV MMA requires VectorType(N8,KPack2,KVector8) weights."
        )
    expected_weight_shape = (
        int(outputs[0]["abi"].get("owner_count", 0)),
        source_domain["capacity"] // 16,
        local_n // 8,
    )
    # The tensor map describes real storage; only its shared-memory box may
    # extend past N. Inflating these strides to block_n would read other rows.
    expected_weight_strides = (
        expected_weight_shape[1] * expected_weight_shape[2] * 128,
        expected_weight_shape[2] * 128,
        128,
    )
    if (
        weight_shape != expected_weight_shape
        or weight_strides != expected_weight_strides
        or str(weight_abi.get("storage_kind")) != "compact_local"
    ):
        raise CodegenError(
            "PackedQKV MMA requires one contiguous owner-major fused RHS "
            "[owner,K/16,N/8]<8,2,8>."
        )
    if any(
        int(output["abi"].get("owner_count", 0)) != weight_shape[0]
        or str(output["abi"].get("scalar_dtype")) not in {"bfloat16", "float32"}
        or tuple(output["abi"].get("scalar_lane_shape", ())) != (8,)
        for output in outputs
    ):
        raise CodegenError(
            "PackedQKV MMA output owner counts or supported floating-point vector lanes differ."
        )
    # The immutable packed backing is [owner,K/16,N/8]<N8,KPack2,K8>.
    # Present a strided [owner,N/8,K/16,2,64] tensor map so the Shared tile is
    # N-major and can be reshaped directly to the MMA [N,K] operand.
    descriptor_shape = (
        weight_shape[0], weight_shape[2], weight_shape[1], 2, 64
    )
    descriptor_strides = (
        weight_strides[0], weight_strides[2], weight_strides[1], 64, 1
    )
    descriptor_block_shape = (1, block_n // 8, block_k // 16, 2, 64)
    descriptor_kind = str(parameters.get("descriptor_kind", "single"))
    if descriptor_kind == "table":
        rendered_block_shape = descriptor_block_shape[1:]
    elif descriptor_kind == "single":
        rendered_block_shape = descriptor_block_shape
    else:
        raise CodegenError(
            f"PackedQKV MMA has unsupported descriptor kind {descriptor_kind!r}."
        )
    expected_shared_shapes = ((num_stages, *rendered_block_shape),) + (
        () if direct_lhs else ((1, source_domain["capacity"]),)
    )
    if tuple(tuple(value["shape"]) for value in workspaces) != expected_shared_shapes:
        raise CodegenError(
            "PackedQKV MMA Shared workspace shapes disagree with its selected tiles."
        )
    descriptor_offset_bytes = (
        int(weight_abi["pool_byte_offset"])
        if str(weight_abi.get("storage")) in {"rdata", "workspace"}
        else 0
    )
    return (
        descriptor_shape,
        descriptor_strides,
        descriptor_block_shape,
        descriptor_kind,
        rendered_block_shape,
        descriptor_offset_bytes,
    )


def _configure_qkv_staged_rms(raw, source_abi, result, variant, direct_lhs, source_domain, source):
    from flagmega.codegen.triton.renderers.distributed.boxing import _partial_group_owner_expression_for_axes

    scale = _buffer(raw, "inputs", "norm_scale")
    stats = _buffer(raw, "inputs", "norm_stats")
    scale_domain = _scalar_last_axis_domain(scale["abi"], "qkv_local_k_offsets", owner="PackedQKV norm scale")
    stats_abi = stats["abi"]
    partial = stats_abi["distributed_type"].get("partial")
    rms = {
        "scale": _pointer(scale), "scale_offset": scale_domain["offset"],
        "epsilon": float(raw["semantic_attrs"]["epsilon"]),
        "round_before_scale": raw["semantic_attrs"]["round_before_scale"],
        "hidden_size": _scalar_logical_axis_extent(source_abi, -1),
        "stats": _pointer(stats),
    }
    if partial:
        axes = tuple(partial["axes"])
        hierarchy = stats_abi["distributed_type"]["placement"]["hierarchy"]
        count = prod(hierarchy[axis] for axis in axes)
        rms.update({
            "stats": emit_storage_pointer(stats_abi, str(stats["runtime_argument"])),
            "count": count, "width": _next_power_of_two(count),
            "owner": _partial_group_owner_expression_for_axes(stats_abi, axes, "rms_member"),
            "stride": int(stats_abi["component_stride_scalar_elements"]),
        })
    result["rms"] = rms
    if variant == "packed_gemv_smem_pipeline" and not direct_lhs:
        from flagmega.codegen.triton.layout.row_transfer import validate_async_row_copy

        extent = source_domain["capacity"]
        try:
            validate_async_row_copy(
                source_abi, extent,
                owned_pool_origin=raw.get("owned_pool_origins", {}).get(source["runtime_argument"]),
            )
        except CodegenError:
            pass
        else:
            result["rms_async_copy"] = True
