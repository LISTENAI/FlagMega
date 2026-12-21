# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Glu."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.codegen.triton.descriptors.tensor_descriptor_planner import packed_distributed_tensor_map_table_request
from flagmega.codegen.triton.layout.physical_access import (
    emit_local_scalar_offset,
    emit_storage_pointer,
)
from flagmega.codegen.triton.renderers.common import (
    _active_prefix_size,
    _bounded_vector_tile,
    _buffer,
    _pointer,
    _scalar_last_axis_domain,
    _scalar_logical_axis_extent,
    _static_shape,
    _triton_dtype,
)
from flagmega.codegen.triton.renderers.distributed.boxing import (
    _canonical_writer_active,
    _partial_group_owner_expression_for_axes,
)
from flagmega.codegen.triton.renderers.matmul.gemv import (
    _bf16_row_vector_width as _bf16_row_vector_width,
)
from flagmega.codegen.triton.renderers.matmul.gemv import (
    _split_n_gemv_call as _split_n_gemv_call,
)
from flagmega.codegen.triton.renderers.matmul.weight_access import (
    _dense_weight_access as _dense_weight_access,
)
from flagmega.codegen.triton.renderers.matmul.weight_access import (
    _verify_k_major_n8_k16_weight as _verify_k_major_n8_k16_weight,
)
from flagmega.errors import CodegenError


def _dense_matmul_glu_call(raw) -> dict[str, object]:
    variant = str(raw["variant"])
    if variant == "split_n_gemv":
        return _split_n_gemv_call(raw)
    explicit_rms = raw.get("semantic_op") in {
        "ftt.partial_rms_packed_dense_matmul_glu",
        "ftt.rms_packed_dense_matmul_glu",
    }
    source = _buffer(raw, "inputs", "raw" if explicit_rms else "value")
    gate_weight = _buffer(raw, "inputs", "gate_weight")
    up_weight = _buffer(raw, "inputs", "up_weight")
    result = _buffer(raw, "outputs", "result")
    source_abi = source["abi"]
    result_abi = result["abi"]
    # M==1 is decode; M>1 (prefill) wraps the fused gate/up gemv in a token-row
    # loop (dense_glu_local_m); the gate/up weights are shared across rows.
    source_local_shape = _static_shape(source_abi, "local_capacity_shape")
    local_m = prod(source_local_shape[:-1], start=1)
    row_coordinate = "dense_glu_local_m" if local_m != 1 else None
    source_domain = _scalar_last_axis_domain(
        source_abi, "dense_glu_local_k_offsets", owner="DenseMatMulGlu input",
        row_coordinate=row_coordinate,
    )
    result_domain = _scalar_last_axis_domain(
        result_abi, "dense_glu_local_n_offsets", owner="DenseMatMulGlu result",
        row_coordinate=row_coordinate,
    )
    global_k = _scalar_logical_axis_extent(source_abi, -1)
    global_n = _scalar_logical_axis_extent(result_abi, -1)
    packed_layout = raw["parameters"].get("packed_layout")
    if packed_layout is not None:
        if str(packed_layout) != "k_major_n8_k16":
            raise CodegenError(
                f"TIR DenseMatMulGlu has unsupported packed layout {packed_layout!r}."
            )
        for binding in (gate_weight, up_weight):
            _verify_k_major_n8_k16_weight(binding["abi"], global_n, global_k)
    else:
        expected = (global_n, global_k)
        for binding in (gate_weight, up_weight):
            if _static_shape(binding["abi"], "logical_shape") != expected:
                raise CodegenError(
                    "TIR DenseMatMulGlu logical weights must be [N, K]."
                )
    gate_weight_pointer, gate_weight_offset = _dense_weight_access(
        gate_weight,
        packed_layout=None if packed_layout is None else str(packed_layout),
        transpose_b=True,
        local_n="dense_glu_local_n_offsets[:, None]",
        local_k="dense_glu_local_k_offsets[None, :]",
        global_n="dense_glu_global_n[:, None]",
        global_k="dense_glu_global_k[None, :]",
    )
    up_weight_pointer, up_weight_offset = _dense_weight_access(
        up_weight,
        packed_layout=None if packed_layout is None else str(packed_layout),
        transpose_b=True,
        local_n="dense_glu_local_n_offsets[:, None]",
        local_k="dense_glu_local_k_offsets[None, :]",
        global_n="dense_glu_global_n[:, None]",
        global_k="dense_glu_global_k[None, :]",
    )
    helper_by_variant = {
        "ordered_mma": "",
        "gemv": "_flagmega_dense_matmul_glu_gemv_accumulate",
        "packed_k_major_gemv": (
            "_flagmega_dense_matmul_glu_packed_k_major_gemv_accumulate"
        ),
        "packed_tensor_descriptor_smem_pipeline_gemv": (
            "_flagmega_dense_matmul_glu_packed_tensor_descriptor_"
            "smem_pipeline_accumulate"
        ),
    }
    variant = str(raw["variant"])
    try:
        accumulate_helper = helper_by_variant[variant]
    except KeyError as error:
        raise CodegenError(
            f"TIR DenseMatMulGlu variant {variant!r} has no local-shard template ABI."
        ) from error
    block_k = _bounded_vector_tile(
        raw["parameters"]["block_k"],
        source_domain["capacity"],
        name="DenseMatMulGlu reduction tile",
    )
    tile_n = _bounded_vector_tile(
        raw["parameters"]["tile_n"],
        result_domain["capacity"],
        name="DenseMatMulGlu output tile",
    )
    if variant == "ordered_mma":
        tile_n = max(8, tile_n)
    if variant == "packed_tensor_descriptor_smem_pipeline_gemv":
        # A TMA tile is a selected physical Shared/descriptor ABI, not just a
        # register-vector bound. Tail owners mask outputs; they must not shrink
        # the tile and silently change the declared Shared allocation shape.
        tile_n = int(raw["parameters"]["tile_n"])
    result = {
        "source": _pointer(source),
        "local_m_capacity": local_m,
        "active_m": _active_prefix_size(result_abi, -1),
        "result_writer_active": _canonical_writer_active(result_abi),
        "round_activation": bool(raw.get("semantic_attrs", {}).get("round_activation", True)),
        "gate_clamp_max": raw.get("semantic_attrs", {}).get("gate_clamp_max"),
        "up_clamp": raw.get("semantic_attrs", {}).get("up_clamp"),
        "gate_weight": gate_weight_pointer,
        "up_weight": up_weight_pointer,
        "result": _pointer(result),
        "local_m": local_m,
        "local_k_capacity": source_domain["capacity"],
        "local_n_capacity": result_domain["capacity"],
        "source_active": source_domain["active"],
        "source_owner_active": source_domain["owner_active"],
        "source_active_extent": source_domain["physical_active_extent"],
        "source_lane_count": source_domain["lane_count"],
        "result_active": result_domain["active"],
        "source_offset": source_domain["offset"],
        "result_offset": result_domain["offset"],
        "global_k": source_domain["global_scalar"],
        "global_n": result_domain["global_scalar"],
        "global_n_size": global_n,
        "gate_weight_offset": gate_weight_offset,
        "up_weight_offset": up_weight_offset,
        "packed_layout": None if packed_layout is None else str(packed_layout),
        "accumulate_helper": accumulate_helper,
        "block_k": block_k,
        "tile_n": tile_n,
        "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
    }
    if variant == "packed_tensor_descriptor_smem_pipeline_gemv":
        descriptor_shape, descriptor_strides, descriptor_requests, descriptor_block_shape, descriptor_kind = (
            _glu_weight_descriptor_geometry(packed_layout, block_k, tile_n, raw)
        )
        descriptor_shape, descriptor_strides = _bind_glu_weight_descriptors(
            gate_weight,
            up_weight,
            raw,
            result,
            descriptor_kind,
            descriptor_shape,
            descriptor_strides,
            descriptor_requests,
            descriptor_block_shape,
        )
        if tile_n % 8 or block_k % 16:
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu tile does not preserve N8/K16 atoms."
            )
        if descriptor_kind == "table":
            descriptor_n_offset = "dense_glu_local_n_start"
            descriptor_k_offset = "dense_glu_local_k_start"
        else:
            descriptor_n_offset = _scalar_last_axis_domain(
                result_abi,
                "dense_glu_local_n_start",
                owner="DenseMatMulGlu descriptor result",
            )["global_scalar"]
            descriptor_k_offset = _scalar_last_axis_domain(
                source_abi,
                "dense_glu_local_k_start",
                owner="DenseMatMulGlu descriptor input",
            )["global_scalar"]
        lhs_stage_extent, pipeline, workspaces, consumer_warps, worker_width = _configure_glu_pipeline(
            raw,
            block_k,
            tile_n,
            result,
            descriptor_requests,
            descriptor_k_offset,
            descriptor_n_offset,
            descriptor_block_shape,
            descriptor_kind,
        )
        _configure_glu_staged_workspaces(
            result,
            pipeline,
            descriptor_block_shape,
            lhs_stage_extent,
            workspaces,
            source_domain,
            consumer_warps,
            worker_width,
        )
    if explicit_rms:
        result["norm_stage"] = _explicit_rms_glu_stage(raw, source, result)
        # Keep the reshape-based reduction order of the direct RMS ABI.
        result["norm_vector_width"] = (
            _bf16_row_vector_width(result["norm_stage"]["extent"], consumer_warps * worker_width)
            if result["norm_stage"]["schema"] == "flagmega.rms-glu-stage/v2"
            and result["norm_stage"]["input_dtype"] == "bfloat16"
            else 1
        )
    return result


def _glu_weight_descriptor_geometry(packed_layout, block_k, tile_n, raw):
    if packed_layout != "k_major_n8_k16":
        raise CodegenError(
            "Packed descriptor DenseMatMulGlu requires k_major_n8_k16 weights."
        )
    descriptor_shape = None
    descriptor_strides = None
    descriptor_requests = []
    descriptor_block_shape = (block_k // 16, tile_n // 8, 2, 64)
    descriptor_kind = str(
        raw["parameters"].get("descriptor_kind", "single")
    )
    if descriptor_kind not in {"single", "table"}:
        raise CodegenError(
            "Packed descriptor DenseMatMulGlu has unsupported descriptor "
            f"kind {descriptor_kind!r}."
        )
    return descriptor_shape, descriptor_strides, descriptor_requests, descriptor_block_shape, descriptor_kind


def _bind_glu_weight_descriptors(
    gate_weight,
    up_weight,
    raw,
    result,
    descriptor_kind,
    descriptor_shape,
    descriptor_strides,
    descriptor_requests,
    descriptor_block_shape,
):
    for parameter, binding in (
        ("gate_weight_descriptor", gate_weight),
        ("up_weight_descriptor", up_weight),
    ):
        abi = binding["abi"]
        device_view = raw.get("readonly_device_views", {}).get(parameter.removesuffix("_descriptor"))
        if device_view is not None:
            from flagmega.codegen.triton.layout.platforms.nvidia.readonly_layout import OwnerMajorWeightView
            if not isinstance(device_view, OwnerMajorWeightView):
                raise CodegenError("Readonly descriptor requires a validated typed device view.")
            abi = device_view.resolve(abi)
            result.setdefault("device_weight_layouts", {})[parameter] = device_view.to_data()
        # Same contract the DenseMatMul descriptor path states: a table
        # names one resident owner component per entry, so it describes the
        # local shape of whatever storage the weight has, while a single map
        # spans the canonical tensor and needs canonical storage.
        chip_local_table = (
            descriptor_kind == "table"
            and str(abi.get("storage_kind"))
            in {"compact_per_chip", "compact_per_owner"}
        )
        if (
            not chip_local_table
            and str(abi.get("coordinate_space")) != "canonical_global"
        ):
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu requires canonical-global "
                "weight storage."
            )
        weight_shape = _static_shape(
            abi,
            "local_capacity_shape" if chip_local_table else "logical_shape",
        )
        weight_strides = _static_shape(abi, "scalar_storage_strides")
        lane_shape = tuple(abi.get("scalar_lane_shape", ()))
        if lane_shape == (8, 2, 8) and len(weight_shape) == 2:
            expected_strides = (weight_shape[1] * 128, 128)
            current_shape = (*weight_shape, 2, 64)
            current_strides = (*weight_strides, 64, 1)
        elif (
            not lane_shape
            and len(weight_shape) == 4
            and weight_shape[-2:] == (2, 64)
        ):
            expected_strides = (weight_shape[1] * 128, 128, 64, 1)
            current_shape = weight_shape
            current_strides = weight_strides
        else:
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu requires either typed "
                "VectorType(N8,KPack2,KVector8) weights or canonical "
                "physical [K/16,N/8,2,64] weights."
            )
        if weight_strides != expected_strides:
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu requires contiguous "
                "[K/16,N/8,2,64] scalar backing."
            )
        if descriptor_shape is not None and (
            current_shape != descriptor_shape
            or current_strides != descriptor_strides
        ):
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu gate/up weights must have "
                "identical physical geometry."
            )
        descriptor_shape = current_shape
        descriptor_strides = current_strides
        offset_bytes = (
            int(abi["pool_byte_offset"])
            if str(abi.get("storage")) in {"rdata", "workspace"}
            else 0
        )
        if descriptor_kind == "table":
            descriptor_requests.append(
                packed_distributed_tensor_map_table_request(
                    abi,
                    parameter=parameter,
                    source=str(binding["runtime_argument"]),
                    offset_bytes=offset_bytes,
                    descriptor_shape=current_shape,
                    descriptor_strides=current_strides,
                    block_shape=descriptor_block_shape,
                )
            )
        else:
            descriptor_requests.append({
                "parameter": parameter,
                "source": str(binding["runtime_argument"]),
                "kind": "single",
                "offset_bytes": offset_bytes,
                "dtype": str(abi["scalar_dtype"]),
                "shape": current_shape,
                "strides": current_strides,
                "block_shape": descriptor_block_shape,
                "source_shape_axes": tuple(() for _ in current_shape),
                "padding": "zero",
            })
    return descriptor_shape, descriptor_strides


def _configure_glu_pipeline(
    raw,
    block_k,
    tile_n,
    result,
    descriptor_requests,
    descriptor_k_offset,
    descriptor_n_offset,
    descriptor_block_shape,
    descriptor_kind,
):
    pipeline = raw.get("transfer_pipeline")
    workspaces = raw.get("shared_workspaces")
    if not isinstance(pipeline, Mapping) or not isinstance(
        workspaces, (tuple, list)
    ):
        raise CodegenError(
            "Packed descriptor DenseMatMulGlu requires typed transfer-pipeline "
            "and Shared workspace ABI metadata."
        )
    parameters = raw["parameters"]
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
        raise CodegenError(
            "Packed descriptor DenseMatMulGlu has an invalid reduction/"
            "consumer partition."
        )
    threads_per_warp_n = tile_n // consumer_warps
    if threads_per_warp_n <= 0 or worker_width % threads_per_warp_n:
        raise CodegenError(
            "Packed descriptor DenseMatMulGlu cannot partition its output tile."
        )
    threads_per_warp_k = worker_width // threads_per_warp_n
    if reduction_group % threads_per_warp_k:
        raise CodegenError(
            "Packed descriptor DenseMatMulGlu cannot partition its reduction."
        )
    reduction_groups = block_k // reduction_group
    reduction_unroll = parameters.get("reduction_unroll", reduction_groups)
    if (
        not isinstance(reduction_unroll, int)
        or isinstance(reduction_unroll, bool)
        or reduction_unroll <= 0
        or reduction_groups % reduction_unroll
    ):
        raise CodegenError(
            "Packed descriptor DenseMatMulGlu reduction unroll must be a "
            "positive integer divisor of its reduction groups."
        )
    result.update({
        "host_tensor_descriptor_requests": tuple(descriptor_requests),
        "gate_weight_descriptor": "gate_weight_descriptor",
        "up_weight_descriptor": "up_weight_descriptor",
        "descriptor_offsets": (
            "tl.full((), "
            f"(({descriptor_k_offset}) // 16), tl.int32)",
            "tl.full((), "
            f"(({descriptor_n_offset}) // 8), tl.int32)",
            "tl.full((), 0, tl.int32)",
            "tl.full((), 0, tl.int32)",
        ),
        "descriptor_block_shape": descriptor_block_shape,
        "descriptor_kind": descriptor_kind,
        "pipeline_contract": dict(pipeline),
        "shared_workspaces": tuple(workspaces),
        "num_stages": int(parameters["num_stages"]),
        "producer_warps": int(parameters["producer_warps"]),
        "producer_registers": int(parameters["producer_registers"]),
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
        "paired_weight_fields": bool(
            parameters.get("paired_weight_fields", False)
        ),
    })
    lhs_stage_extent = parameters.get("lhs_stage_extent")
    return lhs_stage_extent, pipeline, workspaces, consumer_warps, worker_width


def _configure_glu_staged_workspaces(
    result, pipeline, descriptor_block_shape, lhs_stage_extent, workspaces, source_domain, consumer_warps, worker_width
):
    if result["paired_weight_fields"]:
        capacity = pipeline.get("capacity")
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
            raise CodegenError("Packed descriptor DenseMatMulGlu requires a positive integer pipe capacity.")
        expected_stage_shape = (capacity, *descriptor_block_shape)
        channels = pipeline.get("channels", ())
        consumer_indices = tuple(
            pipeline.get("consumer_shared_workspace_indices", ())
        )
        expected_consumer_indices = (
            (2,) if lhs_stage_extent is not None else ()
        )
        expected_workspace_count = 2 + int(lhs_stage_extent is not None)
        if (
            len(workspaces) != expected_workspace_count
            or len(channels) != 1
            or tuple(channels[0].get("shared_workspace_indices", ()))
            != (0, 1)
            or consumer_indices != expected_consumer_indices
        ):
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu paired transfer requires "
                "one two-field channel with the selected capacity and any complete "
                "LHS workspace owned by the consumer."
            )
        if tuple(
            (value.get("name"), tuple(value.get("shape", ())))
            for value in workspaces[:2]
        ) != (
            ("gate_stage", expected_stage_shape),
            ("up_stage", expected_stage_shape),
        ):
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu paired transfer Shared "
                "workspaces do not match its two descriptor tiles."
            )
        result["pipeline_channel_field_names"] = {
            "weight": ("gate", "up")
        }
    if lhs_stage_extent is not None:
        if (
            isinstance(lhs_stage_extent, bool)
            or not isinstance(lhs_stage_extent, int)
            or lhs_stage_extent != source_domain["capacity"]
            or lhs_stage_extent & (lhs_stage_extent - 1)
        ):
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu complete LHS staging "
                "requires a power-of-two extent equal to the local input "
                "capacity."
            )
        consumer_indices = tuple(
            pipeline.get("consumer_shared_workspace_indices", ())
        )
        lhs_workspace_index = (
            2 if result["paired_weight_fields"] else 1
        )
        if (
            consumer_indices != (lhs_workspace_index,)
            or len(workspaces) != lhs_workspace_index + 1
        ):
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu complete LHS staging "
                "requires one consumer-owned workspace after the weight stage."
            )
        lhs_workspace = workspaces[lhs_workspace_index]
        if (
            not isinstance(lhs_workspace, Mapping)
            or lhs_workspace.get("name") != "lhs_stage"
            or tuple(lhs_workspace.get("shape", ()))
            != (1, lhs_stage_extent)
        ):
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu LHS workspace does not "
                "match its selected staging extent."
            )
        copy_denominator = consumer_warps * worker_width * 2
        if lhs_stage_extent % copy_denominator:
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu LHS copy cannot be evenly "
                "partitioned across its consumer warps."
            )
        result.update({
            "lhs_stage_extent": lhs_stage_extent,
            "input_copy_size_per_thread": (
                lhs_stage_extent // copy_denominator
            ),
        })


def _explicit_rms_glu_stage(raw, source, call):
    """Serialize explicit normalization from actual planned buffer views."""
    partial_input = raw.get("semantic_op") == 'ftt.partial_rms_packed_dense_matmul_glu'
    formals = ("raw", "scale", "bias", "gate_weight", "up_weight")
    if partial_input:
        formals += ("partial_stats",)
    attrs, parameters = raw.get("semantic_attrs", {}), raw["parameters"]
    pipeline = raw.get("transfer_pipeline", {})
    channels = pipeline.get("channels", ())
    extent = call.get("lhs_stage_extent")
    tree_group = attrs.get("norm_tree_group_size")
    partial_group = attrs.get("norm_partial_group_size")
    round_before_scale = attrs.get("round_before_scale", False)
    if (str(raw["variant"]) != "packed_tensor_descriptor_smem_pipeline_gemv"
            or tuple(value["formal"] for value in raw["inputs"]) != formals
            or call.get("descriptor_kind") != "table" or not call.get("paired_weight_fields")
            or call.get("local_m_capacity") != 1
            or len(channels) != 1 or tuple(channels[0].get("source_argument_indices", ())) != (3, 4)
            or tuple(pipeline.get("consumer_shared_workspace_indices", ())) != (2,)
            or any(type(group) is not int or group <= 0 or group & (group - 1)
                   for group in (extent, tree_group, partial_group))
            or extent % (tree_group * partial_group)
            or attrs.get("norm_math_mode", "fast") != "fast"
            or type(round_before_scale) is not bool
            or type(parameters.get("norm_bias_is_zero")) is not bool):
        raise CodegenError("Explicit RMS GLU requires its explicit-input, full-row staging contract.")
    workspaces = raw.get("shared_workspaces", ())
    if (len(workspaces) != 3 or workspaces[2].get("dtype") != "bfloat16"
            or tuple(workspaces[2].get("shape", ())) != (1, extent)):
        raise CodegenError("Explicit RMS GLU requires a complete BF16 LHS workspace.")
    bindings = {"raw": source, "scale": _buffer(raw, "inputs", "scale"),
                "bias": _buffer(raw, "inputs", "bias")}
    input_dtype = source["abi"].get("scalar_dtype")
    result = {"schema": "flagmega.rms-glu-stage/v1", "extent": extent,
              "tree_group_size": tree_group, "tree_groups": extent // tree_group,
              "partial_group_size": partial_group, "final_groups": extent // (tree_group * partial_group),
              "epsilon": float(attrs["epsilon"]), "math_mode": "fast",
              "round_before_scale": round_before_scale, "input_dtype": input_dtype,
              "normalized_dtype": "bfloat16", "bias_is_zero": parameters["norm_bias_is_zero"]}
    for role, binding in bindings.items():
        abi = binding["abi"]
        expected_shape = (1, extent) if role == "raw" else (extent,)
        allowed_dtypes = {"float32": 4, "bfloat16": 2} if role == "raw" else {"bfloat16": 2}
        dtype = abi.get("scalar_dtype")
        if (
            dtype not in allowed_dtypes
            or abi.get("scalar_itemsize") != allowed_dtypes[dtype]
            or abi.get("scalar_lane_count", 1) != 1
            or _static_shape(abi, "logical_shape") != expected_shape
            or _static_shape(abi, "local_capacity_shape") != expected_shape
            or tuple(abi.get("scalar_storage_strides", ())) != ((extent, 1) if role == "raw" else (1,))
            or abi.get("coordinate_space") != "canonical_global"
            or abi.get("storage_kind") != "canonical_global"
            or abi.get("memory_sharing_scope") != "chip"
            or abi.get("pool_scope_local", False)
        ):
            raise CodegenError(
                f"Explicit RMS GLU {role} must expose a scalar, complete canonical row in shared global storage."
            )
        domain = _scalar_last_axis_domain(abi, "dense_glu_norm_k", owner=f"Explicit RMS GLU {role}")
        result[role] = _pointer(binding)
        result[role + "_offset"] = domain["offset"]
    if partial_input:
        partial = _buffer(raw, "inputs", "partial_stats")
        abi = partial["abi"]
        distributed = abi.get("distributed_type", {})
        placement = distributed.get("placement", {})
        description = distributed.get("partial", {})
        axes = tuple(description.get("axes", ()))
        hierarchy = tuple(placement.get("hierarchy", ()))
        owners = extent // tree_group
        placement_owners = prod(hierarchy)
        source_placement = source["abi"].get("distributed_type", {}).get("placement")
        if (
            abi.get("scalar_dtype") != "float32"
            or abi.get("scalar_itemsize") != 4
            or abi.get("scalar_lane_count", 1) != 1
            or _static_shape(abi, "logical_shape") != (1, 1, 1)
            or _static_shape(abi, "local_capacity_shape") != (1, 1, 1)
            or abi.get("coordinate_space") != "local"
            or abi.get("storage_kind") != "compact_per_owner"
            or abi.get("component_stride_scalar_elements") != 1
            or abi.get("owner_count") != placement_owners
            or abi.get("placement_owner_count") != placement_owners
            or abi.get("memory_sharing_scope") != "chip"
            or abi.get("pool_scope_local", False)
            or tuple(abi.get("scalar_storage_strides", ())) != (1, 1, 1)
            or description.get("reduce_op") != "sum"
            or not axes
            or tuple(sorted(set(axes))) != axes
            or any(axis < 0 or axis >= len(hierarchy) for axis in axes)
            or prod(hierarchy[axis] for axis in axes) != owners
            or (axes != tuple(range(len(hierarchy))) and placement != source_placement)
            or placement.get("hierarchy_levels") != "b" * len(hierarchy)
            or tuple(p.get("kind") for p in distributed.get("axis_policies", ())) != ("broadcast",) * 3
        ):
            raise CodegenError(
                "Explicit RMS GLU partial statistics require one compact FP32 Sum value per owner in chip-visible "
                "storage."
            )
        owner = _partial_group_owner_expression_for_axes(abi, axes, "dense_glu_norm_partial_lane")
        local = emit_local_scalar_offset(abi, ("0", "0", "0"))
        result.update(schema="flagmega.rms-glu-stage/v2", statistics_source="partial_owners",
                      partial_owner_count=owners, partial_scalar_dtype="float32",
                      partial_stats=emit_storage_pointer(abi, str(partial["runtime_argument"])),
                      partial_stats_offset=f"({owner}) + ({local})")
    return result
