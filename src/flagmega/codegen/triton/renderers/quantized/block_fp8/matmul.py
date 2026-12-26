# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Quantized call rendering for bufferized Triton."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from math import prod

from flagmega.abi.programs.prefill_projection import (
    HC8_VERIFY_SPLITS,
    HC8_VERIFY_TILE,
    Q6_K_CAST_BLOCK,
    Q6_K_UNPACK_ROWS,
    hc8_affine_projection,
    hc8_prefill_tile,
    hc8_unpack_tasks,
    prefill_projection_recipe,
    q6_k_affine_projection,
    q6_k_affine_row_bytes,
    q6_k_affine_value_bytes,
    q6_k_direct_unpack_recipe,
    q6_k_m8_tuning,
    q6_k_prefill_tile,
    q6_k_unpack_tasks,
)
from flagmega.codegen.triton.implementation import ascend_inline_f16_projection_geometry, ascend_wide_proj_geometry
from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_global_scalar_offset,
    emit_local_scalar_offset,
    emit_logical_coordinate,
)
from flagmega.codegen.triton.programs.kernel_programs import iq4_v2_geometry_supported
from flagmega.codegen.triton.renderers.common import (
    _MAX_OWNER_LOCAL_ROWS,
    _buffer,
    _call_runtime_arguments,
    _contiguous_vector_strides,
    _logical_dimensions,
    _pointer,
    _scalar_last_axis_domain,
    _scalar_logical_axis_extent,
    _semantic_weight_block_shape,
    _static_shape,
    _triton_dtype,
    verify_q8_planes,
    verify_split_outputs,
)
from flagmega.codegen.triton.renderers.distributed.boxing import _canonical_writer_active
from flagmega.errors import (
    CodegenError,
    IRSchemaError,
)
from flagmega.ir import local_shard_descriptor, type_from_data
from flagmega.ir.formats.block_scaled import (
    NATIVE_ACTIVATION_QUANTIZATIONS,
    block_scaled_mma_supports_precision,
    normalize_block_scaled_precision,
    normalize_glu_activation_quantization,
)
from flagmega.ir.formats.quantized import BLOCK_BYTES, block_elements
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.dim_expr import ceil_div

Q8_1_RECORD_BYTES = 36


def _require_native_activation(precision, value_abis, owner: str) -> bool:
    """True for an activation quantization that native GGUF weights define (Hexagon); its activations are scalar."""
    if precision.get("activation_quantization") not in NATIVE_ACTIVATION_QUANTIZATIONS:
        return False
    if any(abi["scalar_dtype"] not in {"float16", "bfloat16", "float32"} or int(abi.get("scalar_lane_count", 1)) != 1
           for abi in value_abis):
        raise CodegenError(f"{owner} native activation quantization requires scalar F16/BF16/F32 activations.")
    return True


def _native_gguf_row_start(
    weight_abi: Mapping[str, object],
    local_n: str,
    owner: str,
    *,
    bounded_vars=None,
) -> str:
    """Element offset of K = 0 of a native GGUF weight row.

    Native GGUF GEMVs walk a whole packed row from its first block. A
    canonical-global weight is addressed at its global row with K = 0, so an
    owner's K shard of the weight does not move the start of the row. Compact
    and other local storage must hold each owner's complete K row.
    """
    if str(weight_abi.get("coordinate_space")) == "canonical_global":
        row = emit_logical_coordinate(weight_abi, 0, (local_n, "0"))
        return emit_global_scalar_offset(weight_abi, (row, "0"), bounded_vars=bounded_vars)
    if _static_shape(weight_abi, "local_capacity_shape")[-1] != _static_shape(weight_abi, "logical_shape")[-1]:
        raise CodegenError(f"{owner} requires each owner to store complete K rows of its native GGUF weight.")
    _require_complete_active_k_rows(weight_abi, owner)
    return emit_local_scalar_offset(weight_abi, (local_n, "0"), bounded_vars=bounded_vars)


def _require_complete_active_k_rows(weight_abi: Mapping[str, object], owner: str) -> None:
    """Reject a local native GGUF weight unless every executing owner holds whole K rows.

    Capacity alone does not prove this: a block-cyclic K split can give every
    owner a full-row allocation while some owners hold an empty K shard. The
    kernel would still walk the whole row there, so check the active K extent
    of every owner whose shard has active rows.
    """
    data = weight_abi.get("distributed_type")
    if not isinstance(data, Mapping) or data.get("kind") != "distributed":
        return
    distributed = type_from_data(data)
    row_bytes = _static_shape(weight_abi, "logical_shape")[-1]
    for coordinates in itertools.product(*(range(extent) for extent in distributed.placement.hierarchy)):
        active = local_shard_descriptor(distributed, coordinates).active_shape
        rows, k_extent = active[0], active[-1]
        if rows.is_fixed and rows.fixed_value == 0:
            continue
        if not k_extent.is_fixed or k_extent.fixed_value != row_bytes:
            raise CodegenError(
                f"{owner} requires each executing owner to hold a complete active K row of its native GGUF "
                f"weight; owner {coordinates} holds {k_extent} of {row_bytes} bytes."
            )


def _q6_k_q8_1_prepare_call(raw):
    value = _buffer(raw, "inputs", "value")
    result = _buffer(raw, "outputs", "result")
    k = raw["semantic_attrs"]["k"]
    if type(k) is not int or k <= 0 or k % 512:
        raise CodegenError("Q6_K activation preparation requires complete K512 pairs.")
    for binding, width, dtype, alignment in (
        (value, k, "float32", 4),
        (result, k // 32 * 36, "uint8", 16),
    ):
        abi = binding["abi"]
        if (
            _static_shape(abi, "logical_shape") != (1, width)
            or _static_shape(abi, "local_capacity_shape") != (1, width)
            or abi["scalar_dtype"] != dtype
            or tuple(abi["scalar_storage_strides"]) != (width, 1)
            or abi["alignment_bytes"] < alignment
            or abi["pool_byte_offset"] % alignment
        ):
            raise CodegenError("Q6_K activation preparation requires dense aligned scalar input and output.")
    return {
        "value": _pointer(value),
        "result": _pointer(result),
        "k": k,
        "task_partition": {
            "tasks_per_owner": k // 128,
            "disjoint_writes": True,
            "owner_extent": k // 32,
            "task_extent": 4,
        },
    }


def _batched_q6_k_call(raw):
    value = _buffer(raw, "inputs", "value")
    weight = _buffer(raw, "inputs", "weight")
    paired = raw["semantic_attrs"].get("paired_swiglu", False)
    params = raw["parameters"]
    packed_k = params.get("verify_q8_input_k")
    m, k_dim = _logical_dimensions(value["abi"])
    k = packed_k or k_dim.fixed_value
    split_width = params.get("verify_output_width")
    q8_output = params.get("verify_q8_output")
    result = None if split_width else _buffer(raw, "outputs", "result" if q8_output is None else "result_0")
    n = split_width or _scalar_logical_axis_extent(result["abi"], -1)
    weight_rows = n * (2 if paired else 1)
    row_bytes = k // 256 * 210
    active_rows = emit_active_extent((result or value)["abi"], 0)
    bindings = [(weight, (weight_rows, row_bytes), row_bytes)]
    if not packed_k:
        bindings.append((value, (m.maximum, k), k))
    if result is not None:
        bindings.append((result, (m.maximum, _logical_dimensions(result["abi"])[1].fixed_value), n))
    for binding, shape, row_stride in bindings:
        abi = binding["abi"]
        if (_static_shape(abi, "local_capacity_shape") != shape
                or tuple(abi["scalar_storage_strides"]) != (row_stride, abi.get("scalar_lane_count", 1))):
            raise CodegenError("SM120 Q6_K MMA requires contiguous chip-local projection rows.")
    columns = params["tile_n"] // (2 if paired else 1)
    tasks = ceil_div(m, params["tile_m"]) * (-(-n // columns))
    recipe = TaskLaunchRecipe.from_data(params["task_mapping"])
    if recipe != TaskLaunchRecipe(tasks, 1, "ordinary") or emit_active_extent(value["abi"], 0) != active_rows:
        raise CodegenError("SM120 Q6_K MMA launch must cover all active projection rows.")
    if params.get("verify_m8"):
        from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T
        from flagmega.ir.types.dim_expr import is_bounded_rows

        if not is_bounded_rows(m, max_rows=MAX_SMALL_T) or k % 512:
            raise CodegenError("SM120 Q6_K verification requires bounded contiguous rows and paired K256 blocks.")
        tile_n = 8 if n >= 1024 else 4
        warps, token_tiles, epilogue = 4, 1, {}
        if q8_output is not None:
            if not paired or n % 32 or split_width:
                raise CodegenError("Q8_1 output requires complete SwiGLU tiles.")
            tile_n, warps = 32, 8
            token_tiles = 2 if params.get("verify_q8_token_quads") else 1
            out = verify_q8_planes(_buffer(raw, "outputs", f"result_{q8_output}"), n)
            epilogue = {"out_q8_words": out["q8_words"], "out_q8_scales": out["q8_scales"]}
        planes = verify_q8_planes(value, k) if packed_k else {
            "q8_words": _pointer(_buffer(raw, "workspaces", "q8_words")),
            "q8_scales": _pointer(_buffer(raw, "workspaces", "q8_scales")),
        }
        unroll, preload, maxnreg = q6_k_m8_tuning(n, k, paired)
        return {
            "value": _pointer(value), "weight": _pointer(weight), "result": _pointer(result) if result else "None",
            "q6_unroll": unroll, "q6_preload": preload, "q6_maxnreg": maxnreg,
            **planes, "verify_q8_input": bool(packed_k), "verify_splits": verify_split_outputs(raw, n, row_axis=m),
            "verify_tokens": active_rows, "verify_groups": -(-m.maximum // 8),
            "q6_tile_n": tile_n, "q6_warps": warps, "q6_token_quads": token_tiles == 2, **epilogue,
            "n": n, "k": k, "paired_swiglu": paired, "q6_verify_m8": True, "weight_encoding": "Q6_K",
            "prefill_recipe": TaskLaunchRecipe(
                ceil_div(m, 8) * (token_tiles * -(-n // tile_n)), 1, "ordinary",
            ).to_data(),
        }
    dense_value = _buffer(raw, "workspaces", "dense_value")
    dense_weight = _buffer(raw, "workspaces", "dense_weight")
    affine = m.maximum >= 256 and q6_k_affine_projection(n, k, paired)
    direct_bf16 = False
    for scratch, shape in ((dense_value, (m.maximum, k)), (dense_weight, (weight_rows, k))):
        if scratch is dense_value and affine and scratch["abi"]["scalar_dtype"] == "uint8":
            abi = scratch["abi"]
            shape = _static_shape(abi, "local_capacity_shape")
            strides = tuple(abi["scalar_storage_strides"])
            row_bytes = q6_k_affine_row_bytes(k)
            direct_bf16 = shape == (m.maximum, row_bytes) and strides == (row_bytes, 1)
            legacy = shape == (q6_k_affine_value_bytes(m.maximum, k),) and strides == (1,)
            if not (direct_bf16 or legacy) or abi["pool_byte_offset"] % 16:
                raise CodegenError("SM120 affine Q6_K requires aligned byte scratch for codes and scales.")
            continue
        if (scratch["abi"]["scalar_dtype"] != "bfloat16"
                or _static_shape(scratch["abi"], "local_capacity_shape") != shape
                or tuple(scratch["abi"]["scalar_storage_strides"]) != (k, 1)):
            raise CodegenError("SM120 Q6_K MMA requires contiguous BF16 scratch.")
    legacy_unpack_tasks = -(-weight_rows // 8) * (k // 256) + -(-(m.maximum * k) // 1024)
    if params["unpack_tasks"] != legacy_unpack_tasks:
        raise CodegenError("SM120 Q6_K unpack launch must cover both operands.")
    tile = q6_k_prefill_tile(n, k, paired)
    # Unpaired 128-row tiles spill with deeper software pipelining.
    stages = params["stages"] if paired or tile[0] < 128 else 1
    return {
        "value": _pointer(value), "weight": _pointer(weight), "result": _pointer(result) if result else "None",
        "splits": verify_split_outputs(raw, n, row_axis=m),
        "dense_value": _pointer(dense_value), "dense_weight": _pointer(dense_weight),
        "n": n, "k": k, "active_rows": active_rows, "paired_swiglu": paired, "prefill_stages": stages,
        "q6_k_unpack_tasks": q6_k_unpack_tasks(m.maximum, n, k, paired),
        "q6_k_unpack_recipe": q6_k_direct_unpack_recipe(m, n, k, paired).to_data() if direct_bf16 else None,
        "unpack_rows": Q6_K_UNPACK_ROWS, "cast_block": Q6_K_CAST_BLOCK,
        "prefill_tile": tile, "weight_encoding": "Q6_K",
        "q6_k_affine": affine, "q6_k_direct_bf16": direct_bf16,
        "q6_k_max_rows": m.maximum,
        "prefill_recipe": prefill_projection_recipe(m, n, tile, paired).to_data(),
    }


def _hc8_mma_call(raw):
    from flagmega.codegen.triton.renderers.common import dense_row_abi, dense_token_abi

    value, weight, scale = (_buffer(raw, "inputs", name) for name in ("value", "weight", "weight_scale"))
    result = _buffer(raw, "outputs", "result")
    value_dtype = value["abi"]["scalar_dtype"]
    packed_k = raw["parameters"].get("hc8_packed_value_k")
    allowed = ("uint8",) if packed_k else ("float32", "bfloat16")
    if value_dtype not in allowed:
        raise CodegenError("HC8 MMA activation must match its dense or packed representation.")
    rows, value_width = dense_token_abi(value["abi"], value_dtype)
    k = packed_k or value_width
    if packed_k and value_width != k + 16:
        raise CodegenError("Packed HC8 activation requires four contiguous FP32 scales.")
    abi = result["abi"]
    m_axis, packed_n = _logical_dimensions(abi)
    n = _scalar_logical_axis_extent(abi, -1)
    if (rows == 1 or k % 32 or m_axis != _logical_dimensions(value["abi"])[0]
            or abi["scalar_dtype"] != "float32"
            or _static_shape(abi, "local_capacity_shape") != (m_axis.maximum, packed_n.fixed_value)
            or tuple(abi["scalar_storage_strides"]) != (n, abi["scalar_lane_count"])
            or dense_row_abi(weight["abi"], "uint8") != (n, k)
            or dense_row_abi(scale["abi"], "float16") != (n, k // 32)):
        raise CodegenError("HC8 MMA requires dense FP32/BF16 rows and block-32 INT8 weights.")
    m = _logical_dimensions(value["abi"])[0].maximum
    unpack_tasks = -(-(n * k) // 1024) + -(-(m * k) // 1024)
    if raw["parameters"]["unpack_tasks"] != unpack_tasks:
        raise CodegenError("HC8 unpack launch must cover both operands.")
    if any(buffer["formal"] == "split_partials" for buffer in raw["workspaces"]):
        partials = _buffer(raw, "workspaces", "split_partials")
        parts_abi = partials["abi"]
        if (rows != 8 or not hc8_affine_projection(n, k)
                or _static_shape(parts_abi, "local_capacity_shape") != (HC8_VERIFY_SPLITS, 8, n)
                or parts_abi["scalar_dtype"] != "float32"
                or tuple(parts_abi["scalar_storage_strides"]) != (8 * n, n, 1)):
            raise CodegenError("HC8 split-K requires contiguous FP32 partials for eight rows.")
        return {
            "value": _pointer(value), "weight": _pointer(weight), "scale": _pointer(scale), "result": _pointer(result),
            "split_partials": _pointer(partials), "hc8_splits": HC8_VERIFY_SPLITS,
            "prefill_tile": HC8_VERIFY_TILE,
            "prefill_recipe": TaskLaunchRecipe(-(-(8 * n) // 128), 1, "ordinary").to_data(),
            "rows": rows, "k": k, "n": n, "tiles_n": -(-n // HC8_VERIFY_TILE[1]),
        }
    affine = m >= 256 and hc8_affine_projection(n, k)
    wide_tile = affine and raw["parameters"].get("num_warps") == 8
    tile = hc8_prefill_tile(n, k, affine=wide_tile)
    if packed_k and not affine:
        raise CodegenError("Packed HC8 activation requires the prefill INT8 projection.")
    packed_weight = None
    if packed_k and any(item["formal"] == "prefill_weight" for item in raw["inputs"]):
        binding = _buffer(raw, "inputs", "prefill_weight")
        if dense_row_abi(binding["abi"], "uint8") != (n, k + 16):
            raise CodegenError("Packed HC8 weight requires four contiguous FP32 scales.")
        packed_weight = _pointer(binding)
    scratch = {}
    for name, count, required in (
        ("dense_value", m, not packed_k),
        ("dense_weight", n, packed_weight is None),
    ):
        if required:
            operand = _buffer(raw, "workspaces", name)
            if dense_row_abi(operand["abi"], "bfloat16") != (count, k):
                raise CodegenError("HC8 MMA requires contiguous BF16 scratch.")
            scratch[name] = _pointer(operand)
    unpack_tasks = 0
    if affine and not packed_weight:
        unpack_tasks = n if packed_k else hc8_unpack_tasks(m, n)
    # Long-only call frames keep more affine address operands live.
    int8_stages = 2 if m_axis.minimum >= 256 else 3
    return {
        "value": _pointer(value), "weight": _pointer(weight), "scale": _pointer(scale), "result": _pointer(result),
        **scratch,
        "prefill_tile": tile,
        "prefill_recipe": prefill_projection_recipe(m_axis, n, tile).to_data(),
        "hc8_affine": affine,
        **({"hc8_int8_stages": int8_stages} if wide_tile else {}),
        "hc8_max_rows": m,
        "hc8_unpack_tasks": unpack_tasks, "hc8_packed_weight": packed_weight,
        "hc8_packed_value": bool(packed_k),
        "rows": rows, "k": k, "n": n, "tiles_n": -(-n // tile[1]),
        "weight_encoding": None,
    }


def _block_fp8_call(raw) -> dict[str, object]:
    if raw["variant"] == "prefill_mma":
        return _batched_q6_k_call(raw)
    if raw["variant"] == "hc8_mma":
        return _hc8_mma_call(raw)
    value = _buffer(raw, "inputs", "value")
    weight = _buffer(raw, "inputs", "weight")
    scale = _buffer(raw, "inputs", "weight_scale")
    result = _buffer(raw, "outputs", "result")
    value_abi = value["abi"]
    scale_abi = scale["abi"]
    weight_abi = weight["abi"]
    result_abi = result["abi"]
    encoding = raw["semantic_attrs"].get("weight_encoding")
    lanes = tuple(raw["semantic_attrs"].get("output_lanes", ()))
    output_dtype = raw["semantic_attrs"].get("output_data_type") or value_abi["scalar_dtype"]
    if (
        tuple(result_abi.get("scalar_lane_shape", ())) != lanes
        or int(result_abi.get("scalar_lane_count", 1)) != prod(lanes)
        or result_abi["scalar_dtype"] != output_dtype
    ):
        raise CodegenError("TIR block-FP8 output ABI disagrees with output_lanes or declared output dtype.")
    value_shape = _static_shape(value_abi, "logical_shape")
    value_local = _static_shape(value_abi, "local_capacity_shape")
    result_local = _static_shape(result_abi, "local_capacity_shape")
    if len(value_shape) != 2 or len(result_local) != 2:
        raise CodegenError("TIR block-FP8 renderer requires rank-two GEMV buffers.")
    local_names = _scoped_local_names(raw, _BLOCK_FP8_LOCALS)
    local_n = local_names["local_n_offsets"]
    local_m = prod(result_local[:-1], start=1)
    # A native-GGUF multi-row call (a CPU prefill chunk) may carry any number of
    # token rows; the cpu_worker template quantizes each row once and applies
    # every weight row it reads to all of them, naming its row loop bfp_local_m.
    # Only the C++ CPU path uses that name; the Triton SIMT replay (nvidia/amd/
    # ascend) owns a row loop spelled linear_row, so leave those calls untouched.
    native_rows = local_m != 1 and encoding is not None and raw.get("platform") == "cpu"
    if native_rows:
        local_names = {**local_names, "linear_row": "bfp_local_m"}
    # The decode GEMV replays one owner-local row at a time: row r reads its own
    # activation row and walks K in the same order a single-row decode call
    # does. The SIMT template owns that row loop, so only it may accept M>1;
    # every other variant keeps the single-row contract.
    multirow_capable = raw.get("family") == "block_fp8" and raw.get("variant") in ("simt", "q4_wmma")
    active_rows = emit_active_extent(result_abi, 0)
    dynamic_rows = result_abi.get("active_shape_data") and active_rows != str(local_m)
    if local_m != 1 and not multirow_capable and not native_rows:
        raise CodegenError(
            f"TIR block-FP8 {raw.get('variant')!r} variant requires exactly one owner-local row; got {local_m}."
        )
    # IQ4_XS SIMT can replay every row when the row-limited Q8 variants are
    # inapplicable. The native one-row schedules check their shape below.
    if (
        local_m > _MAX_OWNER_LOCAL_ROWS
        and encoding != "IQ4_XS"
        and not dynamic_rows
        and not native_rows
        and raw.get("platform") != "hexagon"
        and raw.get("variant") != "q4_wmma"
    ):
        raise CodegenError(f"TIR block-FP8 supports at most {_MAX_OWNER_LOCAL_ROWS} owner-local rows; got {local_m}.")
    if local_m != 1 and prod(value_local[:-1], start=1) != local_m:
        raise CodegenError("TIR block-FP8 activation/result owner-local rows must match.")
    row_coordinate = local_names["linear_row"] if local_m != 1 else None
    output_domain = _scalar_last_axis_domain(
        result_abi, local_n, owner="TIR block-FP8 output", row_coordinate=row_coordinate
    )
    value_domain = _scalar_last_axis_domain(
        value_abi, "0", owner="TIR block-FP8 activation", row_coordinate=row_coordinate
    )
    global_n = output_domain["global_scalar"]
    global_k_size = _scalar_logical_axis_extent(value_abi, -1)
    global_n_size = _scalar_logical_axis_extent(result_abi, -1)
    paired_swiglu = raw["semantic_attrs"].get("paired_swiglu", False)
    weight_n_size = global_n_size * (2 if paired_swiglu else 1)
    prequantized = raw["parameters"].get("prequantize_q8_1", False)
    global_k_size, block_n, block_k, precision, row_bytes, int8_weight_only = _validate_block_fp8_operands(
        raw, encoding, value_abi, scale_abi, weight, scale, value_shape, value_domain, result_abi,
        lanes, global_k_size, weight_n_size, output_dtype, prequantized,
        paired_swiglu=paired_swiglu, local_m=local_m, global_n_size=global_n_size, output_domain=output_domain,
    )
    # Each UINT8 row of a native GGUF weight holds one output row's packed blocks.
    if encoding is None:
        weight_row = emit_local_scalar_offset(weight["abi"], (local_n, "0"))
    else:
        bounds = {local_n: output_domain["capacity"]} if raw.get("platform") == "ascend" else None
        weight_row = _native_gguf_row_start(
            weight["abi"], local_n, "Native GGUF quantized GEMV", bounded_vars=bounds,
        )
    scale_row = emit_global_scalar_offset(
        scale_abi,
        (f"({global_n}) // {block_n}", f"({value_domain['global_scalar']}) // {block_k}"),
    )
    value_base = f"({_pointer(value)} + ({value_domain['owner_base_offset']}))"
    context = {
        "value": value_base,
        # Row 0 for a single-row call (byte-identical spelling), the loop row's
        # own activation row otherwise.
        "value_row": (value_base if local_m == 1 else f"({_pointer(value)} + ({value_domain['offset']}))"),
        "local_m": local_m,
        **({"active_rows": active_rows} if dynamic_rows else {}),
        "local_names": local_names,
        "local_m_capacity": local_m,
        "weight": _pointer(weight),
        "scale": _pointer(scale),
        "result": _pointer(result),
        "local_n_capacity": output_domain["capacity"],
        "active_n": emit_active_extent(result_abi, 1),
        "n_mask": output_domain["active"],
        "global_n": global_n,
        "weight_row_offset": weight_row,
        "scale_row_offset": scale_row,
        "destination_offset": output_domain["offset"],
        "k": value_domain["capacity"],
        "block_k": block_k,
        "tile_n": int(raw["parameters"]["tile_n"]),
        "weight_encoding": encoding,
        "dequant_mma_splits": raw["parameters"].get("dequant_mma_splits", 1),
        "scaled_accumulation": _scaled_accumulation_mode(
            raw, precision.get("activation_quantization", "dynamic_fp8"), block_k
        ),
        "activation_quantization": precision.get("activation_quantization", "dynamic_fp8"),
        "weight_dequant_type": _triton_dtype(precision["weight_dequant_dtype"])
        if precision.get("weight_dequant_dtype") is not None
        else "None",
    }
    _configure_weight_only_gemv(
        raw, context, encoding, int8_weight_only, weight, scale, value_abi, scale_abi,
        block_n, block_k, global_k_size, global_n_size, weight_n_size, local_m, output_domain, paired_swiglu,
        value_domain,
    )
    if raw["semantic_attrs"].get("int8_plane_screen"):
        n, k = global_n_size, global_k_size
        if (not int8_weight_only or not context["int8_vector_load"] or local_m != 1
                or (n, k) != (248320, 2048) or output_domain["capacity"] != n or value_domain["capacity"] != k
                or _static_shape(weight["abi"], "local_capacity_shape") != (n, k)
                or _contiguous_vector_strides(value) != (k, 1)
                or _contiguous_vector_strides(scale) != (k // block_k, 1)
                or _contiguous_vector_strides(result) != (n, 1)
                or scale_abi["scalar_dtype"] != "float16" or result_abi["scalar_dtype"] != "float32"):
            raise CodegenError("INT8 head screening requires complete aligned contiguous device buffers.")
        slots = {}
        lower = n // 8
        screen_slots = (
            ("upper", "float32", n), ("lower", "float32", lower),
            ("max", "float32", -(-lower // 1024)), ("threshold", "float32", 1),
            ("candidates", "int32", n), ("count", "int32", 1),
        )
        if any(value["formal"] == "screen_final_count" for value in raw["workspaces"]):
            screen_slots += (("final_candidates", "int32", n), ("final_count", "int32", 1))
        for name, dtype, extent in screen_slots:
            binding = _buffer(raw, "workspaces", f"screen_{name}")
            abi = binding["abi"]
            if (_static_shape(abi, "local_capacity_shape") != (extent,)
                    or abi["scalar_dtype"] != dtype or tuple(abi["scalar_storage_strides"]) != (1,)):
                raise CodegenError(f"Invalid INT8 head screen workspace for {name}.")
            slots[name] = _pointer(binding)
        screen_attr = raw["semantic_attrs"].get("int8_plane_screen")
        context.update(int8_plane_screen=slots, screen_lower_size=lower,
                       screen_partial_size=-(-lower // 1024),
                       int8_plane_screen_layout=("dp4a_3_3_2" if screen_attr == "dp4a_3_3_2" else "hi4_mid2_lo2"))
    parameters = raw["parameters"]
    _configure_ascend_block_fp8(
        raw,
        parameters,
        context,
        weight_abi,
        weight,
        value_abi,
        result_abi,
        result,
        value,
        value_domain,
        output_domain,
        global_n_size,
        global_k_size,
        local_m,
        encoding,
        row_bytes,
        result_local,
    )

    return _configure_native_block_fp8(
        raw,
        context,
        weight,
        value_abi,
        result_abi,
        value,
        scale,
        result,
        encoding,
        global_k_size,
        global_n_size,
        local_m,
        row_bytes,
        lanes,
        value_domain,
        output_domain,
        prequantized,
    )


def _configure_weight_only_gemv(
    raw, context, encoding, int8_weight_only, weight, scale, value_abi, scale_abi,
    block_n, block_k, global_k_size, global_n_size, weight_n_size, local_m, output_domain, paired_swiglu,
    value_domain,
):
    if encoding == "NVFP4":
        from flagmega.codegen.triton.programs.kernel_programs import nvfp4_gemv_schedule
        from flagmega.ir.ops.nn.quantized.pack_nvfp4_weight import NVFP4_GLOBAL_SCALE

        weight_abi = weight["abi"]
        if (not raw["parameters"].get("nvfp4_gemv") or raw["variant"] != "simt"
                or value_domain["capacity"] != global_k_size or global_k_size % 32
                or block_n != 1 or block_k != 16 or weight_abi["scalar_dtype"] != "uint8"
                or _static_shape(weight_abi, "logical_shape") != (global_n_size, global_k_size // 2)
                or tuple(weight_abi["scalar_storage_strides"])[-1] != 1
                or tuple(weight_abi["scalar_storage_strides"])[-2] % 16
                or scale_abi["scalar_dtype"] != "uint8" or tuple(scale_abi["scalar_storage_strides"])[-1] != 1):
            raise CodegenError("SM120 NVFP4 GEMV requires aligned packed rows, block-16 scales and unsharded K.")
        tile, chunk, vec = nvfp4_gemv_schedule(global_k_size, output_domain["capacity"])
        context.update(nvfp4_weight_only=True, nvfp4_tile_n=tile, nvfp4_chunk_k=chunk, nvfp4_vec=vec,
                       nvfp4_rows_per_warp=4 if global_k_size > 4096 else tile,
                       nvfp4_unroll=4 if global_k_size == 8192 and tile == 2 else None,
                       nvfp4_value_stride=value_abi["scalar_storage_strides"][-1],
                       nvfp4_global_scale=NVFP4_GLOBAL_SCALE)
    if int8_weight_only:
        tile_k = min(block_k, context["k"], 128)
        weight_abi = weight["abi"]
        weight_strides = _contiguous_vector_strides(weight)
        vector_load = (
            block_k in (32, 128) and context["k"] % 128 == 0
            and weight_strides == (context["k"], 1)
            and weight_abi["alignment_bytes"] >= 16
            and weight_abi["pool_byte_offset"] % 16 == 0
            and "view_byte_offset" not in weight_abi
        )
        if vector_load:
            tile_k = 128
        context.update(
            int8_weight_only=True,
            int8_shape_tuning=raw["parameters"].get("int8_shape_tuning", False),
            int8_tile_n=min(context["tile_n"], 1 << (context["local_n_capacity"] - 1).bit_length()),
            int8_tile_k=1 << (tile_k - 1).bit_length(),
            int8_weight_stride=weight_strides[-1],
            int8_scale_stride=scale_abi["scalar_storage_strides"][-1],
            int8_value_stride=value_abi["scalar_storage_strides"][-1],
            int8_vector_load=vector_load,
            int8_narrow_offsets=vector_load and weight_n_size * context["k"] <= (1 << 31),
        )
        if paired_swiglu:
            context.update(int8_swiglu_weight_offset=global_n_size * context["k"],
                           int8_swiglu_scale_offset=global_n_size * (context["k"] // block_k))
        # This dispatch parameter also identifies the existing independent LM head task domain.
        if raw["parameters"].get("int8_chunk_k"):
            context["int8_chunk_k"] = raw["parameters"]["int8_chunk_k"]


def _configure_amd_q4_0x8_wmma(
    raw, context, weight, value_abi, result_abi, result, encoding, global_k_size, global_n_size, local_m,
    lanes, value_domain, output_domain,
):
    # One ordinary CTA per 128x128 tile of the whole [M, N] result: dense rows on both sides.
    lane_count = prod(lanes)
    if (encoding != "Q4_0X8" or context["activation_quantization"] != "fp16_operands"
            or value_domain["capacity"] != global_k_size or output_domain["capacity"] != global_n_size
            or global_k_size % 64
            or tuple(value_abi["scalar_storage_strides"]) != (global_k_size, 1)
            or tuple(result_abi["scalar_storage_strides"]) != (global_n_size, lane_count)
            or result_abi["scalar_dtype"] not in ("float32", "float16")):
        raise CodegenError("Q4_0X8 WMMA tiles require dense [M, K] activations and dense [M, N] results.")
    context.update(
        amd_q4_0x8_wmma=True, cpp_task_mapping="independent-cta",
        wmma_tile_m=raw["parameters"]["tile_m"], wmma_tile_n=raw["parameters"]["tile_n"],
        wmma_m=local_m, wmma_n=global_n_size, wmma_k=global_k_size,
        wmma_row_bytes=global_k_size // 256 * 144,
        wmma_value=context["value"],
        wmma_weight=f"({_pointer(weight)} + ({_native_gguf_row_start(weight['abi'], '0', 'Q4_0X8 WMMA')}))",
        wmma_result=f"({_pointer(result)} + ({output_domain['owner_base_offset']}))",
    )


def _configure_native_block_fp8(
    raw,
    context,
    weight,
    value_abi,
    result_abi,
    value,
    scale,
    result,
    encoding,
    global_k_size,
    global_n_size,
    local_m,
    row_bytes,
    lanes,
    value_domain,
    output_domain,
    prequantized,
):
    if raw.get("variant") == "cooperative_wgmma":
        from flagmega.codegen.triton.renderers.quantized.block_fp8.cooperative import cooperative_block_context

        return cooperative_block_context(
            raw, context, {"value": value, "weight": weight, "weight_scale": scale}, result
        )
    if raw["parameters"].get("iq4_schedule"):
        context.update(_iq4_row_task_context(raw, context, weight["abi"], global_n_size, global_k_size, local_m))
        if context["dp4a_tile_n"] >= 1:
            if (
                value_abi["scalar_dtype"] != "float32"
                or result_abi["scalar_dtype"] != "float32"
                or value_domain["capacity"] != global_k_size
                or output_domain["capacity"] != global_n_size
                or tuple(value_abi["scalar_storage_strides"])[-1] != 1
                or tuple(result_abi["scalar_storage_strides"])[-1] != prod(lanes)
            ):
                raise CodegenError("IQ4_XS row tasks require dense FP32 activation and output rows.")
            context.update(_iq4_projection_alignment(value_abi, weight["abi"]))
    elif raw["parameters"].get("iq4_xs_dp4a"):
        context.update(_iq4_dp4a_context(raw, context, value_abi, weight["abi"], global_n_size, global_k_size, local_m))
    if raw["parameters"].get("amd_q4_0x8_wmma"):
        _configure_amd_q4_0x8_wmma(
            raw, context, weight, value_abi, result_abi, result, encoding,
            global_k_size, global_n_size, local_m, lanes, value_domain, output_domain,
        )
    if raw["parameters"].get("amd_q4_k_dp4a") or raw["parameters"].get("amd_q6_k_dp4a"):
        context["amd_q4_k_dp4a"] = bool(raw["parameters"].get("amd_q4_k_dp4a"))
        context["amd_q6_k_dp4a"] = bool(raw["parameters"].get("amd_q6_k_dp4a"))
        context["dp4a_tile_n"] = raw["parameters"]["dp4a_tile_n"]
    if raw["parameters"].get("q6_k_dp4a"):
        if (
            encoding != "Q6_K"
            or context["activation_quantization"] != "ggml_q8_1"
            or local_m != 1
            or global_k_size % 512
            or tuple(weight["abi"]["scalar_storage_strides"]) != (row_bytes, 1)
        ):
            raise CodegenError("Q6_K DP4A requires one Q8_1 activation row and dense pairs of K256 blocks.")
        if prequantized:
            context.update(
                q6_k_dp4a_prequantized=True,
                active_n=f"({context['active_n']}) * {prod(lanes)}",
                q6_k_swiglu_up_offset=(
                    global_n_size * row_bytes if raw["semantic_attrs"].get("paired_swiglu") else 0
                ),
                k=global_k_size,
                weight_base_offset=emit_local_scalar_offset(weight["abi"], ("0", "0")),
                destination_base_offset=output_domain["owner_base_offset"],
            )
        else:
            context["q6_k_dp4a"] = True
        weight_abi = weight["abi"]
        context["q6_k_aligned_words"] = weight_abi["alignment_bytes"] >= 4 and weight_abi["pool_byte_offset"] % 4 == 0
    if raw["parameters"].get("q5_k_dp4a"):
        weight_abi = weight["abi"]
        tile = raw["parameters"].get("dp4a_tile_n")
        if (
            encoding != "Q5_K"
            or context["activation_quantization"] != "ggml_q8_1_ds4"
            or local_m != 1
            or global_k_size % 256
            or tile not in (4, 8)
            or tuple(weight_abi["scalar_storage_strides"]) != (row_bytes, 1)
        ):
            raise CodegenError("Q5_K DP4A requires one DS4 activation row and dense K256 blocks.")
        context.update(
            q5_k_dp4a=True,
            dp4a_tile_n=tile,
            q5_k_aligned_words=(weight_abi["alignment_bytes"] >= 4 and weight_abi["pool_byte_offset"] % 4 == 0),
        )
    q5_v4 = raw["parameters"].get("q5_k_dp4a_v4")
    if q5_v4 or raw["parameters"].get("q5_k_dp4a_v3"):
        weight_abi = weight["abi"]
        from flagmega.codegen.triton.programs.kernel_programs import q5_v4_geometry_supports_k

        supported_k = (
            q5_v4_geometry_supports_k(raw["parameters"], global_k_size) if q5_v4 else global_k_size in (512, 2048)
        )
        if (
            encoding != "Q5_K"
            or context["activation_quantization"] != "ggml_q8_1_ds4"
            or local_m != 1
            or not supported_k
            or tuple(weight_abi["scalar_storage_strides"]) != (row_bytes, 1)
        ):
            raise CodegenError(
                "Direct Q5_K DP4A requires one DS4 activation row and dense weights with supported K geometry."
            )
        context.update(
            dp4a_tile_n=raw["parameters"]["dp4a_tile_n"],
            dp4a_warps=raw["parameters"]["dp4a_warps"],
            q5_k_aligned_vectors=weight_abi["alignment_bytes"] >= 16 and weight_abi["pool_byte_offset"] % 16 == 0,
        )
        if q5_v4:
            context.update(
                q5_k_dp4a_v4=True,
                q5_v4_cache=raw["parameters"].get("dp4a_cache", ""),
                q5_v4_header=raw["parameters"].get("dp4a_vector_header", True),
                q5_v4_prefetch=raw["parameters"].get("dp4a_prefetch", "none"),
                q5_v4_pipeline=raw["parameters"].get("dp4a_pipeline", False),
                q5_vector_source=(
                    value_abi["scalar_dtype"] == "float32"
                    and value_abi["alignment_bytes"] >= 16
                    and value_abi["pool_byte_offset"] % 16 == 0
                ),
            )
        else:
            context["q5_k_dp4a_v3"] = True
    if raw["parameters"].get("q5_k_dp4a_v2"):
        tile = raw["parameters"].get("dp4a_tile_n")
        warps = raw["parameters"].get("dp4a_warps")
        weight_abi = weight["abi"]
        if (
            encoding != "Q5_K"
            or context["activation_quantization"] != "ggml_q8_1_ds4"
            or local_m != 1
            or global_k_size <= 0
            or global_k_size % 512
            or tuple(weight_abi["scalar_storage_strides"]) != (row_bytes, 1)
        ):
            raise CodegenError("Warp Q5_K DP4A requires one DS4 activation row and dense K512 pairs.")
        context.update(
            q5_k_dp4a_v2=True,
            dp4a_tile_n=tile,
            dp4a_warps=warps,
            q5_k_aligned_words=(weight_abi["alignment_bytes"] >= 4 and weight_abi["pool_byte_offset"] % 4 == 0),
        )

    return context


def _configure_ascend_block_fp8(
    raw,
    parameters,
    context,
    weight_abi,
    weight,
    value_abi,
    result_abi,
    result,
    value,
    value_domain,
    output_domain,
    global_n_size,
    global_k_size,
    local_m,
    encoding,
    row_bytes,
    result_local,
):
    if raw.get("platform") == "ascend" and parameters.get("wide_schedule") == "proj":
        context["tile_n"], tasks = ascend_wide_proj_geometry(
            context["local_n_capacity"],
            parameters,
            parameters["ascend_vector_cores"],
        )
        context["wide_schedule"] = "proj"
        context["persistent_ascend"] = parameters.get("persistent_ascend", False)
        context["wide_proj_full_tiles"] = context["local_n_capacity"] % context["tile_n"] == 0 and all(
            emit_active_extent(result_abi, axis) == str(extent) for axis, extent in enumerate(result_local)
        )
        if parameters.get("planar_q4_0") is True:
            layout = parameters.get("planar_q4_layout", "matrix")
            tile_k = parameters.get("planar_q4_tile_k", min(global_k_size & -global_k_size, 512))
            tile_n = context["tile_n"]
            if (
                encoding != "Q4_0"
                or weight_abi["storage"] not in ("rdata", "parameter")
                or context["local_n_capacity"] != global_n_size
                or tuple(weight_abi["scalar_storage_strides"]) != (row_bytes, 1)
                or type(tile_k) is not int
                or tile_k < 32
                or tile_k & (tile_k - 1)
                or global_k_size % tile_k
                or layout not in ("matrix", "row", "tiled_k_major", "tiled_transposed_f16_codes")
                or layout in ("tiled_k_major", "tiled_transposed_f16_codes")
                and global_n_size % tile_n
            ):
                raise CodegenError("Invalid Ascend planar Q4_0 projection ABI.")
            if layout == "tiled_transposed_f16_codes" and (
                not context["wide_proj_full_tiles"]
                or local_m != 1
                or weight_abi["pool_byte_offset"] % 2
                or value_abi["scalar_storage_strides"][-1] != 1
                or result_abi["scalar_storage_strides"][-1] != 1
            ):
                raise CodegenError("FP16-code Ascend projections require aligned, dense GEMV buffers.")
            context.update(
                planar_q4_layout=layout,
                planar_q4_tile_k=tile_k,
                planar_q4_expand_scales=parameters.get("planar_q4_expand_scales", False),
            )
            if splits := parameters.get("planar_q4_inline_splits"):
                from flagmega.codegen.triton.layout.physical_access import simplify_affine_index

                cores = parameters["ascend_vector_cores"]
                geometry = ascend_inline_f16_projection_geometry(global_n_size, global_k_size, cores)
                if (
                    layout != "tiled_transposed_f16_codes"
                    or result_abi["scalar_dtype"] != "float32"
                    or geometry != (tile_n, splits)
                ):
                    raise CodegenError("Invalid geometry for inline Split-K Ascend GEMV.")
                partials = _buffer(raw, "workspaces", "partials")
                abi = partials["abi"]
                tiles = global_n_size // tile_n
                if (
                    abi["scalar_dtype"] != "float32"
                    or _static_shape(abi, "logical_shape") != (tiles, splits, tile_n)
                    or tuple(abi["scalar_storage_strides"]) != (splits * tile_n, tile_n, 1)
                ):
                    raise CodegenError("Inline Split-K Ascend GEMV has an incompatible partials workspace.")

                def bound_pointer(buffer, dtype):
                    binding = buffer["abi"]
                    if "view_byte_offset" in binding or binding.get("pool_scope_stride_bytes", 0):
                        raise CodegenError("Inline Split-K Ascend GEMV requires static, chip-local buffers.")
                    return buffer["runtime_argument"], dtype, binding["pool_byte_offset"]

                if any(
                    simplify_affine_index(domain["owner_base_offset"]) != "0"
                    for domain in (value_domain, output_domain)
                ):
                    raise CodegenError("Inline Split-K Ascend GEMV requires complete owner-local rows.")
                context.update(
                    ascend_split_k_vocab={
                        "prepare": False,
                        "cores": tasks,
                        "tail": tiles,
                        "splits": splits,
                        "gemv_bindings": (
                            bound_pointer(value, value_abi["scalar_dtype"]),
                            bound_pointer(weight, "float16"),
                            bound_pointer(partials, "float32"),
                        ),
                        "reduce_bindings": (
                            bound_pointer(partials, "float32"),
                            bound_pointer(result, "float32"),
                        ),
                    },
                    ascend_vocab_phase="gemv",
                )
    # A single dense owner permits a row-base ABI for the persistent helper.
    if (
        raw.get("platform") == "ascend"
        and raw["variant"] == "simt"
        and (encoding in ("Q4_0", "Q8_0"))
        and (raw["parameters"].get("wide_schedule") == "vocab")
    ) and (
        local_m == 1
        and output_domain["capacity"] == global_n_size
        and (tuple(value_abi["scalar_storage_strides"])[-1] == value_domain["lane_count"])
        and (tuple(result_abi["scalar_storage_strides"])[-1] == output_domain["lane_count"])
        and (tuple(weight_abi["scalar_storage_strides"]) == (row_bytes, 1))
        and (weight_abi["pool_byte_offset"] % 2 == 0)
    ):
        if weight_abi["coordinate_space"] == "canonical_global":
            output_base = emit_logical_coordinate(result_abi, 1, ("0", "0"))
            weight_base = emit_global_scalar_offset(
                weight_abi,
                (f"({output_base}) * {output_domain['lane_count']}", "0"),
            )
        else:
            weight_base = emit_local_scalar_offset(weight_abi, ("0", "0"))
        context.update(
            wide_schedule="vocab",
            persistent_ascend=raw["parameters"].get("persistent_ascend", False),
            vocab_weight_base=weight_base,
            vocab_destination_base=output_domain["owner_base_offset"],
        )
    _configure_planar_vocab(raw, parameters, context, global_n_size, result_abi, output_domain)


def _configure_planar_vocab(raw, parameters, context, global_n_size, result_abi, output_domain):
    if parameters.get("wide_schedule") == "vocab" and parameters.get("planar_q4_0"):
        layout = raw["parameters"].get("planar_q4_0_layout")
        if context.get("wide_schedule") != "vocab" or layout not in {
            "matrix",
            "row",
            "tiled_transposed",
            "tiled_transposed_f16_codes",
        }:
            raise CodegenError("Planar Q4_0 requires a dense, complete Ascend GEMV weight ABI.")
        if layout.startswith("tiled_transposed") and output_domain["capacity"] % context["tile_n"]:
            raise CodegenError("Tile-transposed Q4_0 requires complete output tiles.")
        context.update(planar_q4_0_layout=layout, planar_q4_0_tile_k=raw["parameters"]["tile_k"])
        tail_n = raw["parameters"].get("planar_q4_0_tail_n", 0)
        if type(tail_n) is not int or (
            tail_n
            and (
                layout != "tiled_transposed"
                or tail_n < 32
                or tail_n >= context["tile_n"]
                or tail_n & (tail_n - 1)
                or context["tile_n"] % tail_n
            )
        ):
            raise CodegenError("Planar Q4_0 tail slices must evenly subdivide a transposed output tile.")
        context["planar_q4_0_tail_n"] = tail_n
        if parameters.get("planar_q4_0_split_k"):
            from flagmega.codegen.triton.implementation import ascend_split_k_vocab_geometry

            tile = context["tile_n"]
            cores = parameters["ascend_vector_cores"]
            k = context["k"]
            if (
                layout != "tiled_transposed_f16_codes"
                or result_abi["scalar_dtype"] != "float32"
                or k < 256
                or k & (k - 1)
                or global_n_size // tile < cores
            ):
                raise CodegenError("Split-K Ascend GEMV requires whole output tiles and power-of-two K.")
            full, tail, splits = ascend_split_k_vocab_geometry(global_n_size, k, tile, cores)
            coeff = _buffer(raw, "workspaces", "activation_coefficients")
            if _static_shape(coeff["abi"], "logical_shape") != (k + k // 32,):
                raise CodegenError("Split-K Ascend GEMV has an incompatible coefficient workspace.")
            partials = "None"
            if tail:
                scratch = _buffer(raw, "workspaces", "tail_partials")
                shape = _static_shape(scratch["abi"], "logical_shape")
                if shape != (tail, splits, tile):
                    raise CodegenError(f"Split-K Ascend GEMV requires partials {(tail, splits, tile)}, got {shape}.")
                partials = _pointer(scratch)
            context["ascend_split_k_vocab"] = {
                "coefficients": _pointer(coeff),
                "partials": partials,
                "cores": cores,
                "full": full,
                "tail": tail,
                "splits": splits,
            }
            context["ascend_vocab_phase"] = "gemv"


def _validate_block_fp8_operands(
    raw, encoding, value_abi, scale_abi, weight, scale, value_shape, value_domain, result_abi,
    lanes, global_k_size, weight_n_size, output_dtype, prequantized, *,
    paired_swiglu, local_m, global_n_size, output_domain,
):
    activation_extent = global_k_size
    row_bytes = None
    if prequantized:
        if (value_shape != (1, activation_extent) or value_abi["scalar_dtype"] != "uint8"
                or activation_extent <= 0 or activation_extent % (16 * Q8_1_RECORD_BYTES)
                or tuple(value_abi["scalar_storage_strides"]) != (activation_extent, 1)
                or value_abi["alignment_bytes"] < 16 or value_abi["pool_byte_offset"] % 16
                or tuple(result_abi["scalar_storage_strides"]) != (global_n_size, prod(lanes))
                or output_dtype != "float32"):
            raise CodegenError("Prepared Q6_K requires dense aligned Q8_1 input and float32 output.")
        global_k_size = activation_extent // Q8_1_RECORD_BYTES * 32
    block_n, block_k = _semantic_weight_block_shape(
        raw,
        scales=(scale_abi, ),
        global_n=weight_n_size,
        global_k=global_k_size,
        owner="TIR block-FP8",
    )
    if (encoding not in (None, "NVFP4", "IQ4_XS", "Q4_0", "Q4_0X8", "Q4_1", "Q4_K", "Q5_0", "Q5_K", "Q8_0", "Q6_K")
            and not (raw.get("platform") == "ascend" and encoding == "IQ4_NL")):
        raise CodegenError(f"Unsupported native GGUF weight encoding {encoding!r}.")
    try:
        precision = normalize_block_scaled_precision(raw["semantic_attrs"], "TIR block-FP8")
    except IRSchemaError as error:
        raise CodegenError(str(error)) from error
    q8_activations = precision.get("activation_quantization") == "q8_1_rne"
    if q8_activations and (encoding != "IQ4_XS" or value_abi["scalar_dtype"] != "bfloat16"
                           or int(value_abi.get("scalar_lane_count", 1)) != 1):
        raise CodegenError("TIR block-FP8 q8_1_rne activations require scalar BF16 activations and IQ4_XS weights.")
    _require_native_activation(precision, (value_abi,), "TIR block-FP8")
    int8_weight_only = (encoding is None and weight["abi"]["scalar_dtype"] in {"int8", "uint8"}
                        and precision == {"activation_quantization": "none"})
    if paired_swiglu and not (encoding == "Q6_K" and prequantized) and (not int8_weight_only or local_m != 1
                         or output_domain["capacity"] != global_n_size
                         or _static_shape(weight["abi"], "local_capacity_shape") != (weight_n_size, global_k_size)
                         or _contiguous_vector_strides(weight) != (global_k_size, 1)
                         or _contiguous_vector_strides(scale) != (global_k_size // 128, 1)):
        raise CodegenError("Paired INT8 SwiGLU requires a single activation row and contiguous gate/up matrices.")
    scale_dtypes = {"float16", "float32"} if int8_weight_only else {"float32"}
    if precision and encoding is None and (value_abi["scalar_dtype"] not in {"float16", "bfloat16", "float32"}
                      or (weight["abi"]["scalar_dtype"] != "float8_e4m3fn" and not int8_weight_only)
                      or scale_abi["scalar_dtype"] not in scale_dtypes
                      or int(value_abi.get("scalar_lane_count", 1)) != 1
                      or int(scale_abi.get("scalar_lane_count", 1)) != 1):
        raise CodegenError("TIR block-FP8 precision overrides require scalar F16/BF16/F32 activations, "
                           "FP8 codes with FP32 scales or INT8 codes with FP16 or FP32 scales.")
    if precision.get("activation_quantization") == "dynamic_fp8_sm90" and value_abi["scalar_dtype"] != "bfloat16":
        raise CodegenError("SM90 reciprocal activation quantization requires scalar BF16 input.")
    if raw.get("variant") in {"mma", "cooperative_wgmma"} and not block_scaled_mma_supports_precision(
            precision, value_abi["scalar_dtype"], block_k=block_k):
        raise CodegenError("TIR block-FP8 MMA does not support the declared computation precision.")
    dequant_mma_splits = raw["parameters"].get("dequant_mma_splits", 1)
    if (type(dequant_mma_splits) is not int or dequant_mma_splits <= 0
            or dequant_mma_splits & (dequant_mma_splits - 1)):
        raise CodegenError("TIR block-FP8 dequant_mma_splits must be a positive power of two.")
    if dequant_mma_splits != 1 and (
            raw.get("variant") != "mma" or precision.get("activation_quantization") != "none"
            or value_domain["capacity"] % (dequant_mma_splits * block_k)):
        raise CodegenError("TIR block-FP8 dequant_mma_splits requires complete dequantized MMA scale blocks.")
    if encoding is not None and encoding != "NVFP4":
        from flagmega.ir.formats.quantized import BLOCK_BYTES, block_elements

        if value_domain["capacity"] != activation_extent:
            raise CodegenError("Native GGUF quantized GEMV requires an unsharded K axis.")
        block_elements_k = block_elements(encoding)
        weight_abi = weight["abi"]
        block_bytes = BLOCK_BYTES[encoding]
        if (raw["parameters"].get("planar_q4_0_split_k")
                or raw["parameters"].get("planar_q4_layout") == "tiled_transposed_f16_codes"):
            if encoding != "Q4_0":
                raise CodegenError("FP16-code Ascend GEMV requires Q4_0 weights.")
            block_bytes = 2 * (block_bytes - 2) + 2
        row_bytes = global_k_size // block_elements_k * block_bytes
        if (global_k_size % block_elements_k or weight_abi["scalar_dtype"] != "uint8"
                or _static_shape(weight_abi, "logical_shape") != (weight_n_size, row_bytes)
                or tuple(weight_abi["scalar_storage_strides"])[-1] != 1):
            raise CodegenError(f"{encoding} GEMV requires complete K{block_elements_k} blocks in contiguous "
                               "UINT8 rows.")
    return global_k_size, block_n, block_k, precision, row_bytes, int8_weight_only

def _iq4_dp4a_context(raw, context, value_abi, weight_abi, n, k, rows, *, gated=False):
    parameters = raw["parameters"]
    tile = parameters.get("dp4a_tile_n")
    v2 = parameters.get("iq4_xs_dp4a_v2", False)
    warps = parameters.get("dp4a_warps")
    valid_geometry = iq4_v2_geometry_supported(tile, warps, gated=gated) and k == 4096 if v2 else tile in (1, 2, 4)
    if (
        context["weight_encoding"] != "IQ4_XS"
        or context["activation_quantization"] != "ggml_q8_1_fp32"
        or rows != 1
        or not 0 < k <= 4096
        or k % 256
        or not valid_geometry
        or n % tile
        or tuple(weight_abi["scalar_storage_strides"]) != (k // 256 * 136, 1)
    ):
        raise CodegenError("IQ4_XS DP4A requires one FP32 Q8_1 activation row and complete row tasks.")
    aligned_words = weight_abi["alignment_bytes"] >= 4 and weight_abi["pool_byte_offset"] % 4 == 0
    result = {"iq4_xs_dp4a": True, "dp4a_tile_n": tile, "iq4_aligned_words": aligned_words}
    if v2:
        if tuple(value_abi["scalar_storage_strides"])[-1] != 1 or context["local_n_capacity"] != n:
            raise CodegenError("Warp IQ4_XS DP4A requires contiguous activations and the full output width.")
        aligned_u64 = weight_abi["alignment_bytes"] >= 8 and weight_abi["pool_byte_offset"] % 8 == 0
        cache = parameters.get("iq4_weight_cache", ".nc")
        if cache not in ("", ".cs", ".nc"):
            raise CodegenError("Unsupported IQ4_XS weight cache modifier.")
        magic_float = parameters.get("iq4_magic_float", False)
        if type(magic_float) is not bool or (magic_float and not gated):
            raise CodegenError("IQ4_XS magic-float decode requires a gated row task.")
        iq4_int8_dp4a = parameters.get("iq4_int8_dp4a", False)
        iq4_exact_div = parameters.get("iq4_exact_div", False)
        iq4_round_to_even = parameters.get("iq4_round_to_even", False)
        if any(type(flag) is not bool for flag in (iq4_int8_dp4a, iq4_exact_div, iq4_round_to_even)):
            raise CodegenError("IQ4_XS integer dot, exact division and rounding flags must be boolean.")
        if iq4_int8_dp4a and (warps > tile or magic_float):
            raise CodegenError("IQ4_XS integer dot requires whole-row tasks without magic-float decode.")
        result.update(
            iq4_xs_dp4a_v2=True,
            dp4a_warps=warps,
            iq4_weight_cache=cache,
            iq4_magic_float=magic_float,
            iq4_int8_dp4a=iq4_int8_dp4a,
            iq4_exact_div=iq4_exact_div,
            iq4_round_to_even=iq4_round_to_even,
            iq4_weight_alignment=8 if aligned_u64 else 4 if aligned_words else 1,
            iq4_wide_source=value_abi["alignment_bytes"] >= 16 and value_abi["pool_byte_offset"] % 16 == 0,
        )
    return result


def _gated_block_fp8_call(raw):
    from flagmega.codegen.triton.renderers.common import dense_row_abi

    value, weight, scale, gate = (_buffer(raw, "inputs", name) for name in ("value", "weight", "weight_scale", "gate"))
    result = _buffer(raw, "outputs", "result")
    rows, k = dense_row_abi(value["abi"], "float32")
    n, row_bytes = dense_row_abi(weight["abi"], "uint8")
    from flagmega.ir.formats.quantized import BLOCK_BYTES, block_elements

    encoding = raw["semantic_attrs"].get("weight_encoding")
    quantization = raw["semantic_attrs"].get("activation_quantization")
    if (encoding, quantization) not in {("IQ4_XS", "ggml_q8_1_fp32"), ("Q4_0", "none"), ("Q8_0", "none")}:
        raise CodegenError("Unsupported gated native weight/activation encoding.")
    elements = block_elements(encoding)
    if (
        k % elements
        or row_bytes != k // elements * BLOCK_BYTES[encoding]
        or dense_row_abi(scale["abi"], "float32") != (n, k // elements)
        or dense_row_abi(gate["abi"], "float32") != (rows, 4)
        or dense_row_abi(result["abi"], "float32") != (rows, 4 * n)
    ):
        raise CodegenError("Invalid gated native row or gate ABI.")
    context = {
        "value": _pointer(value),
        "weight": _pointer(weight),
        "gate": _pointer(gate),
        "result": _pointer(result),
        "k": k,
        "local_m": rows,
        "local_n_capacity": n,
        "logical_n": n,
        "n_gates": 4,
        "row_bytes": row_bytes,
        "tile_n": int(raw["parameters"]["tile_n"]),
        "weight_encoding": raw["semantic_attrs"].get("weight_encoding"),
        "activation_quantization": raw["semantic_attrs"].get("activation_quantization"),
        "writer_active": _canonical_writer_active(result["abi"]),
    }
    if raw["parameters"].get("iq4_xs_dp4a"):
        context.update(_iq4_dp4a_context(raw, context, value["abi"], weight["abi"], n, k, rows, gated=True))
    return context


def _iq4_row_task_context(raw, context, weight_abi, n, k, rows):
    from flagmega.codegen.triton.programs.kernel_programs import iq4_schedule_supports_k

    tile = raw["parameters"].get("dp4a_tile_n")
    if (
        context["weight_encoding"] != "IQ4_XS"
        or context["activation_quantization"] != "ggml_q8_1_fp32"
        or rows != 1
        or tile < 1
        or n % tile
        or not iq4_schedule_supports_k(raw["parameters"], k)
        or tuple(weight_abi["scalar_storage_strides"]) != (k // 256 * 136, 1)
    ):
        raise CodegenError("IQ4_XS DP4A requires one FP32 Q8_1 activation row and complete row tasks.")
    return _iq4_schedule_context(raw["parameters"])


def _iq4_schedule_context(parameters):
    return {
        "iq4_xs_dp4a": True,
        "dp4a_tile_n": parameters["dp4a_tile_n"],
        "dp4a_warps": parameters.get("dp4a_warps", 4),
        "iq4_schedule": parameters.get("iq4_schedule", "v3"),
        "iq4_exact_div": parameters.get("iq4_exact_div", True),
    }


def _iq4_projection_alignment(value_abi, weight_abi):
    def aligned(abi, width):
        return (
            abi["alignment_bytes"] >= width and abi["pool_byte_offset"] % width == 0 and "view_byte_offset" not in abi
        )

    return {
        "iq4_weight_alignment": next((width for width in (16, 8, 4) if aligned(weight_abi, width)), 1),
        "iq4_wide_source": aligned(value_abi, 16),
    }


def _scaled_accumulation_mode(raw, activation_quantization, block_k):
    """Validate a selected promotion schedule independently of FP8 storage.

    The FMA schedule combines both scales before promoting each raw MMA tile.
    Dequantized BF16 GEMM has no scaled promotion and keeps its own accumulator.
    """
    mode = raw["parameters"].get("scaled_accumulation", "compensated")
    if not isinstance(mode, str) or mode not in {"compensated", "fma"}:
        raise CodegenError("TIR scaled_accumulation must be compensated or fma.")
    cooperative = raw.get("family") in {"block_fp8", "matmul_glu"} and raw.get("variant") == "cooperative_wgmma"
    if mode == "fma" and (
        raw.get("variant") != "mma"
        and not cooperative
        or activation_quantization not in {"none", "dynamic_fp8_sm90"}
        or activation_quantization == "dynamic_fp8_sm90"
        and block_k < 32
    ):
        raise CodegenError("TIR scaled FMA requires SM90 MMA quantization and a complete MMA tile.")
    return mode


_BLOCK_FP8_LOCALS = (
    "projected",
    "linear_row",
    "local_n_tile",
    "local_n_start",
    "local_n_offsets",
    "n_mask",
    "weight_rows",
    "scale_rows",
    "destination_offsets",
)

_MATMUL_GLU_LOCALS = (
    "linear_row",
    "local_n_tile",
    "local_n_start",
    "local_n_offsets",
    "n_mask",
    "weight_rows",
    "up_weight_rows",
    "scale_rows",
    "destination_offsets",
    "glu_gate",
    "glu_up",
    # Tile-queue hook locals.
    "queue_counter",
    "queue_tile",
    "queue_step",
    "queue_next",
    "queue_claim",
    "queue_rows",
)


def _grid_addressable(abi: Mapping[str, object]) -> bool:
    """Whether every block of the grid can address any element of the buffer.

    The buffer must expose canonical logical coordinates and live in one memory
    instance shared by the whole chip, not in a per-block or per-die copy.
    """
    return (
        str(abi.get("coordinate_space")) == "canonical_global"
        and str(abi.get("memory_sharing_scope", "chip")) == "chip"
        and str(abi.get("pool_scope", "chip")) != "block"
        and int(abi.get("scalar_lane_count", 1)) == 1
    )


def _native_glu_global_rows(gate_abi, up_abi, result_abi, row: str, global_n_size: int) -> dict[str, object] | None:
    """Global-row addressing of a native GGUF MatMulGlu, when every block may use it.

    A schedule that hands any output row to any block (the tile-queue hook)
    needs both weights and the result to be grid-addressable. Each buffer is
    addressed through its own ABI, so gate and up keep independent layouts.
    """
    if not all(_grid_addressable(abi) for abi in (gate_abi, up_abi, result_abi)):
        return None
    if len(_static_shape(result_abi, "logical_shape")) != 2 or _static_shape(result_abi, "logical_shape")[0] != 1:
        return None
    return {
        "total": global_n_size,
        "row": row,
        "gate_weight_row_offset": emit_global_scalar_offset(gate_abi, (row, "0")),
        "up_weight_row_offset": emit_global_scalar_offset(up_abi, (row, "0")),
        "destination_offset": emit_global_scalar_offset(result_abi, ("0", row)),
    }


def _scoped_local_names(raw, names: Sequence[str]) -> dict[str, str]:
    """Map each kernel-local name to one that no bound argument of ``raw`` uses.

    A rendered call function binds its parameters to runtime argument names
    taken from editable IR values. A local that reuses one of them would
    rebind that argument, so a clashing local gets the first free ``_<n>``
    suffix instead.
    """
    taken = set(_call_runtime_arguments(raw))
    scoped: dict[str, str] = {}
    for name in names:
        candidate, suffix = name, 0
        while candidate in taken:
            suffix += 1
            candidate = f"{name}_{suffix}"
        taken.add(candidate)
        scoped[name] = candidate
    return scoped


def _matmul_glu_call(raw) -> dict[str, object]:
    value = _buffer(raw, "inputs", "value")
    gate_weight = _buffer(raw, "inputs", "gate_weight")
    up_weight = _buffer(raw, "inputs", "up_weight")
    gate_scale = _buffer(raw, "inputs", "gate_scale")
    up_scale = _buffer(raw, "inputs", "up_scale")
    result = _buffer(raw, "outputs", "result")
    value_shape = _static_shape(value["abi"], "logical_shape")
    value_local = _static_shape(value["abi"], "local_capacity_shape")
    result_abi = result["abi"]
    result_local = _static_shape(result_abi, "local_capacity_shape")
    if len(value_shape) != 2 or len(result_local) != 2:
        raise CodegenError("TIR MatMulGlu renderer requires rank-two GEMV buffers.")
    local_names = _scoped_local_names(raw, _MATMUL_GLU_LOCALS)
    local_n = local_names["local_n_offsets"]
    # Same row contract as block_fp8: the SIMT template replays decode-1's K
    # order once per owner-local row; every other variant stays single-row.
    local_m = prod(result_local[:-1], start=1)
    active_rows = emit_active_extent(result_abi, 0)
    dynamic_rows = result_abi.get("active_shape_data") and active_rows != str(local_m)
    multirow_capable = raw.get("family") == "matmul_glu" and raw.get("variant") == "simt"
    if local_m != 1 and not multirow_capable:
        raise CodegenError(
            f"TIR MatMulGlu {raw.get('variant')!r} variant requires exactly one owner-local row; got {local_m}."
        )
    if local_m > _MAX_OWNER_LOCAL_ROWS and not dynamic_rows and raw.get("platform") != "hexagon":
        raise CodegenError(f"TIR MatMulGlu supports at most {_MAX_OWNER_LOCAL_ROWS} owner-local rows; got {local_m}.")
    if local_m != 1 and prod(value_local[:-1], start=1) != local_m:
        raise CodegenError("TIR MatMulGlu activation/result owner-local rows must match.")
    row_coordinate = local_names["linear_row"] if local_m != 1 else None
    output_domain = _scalar_last_axis_domain(
        result_abi, local_n, owner="TIR MatMulGlu output", row_coordinate=row_coordinate
    )
    value_domain = _scalar_last_axis_domain(
        value["abi"], "0", owner="TIR MatMulGlu activation", row_coordinate=row_coordinate
    )
    global_n = emit_logical_coordinate(result_abi, 1, ("0", local_n))
    global_k_size = _scalar_logical_axis_extent(value["abi"], -1)
    global_n_size = _scalar_logical_axis_extent(result_abi, -1)
    block_n, block_k = _semantic_weight_block_shape(
        raw,
        scales=(gate_scale["abi"], up_scale["abi"]),
        global_n=global_n_size,
        global_k=global_k_size,
        owner="TIR MatMulGlu",
    )
    gate_encoding = raw.get("semantic_attrs", {}).get("gate_weight_encoding")
    up_encoding = raw.get("semantic_attrs", {}).get("up_weight_encoding")
    if gate_encoding != up_encoding:
        raise CodegenError("Native GGUF MatMulGlu requires matching gate/up encodings.")
    supported = (None, *BLOCK_BYTES) if raw.get("platform") in {"cpu", "hexagon"} else (None, "IQ4_XS", "Q4_K")
    if gate_encoding not in supported:
        raise CodegenError(f"Unsupported native GGUF MatMulGlu encoding {gate_encoding!r}.")
    try:
        precision = normalize_glu_activation_quantization(raw.get("semantic_attrs", {}), "TIR MatMulGlu")
    except IRSchemaError as error:
        raise CodegenError(str(error)) from error
    q8_activations = precision.get("activation_quantization") == "q8_1_rne"
    if q8_activations and (
        gate_encoding != "IQ4_XS"
        or value["abi"]["scalar_dtype"] != "bfloat16"
        or int(value["abi"].get("scalar_lane_count", 1)) != 1
    ):
        raise CodegenError("TIR MatMulGlu q8_1_rne activations require scalar BF16 activations and IQ4_XS weights.")
    native_activations = _require_native_activation(precision, (value["abi"],), "TIR MatMulGlu")
    if (
        precision
        and not (q8_activations or native_activations)
        and (
            value["abi"]["scalar_dtype"] != "bfloat16"
            or int(value["abi"].get("scalar_lane_count", 1)) != 1
            or any(weight["abi"]["scalar_dtype"] != "float8_e4m3fn" for weight in (gate_weight, up_weight))
            or any(
                scale["abi"]["scalar_dtype"] != "float32" or int(scale["abi"].get("scalar_lane_count", 1)) != 1
                for scale in (gate_scale, up_scale)
            )
        )
    ):
        raise CodegenError("SM90 reciprocal MatMulGlu requires scalar BF16 activations, FP8 weights and FP32 scales.")
    if gate_encoding is not None:
        elements = block_elements(gate_encoding)
        if global_k_size % elements:
            raise CodegenError(f"Native GGUF quantized MatMulGlu requires K divisible by {elements}.")
        if value_domain["capacity"] != global_k_size:
            # The packed kernel walks whole GGUF blocks from K = 0.
            raise CodegenError("Native GGUF quantized MatMulGlu requires an unsharded K axis.")
    # Each UINT8 row of a native GGUF weight holds one output row's packed blocks,
    # and the gate and up weights may be stored in different owner-local layouts.
    if gate_encoding is None:
        weight_row_offset = emit_local_scalar_offset(gate_weight["abi"], (local_n, "0"))
        up_weight_row_offset = emit_local_scalar_offset(up_weight["abi"], (local_n, "0"))
    else:
        weight_row_offset = _native_gguf_row_start(gate_weight["abi"], local_n, "Native GGUF quantized MatMulGlu")
        up_weight_row_offset = _native_gguf_row_start(up_weight["abi"], local_n, "Native GGUF quantized MatMulGlu")
    context = {
        "value": _pointer(value),
        "value_row": (_pointer(value) if local_m == 1 else f"({_pointer(value)} + ({value_domain['offset']}))"),
        "local_m": local_m,
        **({"active_rows": active_rows} if dynamic_rows else {}),
        "local_names": local_names,
        "gate_weight": _pointer(gate_weight),
        "up_weight": _pointer(up_weight),
        "gate_scale": _pointer(gate_scale),
        "up_scale": _pointer(up_scale),
        "result": _pointer(result),
        "local_n_capacity": result_local[-1],
        "active_n": emit_active_extent(result_abi, 1),
        "global_n": global_n,
        "weight_row_offset": weight_row_offset,
        "up_weight_row_offset": up_weight_row_offset,
        "gate_clamp_max": repr(raw.get("semantic_attrs", {}).get("gate_clamp_max")),
        "up_clamp": repr(raw.get("semantic_attrs", {}).get("up_clamp")),
        "scaled_accumulation": _scaled_accumulation_mode(
            raw, precision.get("activation_quantization", "dynamic_fp8"), block_k
        ),
        "activation_quantization": precision.get("activation_quantization", "dynamic_fp8"),
        "scale_row_offset": emit_global_scalar_offset(
            gate_scale["abi"],
            (f"({global_n}) // {block_n}", "0"),
        ),
        "destination_offset": output_domain["offset"],
        "n_mask": (f"{local_n} < ({emit_active_extent(result_abi, 1)})" if local_m == 1 else output_domain["active"]),
        "global_rows": (
            _native_glu_global_rows(
                gate_weight["abi"], up_weight["abi"], result_abi, local_names["queue_rows"], global_n_size
            )
            if gate_encoding is not None and local_m == 1
            else None
        ),
        "k": global_k_size,
        "block_k": block_k,
        "tile_n": int(raw["parameters"]["tile_n"]),
        "weight_encoding": gate_encoding,
    }
    if local_m > 1:
        context["source_row_offset"] = value_domain["offset"]
    if raw.get("variant") == "cooperative_wgmma":
        from flagmega.codegen.triton.renderers.quantized.block_fp8.matmul_glu_cooperative import cooperative_glu_context

        return cooperative_glu_context(
            raw,
            context,
            {
                "value": value,
                "gate_weight": gate_weight,
                "up_weight": up_weight,
                "gate_scale": gate_scale,
                "up_scale": up_scale,
            },
            result,
        )
    return context


def expand_sm120_prefill_projection(program, launch):
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

    calls = program["render_calls"]
    if not any(call.get("prefill_recipe") for call in calls):
        yield program, launch
        return
    if (len(calls) != 1 or len(program["entry_events"]) != 1 or program["device_functions"]
            or program["pipeline_schedule"] is not None or launch["requires_grid_wide_sync"]
            or "launch_recipe" not in launch):
        raise CodegenError("SM120 prefill projection requires an isolated kernel.")
    call, = calls
    parent = program["symbol"]
    if call.get("hc8_splits"):
        grid = [call["tiles_n"], call["hc8_splits"], 1]
        geometry = {"symbol": f"{parent}_split", "grid": grid}
        split = {**launch, **geometry}
        del split["launch_recipe"]
        split.pop("task_owner_partition", None)
        yield ({**program, **geometry, "phased_parent": parent,
                "render_calls": [{**call, "hc8_split_compute": True}]}, split)
        recipe = TaskLaunchRecipe.from_data(call["prefill_recipe"])
        geometry = {"grid": list(recipe.grid_upper_bound)}
        yield {**program, **geometry}, {**launch, **geometry, "launch_recipe": recipe.to_data()}
        return
    if call.get("q6_verify_m8"):
        if not call.get("verify_q8_input"):
            grid = [call["k"] // 128, call["verify_groups"], 1]
            geometry = {"symbol": f"{parent}_prepare", "grid": grid, "num_warps": 4}
            prepare = {**launch, **geometry}
            del prepare["launch_recipe"]
            prepare.pop("task_owner_partition", None)
            yield ({**program, **geometry, "phased_parent": parent,
                    "render_calls": [{**call, "verify_prepare": True}]}, prepare)
        recipe = TaskLaunchRecipe.from_data(call["prefill_recipe"])
        geometry = {"grid": list(recipe.grid_upper_bound), "num_warps": call["q6_warps"]}
        if call["q6_maxnreg"] is not None:
            geometry["maxnreg"] = call["q6_maxnreg"]
        yield {**program, **geometry}, {**launch, **geometry, "launch_recipe": recipe.to_data()}
        return
    for tasks_key, flag_key in (("q6_k_unpack_tasks", "q6_k_unpack"), ("hc8_unpack_tasks", "hc8_unpack")):
        if tasks := call.get(tasks_key):
            unpack_recipe = call.get("q6_k_unpack_recipe") if flag_key == "q6_k_unpack" else None
            grid = TaskLaunchRecipe.from_data(unpack_recipe).grid_upper_bound if unpack_recipe else (tasks, 1, 1)
            geometry = {"symbol": f"{parent}_unpack", "grid": list(grid), "num_warps": 8}
            unpack = {**launch, **geometry}
            del unpack["launch_recipe"]
            if unpack_recipe:
                unpack["launch_recipe"] = unpack_recipe
            unpack.pop("task_owner_partition", None)
            yield ({**program, **geometry, "phased_parent": parent,
                    "render_calls": [{**call, flag_key: True}]}, unpack)
            break
    recipe = TaskLaunchRecipe.from_data(call["prefill_recipe"])
    geometry = {"grid": list(recipe.grid_upper_bound)}
    if call.get("hc8_verify_m8"):
        geometry["num_warps"] = 8
    if call.get("q6_k_affine") or (
        call.get("weight_encoding") == "Q6_K" and tuple(call.get("prefill_tile", ())) == (64, 128, 64)
    ):
        geometry["num_warps"] = 8
    yield {**program, **geometry}, {**launch, **geometry, "launch_recipe": recipe.to_data()}
