# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gemv."""

from __future__ import annotations

from math import prod

from flagmega.codegen.triton.layout.physical_access import emit_active_extent
from flagmega.codegen.triton.renderers.common import (
    _active_prefix_size,
    _bounded_vector_tile,
    _buffer,
    _buffer_from_formals,
    _next_power_of_two,
    _pointer,
    _scalar_last_axis_domain,
    _scalar_logical_axis_extent,
    _static_shape,
    _triton_dtype,
)
from flagmega.codegen.triton.renderers.distributed.boxing import _canonical_writer_active
from flagmega.codegen.triton.renderers.matmul.weight_access import (
    _dense_weight_access as _dense_weight_access,
)
from flagmega.errors import CodegenError

# GCU400 2D matrix (CAPS 9.13) tile atoms: (K atom, N atom).  M is a
# power-of-two in [8, 256]; the compiler pads accumulators to GEMM_MIN_M=32
# rows and OACC_F32_LENGTH=128 columns (512B OACC slot).
_GCU_DSM_DTYPE_ATOMS = {
    "bfloat16": (32, 64),
    "float16": (32, 64),
    "float32": (16, 32),
    "int8": (64, 64),
    "uint8": (64, 64),
    "float8_e4m3fn": (64, 64),
    "float8_e5m2": (64, 64),
}
_GCU_DSM_DTYPE_ITEMSIZE = {
    "bfloat16": 2,
    "float16": 2,
    "float32": 4,
    "float64": 8,
    "int8": 1,
    "uint8": 1,
    "int32": 4,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
}
_GCU_DSM_M_LADDER = (256, 128, 64, 32, 16, 8)
_GCU_DSM_MAX_TILE = 256
_GCU_DSM_M_PAD = 32
_GCU_DSM_MIN_N = 16
_GCU_DSM_MIN_K = 16


def _gcu_dsm_tile_upper(value, *, name: str) -> int:
    if isinstance(value, bool):
        raise CodegenError(f"DenseMatMul mma {name} must be a positive power of two.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise CodegenError(f"DenseMatMul mma {name} must be an integer.") from error
    if parsed <= 0 or parsed & (parsed - 1):
        raise CodegenError(f"DenseMatMul mma {name} must be a positive power of two.")
    return parsed


def _gcu_dsm_positive_int(value, *, name: str) -> int:
    if isinstance(value, bool):
        raise CodegenError(f"DenseMatMul mma {name} must be a positive integer.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise CodegenError(f"DenseMatMul mma {name} must be an integer.") from error
    if parsed <= 0:
        raise CodegenError(f"DenseMatMul mma {name} must be a positive integer.")
    return parsed


def _gcu_dsm_ladder(atom: int, upper: int, cap: int, *, floor: int) -> tuple[int, ...]:
    values = []
    value = upper
    while value >= atom and value >= floor:
        if value <= cap:
            values.append(value)
        value //= 2
    if not values:
        # Small input extent: honor its (power-of-two) shape directly.
        values.append(cap)
    elif cap < values[-1]:
        values.append(cap)
    return tuple(values)


def _select_gcu_dsm_tiles(local_m: int, local_n: int, local_k: int, *,
                          parameters, scalar_dtype: str,
                          scalar_itemsize: int | None) -> tuple[int, int, int, int]:
    """Choose GCU400 bf16/f16 GEMM tiles from 9.13 atoms under a DSM budget.

    The compiler's emitted DSM for the two staged operands is
    ``(max(block_m, GEMM_MIN_M) + tile_n) * block_k * input_bpe`` (the
    compiler pads M to 32).  Legal tiles are powers of two on the 9.13
    per-dtype atoms; each dimension is capped by the owner-local shape rounded
    up to a power of two (a small power-of-two shape is used directly).
    Among legal tiles within the budget, prefer the largest M*N output tile
    and then the largest K tile.
    """
    atom = _GCU_DSM_DTYPE_ATOMS.get(str(scalar_dtype))
    if atom is None:
        raise CodegenError(
            f"DenseMatMul mma GCU DSM tile selection does not support dtype {scalar_dtype!r}.")
    k_atom, n_atom = atom
    bpe = scalar_itemsize if scalar_itemsize is not None else _GCU_DSM_DTYPE_ITEMSIZE.get(str(scalar_dtype))
    if bpe is None or bpe <= 0:
        raise CodegenError(
            f"DenseMatMul mma GCU DSM tile selection requires itemsize for dtype {scalar_dtype!r}.")
    budget = _gcu_dsm_positive_int(parameters.get("dsm_budget_bytes", 256 * 1024),
                                   name="dsm_budget_bytes")
    max_m = min(_GCU_DSM_MAX_TILE,
                _gcu_dsm_tile_upper(parameters.get("tile_m", _GCU_DSM_MAX_TILE), name="tile_m"))
    max_n = min(_GCU_DSM_MAX_TILE,
                _gcu_dsm_tile_upper(parameters.get("tile_n", _GCU_DSM_MAX_TILE), name="tile_n"))
    max_k = min(_GCU_DSM_MAX_TILE,
                _gcu_dsm_tile_upper(parameters.get("block_k", _GCU_DSM_MAX_TILE), name="block_k"))
    if local_m <= 0 or local_n <= 0 or local_k <= 0:
        raise CodegenError("DenseMatMul mma requires positive owner-local M/N/K extents.")
    m_cap = min(max_m, max(8, _next_power_of_two(local_m)))
    n_cap = min(max_n, max(_GCU_DSM_MIN_N, _next_power_of_two(local_n)))
    k_cap = min(max_k, max(_GCU_DSM_MIN_K, _next_power_of_two(local_k)))
    m_values = tuple(value for value in _GCU_DSM_M_LADDER if value <= m_cap)
    if not m_values:
        m_values = (8, )
    n_values = _gcu_dsm_ladder(n_atom, max_n, n_cap, floor=_GCU_DSM_MIN_N)
    k_values = _gcu_dsm_ladder(k_atom, max_k, k_cap, floor=_GCU_DSM_MIN_K)
    candidates = []
    for tile_m in m_values:
        for tile_n in n_values:
            for block_k in k_values:
                dsm = (max(tile_m, _GCU_DSM_M_PAD) + tile_n) * block_k * bpe
                candidates.append((dsm, tile_m, tile_n, block_k))
    fitting = [item for item in candidates if item[0] <= budget]
    if not fitting:
        # No legal tile fits; keep the smallest footprint so codegen proceeds
        # and the compiler reports the actual limit.
        best = min(candidates, key=lambda item: (item[0], -(item[1] * item[2]), -item[3]))
    else:
        best = max(fitting, key=lambda item: (item[1] * item[2], item[3], item[2], item[1]))
    dsm, tile_m, tile_n, block_k = best
    return tile_m, tile_n, block_k, dsm


def _dense_matmul_mma_call(raw) -> dict[str, object]:
    """Render a bf16 WMMA GEMM (M>1) dense_matmul: M is a tile, not a row loop,
    so the weight tile is read once and reused across BM rows via tl.dot."""
    source = _buffer(raw, "inputs", "lhs")
    weight = _buffer_from_formals(raw, "inputs", ("rhs", "weight"))
    result = _buffer(raw, "outputs", "result")
    source_abi = source["abi"]
    weight_abi = weight["abi"]
    result_abi = result["abi"]
    if raw["parameters"].get("packed_layout") is not None:
        raise CodegenError("DenseMatMul mma requires a logical (unpacked) RHS.")
    source_shape = _static_shape(source_abi, "local_capacity_shape")
    result_shape = _static_shape(result_abi, "local_capacity_shape")
    local_m = prod(source_shape[:-1], start=1)
    k_lanes = int(source_abi.get("scalar_lane_count", 1))
    n_lanes = int(result_abi.get("scalar_lane_count", 1))
    local_k = source_shape[-1] * k_lanes
    local_n = result_shape[-1] * n_lanes
    global_k = _scalar_logical_axis_extent(source_abi, -1)
    global_n = _scalar_logical_axis_extent(result_abi, -1)
    weight_shape = _static_shape(weight_abi, "logical_shape")
    transpose_b = bool(raw.get("semantic_attrs", {}).get("transpose_b", False))
    weight_lanes = int(weight_abi.get("scalar_lane_count", 1))
    n_axis = 0 if transpose_b else 1
    if weight_lanes != 1 and (raw.get("semantic_op") != "math.vectorized_matmul"
                              or tuple(raw["semantic_attrs"].get("rhs_axes", ())) != (n_axis,)
                              or len(weight_abi.get("scalar_lane_shape", ())) != 1):
        raise CodegenError("TIR DenseMatMul mma can only consume a vector RHS packed along N.")
    expected = (global_n // weight_lanes, global_k) if transpose_b else (global_k, global_n // weight_lanes)
    if len(weight_shape) != 2 or weight_shape != expected or global_n % weight_lanes:
        raise CodegenError("TIR DenseMatMul mma RHS shape disagrees with MxK@KxN contract.")
    # 2D owner-local tile offsets: M as arange rows (dense_m_offsets[:, None]),
    # the contracted/output axis as the last axis (dense_*_offsets[None, :]).
    source_domain = _scalar_last_axis_domain(
        source_abi, "dense_local_k_offsets[None, :]",
        owner="DenseMatMul mma lhs", row_coordinate="dense_m_offsets[:, None]")
    result_domain = _scalar_last_axis_domain(
        result_abi, "dense_local_n_offsets[None, :]",
        owner="DenseMatMul mma result", row_coordinate="dense_m_offsets[:, None]")
    # M-independent (1D) global N/K coordinates for the weight tile (row=0).
    global_k_axis = _scalar_last_axis_domain(
        source_abi, "dense_local_k_offsets", owner="DenseMatMul mma lhs K", row_coordinate="0")
    global_n_axis = _scalar_last_axis_domain(
        result_abi, "dense_local_n_offsets", owner="DenseMatMul mma result N", row_coordinate="0")
    weight_pointer, weight_offset = _dense_weight_access(
        weight, packed_layout=None, transpose_b=transpose_b,
        local_n="dense_local_n_offsets[:, None]",
        local_k="dense_local_k_offsets[None, :]",
        global_n="dense_global_n[:, None]",
        global_k="dense_global_k[None, :]",
    )
    if raw["parameters"].get("dsm_budget_bytes") is not None:
        block_m, tile_n, block_k, _ = _select_gcu_dsm_tiles(
            local_m, local_n, local_k,
            parameters=raw["parameters"],
            scalar_dtype=str(source_abi.get("scalar_dtype", "")),
            scalar_itemsize=source_abi.get("scalar_itemsize"),
        )
        local_m_padded = block_m
    else:
        block_k = max(16, _bounded_vector_tile(raw["parameters"]["block_k"], local_k, name="mma K tile"))
        tile_n = max(16, _bounded_vector_tile(raw["parameters"]["tile_n"], local_n, name="mma N tile"))
        tile_m = raw["parameters"].get("tile_m")
        if tile_m is None:
            block_m = min(64, max(16, 1 << (local_m - 1).bit_length()))
            local_m_padded = 1 << (local_m - 1).bit_length()
        else:
            if (isinstance(tile_m, bool) or not isinstance(tile_m, int)
                    or tile_m <= 0 or tile_m & (tile_m - 1) or tile_m % 8):
                raise CodegenError("DenseMatMul mma tile_m must be a power-of-two multiple of 8.")
            block_m = local_m_padded = tile_m
    return {
        "source": _pointer(source),
        "weight": weight_pointer,
        "result": _pointer(result),
        "local_m_capacity": local_m,
        **({"active_m": _active_prefix_size(result_abi, -1)} if result_abi.get("active_shape_data") else {}),
        # tl.arange / the accumulator shape must be a power of two, but M (prefill
        # token rows, or a standalone matmul's M=3/M=17) need not be. Round the M
        # tile up to the next power of two; m_mask (< m_active_extent) drops the
        # padding rows on load and store, so results are unaffected.
        "local_m_padded": local_m_padded,
        "block_m": block_m,
        "local_k_capacity": local_k,
        "local_n_capacity": local_n,
        "tile_n": tile_n,
        "block_k": block_k,
        "source_offset": source_domain["offset"],
        "result_offset": result_domain["offset"],
        "weight_offset": weight_offset,
        "global_n": global_n_axis["global_scalar"],
        "global_k": global_k_axis["global_scalar"],
        "m_active_extent": emit_active_extent(source_abi, 0),
        "k_active_extent": f"({emit_active_extent(source_abi, len(source_shape) - 1)}) * {k_lanes}",
        "n_active_extent": f"({emit_active_extent(result_abi, len(result_shape) - 1)}) * {n_lanes}",
        "writer_active": _canonical_writer_active(result_abi),
        "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
    }


def _split_n_gemv_call(raw):
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

    glu = raw["family"] == "dense_matmul_glu"
    lhs = _buffer(raw, "inputs", "value" if glu else "lhs")
    rhs = _buffer(raw, "inputs", "gate_weight" if glu else "rhs")
    result = _buffer(raw, "outputs", "result")
    lhs_abi, rhs_abi, result_abi = (value["abi"] for value in (lhs, rhs, result))
    source = _scalar_last_axis_domain(lhs_abi, "_fm_k", owner="Split-N GEMV lhs")
    output = _scalar_last_axis_domain(result_abi, "_fm_n", owner="Split-N GEMV result")
    k, n = source["capacity"], output["capacity"]
    params = raw["parameters"]
    tile_n, block_k = params["tile_n"], params["block_k"]
    recipe = TaskLaunchRecipe.from_data(params.get("task_mapping"))
    attrs = raw["semantic_attrs"]
    transpose_b = glu or attrs.get("transpose_b", False)
    mixed_f32_bf16 = lhs_abi["scalar_dtype"] == "float32" and rhs_abi["scalar_dtype"] == "bfloat16"
    if (attrs.get("transpose_a") or not transpose_b and lhs_abi["scalar_dtype"] == "float32"
            or lhs_abi["scalar_dtype"] not in ("float32", "bfloat16", "float16")
            or (lhs_abi["scalar_dtype"] != rhs_abi["scalar_dtype"] and not mixed_f32_bf16)
            or result_abi["scalar_dtype"] not in (lhs_abi["scalar_dtype"], "float32")
            or any(abi.get("scalar_lane_count", 1) != 1 for abi in (lhs_abi, rhs_abi, result_abi))
            or _static_shape(lhs_abi, "logical_shape") != (1, k)
            or _static_shape(result_abi, "logical_shape") != (1, n)
            or _static_shape(rhs_abi, "logical_shape") != ((n, k) if transpose_b else (k, n))
            or recipe != TaskLaunchRecipe(n, tile_n, "ordinary")):
        raise CodegenError("Split-N GEMV requires complete scalar rows and one CTA per N tile.")
    weight, weight_offset = _dense_weight_access(
        rhs, packed_layout=None, transpose_b=transpose_b, local_n="_fm_n", local_k="_fm_k",
        global_n=output["global_scalar"], global_k=source["global_scalar"],
    )
    local_n, local_k = "_fm_n[:, None]", "_fm_k[None, :]"
    n_axis = _scalar_last_axis_domain(result_abi, local_n, owner="Split-N GEMV result")
    k_axis = _scalar_last_axis_domain(lhs_abi, local_k, owner="Split-N GEMV lhs")
    _, weight_offset_2d = _dense_weight_access(
        rhs, packed_layout=None, transpose_b=transpose_b, local_n=local_n, local_k=local_k,
        global_n=n_axis["global_scalar"], global_k=k_axis["global_scalar"],
    )
    epilogue = {}
    if glu:
        up = _buffer(raw, "inputs", "up_weight")
        if (_static_shape(up["abi"], "logical_shape") != (n, k)
                or up["abi"]["scalar_dtype"] != rhs_abi["scalar_dtype"]):
            raise CodegenError("Split-N GLU requires matching gate and up weights.")
        up_pointer, up_offset = _dense_weight_access(
            up, packed_layout=None, transpose_b=True, local_n="_fm_n", local_k="_fm_k",
            global_n=output["global_scalar"], global_k=source["global_scalar"],
        )
        epilogue = {
            "up_weight": up_pointer, "up_offset": up_offset,
            "round_activation": attrs.get("round_activation", True),
            "gate_clamp_max": attrs.get("gate_clamp_max"),
            "up_clamp": attrs.get("up_clamp"),
        }
    return {
        **epilogue,
        "weight_offset_2d": weight_offset_2d,
        "source": _pointer(lhs), "weight": weight, "result": _pointer(result),
        "source_offset": source["offset"], "weight_offset": weight_offset, "result_offset": output["offset"],
        "source_active": source["active"], "result_active": output["active"],
        "low_precision": lhs_abi["scalar_dtype"] != "float32",
        "writer_active": _canonical_writer_active(result_abi),
        "n": n, "k": k, "tile_n": tile_n, "block_k": block_k,
        "eviction_policy": params.get("eviction_policy"),
        "output_type": _triton_dtype(result_abi["scalar_dtype"]),
    }


def _warp_gemv_call(raw):
    source = _buffer(raw, "inputs", "lhs")
    weight = _buffer(raw, "inputs", "rhs")
    result = _buffer(raw, "outputs", "result")
    tile_n = raw["parameters"]["tile_n"]
    n, k = _static_shape(weight["abi"], "logical_shape")
    for binding, shape, strides in ((source, (1, k), (k, 1)), (weight, (n, k), (k, 1)),
                                    (result, (1, n), (n, 1))):
        abi = binding["abi"]
        if (_static_shape(abi, "local_capacity_shape") != shape
                or tuple(abi["scalar_storage_strides"]) != strides or abi.get("scalar_lane_count", 1) != 1):
            raise CodegenError("Warp GEMV requires contiguous, unsharded scalar operand rows.")
    if not raw["semantic_attrs"].get("round_product") or n % tile_n:
        raise CodegenError("Warp GEMV requires rounded products and complete output tiles.")
    return {"source": _pointer(source), "weight": _pointer(weight), "result": _pointer(result),
            "k": k, "local_n_capacity": n, "tile_n": tile_n, "block_k": _next_power_of_two(k),
            "product_dtype": _triton_dtype(str(source["abi"]["scalar_dtype"]))}


def _split_wmma_call(raw) -> dict[str, object]:
    """Whole dense [rows, columns] operands; one ordinary CTA per 64 x 32 result tile."""
    source, result = _buffer(raw, "inputs", "lhs"), _buffer(raw, "outputs", "result")
    weight = _buffer_from_formals(raw, "inputs", ("rhs", "weight"))
    shapes = [_static_shape(item["abi"], "logical_shape") for item in (source, weight, result)]
    for item, shape in zip((source, weight, result), shapes, strict=True):
        if (
            _static_shape(item["abi"], "local_capacity_shape") != shape
            or tuple(item["abi"]["scalar_storage_strides"])[-1] != 1
        ):
            raise CodegenError("Matrix-core FP32 tiles need whole row-major operands.")
    strides = [int(item["abi"]["scalar_storage_strides"][0]) for item in (source, weight, result)]
    return {"source": _pointer(source), "weight": _pointer(weight), "result": _pointer(result),
            "source_stride": strides[0], "weight_stride": strides[1], "result_stride": strides[2],
            "m": shapes[2][0], "k": shapes[0][1], "column_tiles": shapes[2][1] // int(raw["parameters"]["tile_n"]),
            "cpp_task_mapping": "independent-cta"}


def _configure_dense_lhs_staging(raw, result) -> None:
    """Validate the shared consumer row independently of the dense epilogue."""

    lhs_stage_extent = raw["parameters"].get("lhs_stage_extent")
    lhs_copy_kind = raw["parameters"].get("lhs_copy_kind", "sync")
    if lhs_copy_kind not in ("sync", "async", "prefer_async"):
        raise CodegenError("LHS copy kind must be 'sync', 'async', or 'prefer_async'.")
    if lhs_copy_kind != "sync" and lhs_stage_extent is None:
        raise CodegenError("LHS async copy requires a typed staging workspace.")
    if lhs_stage_extent is not None:
        copy_tile = raw["parameters"].get("lhs_copy_tile")
        if (
            str(raw["variant"]) != "packed_tensor_descriptor_smem_pipeline_gemv"
            or isinstance(lhs_stage_extent, bool)
            or not isinstance(lhs_stage_extent, int)
            or _buffer(raw, "inputs", "lhs")["abi"]["scalar_dtype"] != "bfloat16"
            or lhs_stage_extent < result["local_k_capacity"]
            or lhs_stage_extent <= 0
            or lhs_stage_extent & (lhs_stage_extent - 1)
            or isinstance(copy_tile, bool)
            or not isinstance(copy_tile, int)
            or copy_tile <= 0
            or copy_tile & (copy_tile - 1)
            or lhs_stage_extent % copy_tile
        ):
            raise CodegenError(
                "Packed DenseMatMul LHS staging requires a power-of-two "
                "capacity covering the local input and a dividing copy tile."
            )
        workspaces = result["shared_workspaces"]
        pipeline = result["pipeline_contract"]
        if (
            len(workspaces) != 2
            or tuple(pipeline.get("consumer_shared_workspace_indices", ())) != (1,)
            or workspaces[1].get("name") != "lhs_stage"
            or tuple(workspaces[1].get("shape", ())) != (1, lhs_stage_extent)
            or workspaces[1].get("dtype") != "bfloat16"
            or workspaces[1].get("alignment_bytes", 0) < 128
            or not workspaces[1].get("matrix_compatible", False)
        ):
            raise CodegenError(
                "Packed DenseMatMul LHS staging requires one typed, "
                "128-byte-aligned consumer workspace matching its capacity."
            )
        copy_denominator = result["consumer_warps"] * result["worker_width"]
        if copy_tile % copy_denominator:
            raise CodegenError(
                "Packed DenseMatMul LHS copy cannot partition its consumer warps."
            )
        if lhs_copy_kind != "sync":
            from flagmega.codegen.triton.layout.row_transfer import validate_async_row_copy

            lhs = _buffer(raw, "inputs", "lhs")
            try:
                validate_async_row_copy(
                    lhs["abi"], copy_tile,
                    owned_pool_origin=raw.get("owned_pool_origins", {}).get(lhs.get("runtime_argument")),
                )
            except CodegenError:
                if lhs_copy_kind == "async":
                    raise
                # Output aliases and call bindings can change physical ownership.
                lhs_copy_kind = "sync"
            else:
                lhs_copy_kind = "async"
        result.update({
            "lhs_copy_kind": lhs_copy_kind,
            "lhs_stage_extent": lhs_stage_extent,
            "lhs_copy_tile": copy_tile,
            "input_copy_size_per_thread": _bf16_row_vector_width(copy_tile, copy_denominator),
        })


def _bf16_row_vector_width(row_extent: int, threads: int) -> int:
    """Choose a power-of-two contiguous width up to a 128-bit BF16 vector."""
    if row_extent % threads:
        return 1
    elements = row_extent // threads
    return min(8, elements & -elements)
