# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical binding for SM120 decode and batched router projections."""

from flagmega.codegen.triton.layout.physical_access import emit_active_extent, emit_buffer_pointer
from flagmega.errors import CodegenError
from flagmega.ir.ops.nn.moe.fp32_router_logits import INPUT_ALIGNMENT, Fp32RouterLogits


def _bind_group(values, specs):
    if tuple(value["formal"] for value in values) != tuple(name for name, _, _ in specs):
        raise CodegenError("FP32 router logits require the ordered native formals.")
    for value, (name, shape, alignment) in zip(values, specs, strict=True):
        if len(value.get("buffers", ())) != 1:
            raise CodegenError(f"FP32 router formal {name!r} requires one buffer.")
        binding, = value["buffers"]
        abi = binding["abi"]
        offset = abi["pool_byte_offset"]
        proven_alignment = abi["alignment_bytes"]
        if (tuple(abi["local_capacity_shape"]) != shape or tuple(abi["logical_shape"]) != shape
                or tuple(map(str, abi["active_shape_expressions"])) != tuple(map(str, shape))
                or tuple(abi["scalar_storage_strides"]) != (shape[1], 1)
                or tuple(abi["storage_coordinate_expressions"]) != ("local_coord_0", "local_coord_1")
                or (abi["scalar_dtype"], abi["scalar_itemsize"]) not in
                   ((("float32", 4), ("bfloat16", 2)) if name in ("weights", "activation") else (("float32", 4),))
                or abi["scalar_lane_count"] != 1 or abi["scalar_lane_shape"]
                or abi["owner_count"] != 1 or abi.get("placement_owner_count", 1) != 1
                or abi["component_stride_scalar_elements"] or abi.get("pool_scope_stride_bytes", 0)
                or abi["memory_sharing_scope"] != "chip"
                or "view_byte_offset" in abi or binding.get("address_arguments")
                or proven_alignment < alignment or proven_alignment % alignment
                or offset < 0 or offset % alignment):
            raise CodegenError(f"Invalid FP32 router physical ABI for {name!r}.")
        yield binding, offset, offset + shape[0] * shape[1] * abi["scalar_itemsize"]


def _fp32_router_mma_call(raw):
    from flagmega.codegen.triton.renderers.common import (
        _buffer,
        _logical_dimensions,
        _pointer,
        dense_row_abi,
        dense_token_abi,
        verify_split_outputs,
    )
    from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T
    from flagmega.ir.types.dim_expr import is_bounded_rows

    activation = _buffer(raw, "inputs", "activation")
    weights = _buffer(raw, "inputs", "weights")
    params = raw["parameters"]
    split_width = params.get("verify_output_width")
    result = None if split_width else _buffer(raw, "outputs", "result")
    activation_dtype = activation["abi"]["scalar_dtype"]
    if activation_dtype not in ("float32", "bfloat16"):
        raise CodegenError("Batched router logits require FP32 or BF16 activation rows.")
    rows, k = dense_token_abi(activation["abi"], activation_dtype)
    row_axis = _logical_dimensions(activation["abi"])[0]
    n, weight_k = dense_row_abi(weights["abi"], "bfloat16")
    if (rows == 1 or k != weight_k
            or (result is not None and dense_token_abi(result["abi"], "float32") != (rows, n))
            or (split_width is not None and (not is_bounded_rows(row_axis, max_rows=MAX_SMALL_T)
                                             or n != split_width or n < 16))):
        raise CodegenError("Batched router logits require dense rows and BF16 weights.")
    tile_n = params.get("mma_tile_n", params["tile_n"])
    geometry = {}
    stages = params.get("mma_prefill_stages", 0)
    if (stages and params.get("mma_tile_m", params["tile_m"]) == 128
            and activation_dtype == "float32" and row_axis.maximum <= 2048 and 640 <= n < 1024):
        # Match the PLE path's column panels to keep the accumulator and
        # FP32 input conversion within the register limit of a call frame.
        geometry["mma_prefill_panel_n"] = tile_n // 2
    return {
        **geometry,
        "activation": _pointer(activation), "weights": _pointer(weights), "activation_dtype": activation_dtype,
        "result": _pointer(result) if result else None,
        "bf16_prefill": activation_dtype == "bfloat16" and row_axis.maximum >= 256,
        "verify_splits": verify_split_outputs(raw, n, row_axis=row_axis),
        "rows": rows, "k": k, "n": n, "mma_tile_n": tile_n, "tiles_n": -(-n // tile_n),
        "mma_tile_m": params.get("mma_tile_m", params["tile_m"]),
        "vector_k": params.get("mma_vector_k", min(256, 1 << (k - 1).bit_length())),
        "active_rows": emit_active_extent(activation["abi"], 0),
    }


def fp32_router_logits_call(raw):
    if raw["variant"] in ("mma", "warp_fma"):
        return _fp32_router_mma_call(raw)

    from flagmega.codegen.triton.candidates.moe.fp32_router_logits import SM120_IMPLEMENTATION

    parameters, facts = raw["parameters"], raw["facts"]
    if (raw["semantic_op"] != Fp32RouterLogits.op_name or raw["variant"] != SM120_IMPLEMENTATION.variant
            or raw["execution_kind"] != "local_shard"
            or any(type(parameters.get(key)) is not type(expected) or parameters[key] != expected
                   for key, expected in SM120_IMPLEMENTATION.parameters.items())
            or facts.get("internal_grid_barriers", 0) or "grid_sync" in facts.get("requires", ())
            or raw.get("workspaces") or raw.get("shared_workspaces")):
        raise CodegenError("FP32 router logits require the ordered SM120 row candidate.")
    try:
        activation, weights = (argument["buffers"][0]["abi"]["logical_shape"] for argument in raw["inputs"])
        rows, hidden = activation
        experts, weight_hidden = weights
        tile_k = parameters["tile_k"]
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise CodegenError("FP32 router logits require static activation and weight dimensions.") from error
    if (rows != 1 or type(hidden) is not int or type(experts) is not int
            or hidden < 2 or hidden % 2 or experts < 1 or weight_hidden != hidden or type(tile_k) is not int
            or tile_k < 32 or tile_k & (tile_k - 1)):
        raise CodegenError("Invalid FP32 router projection or K tile geometry.")
    inputs = tuple(_bind_group(raw["inputs"], (
        ("activation", (1, hidden), INPUT_ALIGNMENT),
        ("weights", (experts, hidden), INPUT_ALIGNMENT),
    )))
    (result, start, end), = _bind_group(raw["outputs"], (("result", (1, experts), 4),))
    if result["abi"]["storage"] != "workspace":
        raise CodegenError("FP32 router logits require a CHIP workspace result.")
    for binding, read_start, read_end in inputs:
        same_base = (binding["runtime_argument"] == result["runtime_argument"]
                     or binding["abi"]["physical_buffer"] == result["abi"]["physical_buffer"])
        if same_base and start < read_end and read_start < end:
            raise CodegenError("FP32 router logits overlap an input buffer.")
    bindings = (inputs[0][0], inputs[1][0], result)
    pointers = [emit_buffer_pointer(binding["abi"], binding["runtime_argument"]) for binding in bindings]
    rows_per_cta = (4 if bindings[1]["abi"]["scalar_dtype"] == "bfloat16" and hidden % 256 == 0
                    and tile_k == 256 and experts >= 128 and experts % 4 == 0 else 1)
    return {
        "schema": "flagmega.fp32-router-logits/v1",
        "pointers": pointers,
        "hidden_size": hidden,
        "tile_k": tile_k,
        "masked_k": hidden % tile_k != 0 or hidden % INPUT_ALIGNMENT != 0,
        "rows_per_cta": rows_per_cta,
        "task_partition": {
            "tasks_per_owner": experts // rows_per_cta,
            "owner_extent": experts,
            "task_extent": rows_per_cta,
            "disjoint_writes": True,
        },
    }
