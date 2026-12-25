# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dsa."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_local_scalar_offset,
    emit_logical_coordinate,
)
from flagmega.codegen.triton.renderers.common import (
    _buffer,
    _contiguous_vector_strides,
    _next_power_of_two,
    _pointer,
    _scalar_expression,
    _static_shape,
    _tensor_type,
    _triton_dtype,
)
from flagmega.codegen.triton.renderers.distributed.boxing import _canonical_writer_active
from flagmega.errors import (
    CodegenError,
    IRSchemaError,
)
from flagmega.ir import DistributedType


def _head_window_pointer(binding, window):
    pointer = _pointer(binding)
    strides = _contiguous_vector_strides(binding)
    if window is None:
        return pointer, strides
    start, _ = window
    if len(strides) == 4 and strides[-2] != strides[-1] * (
            _static_shape(binding["abi"], "logical_shape")[-1] * int(binding["abi"].get("scalar_lane_count", 1))):
        raise CodegenError("An interleaved head window requires contiguous inner projection axes.")
    return f"({pointer} + {start * strides[-1]})", (*strides[:2], strides[-1])


def _dsa_head_sharded_fields(raw, query, result, state, cache_shape, query_type, result_type, attrs, head_sharded):
    if head_sharded:
        if tuple(attrs['layout']) != ('seq', 'head', 'dim'):
            raise CodegenError("DSA head-sharded decode requires the implemented seq/head/dim layout.")
        if (not isinstance(result_type, DistributedType) or result_type.placement != query_type.placement
                or result_type.axis_policies != query_type.axis_policies
                or result_type.partial is not None or result_type.exclusive is not None):
            raise CodegenError("DSA result must preserve complete query head ownership.")
    owned = {}
    if head_sharded:
        def packed_offset(binding, head, feature):
            lanes = int(binding['abi'].get('scalar_lane_count', 1))
            return emit_local_scalar_offset(binding['abi'], ('0', head, f'({feature} // {lanes})'),
                lane_coordinate=f'({feature} % {lanes})' if lanes > 1 else None)
        owned['mma_query_offset'] = packed_offset(query, '_fm_dsa_head[:, None]', '_fm_dsa_reduction[None, :]')
        owned['mma_result_offset'] = packed_offset(result, '_fm_dsa_head[:, None]', '_fm_dsa_dim[None, :]')
        owned['head_active'] = emit_active_extent(query['abi'], 1)
        owned['simt_query_offset'] = packed_offset(query, 'head', 'query_dim')
        owned['simt_result_offset'] = packed_offset(result, 'head', 'query_dim')
        owned['global_head'] = emit_logical_coordinate(query['abi'], 1, ('0', 'head', '0'))
    if raw.get("variant") == "prefill_rows":
        if state[0]["abi"]["scalar_dtype"] != "float16":
            raise CodegenError("DSA prefill_rows requires float16 KV cache storage.")
        owned["cpp_task_mapping"] = "independent-cta"
        owned["context_tokens"] = _static_shape(state[4]["abi"], "logical_shape")[-1] * cache_shape[3]
    return owned


def _dsa_paged_attention_call(raw) -> dict[str, object]:
    query = _buffer(raw, "inputs", "q")
    topk = _buffer(raw, "inputs", "topk")
    state = tuple(_buffer(raw, "inputs", "state", index) for index in range(5))
    layer_id = _buffer(raw, "inputs", "layer_id")
    result = _buffer(raw, "outputs", "result")
    attrs = raw.get("semantic_attrs", {})
    query_shape = _static_shape(query["abi"], "logical_shape")
    cache_shape = _static_shape(state[0]["abi"], "logical_shape")
    query_lanes = int(query["abi"].get("scalar_lane_count", 1))
    cache_lanes = int(state[0]["abi"].get("scalar_lane_count", 1))
    query_dim = query_shape[-1] * query_lanes
    cache_dim = cache_shape[-1] * cache_lanes
    if query_dim != cache_dim:
        raise CodegenError("DSA paged attention query/cache scalar dimensions disagree.")
    from flagmega.ir.ops.nn.attention.dsa_paged_attention import _validate_head_distribution
    from flagmega.ir.types.distributed_type import SBPSplit
    query_type, result_type = _tensor_type(query["abi"]), _tensor_type(result["abi"])
    try:
        _validate_head_distribution(query_type, _tensor_type(topk["abi"]), attrs)
    except IRSchemaError as error:
        raise CodegenError(str(error)) from error
    head_sharded = isinstance(query_type, DistributedType) and isinstance(
        query_type.axis_policies[tuple(attrs["layout"]).index("head")], SBPSplit
    )
    owned = _dsa_head_sharded_fields(
        raw, query, result, state, cache_shape, query_type, result_type, attrs, head_sharded,
    )
    cache_scalar_dtype = state[0]["abi"]["scalar_dtype"]
    kv_quant = "int8_g64" if cache_scalar_dtype == "uint8" else None
    block_size = cache_shape[3] * 32 // 33 if kv_quant == "int8_g64" else cache_shape[3]
    scales_offset = block_size * cache_shape[-2] * cache_dim if kv_quant == "int8_g64" else 0
    if raw["variant"] == "sm120_paged_flash":
        return _sm120_paged_flash_call(
            raw, query, topk, state, layer_id, result, attrs, kv_quant, block_size, scales_offset,
        )
    schedule = str(raw.get("parameters", {}).get("decode_schedule", "simt"))
    if schedule not in {"simt", "bf16_mma", "gqa_split_kv"}:
        raise CodegenError(f"Unknown DSA decode_schedule {schedule!r}.")
    index_traversal = attrs.get("index_traversal", "slots")
    if not isinstance(index_traversal, str) or index_traversal not in {"slots", "compact"}:
        raise CodegenError("DSA index_traversal must be slots or compact.")
    if index_traversal == "compact" and schedule != "bf16_mma":
        raise CodegenError("DSA compact index_traversal requires the bf16_mma schedule.")
    if schedule == "bf16_mma":
        _verify_dsa_bf16_mma_buffers(
            attrs, query, state, result, query_shape, cache_shape, query_dim, topk, head_sharded
        )
    split = {}
    if schedule == "gqa_split_kv":
        complete = all(_static_shape(value["abi"], "local_capacity_shape") ==
                       _static_shape(value["abi"], "logical_shape") for value in (query, result))
        if (not complete or (head_sharded and prod(query_type.placement.hierarchy) > 1)
                or query_shape[0] != 1 or tuple(attrs["layout"]) != ("seq", "head", "dim")
                or query["abi"]["scalar_dtype"] != "float32" or result["abi"]["scalar_dtype"] != "float32"):
            raise CodegenError("DSA GQA split-KV requires complete FP32 decode heads.")
        params = raw["parameters"]
        workspaces = {name: _buffer(raw, "workspaces", name)
                      for name in ("partial_max", "partial_sum", "partial_acc")}
        splits = _static_shape(workspaces["partial_max"]["abi"], "logical_shape")[1]
        heads, kv_heads = query_shape[-2], cache_shape[-2]
        group_size = min(params["q_group_max"], heads // kv_heads)
        groups = (heads // kv_heads + group_size - 1) // group_size
        topk_width = _static_shape(topk["abi"], "logical_shape")[-1]
        chunk = params["d_chunk"]
        chunks = (query_dim + chunk - 1) // chunk
        tokens = (topk_width + splits - 1) // splits
        gate = next((item["buffers"][0] for item in raw["inputs"] if item["formal"] == "gate"), None)
        gate_pointer, gate_strides = _head_window_pointer(gate, attrs.get("gate_window")) if gate else (None, ())
        cube_tile = params.get("ascend_cube_tile") if raw.get("platform") == "ascend" else None
        cache_scalar_dtype = state[0]["abi"]["scalar_dtype"]
        if (cache_scalar_dtype not in ("float16", "bfloat16")
                or int(state[0]["abi"]["scalar_storage_strides"][-1]) != cache_lanes
                or query_dim < 16 or query_dim > 256 or query_dim % 16):
            cube_tile = None
        prefix_check_tile = None
        if cube_tile and attrs.get("prefix_topk", False) and cache_shape[3] % cube_tile == 0:
            tokens_per_split = ((topk_width + splits * cube_tile - 1) // (splits * cube_tile)) * cube_tile
            if tokens_per_split <= 512:
                prefix_check_tile = _next_power_of_two(tokens_per_split)
        table_pages = _static_shape(state[4]["abi"], "logical_shape")[-1]
        cache_elements = cache_shape[0] * int(state[0]["abi"]["scalar_storage_strides"][0])
        split = {
            **{name: _pointer(value) for name, value in workspaces.items()},
            "num_splits": splits, "padded_splits": 1 << (splits - 1).bit_length(),
            "tokens_per_split": tokens, "padded_tokens": 1 << (tokens - 1).bit_length(),
            "q_group_size": group_size, "q_groups": groups, "d_chunk": chunk, "d_chunks": chunks,
            "padded_q_group": max(16 if cube_tile else 1, _next_power_of_two(group_size)),
            "cube_tile": cube_tile, "prefix_check_tile": prefix_check_tile, "table_pages": table_pages,
            "sparse_page_tile": 32 if table_pages <= 32 else None,
            "cache_triton_dtype": _triton_dtype(cache_scalar_dtype) if cube_tile else None,
            "gather_offset_type": "tl.int32" if cache_elements < 2**31 else "tl.int64",
            "phase_options": {"partial": params["ascend_attention_options"]} if cube_tile else {},
            "whole_head_cta": True, "phased_whole_head": True,
            # The final feature tile masks its tail in the result buffer.
            "task_partition": {"tasks_per_owner": heads * chunks, "owner_extent": heads * chunks * chunk,
                               "task_extent": chunk, "disjoint_writes": True},
            "phase_launches": (("partial", kv_heads * groups * splits, params["partial_warps"]),
                               ("core", heads * chunks, params["num_warps"])),
            "phase_maxnreg": {"partial": params["partial_maxnreg"]} if "partial_maxnreg" in params else {},
            "gate": gate_pointer, "gate_strides": gate_strides,
            "prefix_topk": attrs.get("prefix_topk", False),
            "query_dim_stride": _contiguous_vector_strides(query)[-1],
            "result_dim_stride": _contiguous_vector_strides(result)[-1],
        }
    return {
        "query": _pointer(query),
        "topk": _pointer(topk),
        "kv_cache": _pointer(state[0]),
        "query_start_loc": _pointer(state[1]),
        "sequence_lengths": _pointer(state[2]),
        "slot_mapping": _pointer(state[3]),
        "block_table": _pointer(state[4]),
        "layer_id": _scalar_expression(layer_id),
        "result": _pointer(result),
        "num_query_heads": _static_shape(query['abi'], 'local_capacity_shape')[1] if head_sharded else query_shape[-2],
        # Verify steps carry one query row per token; decode has one.
        "tokens": query_shape[0] if len(query_shape) == 3 else 1,
        "query_token_stride": int(query["abi"]["scalar_storage_strides"][0]),
        "topk_token_stride": (
            int(topk["abi"]["scalar_storage_strides"][0])
            if len(_static_shape(topk["abi"], "logical_shape")) > 1
            else 0
        ),
        "result_token_stride": int(result["abi"]["scalar_storage_strides"][0]),
        "global_query_heads": query_shape[-2],
        "head_sharded": head_sharded,
        **owned,
        "query_value_type": _triton_dtype(str(query["abi"]["scalar_dtype"])),
        "num_kv_heads": cache_shape[-2],
        "head_dim": query_dim,
        "block_size": block_size,
        "kv_quant": kv_quant,
        "scales_offset": scales_offset,
        "num_layers": cache_shape[1],
        "topk_width": _static_shape(topk["abi"], "logical_shape")[-1],
        "index_traversal": index_traversal,
        "compact_topk_capacity": 1 << (max(_static_shape(topk["abi"], "logical_shape")[-1], 1) - 1).bit_length(),
        "query_head_stride": int(query["abi"]["scalar_storage_strides"][-2]),
        "query_dim_stride": int(query["abi"]["scalar_storage_strides"][-1]),
        # Storage offsets of (row, local head, 0) and of a row's selection, from
        # each buffer's ABI: correct whether the rows are block-local or a
        # chip-visible sharded view.
        **({"cpp_query_offset": emit_local_scalar_offset(query["abi"], ("ftt_row", "h", "0")),
            "cpp_result_offset": emit_local_scalar_offset(result["abi"], ("ftt_row", "h", "0")),
            "cpp_topk_offset": emit_local_scalar_offset(topk["abi"], ("ftt_row", "0"))
            if len(_static_shape(topk["abi"], "logical_shape")) == 2 else "0"}
           if len(query_shape) == 3 and len(_static_shape(result["abi"], "logical_shape")) == 3 else {}),
        "topk_stride": int(topk["abi"]["scalar_storage_strides"][-1]),
        "result_head_stride": int(result["abi"]["scalar_storage_strides"][-2]),
        "result_dim_stride": int(result["abi"]["scalar_storage_strides"][-1]),
        "cache_strides": tuple(int(value) for value in state[0]["abi"]["scalar_storage_strides"]),
        "scale": repr(float(attrs["scale"])),
        # The Ascend vector path keeps both key and value tiles in unified buffer.
        "token_tile": 8 if raw.get("platform") == "ascend" else 64,
        "decode_schedule": schedule,
        "padded_head_dim": 1 << (query_dim - 1).bit_length(),
        "scale_log2": repr(float(attrs["scale"]) * 1.4426950408889634),
        "probability_rounding": str(attrs.get("probability_rounding", "normalized")),
        "writer_active": _canonical_writer_active(result["abi"]),
        **split,
    }


def _sm120_paged_flash_call(raw, query, topk, state, layer_id, result, attrs, kv_quant, block_size, scales_offset):
    gate = _buffer(raw, "inputs", "gate")
    gate_pointer, gate_strides = _head_window_pointer(gate, attrs.get("gate_window"))
    has_union = any(item["formal"] == "union_blocks" for item in raw.get("workspaces", ()))
    union_fields = {}
    if has_union:
        from flagmega.codegen.triton.renderers.common import _logical_dimensions
        from flagmega.ir import ceil_div
        from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

        m_axis = _logical_dimensions(query["abi"])[0]
        union_fields = {
            "has_union_sparse": True,
            "union_blocks": _pointer(_buffer(raw, "workspaces", "union_blocks")),
            "union_masks": _pointer(_buffer(raw, "workspaces", "union_masks")),
            "union_counts": _pointer(_buffer(raw, "workspaces", "union_counts")),
            "union_recipe": TaskLaunchRecipe(ceil_div(m_axis, 4), 1, "ordinary").to_data(),
        }
    return {
        "query": _pointer(query), "result": _pointer(result), "topk": _pointer(topk),
        "cache": _pointer(state[0]), "position": _pointer(state[3]), "table": _pointer(state[4]),
        "layer": _scalar_expression(layer_id), "gate": gate_pointer, "gate_strides": gate_strides,
        "query_strides": _contiguous_vector_strides(query),
        "result_strides": _contiguous_vector_strides(result),
        "topk_strides": _contiguous_vector_strides(topk),
        "cache_strides": tuple(int(stride) for stride in state[0]["abi"]["scalar_storage_strides"]),
        "cache_dim_stride": _contiguous_vector_strides(state[0])[-1],
        "kv_quant": kv_quant, "block_size": block_size, "scales_offset": scales_offset,
        "tokens": emit_active_extent(query["abi"], 0), "scale": repr(float(attrs["scale"])),
        "scale_log2": repr(float(attrs["scale"]) * 1.4426950408889634),
        **union_fields,
    }


def _verify_dsa_bf16_mma_buffers(attrs, query, state, result, query_shape, cache_shape, query_dim, topk, head_sharded):
    if (attrs.get("probability_rounding") != "online_bf16"
            or tuple(attrs["layout"]) != ("seq", "head", "dim")
            or query["abi"]["scalar_dtype"] != "bfloat16"
            or state[0]["abi"]["scalar_dtype"] != "bfloat16"
            or result["abi"]["scalar_dtype"] != "bfloat16"
            or len(query_shape) != 3 or query_shape[0] != 1
            or cache_shape[-2] != 1 or query_dim <= 0
            or query_dim > 512 or query_dim % 16
            or float(attrs["scale"]) <= 0):
        raise CodegenError("DSA bf16_mma requires online_bf16, seq/head/dim layout, one query token, one KV head, "
                           "BF16 buffers and head_dim a positive multiple of 16 up to 512.")
    for value in (query, topk, result):
        logical, local = (_static_shape(value["abi"], key) for key in ('logical_shape', 'local_capacity_shape'))
        permitted = (head_sharded and value is not topk and len(local) == 3
                     and local[0] == logical[0] and local[2] == logical[2])
        if logical != local and not permitted:
            raise CodegenError("DSA bf16_mma requires complete local query/top-k/result domains.")
        distributed = value["abi"].get("distributed_type")
        if isinstance(distributed, Mapping) and (
            distributed.get("partial") is not None
            or not head_sharded
            and any(p.get("kind") == "split" for p in distributed.get("axis_policies", ()))
        ):
            raise CodegenError("DSA bf16_mma does not implement partial or split buffers.")
    for value in (query, state[0], result):
        if int(value["abi"]["scalar_storage_strides"][-1]) != int(value["abi"].get("scalar_lane_count", 1)):
            raise CodegenError("DSA bf16_mma requires contiguous final scalar dimensions.")
