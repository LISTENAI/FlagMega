# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Cache update."""

from __future__ import annotations

from flagmega.codegen.triton.layout.physical_access import emit_local_scalar_offset
from flagmega.codegen.triton.renderers.common import (
    _buffer,
    _next_power_of_two,
    _pointer,
    _scalar_expression,
    _scalar_local_domain,
    _static_shape,
    _triton_dtype,
)
from flagmega.codegen.triton.renderers.distributed.boxing import (
    _chip_local_owner_group,
    _chip_local_unique_writer_active,
)
from flagmega.errors import CodegenError


def _cache_update_call(raw) -> dict[str, object]:
    slots = _buffer(raw, "inputs", "slots")
    state = tuple(
        _buffer(raw, "inputs", "state", index) for index in range(5)
    )
    layer_id = _buffer(raw, "inputs", "layer_id")
    advance = _buffer(raw, "inputs", "advance_sequence")
    slots_abi = slots["abi"]
    domain = _scalar_local_domain(slots_abi, "cache_offsets")
    shape = _static_shape(slots_abi, "logical_shape")
    cache_shape = _static_shape(state[0]["abi"], "logical_shape")
    attrs = raw.get("semantic_attrs", {})
    layout = tuple(attrs["layout"])
    head_axis, dim_axis = layout.index("head"), layout.index("dim")
    lane_count = int(slots_abi.get("scalar_lane_count", 1))
    head_dim = shape[dim_axis] * lane_count
    cache_head_dim = cache_shape[-1] * int(state[0]["abi"].get("scalar_lane_count", 1))
    pair = raw["family"] == "update_paged_attention_kv_cache_pair"
    shared_kv = pair and attrs.get("shared_kv", False)
    local = raw["variant"] == "decode_local"
    if local and _static_shape(slots_abi, "local_capacity_shape") != shape:
        raise CodegenError("Local cache update requires complete slots in one CTA owner.")
    if shape[head_axis] != cache_shape[-2] or head_dim != cache_head_dim * (2 if pair and not shared_kv else 1):
        raise CodegenError("Cache update slots and paged storage have different scalar head geometry.")
    # Both pointers address scalars, even when the IR element is a vector.
    # Lanes belong to the semantic dim axis, which need not be the last axis.
    dimension = domain["logical_coordinates"][dim_axis]
    if lane_count != 1:
        dimension = f"(({dimension}) * {lane_count} + ({domain['lane_coordinate']}))"
    seq_axis = layout.index("seq")
    token_row = {}
    width = shape[head_axis] * cache_head_dim
    identity = tuple(f"local_coord_{axis}" for axis in range(len(shape)))
    if (raw.get("platform") == "ascend" and local and (not pair or shared_kv) and width <= 4096
            and tuple(slots_abi["logical_coordinate_expressions"]) == identity):
        coordinates = [""] * len(shape)
        coordinates[seq_axis] = "cache_token"
        coordinates[head_axis] = f"(cache_offsets // {cache_head_dim})"
        coordinates[dim_axis] = f"((cache_offsets % {cache_head_dim}) // {lane_count})"
        slots_offset = emit_local_scalar_offset(
            slots_abi, coordinates, lane_coordinate=f"(cache_offsets % {lane_count})" if lane_count > 1 else None,
        )
        strides = slots_abi["scalar_storage_strides"]
        if (slots_abi["coordinate_space"] != "parent_shard_local"
                and strides[head_axis] == cache_head_dim and strides[dim_axis] == lane_count):
            slots_offset = f"cache_token * {strides[seq_axis]} + cache_offsets"
        token_row = {"width": width, "slots_offset": slots_offset, "tile": _next_power_of_two(width)}
    cache_dtype = state[0]["abi"]["scalar_dtype"]
    round_cache = (raw.get("platform") == "ascend" and slots_abi["scalar_dtype"] == "float32"
                   and cache_dtype in ("bfloat16", "float16"))
    return {
        "slots": _pointer(slots),
        "kv_cache": _pointer(state[0]),
        "query_start_loc": _pointer(state[1]),
        "sequence_lengths": _pointer(state[2]),
        "slot_mapping": _pointer(state[3]),
        "block_table": _pointer(state[4]),
        "layer_id": _scalar_expression(layer_id),
        "advance_sequence": _scalar_expression(advance),
        "shared_kv": shared_kv,
        "cache_index": 0
        if shared_kv
        else f"(({dimension}) // {cache_head_dim})"
        if pair
        else (0 if attrs.get("cache_kind") == "key" else 1),
        "num_layers": cache_shape[1],
        "num_kv_heads": cache_shape[-2],
        "head_dim": cache_head_dim,
        "block_size": cache_shape[3],
        "local_capacity": domain["capacity"],
        "active": domain["active"],
        "writer_active": "True" if local else _chip_local_unique_writer_active(slots_abi),
        "metadata_writer_active": "True" if local else f"({_chip_local_owner_group(slots_abi, 1)[0]} == 0)",
        "num_tokens": shape[seq_axis],
        "token_row": token_row,
        "logical_token": domain["logical_coordinates"][seq_axis],
        "logical_head": domain["logical_coordinates"][head_axis],
        "logical_dimension": f"(({dimension}) % {cache_head_dim})" if pair else dimension,
        "slots_offset": emit_local_scalar_offset(
            slots_abi, domain["local_coordinates"], lane_coordinate=domain["lane_coordinate"]
        ),
        "tile": int(raw["parameters"]["elements_per_program"]),
        "round_cache_dtype": _triton_dtype(cache_dtype) if round_cache else None,
    }
