# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qkv cache."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.codegen.triton.renderers.attention.layout import (
    _aligned_parameter_offset as _aligned_parameter_offset,
)
from flagmega.codegen.triton.renderers.attention.layout import (
    _attention_layout as _attention_layout,
)
from flagmega.codegen.triton.renderers.attention.layout import (
    _attention_result_access as _attention_result_access,
)
from flagmega.codegen.triton.renderers.attention.layout import (
    _attention_scalar_domain as _attention_scalar_domain,
)
from flagmega.codegen.triton.renderers.attention.layout import (
    _attention_scalar_shape as _attention_scalar_shape,
)
from flagmega.codegen.triton.renderers.attention.layout import (
    _normalized_axis as _normalized_axis,
)
from flagmega.codegen.triton.renderers.attention.layout import (
    _owner_slices as _owner_slices,
)
from flagmega.codegen.triton.renderers.attention.layout import (
    _paged_cache_scalar_offset as _paged_cache_scalar_offset,
)
from flagmega.codegen.triton.renderers.attention.layout import (
    _qkv_norm_rope_context as _qkv_norm_rope_context,
)
from flagmega.codegen.triton.renderers.attention.qkv_statistics import _logical_view_abi, partial_qkv_access
from flagmega.codegen.triton.renderers.common import (
    _bounded_vector_tile,
    _buffer,
    _next_power_of_two,
    _parameter,
    _pointer,
    _scalar_expression,
    _static_shape,
    _triton_dtype,
)
from flagmega.codegen.triton.renderers.distributed.boxing import _distributed_unique_writer_active
from flagmega.errors import CodegenError
from flagmega.ir import (
    TupleType,
    type_from_data,
)
from flagmega.ir.schemas.states.paged_attention import is_ragged_paged_type


def _gather_reduce_qkv_statistics_call(raw):

    partials = tuple(_buffer(raw, "inputs", "qkv", index) for index in range(3))
    logical = raw["semantic_attrs"]["logical_qkv_type"]
    if isinstance(logical, Mapping):
        logical = type_from_data(logical)
    if not isinstance(logical, TupleType) or len(logical.fields) != 3:
        raise CodegenError("Fused QKV statistics require three typed logical views.")
    views = tuple({**dict(source), "abi": _logical_view_abi(source["abi"], field)}
                  for source, field in zip(partials, logical.fields, strict=True))
    partial = tuple(
        isinstance(source["abi"].get("distributed_type"), Mapping)
        and source["abi"]["distributed_type"].get("partial") is not None
        for source in partials
    )
    if any(partial) and not all(partial):
        raise CodegenError("Fused QKV inputs must agree on partial-owner storage.")
    return _encode_qkv_rope_with_cache(
        raw, *views, partial_sources=partials if all(partial) else None,
        inline_stats=True,
    )


def _qkv_rope_with_cache_call(raw) -> dict[str, object]:
    """Encode fused Q/K normalization, RoPE, and paged-cache writes.

    The algorithm is expressed entirely in the local-buffer ABI.  Distribution
    affects active bounds and coordinate expressions; it does not select a
    model-, mesh-, or accelerator-specific kernel body. Rotary pairs must be
    owner-local; Q/K statistics are separate, materialized operands.
    """

    q = _buffer(raw, "inputs", "qkv", 0)
    k = _buffer(raw, "inputs", "qkv", 1)
    v = _buffer(raw, "inputs", "qkv", 2)
    return _encode_qkv_rope_with_cache(raw, q, k, v)


def _encode_qkv_rope_with_cache(
    raw,
    q,
    k,
    v,
    *,
    partial_sources=None,
    inline_stats=False,
) -> dict[str, object]:
    """Build the apply-only context for materialized QKV and statistics."""

    q_scale = _buffer(raw, "inputs", "q_scale")
    k_scale = _buffer(raw, "inputs", "k_scale")
    q_bias = _buffer(raw, "inputs", "q_bias")
    k_bias = _buffer(raw, "inputs", "k_bias")
    cosine = _buffer(raw, "inputs", "cos")
    sine = _buffer(raw, "inputs", "sin")
    state = tuple(_buffer(raw, "inputs", "state", index) for index in range(5))
    state_type = _parameter(raw, "inputs", "state").get("type")
    ragged = state_type is not None and is_ragged_paged_type(type_from_data(state_type))
    layer_id = _buffer(raw, "inputs", "layer_id")
    advance = _buffer(raw, "inputs", "advance_sequence")
    q_result = _buffer(raw, "outputs", "result_0")

    if raw["variant"] == "decode_local" and any(
            _static_shape(value["abi"], "logical_shape") != _static_shape(value["abi"], "local_capacity_shape")
            or int(value["abi"].get("owner_count", 1)) != 1 for value in (q, k, v, q_result)):
        raise CodegenError("Local QKV RoPE requires complete projections owned by one CTA.")
    attrs = raw.get("semantic_attrs", {})
    qkv_layout = _attention_layout(attrs, "qkv_layout")
    output_layout = _attention_layout(attrs, "attention_layout")
    q_axis = _normalized_axis(attrs, "q_axis", len(qkv_layout))
    k_axis = _normalized_axis(attrs, "k_axis", len(qkv_layout))
    q_context = _qkv_norm_rope_context(
        q,
        _buffer(raw, "inputs", "q_stats") if not inline_stats else None,
        q_scale,
        q_bias,
        cosine,
        sine,
        q_result,
        input_layout=qkv_layout,
        output_layout=output_layout,
        axis=q_axis,
        epsilon=attrs.get("q_epsilon"),
        use_mean=attrs.get("q_use_mean"),
        round_before_scale=bool(attrs.get("q_round_before_scale", False)),
        rotary_dim=attrs.get("rotary_dim"),
        prefix="qkv_q",
        tile=raw["parameters"]["elements_per_program"],
    )
    k_context = _qkv_norm_rope_context(
        k,
        _buffer(raw, "inputs", "k_stats") if not inline_stats else None,
        k_scale,
        k_bias,
        cosine,
        sine,
        None,
        input_layout=qkv_layout,
        output_layout=output_layout,
        axis=k_axis,
        epsilon=attrs.get("k_epsilon"),
        use_mean=attrs.get("k_use_mean"),
        round_before_scale=bool(attrs.get("k_round_before_scale", False)),
        rotary_dim=attrs.get("rotary_dim"),
        prefix="qkv_k",
        tile=raw["parameters"]["elements_per_program"],
    )
    v_context = _attention_scalar_domain(v["abi"], qkv_layout, "qkv_v_offsets")

    for head in (q_context, k_context):
        head["intermediate_type"] = (head["input_type"] if attrs.get("round_qk_intermediates", True)
                                     else "tl.float32")

    if partial_sources is not None:
        for source, head, prefix in zip(partial_sources[:2], (q_context, k_context), ("qkv_q", "qkv_k"), strict=True):
            for name, domain in (("partial_reduce", "reduce_domain"), ("partial_input", "apply_domain"),
                                 ("partial_partner", "partner_domain")):
                head[name] = partial_qkv_access(source, head[domain], qkv_layout, f"{prefix}_partial_member",
                                               materialized_dtype=head["input_type"])
        v_context["partial_input"] = partial_qkv_access(
            partial_sources[2], v_context, qkv_layout, "qkv_v_partial_member",
            materialized_dtype=_triton_dtype(str(v["abi"]["scalar_dtype"])))

    cache_abi = state[0]["abi"]
    cache_shape = _static_shape(cache_abi, "logical_shape")
    if len(cache_shape) != 6:
        raise CodegenError(
            "QKVRoPEWithCache requires paged cache "
            "[block, layer, key/value, block_offset, head, dimension]."
        )
    cache_lanes = int(cache_abi.get("scalar_lane_count", 1))
    if cache_lanes <= 0:
        raise CodegenError("QKVRoPEWithCache cache lanes must be positive.")
    cache_head_dim = cache_shape[-1] * cache_lanes
    if (
        q_context["head_dim"] != cache_head_dim
        or k_context["head_dim"] != cache_head_dim
        or v_context["global_extents"]["dim"] != cache_head_dim
    ):
        raise CodegenError(
            "QKVRoPEWithCache Q/K/V scalar head dimensions disagree with the cache."
        )
    if (
        k_context["apply_domain"]["global_extents"]["head"] != cache_shape[-2]
        or v_context["global_extents"]["head"] != cache_shape[-2]
    ):
        raise CodegenError(
            "QKVRoPEWithCache K/V head counts disagree with the cache."
        )

    layer_expression = _scalar_expression(layer_id)
    # The query chunk may carry more than one token (prefill). Each token writes
    # its K/V to a distinct cache slot (chunk base + its own sequence position),
    # so the physical block and in-block offset are computed per token in the
    # kernel (see cache_seq). Decode (one token, seq coordinate 0) is unchanged.
    q_context["cache_seq"] = q_context["apply_domain"]["global_by_kind"]["seq"]
    k_context["cache_seq"] = k_context["apply_domain"]["global_by_kind"]["seq"]
    v_context["cache_seq"] = v_context["global_by_kind"]["seq"]
    k_context["cache_offset"] = _paged_cache_scalar_offset(
        cache_abi,
        k_context["apply_domain"],
        cache_index=0,
        layer=layer_expression,
        physical_block="qkv_k_cache_physical_block",
        block_offset="qkv_k_cache_block_offset",
    )
    v_context["cache_offset"] = _paged_cache_scalar_offset(
        cache_abi,
        v_context,
        cache_index=1,
        layer=layer_expression,
        physical_block="qkv_v_cache_physical_block",
        block_offset="qkv_v_cache_block_offset",
    )
    v_context.update({
        "input": _pointer(v),
        "input_offset": v_context["offset"],
        "writer_active": _distributed_unique_writer_active(
            v["abi"], writer_ordinal=1
        ),
        "tile": _bounded_vector_tile(
            raw["parameters"]["elements_per_program"],
            v_context["capacity"],
            name="QKVRoPEWithCache V elements_per_program",
        ),
    })
    k_context["writer_active"] = _distributed_unique_writer_active(
        k["abi"], writer_ordinal=0
    )
    q_context["compute_active"] = q_context.get("writer_active", "True")
    k_context["compute_active"] = k_context["writer_active"]
    v_context["compute_active"] = v_context["writer_active"]

    num_tokens = q_context["apply_domain"]["global_extents"]["seq"]
    if (k_context["apply_domain"]["global_extents"]["seq"] != num_tokens
            or v_context["global_extents"]["seq"] != num_tokens):
        raise CodegenError("QKVRoPEWithCache Q/K/V must cover the same query chunk.")
    k_context["cache_token"] = k_context["apply_domain"]["global_by_kind"]["seq"]
    v_context["cache_token"] = v_context["global_by_kind"]["seq"]

    return {
        "headwise_partial": (
            partial_sources is not None and q_axis == k_axis == qkv_layout.index("dim") == 2
            and all(head["tile"] == head["reduction_capacity"] == head["head_dim"]
                    for head in (q_context, k_context))
            and v_context["tile"] == v_context["capacity"]
        ),
        "q": q_context,
        "k": k_context,
        "v": v_context,
        "kv_cache": _pointer(state[0]),
        "sequence_lengths": _pointer(state[2]),
        "slot_mapping": _pointer(state[3]),
        "ragged_cache": ragged,
        "query_start_loc": _pointer(state[1]),
        "block_table": _pointer(state[4]),
        "layer_id": layer_expression,
        "advance_sequence": _scalar_expression(advance),
        "block_size": cache_shape[3],
        "num_layers": cache_shape[1],
        "num_kv_heads": cache_shape[4],
        "k_cache_head": k_context["apply_domain"]["global_by_kind"]["head"],
        "v_cache_head": v_context["global_by_kind"]["head"],
        "v_cache_dim": v_context["global_by_kind"]["dim"],
        "v_head_dim": cache_head_dim,
        "num_tokens": k_context["apply_domain"]["global_extents"]["seq"],
    }


def packed_qkv_cache_front_call(raw):
    layout = ("seq", "head", "dim")
    partials = tuple(_buffer(raw, "inputs", "qkv", index) for index in range(3))
    attrs = raw["semantic_attrs"]
    logical = attrs["logical_qkv_type"]
    if isinstance(logical, Mapping):
        logical = type_from_data(logical)
    if not isinstance(logical, TupleType):
        raise CodegenError("Packed QKV cache front requires typed logical views.")
    state = tuple(_buffer(raw, "inputs", "state", index) for index in range(5))
    output = _buffer(raw, "outputs", "result_0")
    tables = tuple(_buffer(raw, "inputs", name) for name in ("cos", "sin"))
    layer = _scalar_expression(_buffer(raw, "inputs", "layer_id"))
    cache_shape = _static_shape(state[0]["abi"], "logical_shape")
    head_dim = cache_shape[-1] * int(state[0]["abi"]["scalar_lane_count"])
    requested = raw["parameters"]["owner_slices"]
    projections = []
    for index, (source, field) in enumerate(zip(partials, logical.fields, strict=True)):
        abi = _logical_view_abi(source["abi"], field)
        rotary = index < 2
        paired = rotary and _static_shape(abi, "local_capacity_shape")[-1] == head_dim // field.tensor.dtype.lanes[0]
        coordinates = ("(qkv_pair // HALF * HEAD + qkv_pair % HALF)",
                       "(qkv_pair // HALF * HEAD + qkv_pair % HALF + HALF)") if paired else ("qkv_pair",)
        domains = tuple(_attention_scalar_domain(abi, layout, coord) for coord in coordinates)
        capacity = domains[0]["capacity"] // len(domains)
        tile_extent, ordinal, slices = _owner_slices(abi, capacity, requested)
        if index == 0 and (output["abi"].get("memory_sharing_scope") == "block"
                           or output["abi"].get("storage_kind") == "compact_per_owner"):
            tile_extent, ordinal, slices = capacity, "0", 1
        pieces = []
        for domain in domains:
            partial = partial_qkv_access(
                source, domain, layout, "qkv_member", materialized_dtype=_triton_dtype(abi["scalar_dtype"]),
            )
            if index == 0:
                destination = _pointer(output)
                offset, active = _attention_result_access(output["abi"], layout, domain)
            else:
                destination = _pointer(state[0])
                offset = _paged_cache_scalar_offset(
                    state[0]["abi"], domain, cache_index=index - 1, layer=layer,
                    physical_block="qkv_page", block_offset="qkv_block_offset",
                )
                active = "True"
            if rotary and not paired:
                dim = domain["global_by_kind"]["dim"]
                partner = {**domain, "global_by_kind": {
                    **domain["global_by_kind"], "dim": f"tl.where(({dim}) < HALF, ({dim}) + HALF, ({dim}) - HALF)",
                }}
                partner_access = partial_qkv_access(
                    source, partner, layout, "qkv_member", materialized_dtype=partial["materialized_dtype"],
                )
            else:
                partner_access = None
            pieces.append({
                "load": partial, "partner": partner_access,
                "dimension": domain["global_by_kind"]["dim"],
                "destination": destination, "offset": offset,
                "active": f"({domain['active']}) & ({active})",
                "table_offsets": tuple(
                    _aligned_parameter_offset(table["abi"], domain, layout, start_axis=0, owner="QKV rotary table")
                    for table in tables
                ) if rotary else (),
            })
        projections.append({
            "pieces": pieces, "tile_extent": tile_extent, "tile": _next_power_of_two(tile_extent),
            "ordinal": ordinal, "slices": slices, "capacity": capacity, "rotary": rotary, "paired": paired,
        })
    result = {
        "head_dim": head_dim, "projections": projections, "block_size": cache_shape[3],
        "kv_cache": _pointer(state[0]),
        "cosine": _pointer(tables[0]), "sine": _pointer(tables[1]),
        "sequence_lengths": _pointer(state[2]), "block_table": _pointer(state[4]),
        "query_start_loc": _pointer(state[1]), "slot_mapping": _pointer(state[3]),
        "advance_sequence": _scalar_expression(_buffer(raw, "inputs", "advance_sequence")),
        "layer_id": layer,
        "reuse_slot_mapping": attrs.get("reuse_slot_mapping", False),
        "max_slices": max(projection["slices"] for projection in projections),
    }
    ordinals = {projection["ordinal"] for projection in projections}
    if len(ordinals) == 1:
        result["ordinal_expr"] = projections[0]["ordinal"]
    if any(binding["formal"] == "head_readiness" for binding in raw.get("workspaces", ())):
        key, value = projections[1:]
        key_abi = _logical_view_abi(partials[1]["abi"], logical.fields[1])
        value_abi = _logical_view_abi(partials[2]["abi"], logical.fields[2])
        key_head = _attention_scalar_domain(key_abi, layout, "qkv_ready_head * HEAD")["global_by_kind"]["head"]
        value_head = _attention_scalar_domain(value_abi, layout, "qkv_ready_head * HEAD")["global_by_kind"]["head"]
        key_extent = key["tile_extent"] * (2 if key["paired"] else 1)
        if (key_head != value_head or key["ordinal"] != value["ordinal"] or key["slices"] != value["slices"]
                or key_extent != value["tile_extent"] or _attention_scalar_shape(key_abi, layout)[-1] != head_dim):
            raise CodegenError("Head readiness requires matching whole-head K/V owner geometry.")
        result["head_readiness"] = _pointer(_buffer(raw, "workspaces", "head_readiness"))
        result["head_readiness_group"] = key_head
        result["head_readiness_tile_extent"] = key_extent
    return result
