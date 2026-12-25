# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for attention operators."""

from __future__ import annotations

from math import prod

from flagmega.abi.states.dsa_indexer import DsaIndexerState
from flagmega.abi.states.paged_attention import PagedAttentionState, _scalar_bool, _scalar_int
from flagmega.abi.states.ragged import query_ranges
from flagmega.errors import EvaluationError
from flagmega.ir.core.model import DType, TupleType, tensor_type
from flagmega.ir.ops.compute_profile import require_host_reference
from flagmega.ir.ops.nn.attention.attention_layout import from_seq_head_dim, require_decode_token, to_seq_head_dim
from flagmega.ir.ops.nn.attention.dsa_paged_attention import DsaPagedAttention, _online_attention
from flagmega.ir.ops.nn.attention.head_window import head_window_view
from flagmega.ir.ops.nn.attention.qkv_rope_with_cache import (
    _logical_attention_value,
    _logical_norm_parameter_value,
    _logical_rope_parameter_value,
    _normalize_and_rope_value,
    _permute_attention_value,
    _physical_attention_value,
)
from flagmega.ir.ops.nn.attention.rope import RoPE
from flagmega.ir.ops.nn.norm.norm_common import repack_default_vector, scalar_dtype, unpack_default_vector
from flagmega.ir.ops.tensors.unpack import unpack_physical
from flagmega.ir.schemas.paged_attention_layout import unpack_split_k_qkv_weight
from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type
from flagmega.ir.types import VectorType
from flagmega.ir.types.distributed_inference import tensor_of


def evaluate_dsa_paged_attention_gated(cls, node, arguments, context):
    attention = DsaPagedAttention.infer_type(
        tuple(context.module.node_map[value] for value in node.inputs[:4]), node.attrs)
    attended = DsaPagedAttention.evaluate(node, arguments[:4], context)
    gate = unpack_default_vector(arguments[4], tensor_of(context.module.node_map[node.inputs[4]].type))
    gate = head_window_view(gate, node.attrs.get("gate_window"))
    output = unpack_default_vector(attended, tensor_of(attention)).float() * gate.float().sigmoid()
    return repack_default_vector(output, tensor_of(node.type))


def evaluate_mla_projection(cls, node, arguments, context):
    torch = context.torch
    source_type = tensor_of(context.types[cls.value.read(node.inputs)])
    x = cls.value.read(arguments).reshape(source_type.shape[0].fixed_value, source_type.shape[1].fixed_value, -1)
    weight = cls.weight.read(arguments)
    scale = cls.scale.read(arguments)
    if scale is not None:
        expanded = scale.repeat_interleave(node.attrs["weight_block_n"], 0).repeat_interleave(
            node.attrs["weight_block_k"], 1
        )
        weight = (weight.float() * expanded[: weight.shape[0], : weight.shape[1]]).bfloat16()
    heads = x.shape[1]
    qk, value_dim = node.attrs["qk_head_dim"], node.attrs["value_head_dim"]
    weight = weight.reshape(heads, qk + value_dim, -1)
    selected = weight[:, :qk] if node.attrs["direction"] == "absorb_query" else weight[:, qk:].transpose(1, 2)
    result = torch.bmm(x.transpose(0, 1).float(), selected.float()).bfloat16().transpose(0, 1).contiguous()
    lanes = node.attrs["output_lanes"]
    return result.reshape(*result.shape[:-1], result.shape[-1] // prod(lanes), *lanes) if lanes else result


def evaluate_rms_norm_ro_pe(cls, node, arguments, context):
    value, weight, cos, sin, *bias = (
        unpack_default_vector(arg, tensor_of(context.types[source]))
        for arg, source in zip(arguments, node.inputs, strict=True)
    )
    attrs = node.attrs
    value = head_window_view(value, node.attrs.get("value_window"))
    if "input_round_dtype" in attrs:
        value = value.to(getattr(context.torch, attrs["input_round_dtype"]))
    squares = value.float().square()
    if attrs.get("compute_profile") == "ggml_f32_v1":
        variance = squares.double().mean(-1, keepdim=True).float()
        rstd = (variance + attrs["epsilon"]).sqrt().reciprocal()
    else:
        rstd = (squares.mean(-1, keepdim=True) + attrs["epsilon"]).rsqrt()
    norm = value.float() * rstd
    if attrs.get("round_before_scale"):
        norm = norm.to(value.dtype).float()
    norm = norm * (weight.float() + attrs.get("weight_bias", 0.0))
    if bias:
        norm = norm + bias[0].float()
    result_type = tensor_of(node.type)
    dtype = getattr(context.torch, scalar_dtype(result_type.dtype).value)
    rope_dtype = getattr(
        context.torch,
        attrs.get("norm_dtype") or attrs.get("rope_input_dtype") or scalar_dtype(result_type.dtype).value,
    )
    rotary_dim = attrs.get("rotary_dim") or norm.shape[-1]
    if cos.shape[-1] * 2 == rotary_dim:
        cos, sin = (context.torch.cat((table, table), dim=-1) for table in (cos, sin))
    result = RoPE.apply_rotary(norm.to(rope_dtype), cos, sin, attrs.get("rotary_dim"), context.torch).to(dtype)
    return repack_default_vector(result, result_type)


def evaluate_ro_pe(cls, node, arguments, context):
    value = cls.input.read(arguments)
    return cls.apply_rotary(value, cls.cos.read(arguments), cls.sin.read(arguments),
                            node.attrs.get("rotary_dim"), context.torch)


def _evaluate_paged_attention(cls, node, arguments, context, *, probability_rounding):
    require_host_reference(node)
    query_type = tensor_of(context.types[cls.q.read(node.inputs)])
    result = paged_attention_scalar_value(
        cls.q.read(arguments),
        query_type,
        cls.state.read(arguments),
        cls.layer_id.read(arguments),
        scale=float(node.attrs["scale"]),
        layout=tuple(node.attrs["layout"]),
        context=context,
        probability_rounding=probability_rounding,
        softmax_block_size=node.attrs.get("softmax_block_size", 64),
        softmax_traversal=node.attrs.get("softmax_traversal", "forward"),
    )
    if isinstance(query_type.dtype, VectorType):
        from flagmega.ir.schemas.paged_attention_layout import pack_dim_from_scalar

        result = pack_dim_from_scalar(
            result,
            query_type.dtype,
            tuple(node.attrs["layout"]).index("dim"),
        )
    return result.contiguous()

def evaluate_paged_attention(cls, node, arguments, context):
    return _evaluate_paged_attention(cls,
        node, arguments, context,
        probability_rounding=node.attrs.get("probability_rounding", "normalized"),
    )


def paged_attention_scalar_value(
    query_value,
    query_type,
    state,
    layer_id_value,
    *,
    scale: float,
    layout: tuple[str, str, str],
    context,
    probability_rounding="normalized",
    softmax_block_size=64,
    softmax_traversal="forward",
):
    """Evaluate attention as scalar elements, independent of vector packing."""

    from flagmega.ir.schemas.paged_attention_layout import unpack_dim_to_scalar

    query_value = unpack_dim_to_scalar(
        query_value, query_type, layout.index("dim")
    )
    query_value = to_seq_head_dim(query_value, layout)
    if query_value.ndim != 3 or query_value.shape[0] == 0:
        raise EvaluationError("PagedAttention requires a nonempty [seq, head, dim] query chunk.")
    if not isinstance(state, PagedAttentionState):
        raise EvaluationError("PagedAttention state must evaluate to PagedAttentionState.")
    state.validate()
    layer_id = _scalar_int(layer_id_value)
    if state.config.is_ragged:
        ranges = query_ranges(state.query_start_loc, state.seq_lens.numel(), query_value.shape[0])
        batches = tuple((seq, begin, end, length) for seq, ((begin, end), length) in
                        enumerate(zip(ranges, state.seq_lens.tolist(), strict=True)))
    else:
        base_position = int(state.slot_mapping[0].item())
        if base_position < 0:
            raise EvaluationError("PagedAttention query chunk base must be non-negative.")
        batches = ((0, 0, query_value.shape[0], base_position + query_value.shape[0]),)
    results = []
    for seq, begin, end, length in batches:
        keys, values = state.gather(layer_id=layer_id, length=length, sequence=seq)
        results.append(_attend_query_chunk(
            query_value[begin:end], keys, values, scale=scale, context=context,
            probability_rounding=probability_rounding, softmax_block_size=softmax_block_size,
            softmax_traversal=softmax_traversal,
        ))
    result = context.torch.cat(results) if len(results) > 1 else results[0]
    return from_seq_head_dim(result, layout).contiguous()


def _online_fp16_row(torch, query, keys, values, length, scale, block):
    """One query row's attention with the online softmax in FP16 (llama.cpp's flash-attention form)."""
    half = torch.float16
    scale2 = (
        torch.tensor(scale, dtype=torch.float32) * torch.tensor(1.4426950408889634, dtype=torch.float32)
    ).to(half).float()
    heads = query.shape[0]
    maximum = torch.full((heads, 1), -float("inf"), device=query.device, dtype=torch.float32)
    denominator = torch.zeros_like(maximum)
    accumulator = torch.zeros(query.shape, device=query.device, dtype=torch.float32)
    for start in range(0, length, block):
        stop = min(start + block, length)
        score = torch.einsum("hd,hsd->hs", query.to(half).float(), keys[:, start:stop].float())
        score = (score.to(half).float() * scale2).to(half).float()
        updated = torch.maximum(maximum, score.max(-1, keepdim=True).values)
        probability = torch.exp2((score - updated).to(half).float()).to(half).float()
        correction = torch.exp2(maximum - updated)
        denominator = denominator * correction + probability.sum(-1, keepdim=True)
        accumulator = accumulator * correction + torch.einsum(
            "hs,hsd->hd", probability, values[:, start:stop].float(),
        ).to(half).float()
        maximum = updated
    return (accumulator / denominator).to(query.dtype)


def _attend_query_chunk(query_value, key_history, value_history, *, scale, context,
                        probability_rounding, softmax_block_size, softmax_traversal):
    tokens, query_heads, head_dim = query_value.shape
    base_position = key_history.shape[0] - tokens
    kv_heads = key_history.shape[1]
    if query_heads % kv_heads or head_dim != key_history.shape[2]:
        raise EvaluationError("PagedAttention query shape disagrees with cache config.")
    groups = query_heads // kv_heads
    head_to_kv = context.torch.arange(query_heads, device=query_value.device) // groups
    expanded_key = key_history[:, head_to_kv, :].permute(1, 0, 2)
    expanded_value = value_history[:, head_to_kv, :].permute(1, 0, 2)
    results = []
    for row, query in enumerate(query_value):
        length = base_position + row + 1
        if probability_rounding == "online_fp16":
            results.append(_online_fp16_row(context.torch, query, expanded_key, expanded_value, length, scale,
                                            softmax_block_size))
            continue
        if probability_rounding == "online_bf16":
            torch = context.torch
            maximum = torch.full((query_heads, 1), -float("inf"), device=query.device, dtype=torch.float32)
            denominator = torch.zeros_like(maximum)
            accumulator = torch.zeros_like(query, dtype=torch.float32)
            starts = range(0, length, softmax_block_size)
            if softmax_traversal == "reverse":
                starts = reversed(starts)
            for start in starts:
                keys = expanded_key[:, start:min(start + softmax_block_size, length)]
                values = expanded_value[:, start:min(start + softmax_block_size, length)]
                valid = keys.shape[1]
                if query.is_cuda and valid < softmax_block_size:
                    # Retain the declared MMA tile for a causal tail. A short
                    # GEMM can select a different accumulation schedule even
                    # when all products have the same BF16 operand dtype.
                    padding = (0, 0, 0, softmax_block_size - valid)
                    keys = torch.nn.functional.pad(keys, padding)
                    values = torch.nn.functional.pad(values, padding)
                score = (torch.bmm(query[:, None, :], keys.transpose(1, 2), out_dtype=torch.float32).squeeze(1)
                         if query.is_cuda else torch.einsum("hd,hsd->hs", query.float(), keys.float())) * scale
                if query.is_cuda and valid < softmax_block_size:
                    score = score.masked_fill(torch.arange(softmax_block_size, device=query.device)[None, :] >= valid,
                                              -float("inf"))
                updated = torch.maximum(maximum, score.max(-1, keepdim=True).values)
                previous_scale = torch.exp2((maximum - updated) * 1.4426950408889634)
                if query.is_cuda:
                    from flagmega.evaluator.math_ref.fp_emulation.attention import probability as online_probability
                    probability = online_probability(score, updated)
                else:
                    probability = torch.exp2(score * 1.4426950408889634 - updated * 1.4426950408889634)
                denominator = denominator * previous_scale + probability.sum(-1, keepdim=True)
                accumulator = accumulator * previous_scale
                if query.is_cuda:
                    accumulator = torch.baddbmm(accumulator[:, None, :], probability.bfloat16()[:, None, :],
                                               values, out_dtype=torch.float32).squeeze(1)
                else:
                    accumulator += torch.einsum("hs,hsd->hd", probability.bfloat16().float(), values.float())
                maximum = updated
            if query.is_cuda:
                from flagmega.evaluator.math_ref.fp_emulation.attention import normalize
                result = normalize(accumulator, denominator)
            else:
                result = accumulator / denominator
            results.append(result.to(query.dtype))
            continue
        scores = context.torch.einsum(
            "hd,hsd->hs", query.float(), expanded_key[:, :length].float()
        ) * scale
        probabilities = context.torch.softmax(scores, dim=-1, dtype=context.torch.float32)
        values = expanded_value[:, :length]
        if probability_rounding == "none":
            # Fused online GQA keeps probabilities and the PV accumulator in FP32.
            attended = context.torch.einsum("hs,hsd->hd", probabilities, values.float()).to(query.dtype)
        else:
            probabilities = probabilities.to(query.dtype)
            if probabilities.dtype != values.dtype:
                attended = context.torch.einsum("hs,hsd->hd", probabilities.float(), values.float()).to(query.dtype)
            else:
                attended = context.torch.einsum("hs,hsd->hd", probabilities, values)
        results.append(attended)
    return context.torch.stack(results)


def evaluate_rotary_cache_table(cls, node, arguments, context):
    from flagmega.evaluator.math_ref.fp_emulation.rotary_cache import rotary_table
    return rotary_table(node.attrs["positions"], node.attrs["inverse_frequencies"],
                        node.attrs["attention_scaling"], node.attrs["output_dtype"])


def evaluate_dsa_indexer(cls, node, arguments, context):
    import torch
    q_flat = cls.q.read(arguments)
    key = cls.key.read(arguments)
    gate = cls.gate.read(arguments)
    weights = cls.weights.read(arguments)
    state = cls.state.read(arguments)
    if not isinstance(state, DsaIndexerState):
        raise EvaluationError("DSA indexer state must evaluate to DsaIndexerState.")
    if node.attrs.get("state_layer_ids") and tuple(node.attrs["state_layer_ids"]) != state.config.layer_ids:
        raise EvaluationError("DSA state_layer_ids disagree with the runtime state contract.")
    layer = _scalar_int(cls.layer_id.read(arguments))
    advance = _scalar_bool(cls.advance_sequence.read(arguments))
    d = int(node.attrs["index_head_dim"])
    heads = int(node.attrs["index_n_heads"])
    pool = int(node.attrs["index_kpool"])
    topk = int(node.attrs["index_topk"])
    eps = float(node.attrs["epsilon"])
    tokens = q_flat.shape[0]
    q = q_flat.float().reshape(tokens, heads, d)
    k = key.float()
    norm_weight = cls.k_norm_weight.read(arguments).float()
    norm_bias = cls.k_norm_bias.read(arguments).float()
    k = (k - k.mean(-1, keepdim=True)) / torch.sqrt(k.var(-1, unbiased=False, keepdim=True) + eps)
    k = (k * norm_weight + norm_bias).to(key.dtype)
    gate = gate.to(key.dtype)
    valid = torch.ones((tokens, 1), dtype=key.dtype, device=key.device)
    packed = torch.cat((k, gate, valid), dim=-1)
    base = state.sequence_length
    state.append(packed, layer_id=layer, advance_sequence=advance)
    length = base + tokens
    packed_states = state.history(layer_id=layer, length=length)
    keys = packed_states[:, :d]
    gate_scores = packed_states[:, d:2 * d]
    valid_keys = packed_states[:, -1].bool()
    first = int(torch.nonzero(valid_keys, as_tuple=False)[0].item()) if bool(valid_keys.any()) else length
    pool_count = (length - first + pool - 1) // pool if first < length else 0
    if pool_count:
        offsets = torch.arange(pool_count * pool, device=key.device).reshape(pool_count, pool)
        pool_indices = first + offsets
        safe = pool_indices.clamp(0, max(length - 1, 0))
        grouped_keys = keys[safe]
        grouped_gate = gate_scores[safe]
        grouped_valid = valid_keys[safe] & (pool_indices < length)
        pool_valid = grouped_valid.all(-1)
        logits = grouped_gate.float() + cls.compress_ape.read(arguments).float()[None, :, :]
        logits = logits.masked_fill(~grouped_valid[:, :, None], float("-inf"))
        probabilities = torch.nan_to_num(torch.softmax(logits, dim=1)).to(keys.dtype)
        pool_keys = (probabilities * grouped_keys).sum(dim=1)
        scores = torch.einsum("thd,pd->thp", q.float(), pool_keys.float())
        scores = torch.relu(scores * (d ** -0.5))
        index_scores = (weights.float()[:, :, None] * scores).sum(dim=1)
    else:
        pool_indices = torch.empty((0, pool), dtype=torch.int64, device=key.device)
        pool_valid = torch.empty((0,), dtype=torch.bool, device=key.device)
        index_scores = torch.empty((tokens, 0), dtype=torch.float32, device=key.device)
    visible = torch.zeros((tokens, length), dtype=torch.bool, device=key.device)
    positions = base + torch.arange(tokens, device=key.device)
    visible = (torch.arange(length, device=key.device)[None, :] <= positions[:, None]) & valid_keys[None, :]
    pool_end = pool_indices[:, -1].clamp(0, max(length - 1, 0)) if pool_count else pool_indices.new_empty((0,))
    candidates = (visible[:, pool_end] if pool_count else visible.new_empty((tokens, 0)))
    candidates &= pool_valid[None, :] if pool_count else candidates
    select = min(topk // pool, index_scores.shape[-1])
    if select:
        masked = index_scores.masked_fill(~candidates, torch.finfo(index_scores.dtype).min)
        selected = torch.topk(masked, select, dim=-1).indices
        selected_valid = candidates.gather(-1, selected)
        selected_indices = pool_indices[selected]
        selected_indices = selected_indices.masked_fill(~selected_valid[..., None], -1).reshape(tokens, -1)
    else:
        selected_indices = torch.empty((tokens, 0), dtype=torch.int64, device=key.device)
    width = topk + (pool - 1 if node.attrs["always_select_tail"] else 0)
    result = torch.full((tokens, width), -1, dtype=torch.int32, device=key.device)
    result[:, :min(selected_indices.shape[1], width)] = selected_indices[:, :width].to(torch.int32)
    if node.attrs["always_select_tail"] and pool > 1:
        visible_count = visible.sum(-1)
        tail_count = visible_count.remainder(pool)
        tail_start = first + visible_count - tail_count
        offsets = torch.arange(pool - 1, device=key.device)
        tail = tail_start[:, None] + offsets[None, :]
        tail_valid = (offsets[None, :] < tail_count[:, None]) & (tail < length)
        tail = tail.masked_fill(~tail_valid, -1).to(torch.int32)
        begin = topk
        result[:, begin:begin + pool - 1] = tail
    return result


def evaluate_dsa_paged_attention(cls, node, arguments, context):
    from flagmega.ir.schemas.paged_attention_layout import pack_dim_from_scalar, unpack_dim_to_scalar
    input_type = tensor_of(context.types[cls.q.read(node.inputs)])
    query_type = input_type
    if not isinstance(input_type.dtype, VectorType):
        dim_axis = tuple(node.attrs["layout"]).index("dim")
        dim = input_type.shape[dim_axis].fixed_value
        lanes = int(node.attrs["lanes"])
        if dim % lanes:
            raise EvaluationError("DSA scalar query dimension is not divisible by the configured lanes.")
        shape = list(input_type.shape)
        shape[dim_axis] = dim // lanes
        query_type = tensor_type(VectorType(input_type.dtype, (lanes,)), shape,
                                 layout=input_type.layout)
    q = unpack_dim_to_scalar(cls.q.read(arguments), input_type, tuple(node.attrs["layout"]).index("dim"))
    q = to_seq_head_dim(q, tuple(node.attrs["layout"]))
    topk = cls.topk.read(arguments)
    state = cls.state.read(arguments)
    if not isinstance(state, PagedAttentionState):
        raise EvaluationError("DSA paged-attention state must evaluate to PagedAttentionState.")
    state.validate()
    layer = _scalar_int(cls.layer_id.read(arguments))
    base = int(state.slot_mapping[0].item())
    keys, values = state.gather(layer_id=layer, length=base + q.shape[0])
    if q.shape[1] % keys.shape[1]:
        raise EvaluationError("DSA query heads must be divisible by KV heads.")
    group = q.shape[1] // keys.shape[1]
    if group != 1:
        keys = keys.repeat_interleave(group, dim=1)
        values = values.repeat_interleave(group, dim=1)
    results = []
    for row, query in enumerate(q):
        length = base + row + 1
        indices = topk[row].to(dtype=context.torch.int64)
        valid = (indices >= 0) & (indices < length)
        indices = indices[valid]
        if indices.numel() == 0:
            raise EvaluationError("DSA top-k selection produced no visible key.")
        if node.attrs.get("probability_rounding", "normalized") == "online_bf16":
            traversed = indices if node.attrs.get("index_traversal", "slots") == "compact" else topk[row]
            results.append(_online_attention(context.torch, query, traversed, keys, values,
                                             length, float(node.attrs["scale"])))
            continue
        selected_keys = keys[indices]
        selected_values = values[indices]
        scores = context.torch.einsum("hd,shd->hs", query.float(), selected_keys.float()) * float(node.attrs["scale"])
        probabilities = context.torch.softmax(scores, dim=-1, dtype=context.torch.float32).to(dtype=query.dtype)
        results.append(context.torch.einsum("hs,shd->hd", probabilities, selected_values.to(probabilities.dtype)))
    result = context.torch.stack(results)
    result = from_seq_head_dim(result, tuple(node.attrs["layout"]))
    if isinstance(query_type.dtype, VectorType):
        result = pack_dim_from_scalar(result, query_type.dtype, tuple(node.attrs["layout"]).index("dim"))
    return result.contiguous()


def evaluate_qsa_indexer(cls, node, arguments, context):
    torch = context.torch
    query, state, layer, norm = arguments
    base = int(state.slot_mapping[0].item())
    block = int(node.attrs.get("query_block", 1))
    rows = []
    for start in range(0, query.shape[0], block):
        end = min(start + block, query.shape[0])
        if block == 1:
            rows.append(_evaluate_qsa_row(torch, query[start], state, layer, norm, node.attrs, base + start + 1))
            continue
        mean = query[start:end].float().mean(dim=0)
        rank_length = base + end
        for i in range(start, end):
            rows.append(_evaluate_qsa_row(torch, mean, state, layer, norm, node.attrs, base + i + 1,
                                          rank_length=rank_length))
    return torch.cat(rows, dim=0)


def _evaluate_qsa_row(torch, query, state, layer, norm, attrs, length, *, rank_length=None):
    ratio = attrs["compress_ratio"]
    budget = attrs["token_budget"]
    complete, tail = divmod(length, ratio)
    output = torch.full((1, budget + ratio - 1), -1, dtype=torch.int32, device=query.device)
    if complete * ratio <= budget:
        output[0, :length] = torch.arange(length, device=query.device, dtype=torch.int32)
        return output
    own = complete
    complete = complete if rank_length is None else rank_length // ratio

    keys, _ = state.gather(layer_id=_scalar_int(layer), length=complete * ratio)
    dim = keys.shape[-1]
    pooled = keys.reshape(complete, ratio, dim).float().mean(dim=1).to(keys.dtype).float()
    pooled = (pooled * torch.rsqrt(pooled.square().mean(-1, keepdim=True) + attrs["epsilon"])
              * (1 + norm.float())).to(keys.dtype)
    rotary_dim = attrs["rotary_dim"]
    starts = torch.arange(complete, device=query.device) * ratio
    # Round the inverse frequency once, before applying the position in FP32.
    exponent = -torch.arange(0, rotary_dim, 2, dtype=torch.float64, device=query.device) / rotary_dim
    inv = (attrs["theta"] ** exponent).float()
    phase = (starts[:, None] * inv).repeat(1, 2)
    pooled = RoPE.apply_rotary(pooled, phase.cos(), phase.sin(), rotary_dim, torch)
    scores = (query.float() @ pooled.float().T).relu().sum(dim=0) * dim**-0.5
    selected = scores.argsort(descending=True, stable=True)[:budget // ratio]
    if attrs.get("selection_order") == "index":
        selected = selected.sort().values
    tokens = selected[:, None] * ratio + torch.arange(ratio, device=query.device)[None, :]
    tokens = torch.where(selected[:, None] < own, tokens, torch.full_like(tokens, -1))
    output[0, :budget] = tokens.flatten()
    output[0, budget:budget + tail] = torch.arange(length - tail, length, device=query.device)
    return output


def evaluate_gqa_decode_attn(cls, node, arguments, context):
    query, gate, key, value, q_weight, k_weight, cosine, sine, state, layer, advance = arguments

    epsilon = node.attrs.get("epsilon", 1e-6)
    scale = node.attrs.get("scale") or query.shape[-1] ** -0.5
    rotary_dim = cosine.shape[-1]

    def norm_rope(x, weight):
        wide = x.float()
        norm = (wide * context.torch.rsqrt(wide.square().mean(-1, keepdim=True) + epsilon)
                * weight).to(x.dtype)
        return RoPE.apply_rotary(norm, cosine, sine, rotary_dim, context.torch)

    query = norm_rope(query, q_weight)
    state.append(norm_rope(key, k_weight), value, layer_id=_scalar_int(layer), advance_sequence=_scalar_bool(advance))
    # Decode-1 keeps its legacy evaluator rounding. Multi-row decode uses FP32 online softmax and PV.
    attended = paged_attention_scalar_value(
        query, tensor_type(DType.BFLOAT16, tuple(query.shape)), state, layer,
        scale=scale, layout=("seq", "head", "dim"), context=context,
        probability_rounding="normalized" if query.shape[0] == 1 else "none",
    )
    return (attended.to(gate.dtype) * gate.float().sigmoid().to(gate.dtype)), state


def evaluate_rotary_embedding(cls, node, arguments, context):
    if node.attrs.get("math_mode") == "ggml":
        require_host_reference(node, key="math_mode", default="fast")
    reference = cls.reference.read(arguments)
    state = cls.state.read(arguments)
    sequence = int(reference.shape[0])
    legacy = isinstance(state, PagedAttentionState)
    if legacy:
        state.validate()
        if state.sequence_length + sequence > state.config.max_sequence_length:
            raise EvaluationError("RotaryEmbedding query positions exceed the configured paged cache capacity.")
        positions = context.torch.arange(state.sequence_length, state.sequence_length + sequence,
                                         device=reference.device)
    else:
        positions = state
    head_dim = int(node.attrs["head_dim"])
    lanes = tuple(node.attrs.get("output_lanes", ()))
    compact = node.attrs.get("compact", False)
    width = head_dim // (2 if compact else 1)
    shape = (sequence, *((1,) if legacy or node.attrs.get("broadcast_heads") else ()),
             width // prod(lanes), *lanes)
    caches = cls.cache.read(arguments)
    if caches:
        cache = caches[0].to(reference.device)
        if bool(((positions < 0) | (positions >= cache.shape[0])).any()):
            raise EvaluationError("RotaryEmbedding query positions exceed its precomputed cache.")
        selected = cache.index_select(0, positions)
        return selected[:, 0].reshape(shape), selected[:, 1].reshape(shape)
    positions = positions.float()
    indices = context.torch.arange(
        0,
        head_dim,
        2,
        dtype=context.torch.float32,
        device=reference.device,
    )
    if node.attrs.get("inverse_frequencies"):
        inverse_frequency = context.torch.tensor(node.attrs["inverse_frequencies"],
                                                 dtype=context.torch.float32, device=reference.device)
    elif node.attrs.get("math_mode", "fast") == "accurate":
        inverse_frequency = 1.0 / (float(node.attrs["theta"]) ** (indices / head_dim))
    else:
        inverse_frequency = float(node.attrs["theta"]) ** (-indices / head_dim)
    angles = context.torch.outer(positions, inverse_frequency)
    frequency = angles if compact else context.torch.cat((angles, angles), dim=-1)
    frequency = frequency.unsqueeze(1)
    scale = float(node.attrs["attention_scaling"])
    dtype = getattr(context.torch, node.attrs.get("output_dtype", "float32"))
    return ((frequency.cos() * scale).to(dtype).reshape(shape),
            (frequency.sin() * scale).to(dtype).reshape(shape))


def evaluate_qkv_rope_with_cache(cls, node, arguments, context):
    require_host_reference(node, key="norm_compute_profile")
    qkv = cls.qkv.read(arguments)
    if not isinstance(qkv, (tuple, list)) or len(qkv) != 3:
        raise EvaluationError("QKVRoPEWithCache expects three Q/K/V values.")
    qkv_type = context.types[cls.qkv.read(node.inputs)]
    if not isinstance(qkv_type, TupleType):
        raise EvaluationError("QKVRoPEWithCache qkv input has no tuple type.")
    cache_config = paged_attention_state_config_from_type(
        context.types[cls.state.read(node.inputs)]
    )
    qkv_layout = tuple(node.attrs["qkv_layout"])
    q_type, k_type, v_type = qkv_type.fields
    q_value = _logical_attention_value(
        qkv[0], q_type, cache_config.lanes, qkv_layout, "q"
    )
    k_value = _logical_attention_value(
        qkv[1], k_type, cache_config.lanes, qkv_layout, "k"
    )
    v_value = _logical_attention_value(
        qkv[2], v_type, cache_config.lanes, qkv_layout, "v"
    )
    q_scale = _logical_norm_parameter_value(
        cls.q_scale.read(arguments),
        context.types[cls.q_scale.read(node.inputs)],
        tensor_of(q_type).rank,
        int(node.attrs["q_axis"]),
        cache_config.lanes,
        qkv_layout,
        "q_scale",
    )
    q_bias = _logical_norm_parameter_value(
        cls.q_bias.read(arguments),
        context.types[cls.q_bias.read(node.inputs)],
        tensor_of(q_type).rank,
        int(node.attrs["q_axis"]),
        cache_config.lanes,
        qkv_layout,
        "q_bias",
    )
    k_scale = _logical_norm_parameter_value(
        cls.k_scale.read(arguments),
        context.types[cls.k_scale.read(node.inputs)],
        tensor_of(k_type).rank,
        int(node.attrs["k_axis"]),
        cache_config.lanes,
        qkv_layout,
        "k_scale",
    )
    k_bias = _logical_norm_parameter_value(
        cls.k_bias.read(arguments),
        context.types[cls.k_bias.read(node.inputs)],
        tensor_of(k_type).rank,
        int(node.attrs["k_axis"]),
        cache_config.lanes,
        qkv_layout,
        "k_bias",
    )
    cos = _logical_rope_parameter_value(
        cls.cos.read(arguments),
        context.types[cls.cos.read(node.inputs)],
        tensor_of(q_type).rank,
        cache_config.lanes,
        qkv_layout,
        "cos",
    )
    sin = _logical_rope_parameter_value(
        cls.sin.read(arguments),
        context.types[cls.sin.read(node.inputs)],
        tensor_of(q_type).rank,
        cache_config.lanes,
        qkv_layout,
        "sin",
    )
    q = _normalize_and_rope_value(
        q_value,
        cls.q_stats.read(arguments),
        q_scale,
        q_bias,
        cos,
        sin,
        axis=int(node.attrs["q_axis"]),
        epsilon=float(node.attrs["q_epsilon"]),
        use_mean=bool(node.attrs["q_use_mean"]),
        round_before_scale=bool(node.attrs.get("q_round_before_scale", False)),
        round_intermediates=bool(node.attrs.get("round_qk_intermediates", True)),
        rotary_dim=node.attrs.get("rotary_dim"),
        torch=context.torch,
    )
    k = _normalize_and_rope_value(
        k_value,
        cls.k_stats.read(arguments),
        k_scale,
        k_bias,
        cos,
        sin,
        axis=int(node.attrs["k_axis"]),
        epsilon=float(node.attrs["k_epsilon"]),
        use_mean=bool(node.attrs["k_use_mean"]),
        round_before_scale=bool(node.attrs.get("k_round_before_scale", False)),
        round_intermediates=bool(node.attrs.get("round_qk_intermediates", True)),
        rotary_dim=node.attrs.get("rotary_dim"),
        torch=context.torch,
    )
    q = _physical_attention_value(
        q, qkv_layout, tuple(node.attrs["attention_layout"]),
        None if "query_output_lanes" in node.attrs else cache_config.lanes,
    )
    k = _permute_attention_value(
        k, qkv_layout, tuple(node.attrs["attention_layout"])
    )
    v = _permute_attention_value(
        v_value, qkv_layout, tuple(node.attrs["attention_layout"])
    )
    state = cls.state.read(arguments)
    if not isinstance(state, PagedAttentionState):
        raise EvaluationError(
            "QKVRoPEWithCache state must evaluate to PagedAttentionState."
        )
    state.update(
        require_decode_token(
            to_seq_head_dim(k, tuple(node.attrs["attention_layout"])),
            operation="QKVRoPEWithCache key",
        ),
        cache_kind="key",
        layer_id=_scalar_int(cls.layer_id.read(arguments)),
        advance_sequence=False,
    )
    state.update(
        require_decode_token(
            to_seq_head_dim(v, tuple(node.attrs["attention_layout"])),
            operation="QKVRoPEWithCache value",
        ),
        cache_kind="value",
        layer_id=_scalar_int(cls.layer_id.read(arguments)),
        advance_sequence=_scalar_bool(cls.advance_sequence.read(arguments)),
    )
    return q, state


def evaluate_update_paged_attention_kv_cache(cls, node, arguments, context):
    slots = cls.slots.read(arguments)
    slots_type = tensor_of(context.types[cls.slots.read(node.inputs)])
    if isinstance(slots_type.dtype, VectorType):
        config = paged_attention_state_config_from_type(
            context.types[cls.state.read(node.inputs)]
        )
        if not config.is_ragged and slots_type.dtype.lanes != (config.lanes,):
            raise EvaluationError(
                "UpdatePagedAttentionKVCache slot vector lanes do not match "
                "the configured cache."
            )
        slots = unpack_physical(
            slots,
            slots_type.rank,
            slots_type.dtype.lanes,
            (tuple(node.attrs["layout"]).index("dim"),) * len(slots_type.dtype.lanes),
        )
    slots = to_seq_head_dim(slots, tuple(node.attrs["layout"]))
    state = cls.state.read(arguments)
    if not isinstance(state, PagedAttentionState):
        raise EvaluationError(
            "UpdatePagedAttentionKVCache state must evaluate to PagedAttentionState.")
    state.update(
        slots,
        cache_kind=str(node.attrs["cache_kind"]),
        layer_id=_scalar_int(cls.layer_id.read(arguments)),
        advance_sequence=_scalar_bool(cls.advance_sequence.read(arguments)),
    )
    return state


def evaluate_update_paged_attention_kv_cache_pair(cls, node, arguments, context):
    slots = cls.slots.read(arguments)
    slots_type = tensor_of(context.types[cls.slots.read(node.inputs)])
    layout = tuple(node.attrs["layout"])
    if isinstance(slots_type.dtype, VectorType):
        slots = unpack_physical(slots, slots_type.rank, slots_type.dtype.lanes,
                                (layout.index("dim"),) * len(slots_type.dtype.lanes))
    slots = to_seq_head_dim(slots, layout)
    state = cls.state.read(arguments)
    if not isinstance(state, PagedAttentionState):
        raise EvaluationError("UpdatePagedAttentionKVCachePair state must evaluate to PagedAttentionState.")
    dim = state.config.head_dim
    key, value = (slots, slots) if node.attrs.get("shared_kv", False) else (slots[..., :dim], slots[..., dim:])
    state.append(key, value,
                 layer_id=_scalar_int(cls.layer_id.read(arguments)),
                 advance_sequence=_scalar_bool(cls.advance_sequence.read(arguments)))
    return state


def evaluate_sm90_pdl_frontend_rms_qkv_proj(cls, node, arguments, context):
    hidden, norm, *weights = arguments[:5]
    wide = hidden.float()
    normalized = wide * (wide.square().mean(dim=-1, keepdim=True) + node.attrs["epsilon"]).rsqrt()
    if node.attrs["round_before_scale"]:
        normalized = normalized.to(hidden.dtype).float()
    normalized = (normalized * norm.float()).to(hidden.dtype).float()
    outputs = tuple((normalized @ weight.float().T).to(hidden.dtype) for weight in weights)
    if len(arguments) == 5:
        return outputs
    cosine, sine, state, layer = arguments[5:]
    dim = state.config.head_dim
    query, key, value = (output.reshape(1, -1, dim) for output in outputs)
    rotary = cosine.shape[-1]
    query = RoPE.apply_rotary(query, cosine, sine, rotary, context.torch)
    key = RoPE.apply_rotary(key, cosine, sine, rotary, context.torch)
    state.append(key, value, layer_id=_scalar_int(layer), advance_sequence=False)
    return query, state


def evaluate_sm90_pdl_frontend_rope_kv_cache_gqa_decode(cls, node, arguments, context):
    query, key, value, cosine, sine, state, layer, advance = arguments
    layer = _scalar_int(layer)
    if key is None:
        position = state.sequence_length
        state.validate()
        state._validate_layer(layer)
        if position >= state.config.max_sequence_length:
            raise EvaluationError("Paged-attention cache capacity is exhausted.")
        state._validate_page_table(position + 1)
    else:
        rotary = cosine.shape[-1]
        query = RoPE.apply_rotary(query, cosine, sine, rotary, context.torch)
        key = RoPE.apply_rotary(key, cosine, sine, rotary, context.torch)
        position = state.append(key, value, layer_id=layer, advance_sequence=_scalar_bool(advance))
    torch = context.torch
    tokens = torch.arange(position + 1, device=query.device)
    pages = state.block_table[0, tokens // state.config.block_size].long()
    offsets = tokens % state.config.block_size
    cache = state.kv_caches[pages, layer, :, offsets].flatten(-2).float()
    keys, values = cache.unbind(1)
    replication = query.shape[1] // keys.shape[1]
    keys = keys.repeat_interleave(replication, dim=1)
    values = values.repeat_interleave(replication, dim=1)
    scale = node.attrs["scale"] or query.shape[-1] ** -0.5
    scores = torch.einsum("hd,thd->ht", query[0].float(), keys) * scale
    output = torch.einsum("ht,thd->hd", scores.softmax(dim=-1), values)
    if key is None and _scalar_bool(advance):
        state.slot_mapping[0] = position
        state.query_start_loc[0] = 0
        state.query_start_loc[1] = 1
        state.seq_lens[0] = position + 1
    return output.unsqueeze(0).to(query.dtype), state


def evaluate_qwen3_paged_attention(cls, node, arguments, context):
    return qwen3_paged_attention(
        cls.value.read(arguments),
        cls.state.read(arguments),
        cls.q_weight.read(arguments),
        cls.k_weight.read(arguments),
        cls.v_weight.read(arguments),
        cls.q_norm_weight.read(arguments),
        cls.k_norm_weight.read(arguments),
        cls.output_weight.read(arguments),
        layer_id=_scalar_int(cls.layer_id.read(arguments)),
        num_attention_heads=int(node.attrs["num_attention_heads"]),
        num_key_value_heads=int(node.attrs["num_key_value_heads"]),
        head_dim=int(node.attrs["head_dim"]),
        epsilon=float(node.attrs["epsilon"]),
        rope_theta=float(node.attrs["rope_theta"]),
        advance_sequence=_scalar_bool(cls.advance_sequence.read(arguments)),
        torch=context.torch,
    )


def qwen3_paged_attention(
    hidden,
    state,
    q_weight,
    k_weight,
    v_weight,
    q_norm_weight,
    k_norm_weight,
    output_weight,
    *,
    layer_id: int,
    num_attention_heads: int,
    num_key_value_heads: int,
    head_dim: int,
    epsilon: float,
    rope_theta: float,
    advance_sequence: bool = True,
    torch=None,
):
    if torch is None:
        import torch
    if not isinstance(state, PagedAttentionState):
        raise EvaluationError(f"Qwen3 attention state must be PagedAttentionState, got {type(state).__name__}.")
    state.validate()
    if hidden.shape[0] != 1:
        raise EvaluationError("Qwen3 P0 decode attention requires exactly one input token.")
    if (
        state.config.num_kv_heads != num_key_value_heads
        or state.config.head_dim != head_dim
        or state.config.num_layers <= layer_id
    ):
        raise EvaluationError("Paged-attention state config does not match the Qwen3 operation.")

    query = torch.nn.functional.linear(hidden, q_weight).reshape(num_attention_heads, head_dim)
    key = torch.nn.functional.linear(hidden, k_weight).reshape(num_key_value_heads, head_dim)
    value = torch.nn.functional.linear(hidden, v_weight).reshape(num_key_value_heads, head_dim)
    query = _rms_norm(query, q_norm_weight, epsilon)
    key = _rms_norm(key, k_norm_weight, epsilon)
    position = state.sequence_length
    query = _apply_rope(query, position=position, theta=rope_theta)
    key = _apply_rope(key, position=position, theta=rope_theta)
    state.append(
        key,
        value,
        layer_id=layer_id,
        advance_sequence=advance_sequence,
    )
    key_history, value_history = state.gather(
        layer_id=layer_id, length=position + 1
    )

    groups = num_attention_heads // num_key_value_heads
    head_to_kv = torch.arange(num_attention_heads, device=hidden.device) // groups
    expanded_key = key_history[:, head_to_kv, :].permute(1, 0, 2)
    expanded_value = value_history[:, head_to_kv, :].permute(1, 0, 2)
    scores = torch.einsum("hd,hsd->hs", query.float(), expanded_key.float()) * (head_dim ** -0.5)
    probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32).to(dtype=query.dtype)
    attention = torch.einsum("hs,hsd->hd", probabilities, expanded_value)
    merged = attention.reshape(1, num_attention_heads * head_dim)
    return torch.nn.functional.linear(merged, output_weight), state


def _rms_norm(value, weight, epsilon: float):
    normalized = value.float() * torch_rsqrt(value.float().pow(2).mean(dim=-1, keepdim=True) + epsilon)
    return normalized.to(dtype=value.dtype) * weight.to(dtype=value.dtype)


def torch_rsqrt(value):
    # Keeping this helper separate makes the exact cast boundary obvious in IR
    # diagnostics and avoids binding a module-global torch dependency.
    return value.rsqrt()


def _apply_rope(value, *, position: int, theta: float):
    torch = __import__("torch")
    head_dim = value.shape[-1]
    indices = torch.arange(0, head_dim, 2, dtype=torch.float32, device=value.device)
    inverse_frequency = theta ** (-indices / head_dim)
    angles = position * inverse_frequency
    frequency = torch.cat((angles, angles), dim=-1)
    cosine = frequency.cos().to(dtype=value.dtype)
    sine = frequency.sin().to(dtype=value.dtype)
    half = head_dim // 2
    rotated = torch.cat((-value[..., half:], value[..., :half]), dim=-1)
    return (value * cosine) + (rotated * sine)


def evaluate_packed_qwen3_paged_attention(cls, node, arguments, context):
    attrs = node.attrs
    q_weight, k_weight, v_weight = unpack_split_k_qkv_weight(
        cls.packed_qkv_weight.read(arguments),
        hidden_size=cls.value.read(arguments).shape[-1],
        num_attention_heads=int(attrs["num_attention_heads"]),
        num_key_value_heads=int(attrs["num_key_value_heads"]),
        head_dim=int(attrs["head_dim"]),
        context_mesh_size=int(attrs["context_mesh_size"]),
        head_mesh_size=int(attrs["head_mesh_size"]),
        block_k=int(attrs["block_k"]),
        n_lane=int(attrs["n_lane"]),
        k_lane=int(attrs["k_lane"]),
    )
    return qwen3_paged_attention(
        cls.value.read(arguments),
        cls.state.read(arguments),
        q_weight,
        k_weight,
        v_weight,
        cls.q_norm_weight.read(arguments),
        cls.k_norm_weight.read(arguments),
        cls.output_weight.read(arguments),
        layer_id=_scalar_int(cls.layer_id.read(arguments)),
        num_attention_heads=int(attrs["num_attention_heads"]),
        num_key_value_heads=int(attrs["num_key_value_heads"]),
        head_dim=int(attrs["head_dim"]),
        epsilon=float(attrs["epsilon"]),
        rope_theta=float(attrs["rope_theta"]),
        advance_sequence=_scalar_bool(cls.advance_sequence.read(arguments)),
        torch=context.torch,
    )


def evaluate_paged_attention_split(cls, node, arguments, context):
    return _evaluate_paged_attention(cls,node, arguments, context, probability_rounding="none")


HANDLERS = {
    "nn.dsa_paged_attention_gated": evaluate_dsa_paged_attention_gated,
    "nn.mla_projection": evaluate_mla_projection,
    "nn.rms_norm_rope": evaluate_rms_norm_ro_pe,
    "nn.rope": evaluate_ro_pe,
    "ftt.paged_attention_split": evaluate_paged_attention_split,
    "nn.dsa_indexer": evaluate_dsa_indexer,
    "nn.dsa_paged_attention": evaluate_dsa_paged_attention,
    "nn.gqa_decode_attn": evaluate_gqa_decode_attn,
    "nn.packed_qwen3_paged_attention": evaluate_packed_qwen3_paged_attention,
    "nn.paged_attention": evaluate_paged_attention,
    "nn.qkv_rope_with_cache": evaluate_qkv_rope_with_cache,
    "nn.qsa_indexer": evaluate_qsa_indexer,
    "nn.qwen3_paged_attention": evaluate_qwen3_paged_attention,
    "nn.rms_qkv_proj": evaluate_sm90_pdl_frontend_rms_qkv_proj,
    "nn.rope_kv_cache_gqa_decode": evaluate_sm90_pdl_frontend_rope_kv_cache_gqa_decode,
    "nn.rotary_cache_table": evaluate_rotary_cache_table,
    "nn.rotary_embedding": evaluate_rotary_embedding,
    "nn.update_paged_attention_kv_cache": evaluate_update_paged_attention_kv_cache,
    "nn.update_paged_attention_kv_cache_pair": evaluate_update_paged_attention_kv_cache_pair,
}
