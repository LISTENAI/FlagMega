# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Qwen4 decoder dataflow, including HC, PLE, GDN, QSA and MoE."""

from flagmega.importer.qwen3_5_moe.decoder import linear as dense_linear, rms_norm
from flagmega.ir import DType, F, tensor_type
from flagmega.ir.ops.math._block_scaled import GGML_Q8_1_WEIGHTS
from flagmega.ir.ops.math._quantized import block_elements


def linear(value, weight, *, name=None, output_dtype=None):
    encoding = weight.metadata.get("gguf_encoding")
    if encoding is None:
        if value.type.dtype != weight.type.dtype:
            weight = F.tensors.cast(weight, value.type.dtype)
        if value.type.dtype == DType.FLOAT32:
            rows, width = (dim.fixed_value for dim in weight.type.shape)
            operands = F.tensors.broadcast_to(value, shape=(rows, width))
            products = F.math.mul(operands, weight)
            dots = F.math.reduce_sum(products, axes=(-1,), keep_dims=False)
            return F.tensors.reshape(dots, (1, rows), name=name)
        return dense_linear(value, weight, name=name, output_dtype=output_dtype)
    n, k = weight.type.shape[0].fixed_value, value.type.shape[1].fixed_value
    block = block_elements(encoding)
    scale = F.builtin.splat_const(tensor_type("float32", (n, k // block)), 1.0)
    quantization = "dynamic_fp8"
    if encoding == "IQ4_XS":
        quantization = "ggml_q8_1_fp32"
    elif encoding == "Q5_K":
        quantization = "ggml_q8_1_ds4"
    elif encoding in GGML_Q8_1_WEIGHTS:
        quantization = "ggml_q8_1"
    return F.math.block_scaled_matmul(value, weight, scale, weight_block_n=1, weight_block_k=block,
                                      weight_encoding=encoding, name=name, output_data_type=output_dtype,
                                      activation_quantization=quantization)


def feature_slice(value, start, stop, *, name=None):
    return F.tensors.slice(value, starts=(start,), ends=(stop,), axes=(-1,), name=name)


def packed_moe(value, weights, config, *, prefix):
    """Select expert matrices by copying packed rows, then run native GEMVs."""
    count = config.num_experts_per_tok
    logits = linear(value, weights["mlp.gate.weight"], output_dtype="float32", name=f"{prefix}_router_logits")
    probabilities = F.nn.softmax(logits, axis=-1)
    scores, ids = F.tensors.get_items(F.tensors.top_k(probabilities, k=count), 0, 1)
    scores = F.math.div(scores, F.tensors.broadcast_to(F.math.reduce_sum(scores, axes=(-1,), keep_dims=True),
                                                      shape=(1, count)))
    banks = {}
    for part in ("gate", "up", "down"):
        weight = weights[f"mlp.experts.{part}_proj"]
        experts, rows, row_bytes = (dim.fixed_value for dim in weight.type.shape)
        banks[part] = (F.tensors.reshape(weight, (experts, rows * row_bytes)), (rows, row_bytes), weight.metadata)

    def expert_linear(activation, part, index):
        bank, shape, metadata = banks[part]
        selected = F.nn.embedding(index, bank)
        matrix = F.tensors.reshape(selected, shape, metadata=metadata)
        return linear(activation, matrix, output_dtype="float32")

    routed = []
    for route in range(count):
        index = F.tensors.reshape(feature_slice(ids, route, route + 1), (1,))
        gate = F.math.silu(expert_linear(value, "gate", index))
        up = expert_linear(value, "up", index)
        down = expert_linear(F.math.mul(gate, up), "down", index)
        score = F.tensors.broadcast_to(feature_slice(scores, route, route + 1), shape=(1, config.hidden_size))
        routed.append(F.math.mul(down, score))
    result = routed[0]
    for contribution in routed[1:]:
        result = F.math.add(result, contribution)
    shared_gate = F.math.sigmoid(linear(value, weights["mlp.shared_expert_gate.weight"], output_dtype="float32"))
    shared = dense_shared_expert(F.tensors.cast(value, "float32"), weights, shared_gate, prefix=prefix)
    return F.tensors.cast(F.math.add(result, shared), value.type.dtype, name=f"{prefix}_moe_output")


def dense_shared_expert(value, weights, shared_gate, *, prefix):
    gate = F.math.silu(linear(value, weights["mlp.shared_expert.gate_proj.weight"]))
    up = linear(value, weights["mlp.shared_expert.up_proj.weight"])
    down = linear(F.math.mul(gate, up), weights["mlp.shared_expert.down_proj.weight"])
    return F.math.mul(down, F.tensors.broadcast_to(shared_gate, shape=tuple(dim.fixed_value for dim in down.type.shape)),
                      name=f"{prefix}_shared_experts")


def scaled(value, factor):
    return F.math.mul(value, F.builtin.splat_const(value.type, factor))


def grouped_norm(value, weight, config, *, name):
    return _grouped_norm(value, weight, config.hc_count, config.hidden_size, config.epsilon, name=name)


def _grouped_norm(value, weight, count, hidden, epsilon, *, name):
    groups = (1, count, hidden)
    value = F.tensors.reshape(value, groups)
    stats = F.nn.norm_stats(value, axis=-1, use_mean=False)
    suffix = tensor_type("float32", (hidden,))
    normalized = F.nn.norm_apply(value, stats, F.builtin.splat_const(suffix, 1.0),
                                 F.builtin.splat_const(suffix, 0.0), axis=-1, epsilon=epsilon,
                                 use_mean=False, round_before_scale=False, output_dtype="float32")
    affine = F.tensors.cast(F.tensors.reshape(weight, groups), "float32")
    scale = F.math.add(affine, F.builtin.splat_const(affine.type, 1.0))
    return F.tensors.cast(F.math.mul(normalized, scale), value.type.dtype, name=name)


def hyper_mix(streams, weights, config, *, inject, prefix, name=None, use_hc_pre=False):
    w = lambda key: weights[f"{prefix}.{key}.weight"]
    merged = weights.get(f"{prefix}.input_mix_weight_down_inject.weight")
    args = (streams, w("hc_norm"), w("input_mix_weight_down") if merged is None else merged,
            w("input_mix_weight_up"), w("block_inject_weight") if inject and merged is None else None)
    attrs = dict(hc_count=config.hc_count, epsilon=config.epsilon, stream_scale=1 / config.hc_count,
                 mix_product_cast_dtype="float32", collapsed_dtype=streams.type.dtype.value, injection_scale=2)
    name = name or prefix
    if use_hc_pre:
        pre = F.nn.qwen4_hc_pre(*args, **attrs, name=name)
        return F.tensors.get_items(pre, 0, 1, name_prefix=name) if inject else (pre, None)
    return hyper_mix_primitives(*args, **attrs, name=name,
                                down_rows=config.hc_lowrank if merged is not None else None)


def hyper_mix_primitives(streams, norm_weight, down_weight, up_weight, injection_weight, *,
                         hc_count, epsilon, stream_scale, mix_product_cast_dtype, collapsed_dtype,
                         injection_scale, name, down_rows=None):
    """Build the original primitive dataflow from the Qwen4 HC attributes."""
    width = streams.type.shape[-1].fixed_value
    hidden = width // hc_count
    norm = _grouped_norm(streams, norm_weight, hc_count, hidden, epsilon, name=f"{name}_norm")
    flat = F.tensors.reshape(norm, (1, width))
    down = linear(flat, down_weight, name=f"{name}_down")
    injection = None
    if down_rows is not None:
        down, injection = feature_slice(down, 0, down_rows), feature_slice(down, down_rows, None)
    down = F.math.silu(scaled(down, stream_scale))
    gate = F.math.sigmoid(linear(down, up_weight, name=f"{name}_up"))
    gate = F.tensors.reshape(gate, (1, hc_count, hidden))
    weighted = F.tensors.cast(F.math.mul(norm, gate), mix_product_cast_dtype)
    mixed = F.math.reduce_sum(weighted, axes=(1,), keep_dims=False)
    mixed = F.tensors.cast(scaled(mixed, stream_scale), collapsed_dtype, name=f"{name}_mixed")
    if injection_weight is not None:
        injection = linear(flat, injection_weight, name=f"{name}_inject_projection")
    if injection is None:
        return mixed, None
    return mixed, scaled(F.math.sigmoid(scaled(injection, stream_scale)), injection_scale)


def hyper_inject(streams, output, injection, config):
    if streams.type.dtype == DType.FLOAT32:
        width = config.hidden_size
        contributions = tuple(
            F.math.mul(output, F.tensors.broadcast_to(feature_slice(injection, i, i + 1), shape=(1, width)))
            for i in range(config.hc_count)
        )
        return F.math.add(streams, F.tensors.concat(*contributions, axis=-1))
    shape = (1, config.hc_count, config.hidden_size)
    injection = F.tensors.broadcast_to(F.tensors.reshape(injection, (1, config.hc_count, 1)), shape=shape)
    output = F.tensors.reshape(F.tensors.concat(*((output,) * config.hc_count), axis=-1), shape)
    return F.math.add(streams, F.tensors.reshape(F.math.mul(injection, output), (1, config.hc_width)))


def linear_attention(value, state, layer_id, weights, config, *, prefix, value_head_order="grouped",
                     packed_projection_q8_1=False):
    w = lambda key: weights[f"linear_attn.{key}"]
    view = F.nn.gated_delta_net_state_slice(state, layer_id, name=f"{prefix}_state_view")
    if "linear_attn.in_proj_qkvz.weight" in weights:
        qkvz = linear(value, w("in_proj_qkvz.weight"), name=f"{prefix}_qkvz")
        qkv, z = feature_slice(qkvz, 0, config.conv_dim), feature_slice(qkvz, config.conv_dim, None)
    else:
        qkv = linear(value, w("in_proj_qkv.weight"), name=f"{prefix}_qkv")
        z = linear(value, w("in_proj_z.weight"), name=f"{prefix}_z")
    convolution = F.nn.gated_delta_net_convolution(
        qkv, view, F.tensors.cast(w("conv1d.weight"), qkv.type.dtype), conv_kernel_size=config.conv_kernel_size,
        round_products=False, round_before_activation=False, name=f"{prefix}_convolution",
        accumulation_order="chronological" if packed_projection_q8_1 else "current_first")
    convolved, view = F.tensors.get_items(convolution, 0, 1, name_prefix=f"{prefix}_conv")
    recurrent = F.nn.gated_delta_net_recurrent_core(
        view, convolved, z, value, w("in_proj_b.weight"), w("in_proj_a.weight"),
        w("A_log"), w("dt_bias"), w("norm.weight"), num_key_heads=config.num_key_heads,
        num_value_heads=config.num_value_heads, key_head_dim=config.key_head_dim,
        value_head_dim=config.value_head_dim, epsilon=config.epsilon, qk_norm_mode="add",
        packed_projection_q8_1=packed_projection_q8_1, round_beta=not packed_projection_q8_1,
        qk_norm_epsilon=1e-6, output_gate="sigmoid", norm_math_mode="accurate", value_head_order=value_head_order,
        b_weight_encoding=w("in_proj_b.weight").metadata.get("gguf_encoding"),
        a_weight_encoding=w("in_proj_a.weight").metadata.get("gguf_encoding"), name=f"{prefix}_recurrent")
    return linear(F.tensors.get_item(recurrent, 0), w("out_proj.weight"), name=f"{prefix}_attention_output")


def full_attention(value, paged, index_cache, layer_id, advance, cosine, sine, weights, config, *, prefix,
                   cache_dtype=DType.BFLOAT16):
    w = lambda key: weights[f"self_attn.{key}"]
    d = config.head_dim
    if "self_attn.gate_proj.weight" not in weights:
        qg = F.tensors.reshape(linear(value, w("q_proj.weight"), name=f"{prefix}_qg"),
                               (1, config.num_attention_heads, 2, d))
        query, gate = (F.tensors.slice(qg, starts=(i,), ends=(i + 1,), axes=(2,)) for i in range(2))
    else:
        query = linear(value, w("q_proj.weight"), name=f"{prefix}_query")
        gate = linear(value, w("gate_proj.weight"), name=f"{prefix}_gate")
    query, gate = (F.tensors.reshape(x, (1, config.num_attention_heads, d)) for x in (query, gate))
    kv_shape = (1, config.num_key_value_heads, d)
    key = F.tensors.reshape(linear(value, w("k_proj.weight"), name=f"{prefix}_key"), kv_shape)
    val = F.tensors.reshape(linear(value, w("v_proj.weight"), name=f"{prefix}_value"), kv_shape)
    query = rms_norm(query, w("q_norm.weight"), config.epsilon, name=f"{prefix}_q_norm", output_dtype=value.type.dtype)
    key = rms_norm(key, w("k_norm.weight"), config.epsilon, name=f"{prefix}_k_norm", output_dtype=value.type.dtype)

    index_dim = config.indexer_head_dim
    index_query = F.tensors.reshape(linear(value, w("indexer.q_proj.weight"), name=f"{prefix}_index_query"),
                                    (1, config.indexer_n_heads, index_dim))
    raw_key = F.tensors.reshape(linear(value, w("indexer.k_proj.weight"), name=f"{prefix}_raw_key"),
                                (1, 1, index_dim))
    index_query = rms_norm(index_query, w("indexer.q_layernorm.weight"), config.epsilon,
                          name=f"{prefix}_index_q_norm", output_dtype=value.type.dtype)

    def rotate(x):
        return F.nn.rope(x, cosine, sine, rotary_dim=config.rotary_dim)

    layout = ("seq", "head", "dim")
    index_cache = F.nn.update_paged_attention_kv_cache(
        F.tensors.pack(as_bf16(raw_key), 8, axis=-1), index_cache, layer_id, advance, cache_kind="key", layout=layout)
    indices = F.nn.qsa_indexer(
        as_bf16(rotate(index_query)), index_cache, layer_id, as_bf16(w("indexer.k_layernorm.weight")),
        compress_ratio=config.indexer_compress_ratio, token_budget=config.indexer_budget,
        rotary_dim=config.rotary_dim, theta=config.rope_theta, epsilon=config.epsilon, name=f"{prefix}_qsa_indices")

    query = F.tensors.pack(rotate(query), 8, axis=-1)
    key, val = (F.tensors.pack(F.tensors.cast(x, cache_dtype), 8, axis=-1) for x in (rotate(key), val))
    no_advance = F.builtin.scalar_const(tensor_type("bool", ()), False)
    paged = F.nn.update_paged_attention_kv_cache(key, paged, layer_id, no_advance, cache_kind="key", layout=layout)
    paged = F.nn.update_paged_attention_kv_cache(val, paged, layer_id, advance, cache_kind="value", layout=layout)
    attended = F.nn.dsa_paged_attention(query, indices, paged, layer_id, scale=d**-0.5, layout=layout,
                                        hidden_size=config.query_size, name=f"{prefix}_attention")
    gated = F.math.mul(F.tensors.unpack(attended, axis=-1), F.math.sigmoid(gate))
    output = linear(F.tensors.reshape(gated, (1, config.query_size)), w("o_proj.weight"),
                    name=f"{prefix}_attention_output")
    return output, paged, index_cache


def ple(streams, embedding, history, weights, config, *, prefix):
    w = lambda key: weights[f"ple.{key}.weight"]
    key = grouped_norm(linear(embedding, w("key_proj")), w("norm_key"), config, name=f"{prefix}_key")
    query = grouped_norm(streams, w("norm_query"), config, name=f"{prefix}_query")
    value = linear(embedding, w("value_proj"), name=f"{prefix}_value")
    dot = F.math.reduce_sum(F.tensors.cast(F.math.mul(key, query), "float32"), axes=(-1,), keep_dims=False)
    gate = F.nn.ple_gate(scaled(F.tensors.cast(dot, streams.type.dtype), config.hidden_size**-0.5))
    shape = (1, config.hc_count, config.hidden_size)
    gate = F.tensors.broadcast_to(F.tensors.reshape(gate, (1, config.hc_count, 1)), shape=shape)
    value = F.tensors.reshape(F.tensors.concat(*((value,) * config.hc_count), axis=-1), shape)
    raw = F.tensors.reshape(F.math.mul(gate, value), (1, config.hc_width))
    normalized = grouped_norm(raw, w("norm_conv"), config, name=f"{prefix}_conv_norm")
    normalized = F.tensors.reshape(normalized, (1, config.hc_width))
    convolution = F.nn.ple_short_conv(normalized, history, F.tensors.cast(w("conv1d"), streams.type.dtype),
                                     dilation=config.ngram_size,
                                     name=f"{prefix}_short_conv")
    convolved, updated = F.tensors.get_items(convolution, 0, 1, name_prefix=f"{prefix}_conv")
    return F.math.add(streams, F.math.add(raw, convolved), name=f"{prefix}_injected"), updated


def as_bf16(value):
    return value if value.type.dtype == DType.BFLOAT16 else F.tensors.cast(value, "bfloat16")
