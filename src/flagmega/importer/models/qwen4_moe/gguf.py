# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: MIT
"""Qwen4 GGUF tensor and metadata bindings."""

from flagmega.errors import ImporterError


def tensor_aliases(raw, prefix, ple_layers):
    names = {
        "attn_qkv_gate.weight": "linear_attn.in_proj_qkvz.weight",
        "attn_qkv.weight": "linear_attn.in_proj_qkv.weight",
        "attn_gate.weight": "linear_attn.in_proj_z.weight",
        "ssm_beta_alpha.weight": "linear_attn.in_proj_ba.weight",
        "ssm_beta.weight": "linear_attn.in_proj_b.weight",
        "ssm_alpha.weight": "linear_attn.in_proj_a.weight",
        "ssm_a": "linear_attn.A_log",
        "ssm_dt.bias": "linear_attn.dt_bias",
        "ssm_conv1d.weight": "linear_attn.conv1d.weight",
        "ssm_norm.weight": "linear_attn.norm.weight",
        "ssm_out.weight": "linear_attn.out_proj.weight",
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "attn_q_norm.weight": "self_attn.q_norm.weight",
        "attn_k_norm.weight": "self_attn.k_norm.weight",
        "indexer.q_proj.weight": "self_attn.indexer.q_proj.weight",
        "indexer.k_proj.weight": "self_attn.indexer.k_proj.weight",
        "indexer.q_norm.weight": "self_attn.indexer.q_layernorm.weight",
        "indexer.k_norm.weight": "self_attn.indexer.k_layernorm.weight",
        "ffn_gate_inp.weight": "mlp.gate.weight",
        "ffn_gate_inp_shexp.weight": "mlp.shared_expert_gate.weight",
        "ple_key.weight": "ple.key_proj.weight",
        "ple_value.weight": "ple.value_proj.weight",
        "ple_norm_key.weight": "ple.norm_key.weight",
        "ple_norm_query.weight": "ple.norm_query.weight",
        "ple_norm_conv.weight": "ple.norm_conv.weight",
        "ple_conv1d.weight": "ple.conv1d.weight",
    }
    for part in ("gate", "up", "down"):
        names[f"ffn_{part}_exps.weight"] = f"mlp.experts.{part}_proj"
        names[f"ffn_{part}_shexp.weight"] = f"mlp.shared_expert.{part}_proj.weight"
    mixer = {"norm": "hc_norm", "down": "input_mix_weight_down", "up": "input_mix_weight_up",
             "down_inject": "input_mix_weight_down_inject", "inject": "block_inject_weight"}
    for base, tail in (("hc_attn", "attn"), ("hc_ffn", "mlp")):
        for suffix, semantic in mixer.items():
            names[f"{base}_{suffix}.weight"] = f"{tail}_hyper_connection.{semantic}.weight"
    aliases = {f"{prefix}embed_tokens.weight": "token_embd.weight"}
    if "output.weight" in raw:
        aliases["lm_head.weight"] = "output.weight"
    for key in ("norm", "down", "up"):
        name = f"output_hc_{key}.weight"
        if name in raw:
            aliases[f"{prefix}hyper_connection_mixer.{mixer[key]}.weight"] = name
    for name in raw:
        kind, _, rest = name.partition(".")
        layer, _, tail = rest.partition(".")
        if kind == "blk" and layer.isdecimal() and tail in names:
            aliases[f"{prefix}layers.{layer}.{names[tail]}"] = name
    for layer in ple_layers:
        aliases[f"{prefix}layers.{layer}.ple.ple_embedding.weight"] = "per_layer_token_embd.weight"
    return {key: name for key, name in aliases.items() if name in raw}


def config_from_gguf(checkpoint):
    meta = checkpoint._metadata

    def field(key, default=None):
        return meta(f"qwen4exp.{key}", default)

    total = field("block_count")
    mtp = field("nextn_predict_layers", 0)
    if type(total) is not int or type(mtp) is not int or not 0 <= mtp < total:
        raise ImporterError("Qwen4 GGUF requires a positive trunk layer count.")
    layers = total - mtp
    ratios = field("attention.compress_ratios")
    if not isinstance(ratios, (list, tuple)) or len(ratios) < layers:
        raise ImporterError("Qwen4 GGUF attention.compress_ratios must describe every decoder layer.")
    indexed = {r for r in ratios[:layers] if r}
    if len(indexed) > 1:
        raise ImporterError("Qwen4 GGUF requires a common QSA compression ratio.")
    attention_heads = field("attention.head_count")
    kv_heads = field("attention.head_count_kv")

    def full_attention_value(value):
        if isinstance(value, (list, tuple)):
            values = {value[i] for i in range(layers) if ratios[i]}
            if len(values) != 1:
                raise ImporterError("Qwen4 GGUF requires uniform full-attention head counts.")
            return values.pop()
        return value

    inner = field("ssm.inner_size")
    value_heads = field("ssm.time_step_rank")
    if type(inner) is not int or type(value_heads) is not int or value_heads <= 0 or inner % value_heads:
        raise ImporterError("Qwen4 GGUF SSM inner size must divide into complete value heads.")
    head_dim = field("attention.key_length")
    rotary = field("rope.dimension_count")
    if type(head_dim) is not int or head_dim <= 0 or type(rotary) is not int:
        raise ImporterError("Qwen4 GGUF requires fixed attention and RoPE dimensions.")
    ple_layers = field("ple.layers", ())
    if not isinstance(ple_layers, (list, tuple)) or any(type(i) is not int or not 0 <= i < layers for i in ple_layers):
        raise ImporterError("Qwen4 GGUF PLE layer indices must refer to the decoder trunk.")
    ngram = field("ple.ngram_size", 2)
    ple_heads = field("ple.heads_per_ngram", 1)
    row_dim = field("embedding_length_per_layer_input", 1)
    if any(type(v) is not int or v <= 0 for v in (ngram, ple_heads, row_dim)) or ngram < 2:
        raise ImporterError("Qwen4 GGUF PLE n-gram dimensions must be positive.")
    embedding = checkpoint.tensor_info("token_embd.weight")
    text = {
        "num_hidden_layers": layers,
        "layer_types": tuple("indexed_attention" if r else "linear_attention" for r in ratios[:layers]),
        "hidden_size": field("embedding_length"),
        "vocab_size": embedding.shape[0],
        "tie_word_embeddings": "output.weight" not in checkpoint._raw,
        "num_attention_heads": full_attention_value(attention_heads),
        "num_key_value_heads": full_attention_value(kv_heads),
        "head_dim": head_dim,
        "linear_num_key_heads": field("ssm.group_count"),
        "linear_num_value_heads": value_heads,
        "linear_key_head_dim": field("ssm.state_size"),
        "linear_value_head_dim": inner // value_heads,
        "linear_conv_kernel_dim": field("ssm.conv_kernel"),
        "rms_norm_eps": field("attention.layer_norm_rms_epsilon", 1e-6),
        "rope_theta": field("rope.freq_base", 10000000.0),
        "partial_rotary_factor": rotary / head_dim,
        "num_experts": field("expert_count"),
        "num_experts_per_tok": field("expert_used_count"),
        "moe_intermediate_size": field("expert_feed_forward_length"),
        "shared_expert_intermediate_size": field("expert_shared_feed_forward_length"),
        "hc_count": field("hyper_connection.count"),
        "hc_lowrank": field("hyper_connection.low_rank"),
        "indexer_n_heads": field("attention.indexer.head_count"),
        "indexer_head_dim": field("attention.indexer.key_length"),
        "indexer_compress_ratio": next(iter(indexed), 1),
        "indexer_budget": field("attention.indexer.top_k"),
        "output_gate_type": "sigmoid",
        "eos_token_id": field("ple.eos_token_id", meta("tokenizer.ggml.eos_token_id")),
        "ple_layer_ids": tuple(i + 1 for i in ple_layers),
        "ple_embed_dim": row_dim * (ngram - 1) * ple_heads,
        "ple_conv_kernel_size": field("ple.conv_kernel", 2),
        "ngram_size": ngram,
        "heads_per_ngram": ple_heads,
        "split_ngram_parts": 1,
    }
    return {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": text,
        "gguf": {
            "architecture": "qwen4exp",
            "path": checkpoint.path.name,
            "value_head_order": "tiled",
            "ple_multipliers": field("ple.layer_multipliers", ()),
            "ple_offsets": field("ple.head_offsets", ()),
            "ple_sizes": field("ple.head_vocab_sizes", ()),
        },
    }
