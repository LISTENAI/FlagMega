# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: MIT
"""Configuration and BF16 checkpoint ABI for Qwen4 text decode."""

from dataclasses import asdict, dataclass

from flagmega.errors import ImporterError
from flagmega.importer.models.qwen3_5.config import Qwen35MoeConfig
from flagmega.ir import tensor_type


@dataclass(frozen=True)
class Qwen4MoeConfig(Qwen35MoeConfig):
    hc_count: int
    hc_lowrank: int
    indexer_n_heads: int
    indexer_head_dim: int
    indexer_compress_ratio: int
    indexer_budget: int
    ple_layer_ids: tuple[int, ...]
    ple_embed_dim: int
    ple_conv_kernel_size: int
    ngram_size: int
    heads_per_ngram: int
    split_ngram_parts: int
    eos_token_id: int

    @classmethod
    def parse(cls, source, *, modelopt=False):
        text = dict(source.get("text_config", source))
        if "layer_types" in text:
            text["layer_types"] = ["full_attention" if kind == "indexed_attention" else kind
                                   for kind in text["layer_types"]]
        backbone = {**source, "text_config": text}
        if modelopt:
            backbone.pop("quantization_config", None)
            text.pop("quantization_config", None)
        base = Qwen35MoeConfig.parse(backbone)
        if text.get("output_gate_type") != "sigmoid" or text.get("norm_topk_prob", True) is not True:
            raise ImporterError("Qwen4 BF16 decode requires sigmoid output gating and normalized top-k routing.")

        def positive(name):
            value = text.get(name)
            if type(value) is not int or value <= 0:
                raise ImporterError(f"Qwen4 {name} must be a positive integer.")
            return value

        values = {name: positive(name) for name in
                  ("hc_count", "hc_lowrank", "indexer_n_heads", "indexer_head_dim",
                   "indexer_compress_ratio", "indexer_budget", "ple_embed_dim",
                   "ple_conv_kernel_size", "ngram_size", "heads_per_ngram", "split_ngram_parts")}
        if (text.get("indexer_kv_heads", 1) != 1 or values["indexer_head_dim"] < base.rotary_dim
                or values["indexer_budget"] % values["indexer_compress_ratio"]):
            raise ImporterError("Qwen4 QSA needs one index KV head and a whole-group selection budget.")
        eos = text.get("eos_token_id")
        if isinstance(eos, list) and eos:
            eos = eos[0]
        if type(eos) is not int or not 0 <= eos < base.vocab_size:
            raise ImporterError("Qwen4 requires an EOS token ID in the text vocabulary.")
        ple_ids = tuple(text.get("ple_layer_ids", ()))
        if (any(type(layer) is not int or not 1 <= layer <= base.num_hidden_layers for layer in ple_ids)
                or len(set(ple_ids)) != len(ple_ids)):
            raise ImporterError("Qwen4 PLE layer IDs must be unique 1-based layer indices.")
        heads = (values["ngram_size"] - 1) * values["heads_per_ngram"]
        if not heads or values["ple_embed_dim"] % heads or values["ple_conv_kernel_size"] < 2:
            raise ImporterError("Qwen4 PLE widths must divide into n-gram heads and use a nontrivial convolution.")
        return cls(**asdict(base), **values, ple_layer_ids=ple_ids, eos_token_id=eos)

    @property
    def hc_width(self):
        return self.hc_count * self.hidden_size

    @property
    def ple_history(self):
        return (self.ple_conv_kernel_size - 1) * self.ngram_size

    @property
    def ngram_heads(self):
        return (self.ngram_size - 1) * self.heads_per_ngram

    def hc_types(self, prefix, *, inject):
        shapes = {
            "hc_norm.weight": (self.hc_width,),
            "input_mix_weight_down.weight": (self.hc_lowrank, self.hc_width),
            "input_mix_weight_up.weight": (self.hc_width, self.hc_lowrank),
        }
        if inject:
            shapes["block_inject_weight.weight"] = (self.hc_count, self.hc_width)
        return {f"{prefix}.{name}": tensor_type("bfloat16", shape) for name, shape in shapes.items()}

    def weight_types(self, kind):
        weights = super().weight_types(kind)
        for name in ("input_layernorm.weight", "post_attention_layernorm.weight"):
            del weights[name]
        for name in ("linear_attn.A_log", "linear_attn.norm.weight"):
            if name in weights:
                weights[name] = tensor_type("bfloat16", weights[name].shape)
        if kind == "full_attention":
            dim = self.indexer_head_dim
            weights.update({
                "self_attn.indexer.index_qk_proj.weight": tensor_type(
                    "bfloat16", ((self.indexer_n_heads + 1) * dim, self.hidden_size)),
                "self_attn.indexer.q_layernorm.weight": tensor_type("bfloat16", (dim,)),
                "self_attn.indexer.k_layernorm.weight": tensor_type("bfloat16", (dim,)),
            })
        for stage in ("attn", "mlp"):
            weights.update(self.hc_types(f"{stage}_hyper_connection", inject=True))
        return weights

    def ple_types(self):
        shapes = {
            "key_proj.weight": (self.hc_width, self.ple_embed_dim),
            "value_proj.weight": (self.hidden_size, self.ple_embed_dim),
            "conv1d.weight": (self.hc_width, 1, self.ple_conv_kernel_size),
            "norm_key.weight": (self.hc_width,),
            "norm_query.weight": (self.hc_width,),
            "norm_conv.weight": (self.hc_width,),
        }
        return {f"ple.{name}": tensor_type("bfloat16", shape) for name, shape in shapes.items()}
