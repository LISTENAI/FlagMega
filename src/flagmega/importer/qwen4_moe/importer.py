# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Qwen4 text inference import with independently owned decode state."""

from collections import Counter
from pathlib import Path

from flagmega.errors import ImporterError
from flagmega.importer.checkpoint import checkpoint_from_path
from flagmega.importer.qwen3_5_moe.decoder import build_moe
from flagmega.importer.qwen4_moe.config import Qwen4MoeConfig
from flagmega.importer.qwen4_moe.decoder import (
    dense_shared_expert, full_attention, hyper_inject, hyper_mix, linear, linear_attention, packed_moe, ple,
)
from flagmega.importer.qwen4_moe.ple_staging import packed_ple_row_bytes
from flagmega.importer.source import attach_import_source_locations
from flagmega.ir import DType, F, Module, TupleType, effect, tensor_type, verify_module
from flagmega.ir.ops.math._quantized import BLOCK_BYTES, block_elements
from flagmega.ir.ops.nn.recurrent._gdn_state import GatedDeltaNetStateConfig
from flagmega.ir.ops.nn.attention._paged_attention_state import PagedAttentionStateConfig


class Qwen4MoeImporter:

    def __init__(self, checkpoint, *, layer=None, revision=None, block_size=256, num_blocks=16, use_hc_pre=False):
        self.checkpoint = checkpoint_from_path(checkpoint) if isinstance(checkpoint, (str, Path)) else checkpoint
        self.config = c = Qwen4MoeConfig.parse(self.checkpoint.config)
        self.gguf = self.checkpoint.config.get("gguf")
        self.activation_dtype = DType.FLOAT32 if self.gguf else DType.BFLOAT16
        if layer is not None and (type(layer) is not int or not 0 <= layer < c.num_hidden_layers):
            raise ImporterError("Qwen4 requested layer is out of range.")
        self.layers = tuple(range(c.num_hidden_layers)) if layer is None else (layer,)
        self.ple_layers = tuple(layer for layer in self.layers if layer + 1 in c.ple_layer_ids)
        if type(use_hc_pre) is not bool:
            raise ImporterError("Qwen4 use_hc_pre must be a boolean.")
        if use_hc_pre and self.gguf:
            raise ImporterError("Qwen4 packed GGUF HC uses native linear projections.")
        self.use_hc_pre = use_hc_pre
        self.revision = revision
        prefixes = [prefix for prefix in ("model.language_model.", "model.")
                    if prefix + "embed_tokens.weight" in self.checkpoint.keys]
        if len(prefixes) != 1:
            raise ImporterError("Qwen4 checkpoint must provide one unambiguous text prefix.")
        self.model_prefix = prefixes[0]
        self.counts = counts = Counter(c.layer_types[layer] for layer in self.layers)
        self.gdn_config = GatedDeltaNetStateConfig(max(1, counts["linear_attention"]), c.num_key_heads,
                                                  c.num_value_heads, c.key_head_dim, c.value_head_dim,
                                                  c.conv_kernel_size, c.hidden_size,
                                                  activation_dtype=self.activation_dtype)
        self.paged_config = PagedAttentionStateConfig(max(1, counts["full_attention"]), c.num_key_value_heads,
                                                      c.head_dim, block_size=block_size, num_blocks=num_blocks,
                                                      cache_dtype=DType.FLOAT16 if self.gguf else DType.BFLOAT16)
        self.index_config = PagedAttentionStateConfig(self.paged_config.num_layers, 1, c.indexer_head_dim,
                                                      block_size=block_size, num_blocks=num_blocks)

    def gguf_layer_types(self, kind, prefix):
        c = self.config
        types = c.weight_types(kind)
        del types["mlp.experts.gate_up_proj"]
        for part in ("gate", "up"):
            types[f"mlp.experts.{part}_proj"] = tensor_type(
                "bfloat16", (c.num_experts, c.intermediate_size, c.hidden_size))
        if kind == "full_attention":
            del types["self_attn.indexer.index_qk_proj.weight"]
            types["self_attn.indexer.q_proj.weight"] = tensor_type(
                "bfloat16", (c.indexer_n_heads * c.indexer_head_dim, c.hidden_size))
            types["self_attn.indexer.k_proj.weight"] = tensor_type("bfloat16", (c.indexer_head_dim, c.hidden_size))
        elif prefix + "linear_attn.in_proj_qkvz.weight" in self.checkpoint.keys:
            del types["linear_attn.in_proj_qkv.weight"], types["linear_attn.in_proj_z.weight"]
            types["linear_attn.in_proj_qkvz.weight"] = tensor_type("bfloat16", (c.conv_dim + c.value_dim, c.hidden_size))
        for block in ("attn", "mlp"):
            stem = f"{block}_hyper_connection."
            combined = stem + "input_mix_weight_down_inject.weight"
            if prefix + combined in self.checkpoint.keys:
                del types[stem + "input_mix_weight_down.weight"], types[stem + "block_inject_weight.weight"]
                types[combined] = tensor_type("bfloat16", (c.hc_lowrank + c.hc_count, c.hc_width))
        return types

    def import_module(self):
        importer = self
        c = self.config

        class Graph(Module):

            def weight_abi(self, key, value_type):
                info = importer.checkpoint.tensor_info(key)
                shape = tuple(dim.fixed_value for dim in value_type.shape)
                if info.shape != shape or (not importer.gguf and info.dtype != value_type.dtype):
                    raise ImporterError(f"Qwen4 tensor {key!r} requires {value_type.dtype.value}{shape}; "
                                        f"got {info.dtype.value}{info.shape}.")
                encoding = info.quant_type
                if encoding is not None:
                    if encoding not in BLOCK_BYTES or info.physical_shape is None:
                        raise ImporterError(f"Qwen4 tensor {key!r} has unsupported packed storage {encoding}.")
                    value_type = tensor_type(DType.UINT8, info.physical_shape)
                else:
                    value_type = tensor_type(info.dtype, info.shape)
                return value_type, encoding

            def weight_at(self, key, value_type, *, group=None):
                value_type, encoding = self.weight_abi(key, value_type)
                info = importer.checkpoint.tensor_info(key)
                metadata = {} if group is None else {"rdata_group": group}
                if encoding is not None:
                    metadata["gguf_encoding"] = encoding
                return self.weight(key, value_type, key=key, source=info.source, id="w_" + key.replace(".", "_"),
                                   metadata=metadata)

            def decoder(self, kind, rotary_type, *, native_types=None, suffix=""):
                is_linear = kind == "linear_attention"
                name = ("decode_linear" if is_linear else "decode_qsa") + suffix
                params = []

                def parameter(key, type_, encoding=None):
                    metadata = {"function_parameter": name}
                    if encoding is not None:
                        metadata["gguf_encoding"] = encoding
                    node = self.input(key, type_, id=f"{name}_{key.replace('.', '_')}",
                                      metadata=metadata)
                    params.append(node)
                    return node

                streams = parameter("streams", tensor_type(importer.activation_dtype, (1, c.hc_width)))
                state = parameter("state", importer.gdn_config.ref_type if is_linear else importer.paged_config.ref_type)
                layer_id = parameter("layer_id", tensor_type("int32", ()))
                if not is_linear:
                    index = parameter("index_state", importer.index_config.ref_type)
                    advance = parameter("advance", tensor_type("bool", ()))
                    cos, sin = (parameter(key, rotary_type) for key in ("cos", "sin"))
                types = c.weight_types(kind)
                del types["mlp.experts.gate_up_proj"]
                for part in ("gate", "up"):
                    types[f"mlp.experts.{part}_proj"] = tensor_type(
                        "bfloat16", (c.num_experts, c.intermediate_size, c.hidden_size))
                if not is_linear:
                    del types["self_attn.indexer.index_qk_proj.weight"]
                    types.update({
                        "self_attn.q_proj.weight": tensor_type("bfloat16", (c.query_size, c.hidden_size)),
                        "self_attn.gate_proj.weight": tensor_type("bfloat16", (c.query_size, c.hidden_size)),
                        "self_attn.indexer.q_proj.weight": tensor_type(
                            "bfloat16", (c.indexer_n_heads * c.indexer_head_dim, c.hidden_size)),
                        "self_attn.indexer.k_proj.weight": tensor_type("bfloat16", (c.indexer_head_dim, c.hidden_size)),
                    })
                if native_types is not None:
                    types = native_types
                    weights = {key: parameter(key, type_, encoding) for key, (type_, encoding) in types.items()}
                else:
                    weights = {key: parameter(key, type_) for key, type_ in types.items()}
                mixed, injection = hyper_mix(streams, weights, c, inject=True, prefix="attn_hyper_connection",
                                             name=f"{name}_attn_hc", use_hc_pre=importer.use_hc_pre)
                if is_linear:
                    output = linear_attention(mixed, state, layer_id, weights, c, prefix=name,
                                              packed_projection_q8_1=bool(importer.gguf),
                                              value_head_order=(importer.gguf or {}).get("value_head_order", "grouped"))
                    states = (state,)
                else:
                    output, state, index = full_attention(mixed, state, index, layer_id, advance, cos, sin,
                                                         weights, c, prefix=name,
                                                         cache_dtype=importer.paged_config.cache_dtype)
                    states = (state, index)
                streams = hyper_inject(streams, output, injection, c)
                mixed, injection = hyper_mix(streams, weights, c, inject=True, prefix="mlp_hyper_connection",
                                             name=f"{name}_mlp_hc", use_hc_pre=importer.use_hc_pre)
                if native_types is not None:
                    mlp = packed_moe(mixed, weights, c, prefix=name)
                else:
                    mlp = build_moe(mixed, weights, c, prefix=name, build_shared_expert=dense_shared_expert,
                                    router_output_dtype="float32")
                output = hyper_inject(streams, mlp, injection, c)
                self.function(name, params, (output, *states),
                              attrs={"calling_convention": "device", "noinline": True, "reusable": True})
                return name, tuple(types)

            def forward(self):
                ids = self.input("input_ids", tensor_type("int32", (1,)), id="input_ids")
                gdn = self.input("gated_delta_net_state", importer.gdn_config.ref_type, id="gdn_state")
                paged = self.input("paged_attention_state", importer.paged_config.ref_type, id="paged_state")
                index = self.input("qsa_index_state", importer.index_config.ref_type, id="qsa_index_state")
                params = [ids, gdn, paged, index]
                prefix = importer.model_prefix
                ple_inputs = {}
                for layer in importer.ple_layers:
                    rows_type = tensor_type("bfloat16", (1, c.ple_embed_dim))
                    encoding = None
                    if importer.gguf:
                        key = f"{prefix}layers.{layer}.ple.ple_embedding.weight"
                        info = importer.checkpoint.tensor_info(key)
                        row_bytes = packed_ple_row_bytes(info, c.ple_embed_dim // c.ngram_heads)
                        rows_type = tensor_type("uint8", (c.ngram_heads, row_bytes))
                        encoding = info.quant_type
                    rows = self.input(f"ple_rows_{layer}", rows_type, id=f"ple_rows_{layer}")
                    history = self.input(f"ple_history_{layer}", tensor_type(importer.activation_dtype, (c.ple_history, c.hc_width)),
                                         id=f"ple_history_{layer}")
                    ple_inputs[layer] = rows, history, encoding
                    params.extend((rows, history))

                embedding = self.weight_at(prefix + "embed_tokens.weight", tensor_type("bfloat16", (c.vocab_size,
                                                                                                    c.hidden_size)))
                hidden = F.nn.embedding(ids, embedding, padding_idx=c.padding_idx, name="token_embedding",
                                        weight_encoding=embedding.metadata.get("gguf_encoding"),
                                        output_data_type=(importer.activation_dtype
                                                          if embedding.metadata.get("gguf_encoding") else None))
                streams = F.tensors.reshape(
                    F.tensors.broadcast_to(F.tensors.reshape(hidden, (1, 1, c.hidden_size)),
                                           shape=(1, c.hc_count, c.hidden_size)),
                    (1, c.hc_width), name="initial_streams")
                cos, sin = None, None
                if importer.counts["full_attention"]:
                    cos, sin = F.tensors.get_items(
                        F.nn.rotary_embedding(hidden, paged, head_dim=c.rotary_dim, theta=c.rope_theta,
                                              name="position_embeddings"), 0, 1, name_prefix="main_rotary")
                rotary = cos.type if cos is not None else None
                decoders = {} if importer.gguf else {kind: self.decoder(kind, rotary) for kind in importer.counts}
                next_history = []
                indices = Counter()
                for layer in importer.layers:
                    kind = c.layer_types[layer]
                    layer_prefix = f"{prefix}layers.{layer}."
                    if layer in ple_inputs:
                        rows, history, encoding = ple_inputs[layer]
                        if encoding is not None:
                            head_ids = [F.builtin.splat_const(tensor_type("int32", (1,)), i)
                                        for i in range(c.ngram_heads)]
                            head_ids = head_ids[0] if len(head_ids) == 1 else F.tensors.concat(*head_ids, axis=0)
                            rows = F.tensors.reshape(F.nn.embedding(head_ids, rows, weight_encoding=encoding,
                                                                                 output_data_type=importer.activation_dtype),
                                                     (1, c.ple_embed_dim))
                        weights = {key: self.weight_at(layer_prefix + key, type_) for key, type_ in c.ple_types().items()}
                        streams, history = ple(streams, rows, history, weights, c, prefix=f"layer_{layer}_ple")
                        next_history.append(history)
                    ordinal = indices[kind]
                    indices[kind] += 1
                    layer_id = F.builtin.scalar_const(tensor_type("int32", ()), ordinal, name=f"layer_{layer}_state_id")
                    is_linear = kind == "linear_attention"
                    states = (gdn,) if is_linear else (paged, index)
                    args = [streams, states[0], layer_id]
                    if not is_linear:
                        advance = F.builtin.scalar_const(tensor_type("bool", ()),
                                                         indices[kind] == importer.counts[kind])
                        args.extend((index, advance, cos, sin))
                    if importer.gguf:
                        layout = importer.gguf_layer_types(kind, layer_prefix)
                        native = {key: self.weight_abi(layer_prefix + key, type_) for key, type_ in layout.items()}
                        signature = (kind, tuple(native.items()))
                        if signature not in decoders:
                            decoders[signature] = self.decoder(kind, rotary, native_types=native,
                                                               suffix=f"_gguf_{layer}")
                        decoder, weight_keys = decoders[signature]
                        weights = {key: self.weight_at(layer_prefix + key, type_) for key, type_ in layout.items()}
                    else:
                        decoder, weight_keys = decoders[kind]
                        weights = self.dense_layer_weights(kind, layer_prefix, ordinal, layer)
                    args.extend(weights[key] for key in weight_keys)
                    resource = "gated_delta_net_state" if is_linear else "paged_attention_kv_cache"
                    call = F.builtin.call(*args, callee=decoder,
                                          result_type=TupleType((streams.type, *(state.type for state in states))),
                                          effect=effect("read_write", resource), name=f"layer_{layer}_call",
                                          metadata={"layer_index": layer, "state_layer_index": ordinal})
                    if is_linear:
                        streams, gdn = F.tensors.get_items(call, 0, 1, name_prefix=f"layer_{layer}")
                    else:
                        streams, paged, index = F.tensors.get_items(call, 0, 1, 2, name_prefix=f"layer_{layer}")

                mixer = {key: self.weight_at(prefix + key, type_)
                         for key, type_ in c.hc_types("hyper_connection_mixer", inject=False).items()}
                hidden, _ = hyper_mix(streams, mixer, c, inject=False, prefix="hyper_connection_mixer",
                                      use_hc_pre=importer.use_hc_pre)
                head = embedding if c.tie_word_embeddings else self.weight_at(
                    "lm_head.weight", tensor_type("bfloat16", (c.vocab_size, c.hidden_size)))
                logits = linear(hidden, head, output_dtype="float32", name="logits")
                token = F.nn.greedy_sample(logits, name="next_token")
                self.function("main", params, (logits, token, gdn, paged, index, *next_history))

            def dense_layer_weights(self, kind, layer_prefix, ordinal, layer):
                weights = {
                    key: self.weight_at(layer_prefix + key, type_,
                                        group={"name": f"decoder.{kind}.{key}", "index": ordinal,
                                               "count": importer.counts[kind]})
                    for key, type_ in c.weight_types(kind).items()
                }
                packed = weights.pop("mlp.experts.gate_up_proj")
                width = c.intermediate_size
                for part, start in (("gate", 0), ("up", width)):
                    weights[f"mlp.experts.{part}_proj"] = F.tensors.slice(
                        packed, starts=(start,), ends=(start + width,), axes=(1,),
                        name=f"layer_{layer}_{part}_bank")
                if kind == "full_attention":
                    q_gate = F.tensors.reshape(weights["self_attn.q_proj.weight"],
                                               (c.num_attention_heads, 2, c.head_dim, c.hidden_size))
                    for offset, part in enumerate(("q", "gate")):
                        rows = F.tensors.slice(q_gate, starts=(offset,), ends=(offset + 1,), axes=(1,))
                        weights[f"self_attn.{part}_proj.weight"] = F.tensors.reshape(
                            rows, (c.query_size, c.hidden_size))
                    index_qk = weights.pop("self_attn.indexer.index_qk_proj.weight")
                    split = c.indexer_n_heads * c.indexer_head_dim
                    for part, start, end in (("q", 0, split), ("k", split, None)):
                        weights[f"self_attn.indexer.{part}_proj.weight"] = F.tensors.slice(
                            index_qk, starts=(start,), ends=(end,), axes=(0,))
                return weights

        metadata = {
            "architecture": "Qwen4MoeForConditionalGeneration",
            "model_type": "qwen4_moe",
            "mode": "decode-1",
            "execution_phase": "decode",
            "tokens_per_call": 1,
            "scope": "text-decoder",
            "revision": self.revision,
            "model_prefix": self.model_prefix,
            "qwen4_decode_abi": 1,
            "checkpoint_path": (str(self.checkpoint.path) if self.gguf else
                                str(self.checkpoint.root) if hasattr(self.checkpoint, "root") else None),
            "num_hidden_layers": len(self.layers),
            "source_num_hidden_layers": c.num_hidden_layers,
            "imported_layer_indices": self.layers,
            "layer_types": tuple(c.layer_types[layer] for layer in self.layers),
            "ple_layer_ids": tuple(layer + 1 for layer in self.ple_layers),
            "hidden_size": c.hidden_size,
            "vocab_size": c.vocab_size,
            "num_experts": c.num_experts,
            "num_experts_per_tok": c.num_experts_per_tok,
            "numerical_contract": "qwen4-gguf-decode" if self.gguf else "qwen4-bf16-decode",
        }
        graph = Graph(dialect="high_level", stage="imported", entry="main", metadata=metadata).build()
        return verify_module(attach_import_source_locations(graph, architecture=metadata["architecture"],
                                                            revision=self.revision))
