# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compiler inputs shared by the SM120 prefill tests and microbenchmarks."""

from dataclasses import replace

from flagmega import ir
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig

TOKENS = ir.DimVar("tokens", 2, 2048)
LAYOUT = ("seq", "head", "dim")
GDN = GatedDeltaNetStateConfig(30, 16, 32, 128, 128, 4, 2048, activation_dtype=ir.DType.FLOAT32)
KV = PagedAttentionStateConfig(10, 2, 256, block_size=256, num_blocks=17)
INDEX = PagedAttentionStateConfig(10, 1, 128, block_size=256, num_blocks=17)


def gdn_graph(tokens=TOKENS, *, layers=1):
    class Graph(ir.Module):
        def forward(self):
            def tensor(name, shape):
                return self.input(name, ir.tensor_type("float32", shape), id=name)

            qkv = tensor("qkv", (tokens, 8192))
            z = tensor("z", (tokens, 4096))
            b = tensor("b", (tokens, 32))
            a = tensor("a", (tokens, 32))
            weight = tensor("weight", (8192, 4))
            a_log = tensor("a_log", (32,))
            dt_bias = tensor("dt_bias", (32,))
            norm = tensor("norm", (128,))
            state = self.input("state", GDN.ref_type, id="state")
            args = (qkv, z, b, a, weight, a_log, dt_bias, norm, state)
            results = []
            for i in range(layers):
                layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), i)
                view = ir.F.nn.gated_delta_net_state_slice(state, layer)
                conv = ir.F.nn.gated_delta_net_convolution(
                    qkv, view, weight, conv_kernel_size=4, round_products=False, round_before_activation=False)
                convolved, view = ir.F.tensors.get_items(conv, 0, 1)
                core = ir.F.nn.gated_delta_net_recurrent_core(
                    view, convolved, z, z, b, a, a_log, dt_bias, norm,
                    num_key_heads=16, num_value_heads=32, key_head_dim=128, value_head_dim=128,
                    qk_norm_mode="add", qk_norm_epsilon=1e-6, epsilon=1e-6, output_gate="sigmoid",
                    norm_math_mode="accurate", preprojected_gates=True)
                results.append(ir.F.tensors.get_item(core, 0))
            self.function("main", args, tuple(results))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


def qsa_graph(tokens=TOKENS, *, layers=1, norm_dtype="bfloat16", kv_quant=None, pages=KV.num_blocks):
    class Graph(ir.Module):
        def forward(self):
            def tensor(name, shape, dtype="float32"):
                return self.input(name, ir.tensor_type(dtype, shape), id=name)

            query = tensor("query", (tokens, 16, 256))
            gate = tensor("gate", (tokens, 16, 256))
            key = tensor("key", (tokens, 2, 256))
            value = tensor("value", (tokens, 2, 256), "bfloat16")
            iq = tensor("index_query", (tokens, 4, 128))
            ik = tensor("index_key", (tokens, 1, 128), "bfloat16")
            norm = tensor("norm", (256,))
            index_norm = tensor("index_norm", (128,), "bfloat16")
            kv_config = replace(KV, num_blocks=pages, kv_quant=kv_quant,
                                cache_dtype="uint8" if kv_quant else KV.cache_dtype)
            kv = self.input("kv", kv_config.ref_type, id="kv")
            index = self.input("index", replace(INDEX, num_blocks=pages).ref_type, id="index")
            args = (query, gate, key, value, iq, ik, norm, index_norm, kv, index)
            index_k, v = (ir.F.tensors.pack(x, 8, axis=-1) for x in (ik, value))
            reference = ir.F.tensors.reshape(query, (tokens, 4096))
            results = []
            for i in range(layers):
                rotary = ir.F.nn.rotary_embedding(reference, kv, head_dim=64, theta=1e6, math_mode="accurate",
                                                  compact=tokens != 1)
                cos, sin = ir.F.tensors.get_items(rotary, 0, 1)

                q, k, index_q = (
                    ir.F.nn.rms_norm_rope(
                        x, w, cos, sin, epsilon=1e-6, weight_bias=1., rotary_dim=64,
                        norm_dtype=norm_dtype, output_dtype=dtype, output_lanes=lanes)
                    for x, w, dtype, lanes in (
                        (query, norm, "float32", (8,)),
                        (key, norm, "bfloat16", (8,)),
                        (iq, index_norm, "bfloat16", ()),
                    )
                )
                layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), i)
                advance = ir.F.builtin.scalar_const(ir.tensor_type("bool", ()), i == layers - 1)
                no_advance = ir.F.builtin.scalar_const(ir.tensor_type("bool", ()), False)
                index = ir.F.nn.update_paged_attention_kv_cache(
                    index_k, index, layer, advance, cache_kind="key", layout=LAYOUT)
                indices = ir.F.nn.qsa_indexer(
                    index_q, index, layer, index_norm, compress_ratio=4, token_budget=2048,
                    rotary_dim=64, theta=1e6, epsilon=1e-6)
                kv = ir.F.nn.update_paged_attention_kv_cache(k, kv, layer, no_advance, cache_kind="key", layout=LAYOUT)
                kv = ir.F.nn.update_paged_attention_kv_cache(v, kv, layer, advance, cache_kind="value", layout=LAYOUT)
                result = ir.F.nn.dsa_paged_attention_gated(
                    q, indices, kv, layer, gate, scale=256**-0.5, layout=LAYOUT, hidden_size=4096,
                    prefix_topk=True)
                results.append(result)
            self.function("main", args, tuple(results))

    return Graph(dialect="high_level", stage="imported", entry="main").build()
