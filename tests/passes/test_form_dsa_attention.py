# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from tests.compiler_host import compiler_for_target

import pytest

from flagmega import ir
from flagmega.compiler import Compiler
from flagmega.evaluator import PagedAttentionStateConfig
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, node_execution_mesh
from flagmega.stages import _prepare_distribution
from flagmega.targets import H800_SXM_132SM, RTX_5060TI_36SM, RTX_5090_170SM, NvidiaSm90Target


def attention_graph(*, heads=12, kv_heads=2, dim=128, width=512, split_norm=True,
                    packed=True, extra_query_use=False, unrelated=False, gated=True,
                    output_norm=False, rows=1):
    config = PagedAttentionStateConfig(1, kv_heads, dim, cache_dtype=ir.DType.FLOAT16)

    class Graph(ir.Module):
        def forward(self):
            q = self.input("query", ir.tensor_type("float32", (rows, heads, dim)))
            weight = self.input("weight", ir.tensor_type("float32", (dim,)))
            bias = self.input("bias", ir.tensor_type("float32", (dim,)))
            cos = self.input("cos", ir.tensor_type("float32", (1, 1, dim // 2)))
            sin = self.input("sin", cos.type)
            topk = self.input("topk", ir.tensor_type("int32", (rows, width)))
            state = self.input("state", config.ref_type)
            gate = self.input("gate", q.type)
            layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), 0)
            advance = ir.F.builtin.scalar_const(ir.tensor_type("bool", ()), False)

            def norm_rope(value, prefix):
                if split_norm:
                    stats = ir.F.nn.norm_stats(value, axis=-1, use_mean=False, name=f"{prefix}_stats")
                    normalized = ir.F.nn.norm_apply(
                        value, stats, weight, bias, axis=-1, epsilon=1e-6, use_mean=False, name=f"{prefix}_norm")
                else:
                    normalized = ir.F.nn.rms_norm(value, weight, epsilon=1e-6, weight_bias=0, name=f"{prefix}_norm")
                return ir.F.nn.rope(normalized, cos, sin, rotary_dim=dim // 2, name=f"{prefix}_rope")

            rotated = norm_rope(q, "query")
            query = ir.F.tensors.pack(rotated, config.lanes, axis=-1, name="query_packed") if packed else rotated
            attention = ir.F.nn.dsa_paged_attention(
                query, topk, state, layer, scale=dim**-0.5, layout=("seq", "head", "dim"),
                hidden_size=heads * dim, name="attention")
            if gated:
                attention = ir.F.tensors.unpack(attention, axis=-1, name="attention_unpacked")
                attention = ir.F.math.mul(attention, ir.F.math.sigmoid(gate, name="gate_sigmoid"), name="gated")
            outputs = [attention]
            if extra_query_use or output_norm:
                outputs.append(rotated)
            if unrelated:
                key = self.input("key", ir.tensor_type("float32", (1, kv_heads, dim)))
                key_rotated = norm_rope(key, "key")
                ir.F.nn.update_paged_attention_kv_cache(
                    key_rotated, state, layer, advance, cache_kind="key", layout=("seq", "head", "dim"), name="update")
                outputs.append(ir.F.math.add(norm_rope(q, "index"), q, name="index_consumer"))
            inputs = (q, weight, bias, cos, sin, topk, state, gate)
            self.function("main", inputs + ((key,) if unrelated else ()), tuple(outputs))

    return Graph(dialect="high_level", stage="decomposed", entry="main", metadata={}).build(), config


@pytest.mark.parametrize("split_norm", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_fuses_only_attention_dataflow(split_norm, packed):
    from flagmega.passes.graph.attention.form_dsa_attention import form_dsa_attention_blocks

    module, _ = attention_graph(split_norm=split_norm, packed=packed, unrelated=True)
    fused = form_dsa_attention_blocks(module)
    assert fused.metadata == {}
    assert sum(node.op == "nn.rms_norm_rope" for node in fused.nodes) == 1
    assert fused.node_map["gated"].op == "nn.dsa_paged_attention_gated"
    assert not {"query_norm", "query_stats", "attention", "attention_unpacked", "gate_sigmoid"} & fused.node_map.keys()
    for name in ("key_norm", "key_rope", "index_norm", "index_rope"):
        assert fused.node_map[name] == module.node_map[name]


def test_shared_rope_stays_unfused():
    from flagmega.passes.graph.attention.form_dsa_attention import form_dsa_attention_blocks

    module, _ = attention_graph(extra_query_use=True)
    fused = form_dsa_attention_blocks(module)
    assert fused.node_map["query_rope"].op == "nn.rope"


def test_single_owner_and_split_count_from_topology():
    from flagmega.codegen.triton.catalogs.attention.dsa_paged_attention import dsa_gqa_split_kv_geometry

    counts = []
    for topology in (RTX_5060TI_36SM, H800_SXM_132SM, RTX_5090_170SM):
        target = NvidiaSm90Target(topology=topology)
        module, _ = attention_graph(width=4096)
        prepared = _prepare_distribution(module, target)
        for op in ("nn.rms_norm_rope", "nn.dsa_paged_attention_gated"):
            node = next(node for node in prepared.nodes if node.op == op)
            assert node_execution_mesh(node) == ExecutionMesh.fixed((1,), axes=("b",))
        plain, _ = attention_graph(width=4096, gated=False)
        assert node_execution_mesh(_prepare_distribution(plain, target).node_map["attention"]) == (
            ExecutionMesh.fixed((1,), axes=("b",))
        )
        compiler = compiler_for_target(target)
        definitions = compiler.compile(module).module.kernel_definitions
        definition = next(item for item in definitions if item.dispatch.semantic_op == "nn.dsa_paged_attention_gated")
        geometry = dsa_gqa_split_kv_geometry(
            num_query_heads=12, num_kv_heads=2, head_dim=128, topk_width=4096, sm_count=topology.sm_count)
        workspaces = {value.name: value for value in definition.dispatch.workspaces}
        assert workspaces["partial_max"].type.shape[1].fixed_value == geometry.num_splits
        counts.append(geometry.num_splits)
    assert len(set(counts)) == len(counts)


def test_split_kv_respects_sm120_shared_memory():
    from flagmega.codegen.triton.catalogs.attention.dsa_paged_attention import dsa_gqa_split_kv_geometry

    geometry = dict(num_query_heads=16, num_kv_heads=2, head_dim=256, topk_width=2051, sm_count=36)
    assert dsa_gqa_split_kv_geometry(**geometry).tokens_per_split > 64
    bounded = dsa_gqa_split_kv_geometry(**geometry, shared_memory_bytes=101376)
    assert bounded.tokens_per_split <= 64
    assert bounded.num_splits * bounded.tokens_per_split >= geometry["topk_width"]


@pytest.mark.parametrize("rows", [8, ir.DimVar("small_t", 1, 16), ir.DimVar("prefill", 2, 2048)])
def test_batched_qsa_fuses_query_norm_rope_with_prefill_lowering(rows):
    from flagmega.passes.graph.attention.form_dsa_attention import form_dsa_attention_blocks

    module, _ = attention_graph(rows=rows)
    fused = form_dsa_attention_blocks(module, batched_query=True)
    assert fused.node_map["query_packed"].op == "nn.rms_norm_rope"
    assert fused.node_map["attention"].op == "nn.dsa_paged_attention"
    assert fused.node_map["gated"].op == "math.mul"
