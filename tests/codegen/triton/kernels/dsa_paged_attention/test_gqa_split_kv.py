# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flagmega import ir
from flagmega.artifacts import write_artifact
from flagmega.compiler import Compiler
from flagmega.evaluator import create_paged_attention_state
from flagmega.runtime import load
from tests.codegen.triton.ttgir_checks import assert_no_layout_changes
from tests.devices import requires_nvidia_sm90
from tests.passes.test_form_dsa_attention import attention_graph
from .test_decode_runtime import prepare


def workload(config, heads, width, pattern, *, gate=True):
    dim = config.head_dim
    rng = torch.Generator(device="cuda").manual_seed(3017)
    def random(shape):
        return torch.randn(shape, generator=rng, device="cuda")

    state = create_paged_attention_state(config, device="cuda")
    state.kv_caches.copy_(random(state.kv_caches.shape))
    state.block_table.copy_(torch.randperm(config.num_blocks, generator=rng, device="cuda").int()[None, :])
    topk = torch.full((1, width), -1, dtype=torch.int32, device="cuda")
    if pattern == "sparse":
        position = config.max_sequence_length - 1
        selected = torch.randperm(position + 1, generator=rng, device="cuda")[:2048].sort().values
        topk[0, :selected.numel()] = selected.int()
    elif pattern in {"short", "single_split"}:
        position = 150 if pattern == "short" else 31
        selected = torch.arange(position + 1, device="cuda")
        topk[0, :selected.numel()] = selected.int()
    elif pattern == "leading":
        position = 150
        selected = torch.tensor([17], device="cuda")
        topk[0, 129] = selected.int()
    else:
        position = 31
        selected = torch.tensor([5, 17], device="cuda")
        topk[0, [1, 129]] = selected.int()
    state.seq_lens.fill_(position + 1)
    state.slot_mapping.fill_(position)
    q = random((1, heads, dim))
    scale = random((dim,))
    bias = random((dim,)) * 0.1
    angle = random((1, 1, dim // 4)).repeat(1, 1, 2)
    cosine, sine = angle.cos(), angle.sin()
    gate_value = random(q.shape)
    normalized = q * (q.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * scale + bias
    rotary, tail = normalized.split(dim // 2, dim=-1)
    first, second = rotary.chunk(2, dim=-1)
    rotated = torch.cat((rotary * cosine + torch.cat((-second, first), dim=-1) * sine, tail), dim=-1)

    cache = state.kv_caches.reshape(config.num_blocks, config.num_layers, 2, config.block_size,
                                   config.num_kv_heads, dim)
    pages = state.block_table[0, selected // config.block_size].long()
    tokens = selected % config.block_size
    k, v = (cache[pages, 0, kind, tokens].float().repeat_interleave(heads // config.num_kv_heads, dim=1)
            for kind in range(2))
    softmax = (torch.einsum("bhd,shd->bhs", rotated, k) * dim**-0.5).softmax(-1)
    expected = torch.einsum("bhs,shd->bhd", softmax, v)
    if gate:
        expected *= gate_value.sigmoid()
    return state, dict(query=q, weight=scale, bias=bias, cos=cosine, sin=sine, topk=topk, gate=gate_value), expected


@pytest.mark.gpu
@requires_nvidia_sm90
@pytest.mark.parametrize(("heads", "kv_heads", "dim", "width", "pattern", "gated"), [
    (16, 2, 256, 2051, "sparse", False),
    (16, 2, 256, 2051, "sparse", True),
    (16, 2, 256, 2051, "short", True),
    (16, 2, 256, 2051, "leading", True),
    (16, 2, 256, 2051, "single_split", True),
    (8, 2, 128, 2051, "sparse_short", True),
    (8, 2, 128, 2051, "short", False),
    (12, 3, 256, 2051, "leading", True),
])
def test_gqa_split_kv(tmp_path, heads, kv_heads, dim, width, pattern, gated):
    assert ir.get_definition("nn.rms_norm_rope")
    module, config = attention_graph(heads=heads, kv_heads=kv_heads, dim=dim, width=width, gated=gated)
    state, inputs, expected = workload(config, heads, width, pattern, gate=gated)
    output = torch.full_like(expected, float("nan"))
    if not gated:
        output = output.reshape(1, heads, dim // config.lanes, config.lanes)
    runtime, arguments = prepare(module, tmp_path / "artifact", inputs, state, output)
    try:
        runtime.run_into(*arguments)
        torch.testing.assert_close(output.reshape_as(expected), expected, rtol=1e-4, atol=1e-4)
        symbols = set()
        for prepared in runtime._prepared:
            compiled = prepared.compiled_kernel
            source = compiled.asm["ttgir"]
            if "rms_norm_rope" in source or "gqa_split_kv" in source:
                assert_no_layout_changes(source)
                assert prepared.resource_report["spill_bytes"] == 0
                symbols.add(compiled.name)
        assert len(symbols) == 3
    finally:
        runtime.close()


@pytest.mark.gpu
@requires_nvidia_sm90
@pytest.mark.parametrize("packed", [False, True])
def test_rms_norm_rope_per_kernel(tmp_path, packed):
    heads, dim, lanes = 8, 128, 4
    rotary_dim = dim // 2
    shape = (1, heads, dim)
    scalar_type = ir.tensor_type("float32", shape)
    query_type = (ir.tensor_type(ir.vector_type("float32", (lanes,)), (1, heads, dim // lanes))
                  if packed else scalar_type)
    affine_type = ir.tensor_type("float32", (dim,))
    table_type = ir.tensor_type("float32", (1, 1, rotary_dim))

    class Graph(ir.Module):
        def forward(self):
            q = self.input("query", query_type)
            w = self.input("weight", affine_type)
            c = self.input("cos", table_type)
            s = self.input("sin", table_type)
            result = ir.F.nn.rms_norm_rope(q, w, c, s, epsilon=1e-6, rotary_dim=rotary_dim, weight_bias=1.0)
            self.function("main", (q, w, c, s), (result,))

    rng = torch.Generator(device="cuda").manual_seed(3915)
    q, weight, angle = (torch.randn(s, device="cuda", generator=rng) for s in (shape, (dim,), (1, 1, rotary_dim)))
    cos, sin = angle.cos(), angle.sin()
    norm = q * (q.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * (weight + 1.0)
    prefix, tail = norm.split(rotary_dim, dim=-1)
    lo, hi = prefix.chunk(2, dim=-1)
    expected = torch.cat((prefix * cos + torch.cat((-hi, lo), dim=-1) * sin, tail), dim=-1)
    if packed:
        q = q.reshape(1, heads, dim // lanes, lanes)
    out = torch.empty_like(q)
    graph = Graph(dialect="high_level", stage="imported", entry="main").build()
    module = Compiler().compile(graph).module
    artifact = write_artifact(module, tmp_path / "artifact", target="nvidia-sm90", emit_executable=True)
    runtime = load(artifact, device="cuda:0")
    args = (q, weight, cos, sin)
    try:
        runtime.prepare(*args, output=out)
        runtime.run_into(out, *args)
        torch.testing.assert_close(out.reshape_as(expected), expected, rtol=1e-4, atol=1e-4)
        kernel, = runtime._prepared
        assert_no_layout_changes(kernel.compiled_kernel.asm["ttgir"])
        assert kernel.resource_report["spill_bytes"] == 0
    finally:
        runtime.close()
