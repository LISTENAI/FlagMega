# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import pytest

from flagmega import ir
from flagmega.artifacts import load_artifact, write_artifact
from flagmega.compiler import Compiler
from flagmega.evaluator import PagedAttentionStateConfig, create_paged_attention_state
from flagmega.ir.ops.nn.attention.qsa_indexer import QsaIndexer
from flagmega.runtime import load
from flagmega.rules.neutral.helpers.utility import make_node
from tests.codegen.triton.kernels.block_fp8.test_dequantized_runtime import _artifact, _run
from tests.codegen.triton.ttgir_checks import assert_no_layout_changes
from tests.data.iq4 import packed_rows
from tests.devices import requires_nvidia_sm90
from tests.passes.test_execution_domain_generalization import _projection
from tests.passes.test_form_dense_linear import dense_decode

torch = pytest.importorskip("torch")
pytestmark = [pytest.mark.gpu, pytest.mark.nvidia, requires_nvidia_sm90]


def _compile(tmp_path, graph):
    module = Compiler().compile(graph).module
    path = write_artifact(module, tmp_path / "artifact", target="nvidia-sm90", emit_executable=True)
    load_artifact(path)
    codegen = json.loads((path / "artifact.json").read_text())["codegen"]
    kernels = codegen.get("kernels", [codegen])
    assert all(not kernel.get("requires_grid_wide_sync", codegen.get("distributed_entry", False)) for kernel in kernels)
    return load(path, device="cuda:0"), kernels


def _check_lowering(tmp_path, runtime):
    for kernel in runtime._prepared:
        ttgir = kernel.compiled_kernel.asm["ttgir"]
        (tmp_path / f"{kernel.compiled_kernel.name}.ttgir").write_text(ttgir)
        assert_no_layout_changes(ttgir)
        assert kernel.resource_report["spill_bytes"] == 0


@pytest.mark.parametrize("rows", [128, 512])
def test_warp_gemv(tmp_path, rows):
    runtime, kernels = _compile(tmp_path, dense_decode(rows))
    with closing(runtime):
        assert [kernel["grid"] for kernel in kernels] == [[rows // 4, 1, 1]]
        generator = torch.Generator(device="cuda").manual_seed(533)
        x = torch.randn((1, 2048), generator=generator, device="cuda")
        w = torch.randn((rows, 2048), generator=generator, device="cuda").bfloat16()
        result = torch.empty((1, rows), device="cuda")
        runtime.prepare(x, w, output=result)
        runtime.run_into(result, x, w)
        torch.testing.assert_close(result, (x * w.float()).sum(-1)[None, :], rtol=1e-5, atol=2e-5)
        _check_lowering(tmp_path, runtime)


@pytest.mark.parametrize(("encoding", "lanes"), [("IQ4_XS", ()), ("Q5_K", ()), ("Q5_K", (2, 4))])
def test_quantized_tile4(tmp_path, encoding, lanes):
    graph = _projection(512, 2048, encoding=encoding,
                        metadata={"execution_mesh": (1,), "kernel_program_kind": "ordinary"})
    if lanes:
        projection = graph.node_map["projection"]
        packed = make_node(projection.op, projection.id, tuple(graph.node_map[i] for i in projection.inputs),
                           {**projection.attrs, "output_lanes": lanes}, projection.metadata)
        graph = replace(graph, nodes=tuple(packed if node.id == packed.id else node for node in graph.nodes))
    shape = (1, 512) if not lanes else (1, 64, *lanes)
    runtime, kernels = _compile(tmp_path, graph)
    with closing(runtime):
        assert [kernel["grid"] for kernel in kernels] == [[128, 1, 1]]
        generator = torch.Generator(device="cuda").manual_seed(533)
        value = torch.randn((1, 2048), generator=generator, device="cuda")
        if encoding == "IQ4_XS":
            packed, _ = packed_rows(encoding, 512, 8)
            weight = torch.from_numpy(packed).cuda()
            # Keep the independently packed codes and scales while bounding the
            # common superblock factor across all 512 rows.
            weight.reshape(512, 8, 136)[..., :2] = torch.tensor([0, 12], dtype=torch.uint8, device="cuda")
        else:
            weight = torch.randint(0, 256, (512, 8, 176), generator=generator, dtype=torch.uint8, device="cuda")
            weight[:, :, :4] = torch.tensor([0, 28, 0, 20], dtype=torch.uint8, device="cuda")
            weight = weight.flatten(1)
        scale = torch.ones((512, 8), device="cuda")
        simt = _artifact(tmp_path / "simt", graph, "tir.block_fp8.simt")
        baseline = _run(simt, {"x": value, "w": weight, "s": scale}, shape, "float32")
        result = torch.empty(shape, device="cuda")
        runtime.prepare(value, weight, scale, output=result)
        runtime.run_into(result, value, weight, scale)
        _check_lowering(tmp_path, runtime)
        torch.testing.assert_close(result.cpu(), baseline, rtol=1e-5, atol=4e-5)


def _indexer(config):
    class Indexer(ir.Module):
        def forward(self):
            query = self.input("query", ir.tensor_type("bfloat16", (1, 4, 128)), id="query")
            key = self.input("key", ir.tensor_type("bfloat16", (1, 1, 128)), id="key")
            norm = self.input("norm", ir.tensor_type("bfloat16", (128,)), id="norm")
            state = self.input("state", config.ref_type, id="state")
            layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), 0)
            advance = ir.F.builtin.scalar_const(ir.tensor_type("bool", ()), False)
            updated = ir.F.nn.update_paged_attention_kv_cache(
                key, state, layer, advance, cache_kind="key", layout=("seq", "head", "dim"), name="update",
            )
            indices = ir.F.nn.qsa_indexer(query, updated, layer, norm, compress_ratio=4, token_budget=2048,
                                         rotary_dim=64, theta=1e7, epsilon=1e-6, name="indices")
            self.function("main", (query, key, norm, state), (indices,))

    return Indexer(dialect="high_level", stage="imported", entry="main").build()


def test_paged_cache_and_phased_indexer(tmp_path):
    config = PagedAttentionStateConfig(1, 1, 128, block_size=64, num_blocks=64)
    graph = _indexer(config)
    runtime, kernels = _compile(tmp_path, graph)
    with closing(runtime):
        assert [kernel["grid"] for kernel in kernels] == [[1, 1, 1], [64, 1, 1], [1, 1, 1]]
        generator = torch.Generator(device="cuda").manual_seed(731)
        query = torch.randn((1, 4, 128), generator=generator, device="cuda").bfloat16()
        key = torch.randn((1, 1, 128), generator=generator, device="cuda").bfloat16()
        norm = (0.1 * torch.randn((128,), generator=generator, device="cuda")).bfloat16()
        state = create_paged_attention_state(config, device="cuda")
        state.kv_caches.normal_(generator=generator)
        state.block_table.copy_(torch.randperm(config.num_blocks, generator=generator, device="cuda"))
        expected_cache = state.kv_caches.clone()
        indices = torch.empty((1, 2051), dtype=torch.int32, device="cuda")
        arguments = (query, key, norm, state.kv_caches, state.query_start_loc, state.seq_lens,
                     state.slot_mapping, state.block_table, indices)
        runtime.prepare(*arguments)
        for length in (16, 1024, 2048, 2049, 2112, 4096):
            state.seq_lens.fill_(length - 1)
            state.slot_mapping.fill_(-1)
            runtime.run_into(*arguments)
            assert state.seq_lens.item() == length - 1
            assert state.slot_mapping.item() == length - 1
            page, slot = divmod(length - 1, config.block_size)
            expected_cache[state.block_table[0, page], 0, 0, slot].copy_(key.reshape(1, 16, 8))
            torch.testing.assert_close(state.kv_caches, expected_cache, rtol=0, atol=0)
            expected = QsaIndexer.evaluate(graph.node_map["indices"], (query, state, 0, norm),
                                           SimpleNamespace(torch=torch))
            torch.testing.assert_close(indices, expected, rtol=0, atol=0, msg=lambda msg: f"length={length}: {msg}")
        _check_lowering(tmp_path, runtime)
