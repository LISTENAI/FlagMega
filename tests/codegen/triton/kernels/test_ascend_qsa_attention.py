# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from contextlib import closing
from dataclasses import replace
import importlib.util
import json
from pathlib import Path

import pytest

from flagmega.targets import Ascend910Target


_HARNESS = (Path(__file__).resolve().parents[4]
            / "examples/04-qwen4-35b-a3b/ascend-910-q4_0/benchmark/kernels/bench_s2_unit1_qsa.py")
_SPEC = importlib.util.spec_from_file_location("bench_s2_unit1_qsa", _HARNESS)
bench = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bench)


@pytest.mark.parametrize("cache_dtype", ["bfloat16", "float16"])
def test_ascend_qsa_block_fuses_private_edges(cache_dtype):
    graph, _, _ = bench.build_graph(cache_dtype=cache_dtype)
    fused = Ascend910Target().form_dsa_attention(graph)
    operations = [node.op for node in fused.nodes]
    assert operations.count("nn.rms_norm_rope") == 3
    assert operations.count("nn.dsa_paged_attention_gated") == 1
    for op in ("tensors.slice", "tensors.cast", "nn.norm_stats", "nn.norm_apply", "nn.rope", "math.sigmoid"):
        assert op not in operations


def test_ascend_private_indexer_keeps_only_membership():
    graph, _, _ = bench.build_graph()
    function, = graph.functions
    graph = replace(graph, functions=(replace(function, outputs=(function.outputs[0],)),))
    fused = Ascend910Target().form_dsa_attention(graph)
    assert fused.node_map["indices"].attrs["selection_order"] == "index"
    assert fused.node_map["gated"].attrs["gate_window"] == (bench.DIM, bench.DIM)
    assert fused.node_map["gated"].attrs["prefix_topk"] is True


@pytest.fixture(scope="module")
def artifact(tmp_path_factory):
    return bench.build_artifact(tmp_path_factory.mktemp("ascend-qsa"))


@pytest.mark.full_model
def test_ascend_qsa_artifact_uses_strides_and_phases(artifact):
    manifest = json.loads((artifact / "artifact.json").read_text())
    codegen = manifest["codegen"]
    calls = codegen["runtime_binding"]["call_abi"]["kernel_calls"]
    families = [call["family"] for call in calls]
    assert families.count("rms_norm_rope") == 3
    assert "slice" not in families
    assert not any("norm_stats" in family for family in families)
    grids = {kernel["entry_symbol"]: kernel["grid"][0] for kernel in codegen["kernels"]}
    assert next(grid for name, grid in grids.items() if name.endswith("_qsa_0_score")) == 48
    assert next(grid for name, grid in grids.items() if name.endswith("_gqa_split_kv_0")) == 32


@pytest.mark.full_model
def test_ascend_qsa_uses_cube_partial_and_scalar_cache_pages(artifact):
    manifest = json.loads((artifact / "artifact.json").read_text())
    kernels = manifest["codegen"]["kernels"]
    partial = next(kernel for kernel in kernels if kernel["entry_symbol"].endswith("_gqa_split_kv_0_partial"))
    assert partial["grid"][0] == 24
    assert partial["enable_ubuf_saving"] is True
    assert partial["enable_hivm_auto_cv_balance"] is True
    assert partial["set_workspace_multibuffer"] == 2
    assert partial["multibuffer"] is False
    combine = next(kernel for kernel in kernels if kernel["entry_symbol"].endswith("_gqa_split_kv_0"))
    assert "enable_ubuf_saving" not in combine
    assert "multibuffer" not in combine
    source = (artifact / "generated_kernels.py").read_text()
    assert "tl.dot(" in source
    assert "tl.make_block_ptr(" in source
    assert source.count("cache_token_position = cache_position + cache_token") == 3


@pytest.mark.gpu
def test_ascend_qsa_npugraph_numerics(artifact):
    pytest.importorskip("torch_npu")
    import torch

    if not torch.npu.is_available() or torch.npu.get_device_name(0) != "Ascend910_9382":
        pytest.skip("Requires Ascend910_9382.")
    records = bench.check_numerics(artifact, (160, 2047, 3072, 4095))
    assert records[2]["topk_exact"]
    bench.check_numerics(artifact, (4095,), ties=True)
    bench.check_numerics(artifact, (2047,), index_position=3071)


@pytest.mark.gpu
def test_ascend_token_rows_cross_physical_pages(tmp_path):
    pytest.importorskip("torch_npu")
    import torch

    if not torch.npu.is_available() or torch.npu.get_device_name(0) != "Ascend910_9382":
        pytest.skip("Requires Ascend910_9382.")

    from flagmega import ir
    from flagmega.evaluator import PagedAttentionStateConfig, create_paged_attention_state
    from flagmega.runtime import load

    config = PagedAttentionStateConfig(2, 2, 64, block_size=256, num_blocks=4,
                                       cache_dtype=ir.DType.BFLOAT16)

    class Update(ir.Module):
        def forward(self):
            slots = self.input("slots", ir.tensor_type("bfloat16", (2, 64, 3)), id="slots")
            cache = self.input("cache", config.ref_type, id="cache")
            layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), 1)
            advance = ir.F.builtin.scalar_const(ir.tensor_type("bool", ()), True)
            result = ir.F.nn.update_paged_attention_kv_cache(
                slots, cache, layer, advance, cache_kind="value", layout=("head", "dim", "seq"))
            self.function("main", (slots, cache), (result,))

    graph = Update(dialect="high_level", stage="imported", entry="main").build()
    artifact_path = bench.build_artifact(tmp_path, graph=graph)
    source = (artifact_path / "generated_kernels.py").read_text()
    assert "cache_token_position = cache_position + cache_token" in source

    state = create_paged_attention_state(config, device="npu:0")
    state.kv_caches.fill_(-9.)
    state.seq_lens.fill_(255)
    state.block_table.copy_(torch.tensor([[2, 0, 3, 1]], dtype=torch.int32, device="npu:0"))
    slots = torch.arange(3 * 2 * 64, dtype=torch.float32, device="npu:0").bfloat16().reshape(3, 2, 64)
    expected = state.kv_caches.clone().reshape(4, 2, 2, 256, 2, 64)
    expected[2, 1, 1, 255] = slots[0]
    expected[0, 1, 1, :2] = slots[1:]
    tensors = {"slots": slots.permute(1, 2, 0).contiguous()}
    for field in ("kv_caches", "query_start_loc", "seq_lens", "slot_mapping", "block_table"):
        tensors[f"cache.{field}"] = getattr(state, field)
    with closing(load(artifact_path, device="npu:0")) as runtime:
        args = tuple(tensors[item["buffer"]] for item in runtime.prepare_arguments)
        runtime.prepare(*args)
        runtime.run_into(*args)
        torch.npu.synchronize()
    torch.testing.assert_close(state.kv_caches.reshape_as(expected).cpu(), expected.cpu(), atol=0, rtol=0)
    assert state.slot_mapping.item() == 255
    assert state.seq_lens.item() == 258
    assert state.query_start_loc.tolist() == [0, 3]


@pytest.mark.gpu
def test_ascend_qsa_fp16_cache_npugraph(tmp_path):
    pytest.importorskip("torch_npu")
    import torch

    if not torch.npu.is_available() or torch.npu.get_device_name(0) != "Ascend910_9382":
        pytest.skip("Requires Ascend910_9382.")
    graph, _, _ = bench.build_graph(cache_dtype="float16")
    artifact = bench.build_artifact(tmp_path, graph=graph)
    bench.check_numerics(artifact, (160, 2047), cache_dtype="float16")
