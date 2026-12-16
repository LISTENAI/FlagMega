# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
import os
import subprocess
import sys

import pytest

from flagmega import CompileOptions, Compiler
from flagmega.codegen.triton import render_triton_package
from tests.codegen.triton.test_generic_elementwise_package import _module

_FORBIDDEN = ("libdevice", "tle.gpu", "inline_asm_elementwise", "tl.div_rn",
              "uint8 >>", "tl.uint16", "tl.uint32", "tl.uint64", "tl.float64")


def test_flagmega_import_does_not_require_cuda_intrinsics():
    subprocess.run([sys.executable, "-c", """
import builtins

original_import = builtins.__import__

def without_cuda_intrinsics(name, *args, **kwargs):
    if name == "triton.language.extra.cuda":
        raise ImportError(name)
    return original_import(name, *args, **kwargs)

builtins.__import__ = without_cuda_intrinsics
import flagmega
"""], check=True)


def test_ascend_kernel_modules_import_without_cann():
    subprocess.run([sys.executable, "-c", """
import builtins
import triton

# Ascend Triton initializes its own backend as part of import.
original_import = builtins.__import__

def without_cann(name, *args, **kwargs):
    if name.startswith("triton.language.extra.cann"):
        raise ModuleNotFoundError(name, name="triton.language.extra.cann")
    return original_import(name, *args, **kwargs)

builtins.__import__ = without_cann
from flagmega.codegen.triton.renderers.moe import ascend_q4_0_routed
from flagmega.codegen.triton.renderers.quantized import ascend_shared_expert_planar, ascend_small_block_proj, ascend_vocab_gemv
from flagmega.codegen.triton.renderers.residual import ascend_hc_prologue
"""], check=True)


@pytest.mark.parametrize("op", ["math.add", "math.silu"])
def test_ascend_generated_package_excludes_gpu_intrinsics(tmp_path, op):
    module = Compiler(CompileOptions(target="ascend-910")).compile(_module(op)).module
    render_triton_package(module, tmp_path)
    source = (tmp_path / "generated_kernels.py").read_text()
    ast.parse(source)
    for forbidden in _FORBIDDEN:
        assert forbidden not in source


def test_ascend_generated_hybrid_gguf_package(tmp_path, capsys):
    from flagmega.cli import main
    from tests.importer.test_qwen4_gguf import build_split_checkpoint

    shards, _, _ = build_split_checkpoint(tmp_path, finite_weights=True)
    path = tmp_path / "artifact"
    assert main(["compile", "--model", str(shards[0]), "--full-model", "--mode", "decode-1",
                 "--target", "ascend-910", "--emit-executable", "--no-rdata-cache",
                 "--output", str(path), "--json"]) == 0, capsys.readouterr()
    assert main(["artifact", "verify", str(path), "--json"]) == 0, capsys.readouterr()
    source = (path / "generated_kernels.py").read_text()
    ast.parse(source)
    for forbidden in _FORBIDDEN:
        assert forbidden not in source


def _run_ascend_package(tmp_path, graph, inputs, expected, *, placement=None):
    import importlib.util

    import torch

    from flagmega.artifacts import load_artifact, write_artifact

    if not os.environ.get("ASCEND_RT_VISIBLE_DEVICES"):
        pytest.skip("Ascend device visibility must be set for live tests")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is required")
    module = Compiler(CompileOptions(target="ascend-910", placement=placement)).compile(graph).module
    path = write_artifact(module, tmp_path / "artifact", target="ascend-910", emit_executable=True)
    manifest, _ = load_artifact(path)
    package = manifest["codegen"]
    assert package["platform"] == "ascend"
    spec = importlib.util.spec_from_file_location("ascend_kernels", path / package["source"])
    generated = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generated)
    output = [torch.empty_like(value, device="npu:0") for value in expected]
    pools = package["runtime_binding"]["pools"]
    runtime_pool = [torch.empty(pool["nbytes"], dtype=torch.uint8, device="npu:0") for pool in pools]
    device_inputs = [value.to("npu:0") for value in inputs]
    args = device_inputs + output + runtime_pool
    for kernel in package["kernels"]:
        assert not kernel["requires_grid_wide_sync"]
        getattr(generated, kernel["symbol"])[tuple(kernel["grid"])](
            *args, num_warps=kernel["num_warps"], num_stages=1,
        )
    torch.npu.synchronize()
    for actual, reference in zip(output, expected, strict=True):
        torch.testing.assert_close(actual.cpu(), reference, rtol=2e-5, atol=2e-4)
    return device_inputs


@pytest.mark.gpu
@pytest.mark.parametrize(("encoding", "precision"), [
    ("IQ4_XS", "ggml_q8_1_fp32"),
    ("Q5_K", "ggml_q8_1_ds4"),
])
def test_ascend_native_quantized_projection(tmp_path, encoding, precision):
    from tests.codegen.triton.kernels.block_fp8.test_native_q8_1 import _projection

    graph, operands, reference = _projection(encoding, precision)
    _run_ascend_package(tmp_path, graph, tuple(operands.values()), (reference,))


@pytest.mark.gpu
def test_ascend_native_q6_k_projection(tmp_path):
    import torch

    from flagmega.evaluator import DictWeightResolver, TorchEvaluator
    from tests.codegen.triton.kernels.block_fp8.test_q6_k_dp4a import _projection

    graph = _projection()
    generator = torch.Generator().manual_seed(621)
    value = torch.randn((1, 512), generator=generator)
    value[:, :32] = 0
    weight = torch.randint(0, 256, (32, 2, 210), dtype=torch.uint8, generator=generator)
    weight[:, 0, 208:210] = torch.tensor([0, 36], dtype=torch.uint8)
    weight[:, 1, 208:210] = torch.tensor([0, 160], dtype=torch.uint8)
    operands = {"value": value, "weight": weight.reshape(32, 420), "scale": torch.ones((32, 2))}
    reference = TorchEvaluator(DictWeightResolver({})).run(graph, operands)
    _run_ascend_package(tmp_path, graph, tuple(operands.values()), reference)


@pytest.mark.gpu
@pytest.mark.parametrize("operator", ["embedding", "projection"])
def test_ascend_iq4_nl(tmp_path, operator):
    import numpy as np
    import torch

    from flagmega import ir
    from tests.data.iq4 import LUT
    from tests.ir.ops.primitive_helpers import primitive_module

    codes = np.arange(16, dtype=np.uint8)
    weights = np.empty((2, 18), dtype=np.uint8)
    weights[:, :2] = np.frombuffer(np.float16(0.125).tobytes(), dtype=np.uint8)
    weights[0, 2:] = codes | (codes[::-1] << 4)
    weights[1, 2:] = codes[::-1] | (codes << 4)
    decoded = torch.from_numpy(np.stack((np.concatenate((LUT, LUT[::-1])),
                                        np.concatenate((LUT[::-1], LUT))))) * 0.125
    weight_type = ir.tensor_type("uint8", weights.shape)
    if operator == "embedding":
        graph = primitive_module(
            ir.get_definition("nn.embedding"), (ir.tensor_type("int32", (1,)), weight_type),
            weight_encoding="IQ4_NL", output_data_type="float32",
        )
        inputs = torch.tensor([1], dtype=torch.int32), torch.from_numpy(weights)
        reference = decoded[1:2]
    else:
        graph = primitive_module(
            ir.get_definition("math.block_scaled_matmul"),
            (ir.tensor_type("float32", (1, 32)), weight_type, ir.tensor_type("float32", (2, 1))),
            weight_encoding="IQ4_NL", weight_block_n=1, weight_block_k=32,
        )
        value = torch.arange(32, dtype=torch.float32)[None, :] / 32
        inputs = value, torch.from_numpy(weights), torch.ones((2, 1))
        reference = value @ decoded.T
    _run_ascend_package(tmp_path, graph, inputs, (reference,))


@pytest.mark.gpu
def test_ascend_routing_matches_reference(tmp_path):
    import torch

    from tests.codegen.triton.kernels.test_dense_routing_kernels import _routing

    graph = _routing(256, k=8, scoring="softmax", normalize=True)
    logits = torch.linspace(-1, 1, 256)[None, :]
    probabilities, indices = logits.softmax(dim=-1).topk(8)
    _run_ascend_package(tmp_path, graph, (logits,), (probabilities / probabilities.sum(-1, keepdim=True), indices))


@pytest.mark.gpu
def test_ascend_gdn_recurrence_matches_reference(tmp_path):
    from dataclasses import replace

    import torch

    from flagmega import ir
    from flagmega.evaluator import DictWeightResolver, TorchEvaluator
    from flagmega.ir.ops.nn.recurrent._gdn_state import create_gdn_state
    from tests.gdn.recurrent_helpers import recurrent_case

    config, attrs, _, fixture = recurrent_case(tokens=1, dimension=64, qk_norm_mode="add", round_beta=False)
    config = replace(config, activation_dtype=ir.DType.FLOAT32)
    state = create_gdn_state(config)
    state.recurrent.copy_(fixture["state"].recurrent)
    values = {name: state if name == "state" else value.float() for name, value in fixture.items()}
    types = {name: config.ref_type if name == "state" else ir.tensor_type("float32", value.shape)
             for name, value in values.items()}

    class Recurrent(ir.Module):
        def forward(self):
            inputs = {name: self.input(name, value_type, id=name) for name, value_type in types.items()}
            result = ir.F.nn.gated_delta_net_recurrent_core(**inputs, **attrs, name="recurrent")
            self.function("main", tuple(inputs.values()), (ir.F.tensors.get_item(result, 0),))

    graph = Recurrent(dialect="high_level", stage="imported", entry="main").build()
    reference_state = create_gdn_state(config)
    reference_state.recurrent.copy_(state.recurrent)
    expected = TorchEvaluator(DictWeightResolver({})).run(graph, {**values, "state": reference_state})
    operands = (state.convolution, state.recurrent, *(value for key, value in values.items() if key != "state"))
    device_inputs = _run_ascend_package(tmp_path, graph, operands, expected)
    state.recurrent.copy_(device_inputs[1].cpu())
    torch.testing.assert_close(state.recurrent_layer(), reference_state.recurrent_layer(), rtol=2e-5, atol=2e-4)


@pytest.mark.gpu
@pytest.mark.parametrize(("head_dim", "width", "rounding"), [(32, 7, "normalized"), (48, 7, "normalized"), (256, 7, "normalized"),
                                                               (256, 2051, "normalized"), (32, 131, "online_bf16")])
def test_ascend_dsa_attention_matches_reference(tmp_path, head_dim, width, rounding):
    import torch

    from flagmega import ir
    from flagmega.evaluator import DictWeightResolver, TorchEvaluator, create_paged_attention_state
    from flagmega.ir.ops.nn.attention._paged_attention_state import PagedAttentionStateConfig

    query_dtype = "bfloat16" if rounding == "online_bf16" else "float32"
    config = PagedAttentionStateConfig(1, 1, head_dim, block_size=32, num_blocks=2,
                                       cache_dtype=ir.DType.FLOAT16)

    class Attention(ir.Module):
        def forward(self):
            query = self.input("query", ir.tensor_type(query_dtype, (1, 2, head_dim)), id="query")
            topk = self.input("topk", ir.tensor_type("int32", (1, width)), id="topk")
            state = self.input("state", config.ref_type, id="state")
            layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), 0)
            result = ir.F.nn.dsa_paged_attention(
                query, topk, state, layer, scale=0.25, layout=("seq", "head", "dim"), hidden_size=2 * head_dim,
                probability_rounding=rounding,
            )
            self.function("main", (query, topk, state), (result,))

    graph = Attention(dialect="high_level", stage="imported", entry="main").build()
    generator = torch.Generator().manual_seed(81)
    state = create_paged_attention_state(config)
    state.kv_caches.normal_(generator=generator)
    state.slot_mapping.fill_(5)
    query = torch.randn((1, 2, head_dim), generator=generator).to(getattr(torch, query_dtype))
    topk = torch.full((1, width), -1, dtype=torch.int32)
    topk[:, :7] = torch.tensor([0, 3, 5, -1, 2, -1, 1], dtype=torch.int32)
    if rounding == "online_bf16":
        topk[:, 64:68] = torch.tensor([4, 2, 0, 1], dtype=torch.int32)
    reference = TorchEvaluator(DictWeightResolver({})).run(graph, {"query": query, "topk": topk, "state": state})
    fields = tuple(getattr(state, name) for name, _ in config.ref_type.fields)
    _run_ascend_package(tmp_path, graph, (query, topk, *fields), reference)


@pytest.mark.gpu
def test_ascend_qsa_ranking_matches_reference(tmp_path):
    import torch

    from flagmega import ir
    from flagmega.evaluator import DictWeightResolver, TorchEvaluator, create_paged_attention_state
    from flagmega.ir.ops.nn.attention._paged_attention_state import PagedAttentionStateConfig

    config = PagedAttentionStateConfig(1, 1, 32, block_size=32, num_blocks=2, cache_dtype=ir.DType.BFLOAT16)

    class Indexer(ir.Module):
        def forward(self):
            query = self.input("query", ir.tensor_type("bfloat16", (1, 2, 32)), id="query")
            state = self.input("state", config.ref_type, id="state")
            norm = self.input("norm", ir.tensor_type("bfloat16", (32,)), id="norm")
            layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), 0)
            result = ir.F.nn.qsa_indexer(query, state, layer, norm, compress_ratio=4, token_budget=8,
                                         rotary_dim=16, theta=1e7, epsilon=1e-6)
            self.function("main", (query, state, norm), (result,))

    graph = Indexer(dialect="high_level", stage="imported", entry="main").build()
    generator = torch.Generator().manual_seed(701)
    state = create_paged_attention_state(config)
    state.kv_caches.normal_(generator=generator)
    state.slot_mapping.fill_(14)
    query = torch.randn((1, 2, 32), generator=generator).bfloat16()
    norm = torch.randn(32, generator=generator).bfloat16() / 4
    reference = TorchEvaluator(DictWeightResolver({})).run(graph, {"query": query, "state": state, "norm": norm})
    fields = tuple(getattr(state, name) for name, _ in config.ref_type.fields)
    _run_ascend_package(tmp_path, graph, (query, *fields, norm), reference)


@pytest.mark.gpu
@pytest.mark.parametrize("op", ["nn.sparse_experts_gate_up", "nn.sparse_experts_down"])
def test_ascend_dense_sparse_experts(tmp_path, op):
    import torch

    from flagmega import ir
    from flagmega.evaluator import DictWeightResolver, TorchEvaluator
    from tests.codegen.triton.kernels.sparse_experts.helpers import stage_module

    graph = stage_module(ir.get_definition(op), tokens=1, dtype="float32", hidden=64, intermediate=32)
    generator = torch.Generator().manual_seed(1793)
    values = {}
    for name in graph.function_map[graph.entry].parameters:
        tensor = graph.node_map[name].type
        shape = tuple(dim.fixed_value for dim in tensor.shape)
        if name == "router_expert_ids":
            values[name] = torch.arange(3, dtype=torch.int32).reshape(shape)
        elif name.endswith("_scale"):
            values[name] = torch.full(shape, 0.5)
        else:
            values[name] = torch.randn(shape, generator=generator) / 8
    expected = TorchEvaluator(DictWeightResolver({})).run(graph, values)
    _run_ascend_package(tmp_path, graph, tuple(values.values()), expected, placement=ir.Placement((1,), "b", "b"))


@pytest.mark.gpu
@pytest.mark.parametrize("has_nan", [False, True])
def test_ascend_greedy_sample_matches_reference(tmp_path, has_nan):
    import torch

    from flagmega import ir
    from tests.ir.ops.primitive_helpers import primitive_module

    shape = (1, 248320)
    graph = primitive_module(ir.get_definition("nn.greedy_sample"), (ir.tensor_type("float32", shape),))
    logits = torch.randn(shape, generator=torch.Generator().manual_seed(73))
    logits[0, 1097] = 10.0
    logits[0, -1] = 10.0
    if has_nan:
        logits[0, 2000] = float("inf")
        logits[0, 3000] = float("nan")
        logits[0, 4000] = float("nan")
    _run_ascend_package(tmp_path, graph, (logits,), (logits.argmax(-1).int(),))


@pytest.mark.gpu
@pytest.mark.parametrize("encoding", ["Q4_0", "Q8_0"])
def test_ascend_small_block_projection_masks_row_and_block_tails(tmp_path, encoding):
    import torch

    from flagmega import ir
    from flagmega.ir.ops.math._quantized import BLOCK_BYTES, decode_native_rows
    from tests.ir.ops.primitive_helpers import primitive_module

    n, k = 65, 96
    generator = torch.Generator().manual_seed(42)
    activation = torch.randn((1, k), generator=generator)
    packed = torch.randint(0, 256, (n, k // 32, BLOCK_BYTES[encoding]), dtype=torch.uint8, generator=generator)
    scales = torch.randn((n, k // 32), generator=generator).half() / 32
    packed[..., :2] = scales[..., None].view(torch.uint8)
    packed = packed.flatten(1)
    reference = activation @ decode_native_rows(packed, encoding, logical_k=k).T
    scale = torch.ones((n, k // 32))
    graph = primitive_module(
        ir.get_definition("math.block_scaled_matmul"),
        tuple(ir.tensor_type(dtype, tensor.shape)
              for dtype, tensor in zip(("float32", "uint8", "float32"), (activation, packed, scale), strict=True)),
        weight_encoding=encoding, weight_block_n=1, weight_block_k=32, output_data_type="float32",
    )
    _run_ascend_package(tmp_path, graph, (activation, packed, scale), (reference,))


def test_ascend_packed_embedding_partitions_wide_byte_rows(tmp_path):
    import json

    from flagmega import ir
    from flagmega.artifacts import write_artifact

    class Embedding(ir.Module):
        def forward(self):
            ids = self.input("ids", ir.tensor_type("int32", (1,)))
            table = self.input("table", ir.tensor_type("uint8", (3, 32771)))
            output = ir.F.nn.embedding(ids, table)
            self.function("main", (ids, table), (output,))

    graph = Embedding(dialect="high_level", stage="imported", entry="main").build()
    module = Compiler(CompileOptions(target="ascend-910")).compile(graph).module
    artifact = write_artifact(module, tmp_path / "artifact", target="ascend-910", emit_executable=True)
    kernels = json.loads((artifact / "artifact.json").read_text())["codegen"]["kernels"]
    assert len(kernels) == 1
    assert kernels[0]["grid"] == [5, 1, 1]
