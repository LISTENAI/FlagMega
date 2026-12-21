# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from flagmega import ir
from flagmega.importer.models.qwen4_moe.decoder import nvfp4_route_apply, nvfp4_route_plan
from flagmega.importer.models.qwen4_moe.importer import Qwen4MoeImporter
from flagmega.ir.bufferization.memory_pool import NVFP4ExpertLayout, nvfp4_bank
from flagmega.passes.core.shape_bucket import refine_shape_bucket
from tests.artifacts.test_multi_bucket_host_staged_expert_bank import BUCKETS, enlarge_mini_experts
from tests.importer.test_qwen4_modelopt import fp8_ple, modelopt_checkpoint  # noqa: F401


class Qwen4RoutedBlock(ir.Module):
    def __init__(self, tokens):
        super().__init__(dialect="high_level", stage="imported", entry="main",
                         metadata={"shape_bucket": BUCKETS} if isinstance(tokens, ir.DimVar) else {})
        self.tokens = tokens

    def forward(self):
        bank = nvfp4_bank(NVFP4ExpertLayout(1, 3, 2, 256, 128, 1))
        roots = {name: self.input(name, ir.tensor_type(root.dtype, root.shape), id=name)
                 for name, root in bank.roots.items() if name != "stage_base"}
        hidden = self.input("hidden", ir.tensor_type("float32", (self.tokens, 256)), id="hidden")
        router = self.input("router", ir.tensor_type("float32", (3, 256)), id="router")
        config = SimpleNamespace(num_experts_per_tok=2)
        plan = nvfp4_route_plan(hidden, router, config, bank, roots, 0)
        result = nvfp4_route_apply(hidden, plan, bank.nvfp4, 0)
        self.function("main", (hidden, router, *roots.values()), (result,))


def test_qwen4_batched_route_shapes_refine():
    module = ir.verify_module(Qwen4RoutedBlock(ir.DimVar("tokens", 1, 2048)).build())
    for bucket, expected in (("decode", ir.DimConst(1)), ("prefill", ir.DimVar("tokens", 2, 2048))):
        refined = ir.verify_module(refine_shape_bucket(module, bucket=bucket))
        projection = refined.node_map[refined.function_map["main"].outputs[0]]
        assert projection.type.shape == (expected, ir.DimConst(256))
        assert projection.op == ("nn.routed_experts_combine" if bucket == "decode"
                                 else "nn.routed_experts_nvfp4_grouped")


def test_qwen4_static_route_keeps_decode_program():
    module = ir.verify_module(Qwen4RoutedBlock(1).build())
    stages = [node.op for node in module.nodes if node.op.startswith("nn.routed_experts_")]
    assert stages == [
        "nn.routed_experts_gather", "nn.routed_experts_nvfp4_gate_up",
        "nn.routed_experts_nvfp4_down", "nn.routed_experts_combine",
    ]


@pytest.mark.usefixtures("fp8_ple")
def test_qwen4_default_import_retains_batch_one(modelopt_checkpoint, monkeypatch):  # noqa: F811
    monkeypatch.setenv("FLAGMEGA_QWEN4_PACK_DENSE_INT8", "1")
    module = Qwen4MoeImporter(modelopt_checkpoint).import_module()
    assert "shape_bucket" not in module.metadata
    for name in ("input_ids", "ple_rows_0", "token_embedding_row"):
        assert module.node_map[name].type.shape[0] == ir.DimConst(1)
    assert "nn.routed_experts_nvfp4_grouped" not in {node.op for node in module.nodes}


@pytest.mark.parametrize("opt_in", ["env", "parameter", "buckets"])
def test_qwen4_dual_bucket_import(modelopt_checkpoint, monkeypatch, opt_in):  # noqa: F811
    from flagmega.importer.core.model import import_model
    from flagmega.importer.models.qwen4_moe.importer import QWEN4_BUCKETS

    enlarge_mini_experts(modelopt_checkpoint)
    if opt_in == "env":
        monkeypatch.setenv("FLAGMEGA_QWEN4_ENABLE_PREFILL", "1")
        source = import_model(str(modelopt_checkpoint))
    elif opt_in == "parameter":
        source = Qwen4MoeImporter(modelopt_checkpoint, enable_prefill=True).import_module()
    else:
        source = import_model(str(modelopt_checkpoint), buckets=QWEN4_BUCKETS)
    for name in ("input_ids", "ple_rows_0", "token_embedding_row"):
        assert source.node_map[name].type.shape[0] == ir.DimVar("tokens", 1, 2048)
    buckets = source.metadata["shape_bucket"]["buckets"]
    assert [bucket["execution_mode"] for bucket in buckets] == ["cuda_graph", "eager_dynamic"]
    assert [tuple(bucket["ranges"]["tokens"]) for bucket in buckets] == [(1, 1), (2, 2048)]
    decode = ir.verify_module(refine_shape_bucket(source, bucket="decode"))
    prefill = ir.verify_module(refine_shape_bucket(source, bucket="prefill"))
    assert decode.node_map["input_ids"].type.shape[0] == ir.DimConst(1)
    assert prefill.node_map["input_ids"].type.shape[0] == ir.DimVar("tokens", 2, 2048)
    last_streams = prefill.node_map["last_streams"]
    assert last_streams.op == "tensors.slice"
    assert "last_streams" not in decode.node_map
    assert decode.node_map[last_streams.inputs[0]].type == last_streams.type
    for key in ("expert_bank", "host_staging_tables", "host_token_embedding"):
        assert decode.metadata[key] == prefill.metadata[key]
    assert "nn.routed_experts_nvfp4_grouped" not in {node.op for node in decode.nodes}
    assert "nn.routed_experts_nvfp4_grouped" in {node.op for node in prefill.nodes}
