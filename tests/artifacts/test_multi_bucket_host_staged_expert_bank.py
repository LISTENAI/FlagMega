# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch

from flagmega import ir
from flagmega.artifacts import verify_artifact
from flagmega.errors import ArtifactError
from flagmega.importer.models.qwen4_moe.importer import Qwen4MoeImporter
from flagmega.ir.bufferization.memory_pool import NVFP4ExpertLayout, nvfp4_bank
from flagmega.runtime import load
from flagmega.runtime.memory import host_staging
from flagmega.runtime.programs.multi_bucket_runtime import HostStagedMultiBucketRuntime
from tests.importer.test_qwen4_modelopt import fp8_ple, modelopt_checkpoint
from tests.runtime.test_dynamic_shape_triton_e2e import cli


def test_batched_ngram_rows_match_decode_across_chunks():
    config = {
        "eos": 7,
        "multipliers": (2**63 - 1, -0x58110AAE76BFE88B, 5),
        "sizes": (17, 23, 31, 37),
        "offsets": (0, 17, 40, 71),
        "heads_per_ngram": 2,
    }
    context = [5, 7]
    tokens = [6, 1, 7, 2, 3, 4, 7, 7, 5]
    expected = []
    history = context[:]
    for token in tokens:
        expected.append(host_staging.ngram_rows(token, history, **config))
        history = [*history[1:], token]

    first = host_staging.ngram_rows_batch(torch.tensor(tokens[:4]), context, **config)
    second = host_staging.ngram_rows_batch(torch.tensor(tokens[4:]), tokens[2:4], **config)
    assert torch.cat((first, second)).tolist() == expected


BUCKETS = {
    "schema": "flagmega.shape-bucket/v2", "enable": True,
    "variables": {"tokens": {"min": 1, "max": 2048}},
    "buckets": [
        {"id": "decode", "ranges": {"tokens": [1, 1]}, "execution_mode": "cuda_graph"},
        {"id": "prefill", "ranges": {"tokens": [2, 2048]}, "execution_mode": "eager_dynamic"},
    ],
}


class MiniHostStagedModel(ir.Module):
    def __init__(self, importer, bank, metadata):
        super().__init__(dialect="high_level", stage="imported", entry="main", metadata=metadata)
        self.importer = importer
        self.bank = bank

    def forward(self):
        importer = self.importer
        t = ir.DimVar("tokens", 1, 2048)
        ids = self.input("input_ids", ir.tensor_type("int32", (t,)), id="input_ids")
        gdn = self.input("gdn", importer.gdn_config.ref_type)
        paged = self.input("paged", importer.paged_config.ref_type)
        index = self.input("index", importer.index_config.ref_type)
        rows = self.input("ple_rows_0", ir.tensor_type("bfloat16", (t, 4)))
        history = self.input("ple_history_0", ir.tensor_type("float32", (1, 4)))
        embedding = self.input("token_embedding_row", ir.tensor_type("bfloat16", (t, 256)),
                               id="token_embedding_row")
        roots = tuple(self.input(name, ir.tensor_type(root.dtype, root.shape), id=name)
                      for name, root in self.bank.roots.items() if name != "stage_base")
        weight = self.weight("head", ir.tensor_type("bfloat16", (256, 256)), key="lm_head.weight",
                             source="checkpoint")
        f = ir.F
        route_column = f.tensors.reshape(ids, (t, 1))
        route_ids = f.tensors.concat(route_column, route_column, axis=1)
        scores = f.nn.softmax(f.tensors.cast(route_ids, "float32"), axis=1)
        hidden = f.tensors.cast(embedding, "float32")
        routed = f.nn.routed_experts_nvfp4_grouped(
            *roots, route_ids, scores, hidden, layer_id=0, intermediate_dim=128,
        )
        first = self.weight("first", ir.tensor_type("int32", (1,)), key="first", source="checkpoint")
        last_fixture_row = f.tensors.cast(f.tensors.gather(routed, first, axis=0), "bfloat16")
        logits = f.math.matmul(last_fixture_row, weight, transpose_b=True, output_data_type="float32")
        token = f.nn.greedy_sample(logits)
        updates = f.tensors.cast(f.tensors.gather(rows, first, axis=0), "float32")
        updated_history = f.math.add(history, updates)
        self.function("main", (ids, gdn, paged, index, rows, history, embedding, *roots),
                      (logits, token, gdn, paged, index, updated_history))


def enlarge_mini_experts(checkpoint):
    from safetensors.torch import load_file, save_file

    config_path = checkpoint / "config.json"
    config = json.loads(config_path.read_text())
    config["text_config"]["moe_intermediate_size"] = 128
    config_path.write_text(json.dumps(config))
    source_path = checkpoint / "model.safetensors"
    weights = load_file(source_path)
    weights["first"] = torch.zeros(1, dtype=torch.int32)
    for name, value in weights.items():
        if ".mlp.experts." in name and value.ndim == 2:
            shape = (1, 4) if ".down_proj." in name else (4, 1)
            weights[name] = value.view(torch.uint8).repeat(*shape).view(value.dtype)
    save_file(weights, source_path)


@pytest.fixture
def artifact(modelopt_checkpoint, monkeypatch, tmp_path):
    monkeypatch.setenv("FLAGMEGA_QWEN4_PACK_DENSE_INT8", "1")
    enlarge_mini_experts(modelopt_checkpoint)
    importer = Qwen4MoeImporter(modelopt_checkpoint)
    original = importer.import_module()
    bank = nvfp4_bank(NVFP4ExpertLayout(2, 3, 2, 256, 128, 1))
    metadata = {key: original.metadata[key] for key in (
        "model_prefix", "host_staging_tables", "host_token_embedding", "ple_layer_ids",
    )}
    metadata.update(shape_bucket=BUCKETS, expert_bank=bank.to_data())
    module = MiniHostStagedModel(importer, bank, metadata).build()
    source = ir.emit_module(module, tmp_path / "imported.py")
    cli("verify", source, "--expect-stage", "imported", "--expect-dialect", "high_level")
    output = tmp_path / "artifact"
    cli("compile", "--input", source, "--checkpoint", modelopt_checkpoint, "--target", "nvidia-sm120",
        "--emit-executable", "--output", output)
    cli("artifact", "verify", output)
    return output


def test_shared_host_and_expert_assets(artifact):
    manifest, _ = verify_artifact(artifact)
    assert manifest["schema"] == "flagmega.artifact/v3"
    assert list(artifact.rglob("rdata.bin")) == [artifact / "assets/rdata.bin"]
    assert list(artifact.rglob("expert-bank")) == [artifact / "assets/expert-bank"]
    assert list(artifact.rglob("host_tables")) == [artifact / "assets/host_tables"]
    assert all("expert_bank" not in bucket and "host_staging" not in bucket for bucket in manifest["buckets"])
    with load(artifact) as runtime:
        assert isinstance(runtime, HostStagedMultiBucketRuntime)
        assert runtime.max_prefill_tokens == 2048
        assert runtime.select_bucket({"tokens": 1}) == "decode"
        assert runtime.select_bucket({"tokens": 2}) == "prefill"
    section = manifest["host_staging"]["sources"][0]
    path = artifact / section["path"]
    path.chmod(0o644)
    raw = path.read_bytes()
    path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
    with pytest.raises(ArtifactError, match="hash mismatch"):
        verify_artifact(artifact)


@pytest.mark.gpu
def test_prefill_then_decode_handoff(artifact):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120")
    with load(artifact, device="cuda:0") as runtime:
        state = runtime.create_state()
        logits, token = runtime.create_outputs()
        histories = tuple(row.data_ptr() for row in state.history)
        runtime.prefill_into(logits, token, [1, 0, 2, 1], state)
        assert state.length == 4
        assert state.context == [2, 1]
        assert histories == tuple(row.data_ptr() for row in state.history)
        assert runtime.last_bucket_id == "prefill"
        runtime.run_into(logits, token, torch.tensor([0], dtype=torch.int32, device="cuda"), state)
        assert state.length == 5
        assert state.context == [1, 0]
        assert runtime.last_bucket_id == "decode"
        assert logits.isfinite().all()

