# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch

from flagmega.errors import ImporterError
from flagmega.importer.core.checkpoint import DirectoryCheckpoint
from flagmega.importer.models.qwen3.platforms.listenai.nebula.w4a16 import (
    LISTENAI_W4A16_ENCODING,
    ListenAIW4A16Checkpoint,
    pack_w4a16_components,
)
from flagmega.importer.models.qwen3.importer import Qwen3ModelImporter
from flagmega.ir import DType


def _write_checkpoint(root):
    from safetensors.torch import save_file

    (root / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}),
        encoding="utf-8",
    )
    qweight = torch.arange(64 * 64, dtype=torch.int16).reshape(64, 64).remainder(16).sub(8).to(torch.int8)
    l1_code = torch.tensor([[5 if (i + j) % 2 == 0 else 10 for j in range(64)] for i in range(2)], dtype=torch.uint8)
    l2_scale = torch.linspace(0.5, 1.5, 64, dtype=torch.float16).reshape(1, 64)
    save_file(
        {"model.layers.0.self_attn.q_proj.qweight": qweight,
         "model.layers.0.self_attn.q_proj.l1_code": l1_code,
         "model.layers.0.self_attn.q_proj.l2_scale": l2_scale},
        str(root / "quant-00001-of-00001.safetensors"),
    )
    save_file(
        {"model.layers.0.input_layernorm.weight": torch.ones(64, dtype=torch.float16)},
        str(root / "model-00001-of-00001.safetensors"),
    )
    (root / "manifest.json").write_text(json.dumps({
        "schema_version": "1.0",
        "platform": "l-quant",
        "chip": "nebula",
        "weight_dtype": "int4",
        "activation_dtype": "fp16",
        "group_size": 32,
        "tensors": {
            "model.layers.0.self_attn.q_proj.weight": {
                "shape": [64, 64], "weight_dtype": "i4", "group_size": 32,
                "l1_dtype": "ue4m0", "l2": True, "activation_dtype": "f16",
            },
        },
    }), encoding="utf-8")
    (root / "nebula_quant_config.json").write_text(json.dumps({"rules": []}), encoding="utf-8")


def test_generic_reader_still_rejects_i8_container(tmp_path):
    _write_checkpoint(tmp_path)
    with pytest.raises(ImporterError, match="unsupported safetensors dtype 'I8'"):
        DirectoryCheckpoint(tmp_path)


def test_listenai_reader_aliases_manifest_and_preserves_physical_components(tmp_path):
    _write_checkpoint(tmp_path)
    checkpoint = ListenAIW4A16Checkpoint(tmp_path)
    logical = "model.layers.0.self_attn.q_proj.weight"
    layout = checkpoint.layout(logical)
    info = checkpoint.tensor_info(logical)
    assert layout.shape == (64, 64)
    assert info.dtype.value == "float16"
    assert info.quant_type == LISTENAI_W4A16_ENCODING
    assert info.physical_shape == (64, 64)
    assert checkpoint.load_tensor(layout.qweight_key).dtype == torch.int8
    assert checkpoint.load_tensor(layout.l1_code_key).dtype == torch.uint8
    assert checkpoint.load_tensor(layout.l2_scale_key).dtype == torch.float16


def test_listenai_packer_matches_nebula_buffer_sizes_and_per_oc_identity(tmp_path):
    _write_checkpoint(tmp_path)
    checkpoint = ListenAIW4A16Checkpoint(tmp_path)
    layout = checkpoint.layout("model.layers.0.self_attn.q_proj.weight")
    rhs, groups, per_oc = pack_w4a16_components(
        checkpoint.load_tensor(layout.qweight_key),
        checkpoint.load_tensor(layout.l1_code_key),
        checkpoint.load_tensor(layout.l2_scale_key),
        group_size=layout.group_size,
    )
    assert len(rhs) == 64 * 64 // 2
    assert len(groups) == 64 * 2 // 2
    assert len(per_oc) == 64 * 16
    # The first record is the identity post-process with the source FP16 scale.
    assert per_oc[4] == 0
    assert per_oc[12:16] == b"\0\0\0\0"


def test_qwen_importer_refuses_to_treat_w4a16_as_dense_fp16(tmp_path):
    _write_checkpoint(tmp_path)
    importer = object.__new__(Qwen3ModelImporter)
    importer.checkpoint = ListenAIW4A16Checkpoint(tmp_path)
    with pytest.raises(ImporterError, match="Native dot_quant projection wiring is required"):
        importer._require_tensor("model.layers.0.self_attn.q_proj.weight", (64, 64), DType.FLOAT16)
