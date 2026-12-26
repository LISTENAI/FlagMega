# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile and verify both Qwen4 buckets on a CPU-only host."""

import json
import re
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from flagmega.importer.models.qwen4_moe.config import Qwen4MoeConfig
from tests.artifacts.test_multi_bucket_host_staged_expert_bank import enlarge_mini_experts
from tests.importer.test_qwen4_modelopt import PREFIX, fp8_ple, modelopt_checkpoint  # noqa: F401
from tests.runtime.test_dynamic_shape_triton_e2e import cli


@pytest.fixture
def hybrid_checkpoint(modelopt_checkpoint):  # noqa: F811
    root = modelopt_checkpoint
    enlarge_mini_experts(root)
    config_path = root / "config.json"
    config = json.loads(config_path.read_text())
    # Preserve the head geometry required by the native SM120 prefill kernels.
    config["text_config"].update(
        hidden_size=512, num_attention_heads=16, head_dim=256, linear_num_key_heads=16,
        linear_num_value_heads=32, linear_key_head_dim=128, linear_value_head_dim=128,
        indexer_n_heads=4, indexer_head_dim=128, indexer_compress_ratio=4, indexer_budget=2048,
        ple_layer_ids=[2], ple_embed_dim=64, shared_expert_intermediate_size=512,
    )
    config_path.write_text(json.dumps(config))

    quant_path = root / "hf_quant_config.json"
    quant = json.loads(quant_path.read_text())
    layers = quant["quantization"]["quantized_layers"]
    first, second = (f"{PREFIX}layers.{i}." for i in range(2))
    table = "ple.ple_embedding.ngram_embedding"
    layers[second + table] = layers.pop(first + table)
    quant_path.write_text(json.dumps(quant))

    path = root / "model.safetensors"
    weights = load_file(path)
    for name in tuple(weights):
        if name.startswith(first + "ple."):
            value = weights.pop(name)
            if name.startswith(first + table) and name.endswith(".weight"):
                value = value.view(torch.uint8).repeat(1, 16).view(value.dtype)
            weights[second + name.removeprefix(first)] = value

    for name, value in weights.items():
        if ".mlp.experts." in name and value.ndim == 2:
            repeats = (2, 1) if ".down_proj." in name else (1, 2)
            weights[name] = value.view(torch.uint8).repeat(*repeats).view(value.dtype)
    for name in (PREFIX + "embed_tokens.weight", "lm_head.weight"):
        weights[name] = weights[name].repeat(1, 2)

    model = Qwen4MoeConfig.parse(config, modelopt=True)
    generator = torch.Generator().manual_seed(42)
    for prefix, types in (
        (second, model.ple_types()),
        (PREFIX, model.hc_types("hyper_connection_mixer", inject=False)),
        *((f"{PREFIX}layers.{i}.", model.weight_types(kind)) for i, kind in enumerate(model.layer_types)),
    ):
        for name, type_ in types.items():
            if not name.startswith("mlp.experts."):
                shape = tuple(dim.fixed_value for dim in type_.shape)
                weights[prefix + name] = (torch.randn(shape, generator=generator) / 32).bfloat16()
    save_file(weights, path)
    return root


def _decode_launches(codegen, tir):
    # Call IDs and kernel hashes can change with the imported graph's numbering.
    families = dict(re.findall(r"T\.Invoke\('([^']+)', @kernel_(\w+)_[0-9a-f]{16},", tir))
    return Counter(
        (tuple(families[call] for call in kernel["calls"]), kernel["program_kind"],
         tuple(kernel["grid"]), kernel["num_warps"])
        for kernel in codegen["kernels"]
    )


def _check_decode_parity(output, manifest, standalone):
    decode = manifest["buckets"][0]
    baseline = json.loads((standalone / "artifact.json").read_text())
    decode_ir = output / decode["ir_path"]
    cli("verify", decode_ir, "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir")
    decode_tir = decode_ir.with_suffix(".script").read_text()
    baseline_tir = (standalone / baseline["final_ir"]).with_suffix(".script").read_text()
    assert len(decode["codegen"]["kernels"]) <= len(baseline["codegen"]["kernels"])
    assert _decode_launches(decode["codegen"], decode_tir) == _decode_launches(baseline["codegen"], baseline_tir)
    for family, count in (
        ("hc_pre_norm", 5), ("hc_pre_down_gate", 5), ("hc_pre_collapse", 5),
        ("hyper_inject", 2), ("gated_residual_inject", 2), ("staged_routing", 2),
    ):
        assert len(re.findall(rf"T\.Invoke\('[^']+', @kernel_{family}_", decode_tir)) == count
    for projection, epilogue in (("down", "gate"), ("up", "q8_epilogue")):
        assert len(re.findall(
            rf"T\.Invoke\('decode_(?:linear|qsa)_(?:attn|mlp)_hc_{projection}',.*\n"
            rf"(?: *T\.Barrier[^\n]*\n)* *T\.Invoke\('[^']+\.{epilogue}',",
            decode_tir,
        )) == 4

    index = json.loads((output / manifest["shared_readonly"]["index"]).read_text())
    assert manifest["shared_readonly"]["nbytes"] == index["nbytes"]
    assert not [entry["buffer"] for entry in index["entries"] if ".bucket" in entry["buffer"]]
    weights = [entry["buffer"] for entry in index["entries"]]
    assert sum(name.endswith("_mlp_gate_weight") for name in weights) == 2
    assert sum(name.endswith("_hyper_connection_hc_norm_weight") for name in weights) == 4


@pytest.mark.full_model
def test_qwen4_dual_bucket_e2e_compile(hybrid_checkpoint, tmp_path, monkeypatch):
    for feature in (
        "ENABLE_PREFILL", "PACK_DENSE_INT8", "HYBRID_Q6K_Q8", "INT8_FP32_STREAMS", "FUSE_INT8_PROJECTIONS",
        "PREACTIVATE_NVFP4", "QSA_BF16_NORMS", "OVERLAP_GATHER", "SCREEN_INT8_HEAD", "BF16_RESIDUALS",
        "INT8_REUSE_ROWS", "SM120_DECODE_TUNING", "PREFILL_BF16_STREAMS",
    ):
        monkeypatch.setenv(f"FLAGMEGA_QWEN4_{feature}", "1")
    profile = tmp_path / "experts.prof"
    ranked = [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)]
    profile.write_bytes(struct.pack("<5I", 1, 2, 3, 6, len(ranked))
                        + b"".join(struct.pack("<HH", *slot) for slot in ranked))
    monkeypatch.setenv("FLAGMEGA_QWEN4_EXPERT_PROFILE", str(profile))
    monkeypatch.setenv("FLAGMEGA_QWEN4_PACKED_EXPERT_COUNT", "4")
    monkeypatch.setenv("FLAGMEGA_QWEN4_WEIGHT_BUDGET_MIB", "15100")
    monkeypatch.setenv("FLAGMEGA_QWEN4_DYNAMIC_EXPERT_SLOTS", "24")
    monkeypatch.setenv("FLAGMEGA_HOST_Q8_CACHE_DIR", str(tmp_path / "host-q8-tables"))
    monkeypatch.delenv("FLAGMEGA_OPT_RDATA_CACHE_DIR", raising=False)
    cache = tmp_path / ".flagmega-rdata-cache"

    output = tmp_path / "artifact"
    cli("compile", "--model", hybrid_checkpoint, "--full-model", "--target", "nvidia-sm120",
        "--topology", "nvidia-rtx5060ti", "--placement", "x=1/b", "--codegen-backend", "triton",
        "--emit-executable", "--output", output, "--rdata-cache-dir", cache)
    cli("artifact", "verify", output)

    manifest = json.loads((output / "artifact.json").read_text())
    assert manifest["schema"] == "flagmega.artifact/v3"
    assert manifest["target"] == "nvidia-sm120"
    assert [(bucket["id"], bucket["ranges"]["tokens"], bucket["execution_mode"]) for bucket in manifest["buckets"]] == [
        ("decode", [1, 1], "cuda_graph"), ("prefill", [2, 2048], "eager_dynamic"),
    ]
    assert manifest["max_workspace_nbytes"] == max(bucket["workspace_nbytes"] for bucket in manifest["buckets"])
    assert manifest["shared_readonly"]["image"] == "assets/rdata.bin"
    bank = manifest["buckets"][0]["metadata"]["expert_bank"]["nvfp4"]
    assert bank["num_layers"] == 2 and bank["resident_ids"] == [[0, 1], [0, 1]]
    assert manifest["expert_bank"]["roots"]["cold_mapped_base"]["file_nbytes"] > 0
    staging = manifest["host_staging"]
    assert staging["token_embedding"]["encoding"] == "q8_0"
    assert [table["encoding"] for table in staging["tables"]] == ["q8_0"]
    assert manifest["buckets"][0]["metadata"]["ple_layer_ids"] == [2]
    templates = {(spec["kernel"], spec["variant"])
                 for spec in manifest["buckets"][1]["codegen"]["kernel_template_specs"]}
    assert {
        ("gdn_convolution", "sm120_prefill"),
        ("gdn_recurrent", "sm120_chunked_wy"),
        ("qsa_indexer", "sm120_prefill"),
        ("dsa_paged_attention", "sm120_paged_flash"),
        ("block_fp8", "prefill_mma"),
        ("block_fp8", "hc8_mma"),
        ("hc_pre_norm", "local"),
        ("hc_pre_down_gate", "local"),
        ("hc_pre_collapse", "sm120_hc8_up_collapse"),
        ("gated_residual_inject", "local"),
        ("fp32_router_logits", "mma"),
        ("routed_experts_nvfp4_grouped", "grouped_mma"),
        ("ple_short_conv", "prefill"),
        ("ple_grouped_gate", "prefill"),
    } <= templates
    assert ("ple_gated_norm", "prefill") not in templates
    assert ("dense_matmul", "gemv") not in templates
    cli("verify", output / "buckets/prefill/ir/final.py", "--expect-stage", "bufferized_tir",
        "--expect-dialect", "bufferized_tir")
    prefill = manifest["buckets"][1]
    source = (output / prefill["codegen"]["source"]).read_text()
    for bucket, dtype in ((prefill, "bfloat16"), (manifest["buckets"][0], "float32")):
        checkpoint = (output / bucket["ir_path"]).read_text()
        for fn in ("decode_linear", "decode_qsa"):
            assert re.search(
                rf"'dtype': '{dtype}',\s*'field': None,\s*'function': '{fn}',\s*"
                rf"'group_count': None,\s*'group_index': None,\s*'id': '{fn}_streams'",
                checkpoint,
            )
    prefill_ir = (output / prefill["ir_path"]).read_text()
    assert "layer_1_ple_injected.stream_bfloat16" not in prefill_ir
    assert {(int(phase), int(layer)) for phase, layer in
            re.findall(r"\.flagmega_cold_stage = \((\d+), (\d+),", source)} == {
        (phase, layer) for phase in (1, 4, 5, 6) for layer in range(2)
    }
    assert "MODE=1, ColdStaging=_fm_stage_weights" in source
    assert "MODE=2, ColdStaging=_fm_stage_weights" in source
    assert "quantize_expert_rows(" in source
    assert not re.search(r"(?m)^(?![ \t]*def\b).*\bcombine_routes\(", source)
    tir = (output / "buckets/prefill/ir/final.script").read_text()
    assert len(re.findall(r"T\.Invoke\('[^']+', @kernel_gated_residual_inject_", tir)) == 2
    decode = manifest["buckets"][0]
    assert "flagmega_cold_stage" not in (output / decode["codegen"]["source"]).read_text()
    standalone = tmp_path / "standalone"
    with monkeypatch.context() as env:
        env.setenv("FLAGMEGA_QWEN4_ENABLE_PREFILL", "0")
        cli("compile", "--model", hybrid_checkpoint, "--full-model", "--target", "nvidia-sm120",
            "--topology", "nvidia-rtx5060ti", "--placement", "x=1/b", "--codegen-backend", "triton",
            "--emit-executable", "--output", standalone, "--no-rdata-cache")
    cli("artifact", "verify", standalone)
    _check_decode_parity(output, manifest, standalone)
    cli("artifact", "refresh-codegen", output, "--target", "nvidia-sm120", "--codegen-backend", "triton")
    cli("artifact", "verify", output)
    refreshed = json.loads((output / "artifact.json").read_text())
    assert refreshed["expert_bank"] == manifest["expert_bank"]
    assert refreshed["shared_readonly"] == manifest["shared_readonly"]
    assert [bucket["semantic_hash"] for bucket in refreshed["buckets"]] == [
        bucket["semantic_hash"] for bucket in manifest["buckets"]
    ]
    assert refreshed["buckets"][0]["codegen"] == decode["codegen"]
    tir = (output / "buckets/prefill/ir/final.script").read_text()
    hc8_calls = dict(re.findall(
        r"T\.Invoke\('(decode_(?:linear|qsa)_(?:attn|mlp)_hc_down(?:\.packed)?)', @(kernel_[^, ]+)", tir,
    ))
    assert len(hc8_calls) == 4
    assert all(callee.startswith("kernel_block_fp8_hc8_mma_") for callee in hc8_calls.values())
    assert "MicroKernel: 'tir.block_fp8.sm120_q6_k_mma'" in tir
    assert "@kernel_dense_matmul_gemv_" not in tir
    dynamic_calls = set(hc8_calls)
    for op in ("hc_pre_norm", "hc_pre_down_gate", "hc_pre_collapse", "gated_residual_inject", "fp32_router_logits",
               "staged_routing", "ple_short_conv", "ple_grouped_gate"):
        calls = set(re.findall(rf"T\.Invoke\('([^']+)', @kernel_{op}_", tir))
        assert calls, op
        dynamic_calls.update(calls)
    assert "@kernel_ple_gated_norm_" not in tir
    assert "SPLIT_RANGES=((0, 8192), (8192, 12288), )" in source
    for call in ("n36", "n37"):
        assert re.search(rf"T\.GetItem\([^\n]+name='{call}'", tir)
        assert f"T.Invoke('{call}', @kernel_slice_local_" not in tir
    dynamic_calls.add("decode_linear_qkvz")
    grids = {}
    for kernel in manifest["buckets"][1]["codegen"]["kernels"]:
        if kernel.get("dynamic_grid_expressions"):
            for call in kernel["calls"]:
                grids[call] = kernel["grid"]
    assert dynamic_calls <= grids.keys()
    assert all(grids[call][0] > 1 for call in dynamic_calls)
    assert not re.search(r'^T\.KernelDef\("kernel_block_fp8_simt_[^"]+"[^\n]*\[tokens,', tir, re.MULTILINE)

    script = (Path(__file__).resolve().parents[2] / "examples" / "04-qwen4-35b-a3b"
              / "nvidia-rtx5060ti-nvfp4" / "compile.py")
    reused = tmp_path / "reuse" / "artifact"
    [cache_receipt] = cache.glob("*/cache.json")
    original_receipt = cache_receipt.stat().st_mtime_ns
    command = [
        sys.executable, str(script), "--checkpoint", str(hybrid_checkpoint), "--expert-profile", str(profile),
        "--enable-prefill", "--reuse-expert-bank-from", str(output), "--output", str(reused),
    ]
    monkeypatch.delenv("FLAGMEGA_QWEN4_ENABLE_PREFILL")
    monkeypatch.delenv("FLAGMEGA_HOST_Q8_CACHE_DIR")
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, f"{command}\n{result.stdout}\n{result.stderr}"
    reused_manifest = json.loads((reused / "artifact.json").read_text())
    assert reused_manifest["shared_readonly"] == manifest["shared_readonly"]
    assert list(cache.glob("*/cache.json")) == [cache_receipt]
    assert cache_receipt.stat().st_mtime_ns == original_receipt
    for section in manifest["sections"]:
        if section["path"].startswith(("assets/expert-bank/", "assets/sources/", "assets/host_tables/")):
            assert (output / section["path"]).samefile(reused / section["path"])


@pytest.mark.full_model
def test_qwen4_longctx_int8_pooled_union_e2e(hybrid_checkpoint, tmp_path, monkeypatch):
    for feature in (
        "ENABLE_PREFILL", "PACK_DENSE_INT8", "HYBRID_Q6K_Q8", "INT8_FP32_STREAMS", "FUSE_INT8_PROJECTIONS",
        "PREACTIVATE_NVFP4", "QSA_BF16_NORMS", "OVERLAP_GATHER", "SCREEN_INT8_HEAD", "BF16_RESIDUALS",
        "INT8_REUSE_ROWS", "SM120_DECODE_TUNING",
    ):
        monkeypatch.setenv(f"FLAGMEGA_QWEN4_{feature}", "1")
    profile = tmp_path / "experts.prof"
    ranked = [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)]
    profile.write_bytes(struct.pack("<5I", 1, 2, 3, 6, len(ranked))
                        + b"".join(struct.pack("<HH", *slot) for slot in ranked))
    monkeypatch.setenv("FLAGMEGA_QWEN4_EXPERT_PROFILE", str(profile))
    monkeypatch.setenv("FLAGMEGA_QWEN4_PACKED_EXPERT_COUNT", "4")
    monkeypatch.setenv("FLAGMEGA_QWEN4_WEIGHT_BUDGET_MIB", "15100")
    monkeypatch.setenv("FLAGMEGA_QWEN4_DYNAMIC_EXPERT_SLOTS", "24")
    monkeypatch.setenv("FLAGMEGA_QWEN4_KV_QUANT", "int8_g64")
    monkeypatch.setenv("FLAGMEGA_QWEN4_MAX_CONTEXT", "8192")
    monkeypatch.setenv("FLAGMEGA_QWEN4_PREFILL_MAX_TOKENS", "2048")
    monkeypatch.setenv("FLAGMEGA_HOST_Q8_CACHE_DIR", str(tmp_path / "host-q8-tables"))
    monkeypatch.delenv("FLAGMEGA_OPT_RDATA_CACHE_DIR", raising=False)

    output = tmp_path / "longctx-artifact"
    cli("compile", "--model", hybrid_checkpoint, "--full-model", "--target", "nvidia-sm120",
        "--topology", "nvidia-rtx5060ti", "--placement", "x=1/b", "--codegen-backend", "triton",
        "--emit-executable", "--output", output, "--rdata-cache-dir", tmp_path / "rdata-cache")
    cli("artifact", "verify", output)

    manifest = json.loads((output / "artifact.json").read_text())
    assert manifest["schema"] == "flagmega.artifact/v3"
    prefill_syms = [k["entry_symbol"] for k in manifest["buckets"][1]["codegen"]["kernels"]]
    assert any(sym.endswith("_union") for sym in prefill_syms)
    assert any(sym.endswith("_commit") for sym in prefill_syms)
    assert any("_score_0" in sym for sym in prefill_syms)

    if torch.cuda.is_available():
        from flagmega.runtime import load

        rt = load(str(output), device="cuda:0")
        try:
            state = rt.create_state()
            logits, next_tok = rt.create_outputs()
            assert state.paged.kv_caches.shape[0] == 16
            assert state.paged.kv_caches.dtype == torch.uint8
            assert state.index.kv_caches.shape[2] == 1
            for plen in (32, 3072):
                rt.reset_state(state)
                prompt = torch.randint(0, 64, (plen,), dtype=torch.int64)
                rt.prefill_into(logits, next_tok, prompt, state)
                torch.cuda.synchronize()
                assert torch.isfinite(logits).all(), f"Non-finite logits at P={plen}"
                for _ in range(4):
                    step_in = next_tok.clone()
                    rt.run_into(logits, next_tok, step_in, state)
                    torch.cuda.synchronize()
                    assert torch.isfinite(logits).all(), f"Non-finite decode logits after P={plen}"
            assert state.paged.kv_caches.shape[0] >= 13
        finally:
            rt.close()


def test_speculative_shape_buckets_allow_short_prefill_without_changing_small_t(monkeypatch):
    from types import SimpleNamespace

    from flagmega.importer.models.qwen4_moe.importer import Qwen4MoeImporter

    monkeypatch.setenv("FLAGMEGA_QWEN4_PREFILL_SHORT_MAX", "2048")
    options = SimpleNamespace(dflash_verify=True, prefill_max_tokens=16384)
    metadata = Qwen4MoeImporter._build_shape_bucket_metadata(options)
    assert {item["id"]: item["ranges"]["tokens"] for item in metadata["buckets"]} == {
        "small_t": [1, 16], "prefill_short": [17, 2048], "prefill": [2049, 16384],
    }
    assert metadata["buckets"][0]["role"] == "speculative_verify"
    assert metadata["buckets"][0]["execution_mode"] == "cuda_graph"


@pytest.mark.parametrize("ple_boundary", [False, True])
def test_speculative_prefill_reuses_one_mlp_with_indexed_layers(
    hybrid_checkpoint, monkeypatch, tmp_path, ple_boundary,
):
    from flagmega.importer.models.qwen4_moe.importer import Qwen4MoeImporter, _Qwen4MoeGraph
    from flagmega.ir import emit_module, load_module, verify_module
    from flagmega.ir.core.graph_walk import function_nodes
    from flagmega.passes.core.shape_bucket import refine_shape_bucket

    for feature in ("HYBRID_Q6K_Q8", "PACK_DENSE_INT8", "INT8_FP32_STREAMS", "PREACTIVATE_NVFP4"):
        monkeypatch.setenv(f"FLAGMEGA_QWEN4_{feature}", "1")
    monkeypatch.delenv("FLAGMEGA_QWEN4_PREFILL_SHORT_MAX", raising=False)
    importer = Qwen4MoeImporter(hybrid_checkpoint, enable_prefill=True)
    # The tiny checkpoint exercises the graph independently of the
    # production-only architecture and checkpoint size checks.
    importer.dflash_verify = True
    importer.dflash_taps = importer.layers
    if not ple_boundary:
        importer.ple_layers = ()
    original_head = _Qwen4MoeGraph._decode_head

    def small_fixture_head(graph, *args, **kwargs):
        graph._screen_head = False
        return original_head(graph, *args, **kwargs)

    monkeypatch.setattr(_Qwen4MoeGraph, "_decode_head", small_fixture_head)
    imported = importer.import_module()
    assert {item["id"]: tuple(item["ranges"]["tokens"])
            for item in imported.metadata["shape_bucket"]["buckets"]} == {
        "small_t": (1, 16), "prefill": (17, importer.prefill_max_tokens),
    }
    checkpoint = emit_module(imported, tmp_path / "spec-imported.py")
    cli("verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
    for bucket in ("prefill", "small_t"):
        module = verify_module(refine_shape_bucket(imported, bucket=bucket))
        assert not any(node.op == "nn.routed_experts_gather" for node in module.nodes)
        mlp = module.function_map["mlp_layer"]
        assert mlp.attrs["reusable"]
        assert len(mlp.outputs) == 1
        assert "mlp_layer_streams" not in mlp.parameters
        assert "mlp_layer_injection" not in mlp.parameters
        routed, = [n for n in function_nodes(module, mlp) if n.op == "nn.routed_experts_nvfp4_grouped"]
        assert routed.inputs[-1] == mlp.parameters[0]
        calls = [n for n in function_nodes(module, module.function_map["main"])
                 if n.op == "builtin.call" and n.attrs["callee"] == mlp.name]
        assert [module.node_map[node.inputs[0]].attrs["value"] for node in calls] == [0, 1]

        output = tmp_path / f"spec-{bucket}"
        cli("compile", "--input", checkpoint, "--bucket", bucket, "--target", "nvidia-sm120",
            "--placement", "x=1/b", "--stop-after", "fuse-shared-expert-and-inject", "--output", output)
        boundary = output / "ir" / "final.py"
        cli("verify", boundary, "--expect-stage", "shared_expert_and_inject_fused", "--expect-dialect", "high_level")
        fused = load_module(boundary)
        mlp_ops = function_nodes(fused, fused.function_map["mlp_layer"])
        epilogue, = (node for node in mlp_ops if node.op == "nn.gated_residual_inject")
        routed, = (node for node in mlp_ops if node.op == "nn.routed_experts_nvfp4_grouped")
        assert epilogue.attrs["gate_reduction"] == "precomputed"
        assert fused.node_map[epilogue.inputs[0]].op == fused.node_map[epilogue.inputs[5]].op == "builtin.none"
        deferred = [fn for fn in fused.functions if fn.name.endswith("_deferred")]
        if ple_boundary:
            assert not deferred
        else:
            layer, = deferred
            leading, = [node for node in function_nodes(fused, layer)
                        if node.op == "nn.hc_pre_norm" and node.inputs[0] == layer.parameters[0]]
            assert len(leading.inputs) == 4
            assert leading.attrs["round_residual_product"]
        assert epilogue.inputs[4] == routed.id
        assert routed.attrs.get("return_parts", False) == (bucket == "prefill")
        assert len(epilogue.inputs) == (7 if bucket == "prefill" else 6)
        assert any(node.op == "nn.fp32_router_logits" for node in mlp_ops)

    importer.dflash_verify = False
    importer.dflash_taps = ()
    decode = verify_module(refine_shape_bucket(importer.import_module(), bucket="decode"))
    gathers = [node for node in decode.nodes if node.op == "nn.routed_experts_gather"]
    assert [node.attrs["layer_id"] for node in gathers] == [0, 1]
