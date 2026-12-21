# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
import json
from pathlib import Path

import pytest

from flagmega import cli, ir


BENCHMARK = (Path(__file__).resolve().parents[3] /
             "examples/04-qwen4-35b-a3b/nvidia-rtx5060ti-nvfp4/benchmark/kernels")


@pytest.fixture
def suite(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCHMARK))
    import bench_prefill_hc8_residual_mma
    return bench_prefill_hc8_residual_mma


@pytest.mark.parametrize(("family", "implementations"), [
    ("hc8", {"tir.block_fp8.sm120_hc8_mma"}),
    ("residual", {"tir.hc_pre_norm.local", "tir.hc_pre_down_gate.local",
                  "tir.hc_pre_collapse.local_t1024", "tir.hyper_inject.sm120_prefill"}),
    ("router", {"tir.fp32_router_logits.sm120_mma"}),
    ("ple", {"tir.ple_short_conv.prefill", "tir.ple_gate.prefill", "tir.ple_grouped_gate.prefill"}),
    ("ple_dilated", {"tir.ple_short_conv.prefill", "tir.ple_gate.prefill", "tir.ple_grouped_gate.prefill"}),
])
def test_dynamic_prefill_artifact(tmp_path, capsys, suite, family, implementations):
    source = ir.emit_module(suite.build_suite(family, ir.DimVar("tokens", 2, 2048)), tmp_path / "source.py")
    artifact = tmp_path / "artifact"

    def run(*args):
        result = cli.main([*map(str, args), "--json"])
        captured = capsys.readouterr()
        assert result == 0, captured
        return json.loads(captured.out)

    run("verify", source, "--expect-stage", "imported", "--expect-dialect", "high_level")
    run("compile", "--input", source, "--target", "nvidia-sm120", "--emit-executable", "--output", artifact)
    run("verify", artifact / "ir/final.py", "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir")
    manifest = run("artifact", "verify", artifact)["artifact"]
    codegen = manifest["codegen"]
    calls = codegen["runtime_binding"]["call_abi"]["kernel_calls"]
    selected = {call["implementation"] for call in calls}
    assert implementations <= selected
    source = ast.parse((artifact / codegen["source"]).read_text())
    dynamic_entries = {
        node.name for node in ast.walk(source) if isinstance(node, ast.FunctionDef)
        for decorator in node.decorator_list if isinstance(decorator, ast.Call)
        for kw in decorator.keywords if kw.arg == "do_not_specialize"
        if "dim_tokens" in ast.literal_eval(kw.value)
    }
    assert {kernel.get("entry_symbol", kernel["symbol"]) for kernel in codegen["kernels"]} == dynamic_entries
    unpack = [kernel for kernel in codegen["kernels"] if kernel.get("entry_symbol", kernel["symbol"]).endswith("_unpack")]
    if family == "hc8":
        assert len(unpack) == 1
        assert all(
            kernel["dynamic_grid_expressions"]
            for kernel in codegen["kernels"]
            if not kernel.get("entry_symbol", kernel["symbol"]).endswith("_unpack")
        )
        assert any(isinstance(node, ast.keyword) and node.arg == "bitcast"
                   and ast.literal_eval(node.value) is True for node in ast.walk(source))
        assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                   and node.func.attr == "zeros" and ast.literal_eval(node.args[0]) == (64, 64)
                   for node in ast.walk(source))
    else:
        assert not unpack
        assert all(kernel["dynamic_grid_expressions"] for kernel in codegen["kernels"])


@pytest.mark.parametrize(("family", "tokens", "implementation"), [
    ("hc8", 1, "tir.block_fp8.sm120_int8_reuse"),
    ("router", 1, "tir.fp32_router_logits.row_k256_v1"),
    ("ple_decode", 1, "tir.ple_short_conv.decode_sharded"),
    ("router", 17, "tir.fp32_router_logits.sm120_mma"),
])
def test_static_prefill_and_decode_dispatch(tmp_path, suite, family, tokens, implementation):
    _, _, manifest = suite.compile_suite(tmp_path, family, tokens)
    calls = manifest["codegen"]["runtime_binding"]["call_abi"]["kernel_calls"]
    assert implementation in {call["implementation"] for call in calls}
    if tokens == 1:
        assert all(call["variant"] not in {"hc8_mma", "mma", "prefill"} for call in calls)


@pytest.mark.gpu
@pytest.mark.parametrize("family", ("hc8", "hc8_up", "residual", "router", "router_1", "ple", "ple_dilated"))
def test_prefill_gpu_parity(tmp_path, suite, family, monkeypatch):
    torch = pytest.importorskip("torch")
    from flagmega.runtime import load

    device = "cuda:0"
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    module, path, _ = suite.compile_suite(tmp_path / family, family, ir.DimVar("tokens", 2, 2048))
    if family.startswith("ple"):
        decode_family = "ple_decode_dilated" if family == "ple_dilated" else "ple_decode"
        _, decode_path, _ = suite.compile_suite(tmp_path / decode_family, decode_family, 1)
        with load(path, device=device) as runtime, load(decode_path, device=device) as decode:
            for tokens in suite.PARITY_TOKENS:
                suite.check_parity(runtime, module, family, tokens, device, decode if tokens in (3, 32) else None)
    else:
        with load(path, device=device) as runtime:
            for tokens in suite.PARITY_TOKENS:
                suite.check_parity(runtime, module, family, tokens, device)


@pytest.mark.parametrize("tokens", (3, 32))
@pytest.mark.parametrize("family", ("ple", "ple_dilated"))
def test_ple_cpu_history_matches_sequential_decode(suite, family, tokens):
    torch = pytest.importorskip("torch")
    from flagmega.evaluator import DictWeightResolver, TorchEvaluator

    evaluator = TorchEvaluator(DictWeightResolver({}))
    batched = suite.build_suite(family, ir.DimVar("tokens", 2, 2048))
    inputs = suite.make_inputs(batched, tokens, "cpu")
    conv, updated, *_ = evaluator.run(batched, inputs)
    decode_family = "ple_decode_dilated" if family == "ple_dilated" else "ple_decode"
    decode = suite.build_suite(decode_family, 1)
    history, weights = inputs["history"], inputs["conv_weight"]
    if family == "ple":
        weights = torch.nn.functional.pad(weights.T, (1, 0)).unsqueeze(1).contiguous()
    outputs = []
    for value in inputs["value"].split(1):
        output, history = evaluator.run(decode, {"value": value, "history": history, "conv_weight": weights})
        outputs.append(output)
    torch.testing.assert_close(conv, torch.cat(outputs), rtol=5e-6, atol=2e-6)
    torch.testing.assert_close(updated, history, rtol=0, atol=0)
