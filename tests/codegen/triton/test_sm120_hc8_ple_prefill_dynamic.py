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
    ("hc8_up_collapse", {"tir.hc_pre_collapse.sm120_hc8_up_collapse"}),
    ("router_8192", {"tir.fp32_router_logits.sm120_mma"}),
    ("residual", {"tir.hc_pre_norm.local", "tir.hc_pre_down_gate.local",
                  "tir.hc_pre_collapse.local_t1024", "tir.hyper_inject.sm120_prefill"}),
    ("router", {"tir.fp32_router_logits.sm120_mma"}),
    ("ple", {"tir.ple_short_conv.prefill", "tir.ple_gate.prefill", "tir.ple_grouped_gate.prefill"}),
    ("ple_dilated", {"tir.ple_short_conv.prefill", "tir.ple_gate.prefill", "tir.ple_grouped_gate.prefill"}),
])
def test_dynamic_prefill_artifact(tmp_path, capsys, suite, family, implementations):
    tokens = ir.DimVar("tokens", 2, 2048)
    if family == "hc8_up_collapse":
        class Collapse(ir.Module):
            def forward(self):
                norm = self.input("norm", ir.tensor_type("bfloat16", (tokens, 8192)))
                head = self.input("head", ir.tensor_type("float32", (tokens, 256)))
                weight = self.input("weight", ir.tensor_type("uint8", (8192, 256)))
                scale = self.input("scale", ir.tensor_type("float16", (8192, 8)))
                mixed = ir.F.nn.hc8_up_collapse(norm, head, weight, scale, hc_count=4, stream_scale=0.5)
                self.function("main", (norm, head, weight, scale), (mixed,))

        module = Collapse(dialect="high_level", stage="imported", entry="main").build()
    else:
        module = suite.build_suite(family, tokens)
    source = ir.emit_module(module, tmp_path / "source.py")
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
                   and node.func.attr == "zeros" and ast.literal_eval(node.args[0]) == (128, 64)
                   for node in ast.walk(source))
        down_calls = unpack[0]["calls"]
        assert [kernel["num_warps"] for kernel in codegen["kernels"] if kernel["calls"] == down_calls] == [8, 8]
    else:
        assert not unpack
        assert all(kernel["dynamic_grid_expressions"] for kernel in codegen["kernels"])
    if family in {"hc8_up_collapse", "router_8192"}:
        from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

        kernel, = codegen["kernels"]
        recipe = TaskLaunchRecipe.from_data(kernel["launch_recipe"])
        tile_m, tile_n = (16, 128) if family == "hc8_up_collapse" else (128, 128)
        width = 2048 if family == "hc8_up_collapse" else 8192
        for tokens in (257, 1024, 2048):
            assert recipe.resolve(sm_count=36, runtime_dims={"tokens": tokens}) == (
                -(-tokens // tile_m) * (width // tile_n), 1, 1,
            )
        assert any(isinstance(node, ast.keyword) and node.arg == "num_stages"
                   and ast.literal_eval(node.value) == (2 if family == "hc8_up_collapse" else 3)
                   for node in ast.walk(source))



def test_gated_ple_convolution_consumes_residual_without_expanded_workspace(tmp_path):
    from tests.codegen.triton.test_sm120_gdn_qsa_prefill_dynamic import _rendered_programs, compile_graph

    tokens = ir.DimVar("tokens", 17, 16384)

    class GatedConvolution(ir.Module):
        def forward(self):
            def f32(name, shape):
                return self.input(name, ir.tensor_type("float32", shape))

            value = f32("value", (tokens, 2048))
            history = f32("history", (9, 8192))
            weight = f32("weight", (8192, 1, 4))
            gate = f32("gate", (tokens, 4))
            scale = f32("scale", (1, 4, 2048))
            stream = f32("stream", (tokens, 8192))
            residual = ir.F.math.add(stream, stream)
            output = ir.F.nn.ple_gated_short_conv(
                value, history, weight, gate, scale, residual, dilation=3, epsilon=1e-6,
            )
            self.function("main", (value, history, weight, gate, scale, stream), (output,))

    module = GatedConvolution(dialect="high_level", stage="imported", entry="main").build()
    artifact = compile_graph(tmp_path, module, decode=True)
    source = _rendered_programs(artifact)
    assert "gated = tl.load" in source
    assert "ple_gated_norm" not in source


def test_prefill_hc_norm_reuses_routed_parts_for_two_streams(tmp_path):
    from tests.codegen.triton.test_sm120_gdn_qsa_prefill_dynamic import _rendered_programs, compile_graph

    tokens = ir.DimVar("tokens", 17, 16384)

    class RoutedNorm(ir.Module):
        def forward(self):
            streams = self.input("streams", ir.tensor_type("bfloat16", (tokens, 8192)))
            shared = self.input("shared", ir.tensor_type("bfloat16", (tokens, 2048)))
            weight = self.input("weight", ir.tensor_type("bfloat16", (8192,)))
            inject = self.input("inject", ir.tensor_type("float32", (tokens, 4)))
            logit = self.input("logit", ir.tensor_type("float32", (tokens, 1)))
            parts = self.input("parts", ir.tensor_type("bfloat16", (tokens * 8, 2048)))
            scores = self.input("scores", ir.tensor_type("float32", (tokens, 8)))
            updated, norm = ir.F.tensors.get_items(ir.F.nn.hc_pre_norm(
                streams, shared, weight, inject, logit, parts, scores,
                hc_count=4, epsilon=1e-6, weight_bias=1.0, output_dtype="bfloat16",
                round_residual_product=True,
            ), 0, 1)
            self.function("main", (streams, shared, weight, inject, logit, parts, scores), (updated, norm))

    artifact = compile_graph(tmp_path, RoutedNorm(dialect="high_level", stage="imported", entry="main").build())
    launch, = json.loads((artifact / "program_abi.json").read_text())["kernels"]
    assert launch["num_warps"] == 8
    assert launch["grid"] == [32768, 1, 1]
    assert "delta[None, :]" in _rendered_programs(artifact)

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


def _compile_deferred_hc8(path, *, expose_norm):
    from tests.codegen.triton.test_sm120_gdn_qsa_prefill_dynamic import compile_graph

    tokens = ir.DimVar("tokens", 2, 2048)

    class Prologue(ir.Module):
        def forward(self):
            f = ir.F
            streams = self.input("streams", ir.tensor_type("bfloat16", (tokens, 4, 2048)))
            residual = self.input("residual", ir.tensor_type("float32", (tokens, 2048)))
            injection = self.input("injection", ir.tensor_type("float32", (tokens, 4)))
            affine = self.input("affine", ir.tensor_type("bfloat16", (8192,)))
            down_weight = self.input("down_weight", ir.tensor_type("uint8", (260, 8192)))
            down_scale = self.input("down_scale", ir.tensor_type("float16", (260, 256)))
            up_weight = self.input("up_weight", ir.tensor_type("uint8", (8192, 256)))
            up_scale = self.input("up_scale", ir.tensor_type("float16", (8192, 8)))
            updated, norm = f.tensors.get_items(f.nn.hc_pre_norm(
                streams, residual, affine, injection, hc_count=4, epsilon=1e-6, weight_bias=1.0,
                output_dtype="bfloat16", round_residual_product=True,
            ), 0, 1)
            down = f.math.block_scaled_matmul(norm, down_weight, down_scale, weight_block_n=1, weight_block_k=32,
                                              activation_quantization="none", output_data_type="float32")
            head, _ = f.tensors.get_items(f.nn.hc_pre_down_gate(down, up_rank=256), 0, 1)
            mixed, tap = f.tensors.get_items(f.nn.hc8_up_collapse(
                norm, head, up_weight, up_scale, hc_count=4, stream_scale=0.5, capture_tap=True,
            ), 0, 1)
            outputs = (updated, mixed, tap, norm) if expose_norm else (updated, mixed, tap)
            self.function("main", (streams, residual, injection, affine, down_weight, down_scale, up_weight, up_scale),
                          outputs)

    graph = Prologue(dialect="high_level", stage="imported", entry="main", metadata={
        "execution_mesh": 1, "kernel_program_kind": "ordinary",
    }).build()
    return compile_graph(path, graph)


def test_deferred_hc8_emits_inverse_rms_with_packed_projection(tmp_path):
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

    path = _compile_deferred_hc8(tmp_path, expose_norm=False)
    checkpoint = (path / "ir/final.py").read_text()
    assert "'emit_inv_rms': True" in checkpoint
    assert "'hc8_packed_output': 2" in checkpoint
    assert "'hc8_packed_value_k': 8192" in checkpoint
    assert "'hc8_wide_reconstruction_tile': True" in checkpoint
    codegen = json.loads((path / "artifact.json").read_text())["codegen"]
    calls = codegen["runtime_binding"]["call_abi"]["kernel_calls"]
    collapse, = (call["call"] for call in calls if call["semantic_op"] == "nn.hc8_up_collapse")
    kernel, = (kernel for kernel in codegen["kernels"] if collapse in kernel["calls"])
    recipe = TaskLaunchRecipe.from_data(kernel["launch_recipe"])
    assert recipe.resolve(sm_count=36, runtime_dims={"tokens": 37}) == (64, 1, 1)
    assert recipe.resolve(sm_count=36, runtime_dims={"tokens": 65}) == (128, 1, 1)


@pytest.mark.gpu
def test_deferred_hc8_inverse_rms_exact(tmp_path):
    torch = pytest.importorskip("torch")
    from flagmega.runtime import load

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    baseline = _compile_deferred_hc8(tmp_path / "dense", expose_norm=True)
    candidate = _compile_deferred_hc8(tmp_path / "inverse", expose_norm=False)
    assert "'emit_inv_rms': True" not in (baseline / "ir/final.py").read_text()
    rng = torch.Generator(device="cuda").manual_seed(616)

    def normal(shape, dtype):
        return torch.randn(shape, dtype=dtype, device="cuda", generator=rng)

    def weights(n, k):
        codes = torch.randint(-127, 128, (n, k), dtype=torch.int8, device="cuda", generator=rng)
        scale = (normal((n, k // 32), torch.float32).abs() / (64 * k**0.5)).to(torch.float16)
        return codes.view(torch.uint8), scale

    parameters = (normal((8192,), torch.bfloat16), *weights(260, 8192), *weights(8192, 256))
    with load(baseline, device="cuda:0") as dense, load(candidate, device="cuda:0") as inverse:
        for tokens in (19, 257, 2048):
            inputs = (
                normal((tokens, 4, 2048), torch.bfloat16),
                normal((tokens, 2048), torch.float32),
                normal((tokens, 4), torch.float32),
                *parameters,
            )
            expected = dense.run(*inputs)
            actual = inverse.run(*inputs)
            for expected_value, actual_value in zip(expected[:3], actual, strict=True):
                assert torch.isfinite(actual_value).all()
                assert torch.equal(expected_value, actual_value)
            assert inverse.resource_report
            assert all(item["spill_bytes"] == 0 for item in inverse.resource_report)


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


@pytest.mark.parametrize("weight_source", ("input", "constant", "nested", "deferred"))
def test_hc8_prefill_quantization_producers(tmp_path, weight_source):
    tokens = ir.DimVar("tokens", 2, 2048)
    nested = weight_source == "nested"
    deferred = weight_source == "deferred"

    class Projection(ir.Module):
        def forward(self):
            def tensor(name, dtype, shape):
                return self.input(name, ir.tensor_type(dtype, shape), id=name)

            streams = tensor("streams", "float32", (tokens, 8192))
            norm_weight = tensor("norm_weight", "bfloat16", (8192,))
            up_weight = tensor("up_weight", "uint8", (8192, 256))
            up_scale = tensor("up_scale", "float16", (8192, 8))
            args = (streams, norm_weight, up_weight, up_scale)
            if deferred:
                delta = tensor("delta", "float32", (tokens, 2048))
                injection = tensor("injection", "float32", (tokens, 4))
                args += (delta, injection)
            if weight_source == "constant":
                weight = ir.F.builtin.splat_const(ir.tensor_type("uint8", (260, 8192)), 7)
                scale = ir.F.builtin.splat_const(ir.tensor_type("float16", (260, 256)), 0.125)
                layer_args = args
            else:
                weight = tensor("weight", "uint8", (260, 8192))
                scale = tensor("scale", "float16", (260, 256))
                layer_args = (*args, weight, scale)
            if deferred:
                updated, normalized = ir.F.tensors.get_items(ir.F.nn.hc_pre_norm(
                    streams, delta, norm_weight, injection, hc_count=4, epsilon=1e-6, output_dtype="bfloat16",
                    round_residual_product=True,
                ), 0, 1)
            else:
                normalized = ir.F.nn.hc_pre_norm(
                    streams, None, norm_weight, hc_count=4, epsilon=1e-6, output_dtype="bfloat16",
                )
            down = ir.F.math.block_scaled_matmul(
                normalized, weight, scale, weight_block_n=1, weight_block_k=32,
                activation_quantization="none", output_data_type="float32",
            )
            head, inject = ir.F.tensors.get_items(ir.F.nn.hc_pre_down_gate(down, up_rank=256), 0, 1)
            mixed = ir.F.nn.hc8_up_collapse(normalized, head, up_weight, up_scale, hc_count=4, stream_scale=0.5)
            if nested:
                self.function("layer", layer_args, (mixed, inject))
                actuals = tuple(self.input(f"input_{formal.id}", formal.type) for formal in args)
                calls = []
                for n in range(2):
                    w = ir.F.builtin.splat_const(weight.type, 7 + n)
                    sc = ir.F.builtin.splat_const(scale.type, 0.125)
                    call = ir.F.builtin.call(*actuals, w, sc, callee="layer",
                                             result_type=ir.TupleType((mixed.type, inject.type)))
                    calls.extend(ir.F.tensors.get_items(call, 0, 1))
                self.function("main", actuals, tuple(calls))
            else:
                self.function("main", layer_args, (mixed, inject, updated) if deferred else (mixed, inject))

    from tests.codegen.triton.test_sm120_gdn_qsa_prefill_dynamic import compile_graph

    graph = Projection(dialect="high_level", stage="imported", entry="main").build()
    weights = None
    if weight_source in ("constant", "nested"):
        import numpy as np
        from safetensors.numpy import save_file

        weights = tmp_path / "dummy.safetensors"
        save_file({"unused": np.zeros((1,), dtype=np.uint8)}, weights)
    artifact = compile_graph(tmp_path, graph, weights=weights)
    source = (artifact / "generated_kernels.py").read_text()
    assert "x_stride: tl.constexpr = 8208" in source
    assert "w_stride: tl.constexpr = " + ("8192" if weight_source in ("input", "deferred") else "8208") in source
    assert "codes.reshape(256)" in source
    assert "head_row = " in source
    assert "row = pid -" not in source
    checkpoint = (artifact / "ir/final.script").read_text()
    assert "%dense_value" not in checkpoint
    assert bool(list((artifact / "program_sources").glob("*_unpack.py"))) == (weight_source in ("input", "deferred"))
    if deferred:
        update = source.index("x = libdevice.add_rn(x, libdevice.mul_rn(gate, delta))")
        affine = source.index("affine = tl.load", update)
        reduction = source.index("inverse = tl.rsqrt", update)
        assert update < affine < reduction


@pytest.mark.parametrize(("shared_dtype", "fused_parts"), [
    ("float32", False), ("bfloat16", False), ("bfloat16", True),
])
def test_deferred_hc_norm_loads_shared_logit_and_routed_rows(tmp_path, shared_dtype, fused_parts):
    from tests.codegen.triton.test_sm120_gdn_qsa_prefill_dynamic import _rendered_programs, compile_graph

    tokens = ir.DimVar("tokens", 17, 64)

    class RoutedPrologue(ir.Module):
        def forward(self):
            def matrix(name, width, dtype="float32"):
                return self.input(name, ir.tensor_type(dtype, (tokens, width)), id=name)

            streams = matrix("streams", 8192, "bfloat16")
            shared = matrix("shared", 2048, shared_dtype)
            affine = self.input("affine", ir.tensor_type("bfloat16", (8192,)))
            injection = matrix("injection", 4)
            logits = matrix("shared_logits", 1)
            if fused_parts:
                parts = self.input("parts", ir.tensor_type("bfloat16", (tokens * 8, 2048)), id="parts")
                routed = (parts, matrix("scores", 8))
            else:
                routed = (matrix("routed_rows", 2048),)
            args = (streams, shared, affine, injection, logits, *routed)
            result = ir.F.nn.hc_pre_norm(
                *args, hc_count=4, epsilon=1e-6, output_dtype="bfloat16",
                round_residual_product=True, emit_inv_rms=True,
            )
            self.function("main", args, (result,))

    module = RoutedPrologue(dialect="high_level", stage="imported", entry="main").build()
    rendered = _rendered_programs(compile_graph(tmp_path, module, decode=True))
    if fused_parts:
        assert "for route in tl.static_range(1, 8)" in rendered
        assert "routed = libdevice.add_rn(0.0, routed)" in rendered
    else:
        assert "routed = tl.load(routed_rows +" in rendered
    assert "logit = tl.load(shared_logits +" in rendered
    assert "delta = libdevice.add_rn(libdevice.mul_rn(tl.sigmoid(logit), shared), routed)" in rendered


def test_bf16_mixed_projection_preserves_fp32_router_output():
    tokens = ir.DimVar("tokens", 17, 1024)

    class CollapseRouter(ir.Module):
        def forward(self):
            norm = self.input("norm", ir.tensor_type("float32", (tokens, 8192)))
            head = self.input("head", ir.tensor_type("float32", (tokens, 256)))
            up = self.input("up", ir.tensor_type("uint8", (8192, 256)))
            scale = self.input("scale", ir.tensor_type("float16", (8192, 8)))
            weights = self.input("weights", ir.tensor_type("bfloat16", (256, 2048)))
            collapse = ir.F.nn.hc8_up_collapse(norm, head, up, scale, hc_count=4, stream_scale=0.5,
                                              capture_tap=True, output_dtype="bfloat16")
            mixed, tap = ir.F.tensors.get_items(collapse, 0, 1)
            logits = ir.F.nn.fp32_router_logits(mixed, weights)
            self.function("main", (norm, head, up, scale, weights), (tap, logits))

    module = CollapseRouter(dialect="high_level", stage="imported", entry="main").build()
    router, = (node for node in module.nodes if node.op == "nn.fp32_router_logits")
    mixed = module.node_map[router.inputs[0]]
    assert mixed.op == "builtin.get_item"
    assert mixed.type.dtype == ir.DType.BFLOAT16
    assert router.type.dtype == ir.DType.FLOAT32
