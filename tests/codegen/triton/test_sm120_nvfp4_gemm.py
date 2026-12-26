# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from flagmega import ir
from flagmega.evaluator.backends.torch_backend import DictWeightResolver, TorchEvaluator
from flagmega.dialects.quantized.nvfp4.ops.ops import decode_operands, quantize_activation
from flagmega.dialects.quantized.nvfp4.ops.packing import SwapNibbles, UnswizzleBlockScale

BENCHMARK = (Path(__file__).resolve().parents[3] /
             "examples/05-qwen-image-2.1-nvfp4/nvidia-rtx5060ti/benchmark/kernels")



@pytest.mark.gpu
def test_nvfp4_tensor_scale_division_rounds_once_on_cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    # Multiplying by the rounded float32 reciprocal of 2688 rounds up one ULP here.
    x = torch.full((1, 16), 5.3125, dtype=torch.bfloat16, device="cuda")
    q, s, scale = quantize_activation(x, x.float().abs().amax())
    expected = torch.tensor([5.3125 / 2688.0], device="cuda", dtype=torch.float32)
    torch.testing.assert_close(scale, expected, rtol=0, atol=0)
    torch.testing.assert_close(decode_operands(q, s) * scale, x.float(), rtol=1e-6, atol=0)


def test_static_nvfp4_packing():
    torch = pytest.importorskip("torch")
    context = SimpleNamespace(torch=torch, as_contiguous=np.ascontiguousarray)
    raw = np.arange(256, dtype=np.uint8)
    swap = SimpleNamespace(attrs={})
    swapped = SwapNibbles.materialize_numpy(swap, (raw,), context)
    assert SwapNibbles.numpy_materializable
    np.testing.assert_array_equal(swapped, (raw // 16) + (raw % 16) * 16)
    np.testing.assert_array_equal(SwapNibbles.evaluate(swap, (torch.from_numpy(raw),), context), swapped)

    linear = np.arange(256 * 8, dtype=np.int32).reshape(256, 8).astype(np.uint8)
    swizzled = linear.reshape(2, 4, 32, 2, 4).transpose(0, 3, 2, 1, 4).copy().reshape(256, 8)
    node = SimpleNamespace(attrs={"rows": 131, "groups": 5})
    assert UnswizzleBlockScale.numpy_materializable
    actual = UnswizzleBlockScale.materialize_numpy(node, (swizzled,), context)
    np.testing.assert_array_equal(actual, linear[:131, :5])
    scale = torch.from_numpy(swizzled).view(torch.float8_e4m3fn)
    np.testing.assert_array_equal(UnswizzleBlockScale.evaluate(node, (scale,), context), actual)


@pytest.fixture
def graph(tmp_path):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    values = {
        **{f"w{i}": torch.full((72, 64), 0x21 * (i + 1), dtype=torch.uint8) for i in range(3)},
        "s": torch.ones((128, 8), dtype=torch.float32).to(torch.float8_e4m3fn),
        "g": torch.tensor(.25),
        "dense_weight": torch.full((72, 128), .5, dtype=torch.bfloat16),
    }
    checkpoint = tmp_path / "test.safetensors"
    safetensors.save_file(values, checkpoint)

    class Projection(ir.Module):
        def forward(self):
            x = self.input("x", ir.tensor_type("bfloat16", (17, 128)), id="x")

            def weight(key, dtype):
                return self.weight(key, ir.tensor_type(dtype, values[key].shape), source=checkpoint.name, key=key)

            s, g = weight("s", "float8_e4m3fn"), weight("g", "float32")
            outputs = [
                ir.F.nn.block_scaled_fp4_matmul(x, weight(f"w{i}", "uint8"), s, g,
                                               swizzled=True, name=f"projection{i}")
                for i in range(3)
            ]
            outputs.append(ir.F.nn.dense_projection(x, weight("dense_weight", "bfloat16")))
            self.function("main", (x,), outputs)

    source = tmp_path / "source.py"
    module = Projection(dialect="high_level", stage="imported", entry="main",
                        metadata={"execution_mesh": 1, "kernel_program_kind": "ordinary"}).build()
    ir.emit_module(module, source)
    return source, checkpoint, values


def _inprocess_flagmega(*args):
    from contextlib import redirect_stderr, redirect_stdout
    import io

    from flagmega import cli as flagmega_cli

    argv = [*map(str, args), "--json"]
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = flagmega_cli.main(argv)
    assert rc == 0, (argv, out.getvalue(), err.getvalue())


@pytest.mark.nvidia
def test_sm120_shared_activation_and_generated_programs(graph, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton.experimental.tle.language")
    monkeypatch.syspath_prepend(str(BENCHMARK))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("FLAGMEGA_JOB_DIR", str(tmp_path))
    import projection_artifact
    from projection_artifact import ProjectionArtifact, compile_artifact

    monkeypatch.setattr(projection_artifact, "flagmega", _inprocess_flagmega)
    flagmega = _inprocess_flagmega

    source, checkpoint, values = graph
    boundary = tmp_path / "boundary"
    flagmega("compile", "--input", source, "--target", "nvidia-sm120", "--codegen-backend", "triton",
             "--stop-after", "constant-cse", "--output", boundary)
    path = boundary / "ir/final.py"
    flagmega("verify", path, "--expect-stage", "canonical_constants", "--expect-dialect", "high_level")
    module = ir.load_module(path)
    ops = [node.op for node in module.nodes]
    assert ops.count("nn.nvfp4_amax_partials") == ops.count("nn.nvfp4_quantize_activation") == 1
    gems = [node for node in module.nodes if node.op == "nn.nvfp4_dot_scaled_matmul"]
    assert len(gems) == 3 and len({node.inputs[:3] for node in gems}) == 1

    # Unit-magnitude blocks quantize to 6 with an exactly representable E4M3 scale.
    x = torch.ones((17, 128), dtype=torch.bfloat16)
    actual, trace = TorchEvaluator(DictWeightResolver(values)).run_with_trace(module, {"x": x})
    q, s, g = next(trace[node.id] for node in module.nodes if node.op == "nn.nvfp4_quantize_activation")
    assert g.item() == 2688
    torch.testing.assert_close(decode_operands(q, s) / g, x.float(), rtol=0, atol=0)
    expected = TorchEvaluator(DictWeightResolver(values)).run(ir.load_module(source), {"x": x})
    for value, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, ref, rtol=0, atol=0)

    artifact = tmp_path / "artifact"
    compile_artifact(source, checkpoint, artifact)
    projection = ProjectionArtifact(artifact)
    from dit_nvfp4_step import buffer_view, weights_for_call

    image = projection.readonly_image()
    for index in range(3):
        weight, scale, global_scale = (buffer_view(image, binding) for binding in
                                       weights_for_call(projection.calls[f"projection{index}"]))
        raw = values[f"w{index}"]
        torch.testing.assert_close(weight, (raw << 4) | (raw >> 4), rtol=0, atol=0)
        torch.testing.assert_close(scale, values["s"].view(torch.uint8), rtol=0, atol=0)
        torch.testing.assert_close(global_scale, values["g"], rtol=0, atol=0)
    audited = projection.audit_offline()
    assert len(audited) == 6


def test_non_sm120_portable_fallback(graph, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(BENCHMARK))
    import projection_artifact
    from projection_artifact import compile_artifact

    monkeypatch.setattr(projection_artifact, "flagmega", _inprocess_flagmega)

    source, checkpoint, _ = graph
    artifact = tmp_path / "sm90"
    compile_artifact(source, checkpoint, artifact, target="nvidia-sm90")
    import json

    manifest = json.loads((artifact / "artifact.json").read_text())
    calls = manifest["codegen"]["runtime_binding"]["call_abi"]["kernel_calls"]
    assert [call["implementation"] for call in calls].count("tir.block_scaled_fp4_matmul.local") == 3
    assert all("nvfp4_" not in call["family"] for call in calls)


@pytest.fixture
def single_row_dense_artifact(tmp_path, capsys):
    import json

    from flagmega import cli

    builder = ir.IRBuilder(dialect="high_level", stage="imported",
                           metadata={"execution_mesh": 1, "kernel_program_kind": "ordinary"})
    x = builder.var("x", ir.tensor_type("bfloat16", (1, 1031)), id="x")
    weight = builder.var("w", ir.tensor_type("bfloat16", (37, 1031)), id="w")
    y = builder.call("nn.dense_projection", (x, weight), ir.tensor_type("bfloat16", (1, 37)),
                     attrs={"apply_silu": True})
    builder.function("main", (x, weight), (y,))
    source = ir.emit_module(builder.build(entry="main"), tmp_path / "dense.py")
    artifact = tmp_path / "artifact"

    def cli_json(*args):
        status = cli.main([*map(str, args), "--json"])
        captured = capsys.readouterr()
        assert status == 0, captured
        return json.loads(captured.out)

    cli_json("verify", source, "--expect-stage", "imported", "--expect-dialect", "high_level")
    cli_json("compile", "--input", source, "--target", "nvidia-sm120", "--codegen-backend", "triton",
             "--emit-executable", "--output", artifact)
    cli_json("verify", artifact / "ir/final.py", "--expect-stage", "bufferized_tir",
             "--expect-dialect", "bufferized_tir")
    manifest = cli_json("artifact", "verify", artifact)["artifact"]
    return artifact, manifest


def test_single_row_dense_uses_gemv(single_row_dense_artifact):
    artifact, manifest = single_row_dense_artifact
    source = (artifact / manifest["codegen"]["source"]).read_text()
    assert "    dense_gemv_sm120(" in source
    kernel, = manifest["codegen"]["kernels"]
    assert kernel["grid"] == [10, 1, 1]


@pytest.mark.gpu
def test_single_row_dense_gemv_accuracy_and_resources(single_row_dense_artifact):
    from flagmega.runtime import load
    from tests.devices import nvidia_capability

    if nvidia_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    torch = pytest.importorskip("torch")
    artifact, _ = single_row_dense_artifact
    generator = torch.Generator(device="cuda").manual_seed(64)
    x = (torch.randint(-8, 9, (1, 1031), device="cuda", generator=generator) / 16).bfloat16()
    w = (torch.randint(-8, 9, (37, 1031), device="cuda", generator=generator) / 16).bfloat16()
    expected = torch.nn.functional.silu(torch.nn.functional.linear(x, w))
    with load(artifact, device="cuda:0") as runtime:
        actual = torch.empty_like(expected)
        runtime.prepare(x, w, output=actual)
        runtime.run_into(actual, x, w)
        compiled = runtime._prepared[0].compiled_kernel
        assert compiled.n_spills == 0
        assert "ttg.convert_layout" not in compiled.asm["ttgir"]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def _producer_graph(family, rows, width, *, partials=0, checkpoint="weights.safetensors", return_tuple=False):
    class Graph(ir.Module):
        def forward(self):
            f = ir.F
            shape = (rows, width * 2 if family == "strided_swiglu" else width)
            x = self.input("x", ir.tensor_type("bfloat16", shape), id="x")
            params, extra_outputs = [x], []
            attrs = dict(amax_partials=partials, name="producer")
            if family == "strided_swiglu":
                producer = f.nn.strided_swiglu(x, **attrs)
            else:
                scale = self.input("scale", ir.tensor_type("bfloat16", (width,)), id="scale")
                params.append(scale)
                if family == "row_norm_scale":
                    producer = f.nn.row_norm_scale(x, scale, mode="rms", scale_offset=1., **attrs)
                else:
                    update = self.input("update", x.type, id="update")
                    gate = self.input("gate", scale.type, id="gate")
                    params.extend((update, gate))
                    producer = f.nn.gated_residual_norm_scale(x, update, gate, scale, scale_offset=1., **attrs)
                    extra_outputs.append(f.tensors.get_item(producer, 0, name="residual"))
                    if return_tuple:
                        extra_outputs.append(producer)
            if family == "gated_residual_norm_scale" or partials:
                activation = f.tensors.get_item(producer, int(family == "gated_residual_norm_scale"),
                                                name="activation")
            else:
                activation = producer

            def weight(key, dtype, shape):
                return self.weight(key, ir.tensor_type(dtype, shape), source=checkpoint, key=key)

            w = weight("w", "uint8", (16, width // 2))
            s = weight("s", "float8_e4m3fn", (16, width // 16))
            g = weight("g", "float32", ())
            outputs = [f.nn.block_scaled_fp4_matmul(activation, w, s, g, swizzled=False, name=f"project{i}")
                       for i in range(3)]
            if partials:
                index = 2 if family == "gated_residual_norm_scale" else 1
                amax = f.tensors.get_item(producer, index, name="producer_amax")
                standalone = f.nn.nvfp4_amax_partials(activation, partials=partials, name="standalone_amax")
                outputs.extend((amax, standalone))
                outputs.append(f.nn.nvfp4_quantize_activation(activation, amax, store_multiplier=True))
            self.function("main", params, [activation, *extra_outputs, *outputs])

    return Graph(dialect="high_level", stage="imported", entry="main",
                 metadata={"execution_mesh": 1, "kernel_program_kind": "ordinary"}).build()


def _producer_data(module, width):
    torch = pytest.importorskip("torch")
    weights = dict(w=torch.full((16, width // 2), 0x21, dtype=torch.uint8),
                   s=torch.ones((16, width // 16)).to(torch.float8_e4m3fn), g=torch.tensor(.25))
    generator = torch.Generator().manual_seed(42)
    inputs = {arg: torch.randn(tuple(dim.fixed_value for dim in module.node_map[arg].type.shape),
                              generator=generator).bfloat16()
              for arg in module.functions[0].parameters}
    return weights, inputs


@pytest.mark.parametrize("family", ("row_norm_scale", "gated_residual_norm_scale", "strided_swiglu"))
@pytest.mark.parametrize("partials", (False, 0.0, 128.0, 64, 2048))
def test_producer_amax_rejects_invalid_partials(family, partials):
    from flagmega.errors import IRSchemaError

    with pytest.raises(IRSchemaError, match="producer amax partials"):
        _producer_graph(family, 17, 128, partials=partials)


def test_row_norm_scale_amax_requires_rank_two():
    from flagmega.errors import IRSchemaError

    class Norm(ir.Module):
        def forward(self):
            x = self.input("x", ir.tensor_type("bfloat16", (2, 3, 128)))
            scale = self.input("scale", ir.tensor_type("bfloat16", (128,)))
            out = ir.F.nn.row_norm_scale(x, scale, amax_partials=128)
            self.function("main", (x, scale), (out,))

    with pytest.raises(IRSchemaError, match="rank-2"):
        Norm(dialect="high_level", stage="imported", entry="main").build()


@pytest.mark.parametrize("family", ("row_norm_scale", "gated_residual_norm_scale", "strided_swiglu"))
@pytest.mark.parametrize("rows,width,partials", [(17, 128, 128), (90, 128, 256), (104, 1152, 512),
                                                 (104, 1152, 1024), (271, 1152, 128)])
def test_producer_amax_partition_exact(family, rows, width, partials):
    torch = pytest.importorskip("torch")
    module = _producer_graph(family, rows, width, partials=partials)
    weights, inputs = _producer_data(module, width)
    _, trace = TorchEvaluator(DictWeightResolver(weights)).run_with_trace(module, inputs)
    activation = trace["activation"]
    tile = min(1024, 1 << (width - 1).bit_length()) if family == "strided_swiglu" else width
    maxima = torch.tensor([activation[row, start:start + tile].float().abs().max()
                           for row in range(rows) for start in range(0, width, tile)])
    expected = torch.zeros(partials)
    for i, value in enumerate(maxima):
        expected[i % partials] = torch.maximum(expected[i % partials], value)
    torch.testing.assert_close(trace["producer_amax"], expected, rtol=0, atol=0)
    torch.testing.assert_close(trace["producer_amax"].max(), trace["standalone_amax"].max(), rtol=0, atol=0)


@pytest.mark.parametrize("family", ("row_norm_scale", "gated_residual_norm_scale", "strided_swiglu"))
@pytest.mark.parametrize("rows,width,expected_partials", [(17, 128, 128), (512, 8192, 1024)])
def test_lower_fuses_producer_and_preserves_shared_activation(family, rows, width, expected_partials):
    from flagmega.targets.nvidia.sm120.passes.lower_nvfp4 import lower_sm120_nvfp4
    from flagmega.targets.core.base import get_target

    module = _producer_graph(family, rows, width)
    target = get_target("nvidia-sm120")
    fused = lower_sm120_nvfp4(module, target)
    assert "amax_partials" not in module.node_map["producer"].attrs
    assert fused.functions == module.functions
    assert lower_sm120_nvfp4(fused, target) == fused
    assert not any(node.op == "nn.nvfp4_amax_partials" for node in fused.nodes)
    quant, = (node for node in fused.nodes if node.op == "nn.nvfp4_quantize_activation")
    producer, = (node for node in fused.nodes if node.op == f"nn.{family}")
    gated = family == "gated_residual_norm_scale"
    activation = "activation" if gated else "producer"
    assert quant.inputs == (activation, f"{activation}.nvfp4_amax")
    assert producer.id == ("producer" if gated else "producer.amax_producer")
    assert producer.attrs["amax_partials"] == expected_partials
    assert fused.node_map[activation].type == module.node_map[activation].type
    assert fused.node_map[quant.inputs[1]].attrs["index"] == (2 if gated else 1)
    gems = [node for node in fused.nodes if node.op == "nn.nvfp4_dot_scaled_matmul"]
    assert len(gems) == 3 and len({node.inputs[:3] for node in gems}) == 1


def test_lower_preserves_returned_residual_tuple():
    from flagmega.targets.nvidia.sm120.passes.lower_nvfp4 import lower_sm120_nvfp4
    from flagmega.targets.core.base import get_target

    module = _producer_graph("gated_residual_norm_scale", 17, 128, return_tuple=True)
    fused = lower_sm120_nvfp4(module, get_target("nvidia-sm120"))
    assert fused.functions == module.functions
    assert fused.node_map["producer"] == module.node_map["producer"]
    assert sum(node.op == "nn.nvfp4_amax_partials" for node in fused.nodes) == 1


@pytest.mark.parametrize("family", ("row_norm_scale", "gated_residual_norm_scale", "strided_swiglu"))
@pytest.mark.nvidia
def test_fused_producer_verified_artifact(family, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton.experimental.tle.language")
    safetensors = pytest.importorskip("safetensors.torch")
    monkeypatch.syspath_prepend(str(BENCHMARK))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("FLAGMEGA_JOB_DIR", str(tmp_path))

    import projection_artifact
    from bench_fused_producer_nvfp4_quant import audit_artifact_offline
    from projection_artifact import ProjectionArtifact, compile_artifact

    monkeypatch.setattr(projection_artifact, "flagmega", _inprocess_flagmega)
    flagmega = _inprocess_flagmega

    checkpoint = tmp_path / "weights.safetensors"
    module = _producer_graph(family, 17, 128, checkpoint=checkpoint.name)
    weights, inputs = _producer_data(module, 128)
    safetensors.save_file(weights, checkpoint)
    source = ir.emit_module(module, tmp_path / "source.py")
    boundary = tmp_path / "boundary"
    flagmega("compile", "--input", source, "--target", "nvidia-sm120", "--codegen-backend", "triton",
             "--stop-after", "constant-cse", "--output", boundary)
    path = boundary / "ir/final.py"
    flagmega("verify", path, "--expect-stage", "canonical_constants", "--expect-dialect", "high_level")
    lowered = ir.load_module(path)
    evaluator = TorchEvaluator(DictWeightResolver(weights))
    _, baseline_trace = evaluator.run_with_trace(module, inputs)
    _, trace = evaluator.run_with_trace(lowered, inputs)
    quant = next(node for node in lowered.nodes if node.op == "nn.nvfp4_quantize_activation")
    activation = trace[quant.inputs[0]]
    torch.testing.assert_close(activation, baseline_trace[quant.inputs[0]], rtol=0, atol=0)
    amax = trace[quant.inputs[1]]
    torch.testing.assert_close(amax.max(), activation.float().abs().max(), rtol=0, atol=0)
    torch.testing.assert_close(amax[17:], torch.zeros(111), rtol=0, atol=0)
    for actual, expected in zip(trace[quant.id], quantize_activation(activation, amax.max(), store_multiplier=True)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    artifact = tmp_path / "artifact"
    compile_artifact(source, checkpoint, artifact)
    compiled = ProjectionArtifact(artifact)
    assert sum(call["family"] == family for call in compiled.calls.values()) == 1
    assert all(call["family"] != "nvfp4_amax_partials" for call in compiled.calls.values())
    quantize, = (call for call in compiled.calls.values() if call["family"] == "nvfp4_quantize_activation")
    assert quantize["parameters"]["groups_per_cta"] == 64
    assert quantize["parameters"]["max_ctas"] == 0
    assert audit_artifact_offline(compiled, stages=(1, 3))
