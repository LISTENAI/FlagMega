# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""A packable FP8 projection keeps its declared output_data_type end to end."""

from math import ceil

import pytest

from flagmega import ir as fm
from flagmega.artifacts import write_artifact
from flagmega.compiler import Compiler
from flagmega.errors import IRSchemaError
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.options import CompileOptions

N, K, BLOCK_N, BLOCK_K = 256, 1024, 128, 128
TARGETS = ("nvidia-sm90", "nvidia-sm120", "amd-gfx1201")


def projection(declared="float32", output_lanes=()):

    class Graph(fm.Module):

        def forward(self):
            value = self.input("value", fm.tensor_type("bfloat16", (1, K)), id="value")
            weight = self.input("weight", fm.tensor_type("float8_e4m3fn", (N, K)), id="weight")
            scale = self.input("weight_scale", fm.tensor_type("float32", (ceil(N / BLOCK_N), ceil(K / BLOCK_K))),
                               id="weight_scale")
            kwargs = {} if declared is None else {"output_data_type": declared}
            output = fm.F.math.block_scaled_matmul(value, weight, scale, weight_block_n=BLOCK_N,
                                                   weight_block_k=BLOCK_K, output_lanes=output_lanes,
                                                   name="projection", **kwargs)
            self.function("main", (value, weight, scale), (output, ))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


def _packed_type(declared, output_lanes=()):

    class Graph(fm.Module):

        def forward(self):
            value = self.input("value", fm.tensor_type("bfloat16", (1, K)), id="value")
            weight = self.input("weight", fm.tensor_type(fm.vector_type("float8_e4m3fn", (2, 16)), (N, K // 32)),
                                id="weight")
            scale = self.input("weight_scale", fm.tensor_type("float32", (N // BLOCK_N, K // BLOCK_K)),
                               id="weight_scale")
            kwargs = {} if declared is None else {"output_data_type": declared}
            output = fm.F.math.packed_block_scaled_matmul(value, weight, scale, weight_block_n=BLOCK_N,
                                                          weight_block_k=BLOCK_K, k_pack=2, k_vector=16,
                                                          output_lanes=output_lanes, name="projection", **kwargs)
            self.function("main", (value, weight, scale), (output, ))

    module = Graph(dialect="high_level", stage="imported", entry="main").build()
    return tensor_of(module.node_map["projection"].type)


@pytest.mark.parametrize("declared", ["float32", fm.DType.FLOAT32], ids=["str", "DType"])
def test_packed_matmul_result_follows_output_data_type(declared):
    assert _packed_type(declared).dtype == fm.DType.FLOAT32
    assert _packed_type(declared, (8, )).dtype == fm.vector_type("float32", (8, ))
    # Without the attribute the result still follows the activation dtype.
    assert _packed_type(None).dtype == fm.DType.BFLOAT16


def test_packed_matmul_rejects_an_unknown_output_data_type():
    with pytest.raises((IRSchemaError, ValueError)):
        _packed_type("float99")


@pytest.mark.parametrize("target", TARGETS)
def test_packing_forwards_output_data_type(target):
    packed = Compiler(CompileOptions(target=target)).compile(projection(), stop_after="AutoPackingPass").module
    nodes = [node for node in packed.nodes if node.op == "math.packed_block_scaled_matmul"]
    assert nodes, "the FP8 projection must be packed"
    for node in nodes:
        assert node.attrs["output_data_type"] == "float32"
        dtype = tensor_of(node.type).dtype
        assert (dtype.elem_type if isinstance(dtype, fm.VectorType) else dtype) == fm.DType.FLOAT32


@pytest.mark.parametrize("output_lanes", [(), (8, )], ids=["scalar", "lanes8"])
@pytest.mark.parametrize("target", TARGETS)
def test_packed_float32_projection_emits_an_executable(tmp_path, target, output_lanes):
    lowered = Compiler(CompileOptions(target=target)).compile(projection(output_lanes=output_lanes)).module
    path = write_artifact(lowered, tmp_path / "artifact", target=target, emit_executable=True)
    assert "# flagmega-kernel: block_fp8/" in (path / "generated_kernels.py").read_text()


def _executable_target(torch):
    """The FP8-capable FlagMega target of GPU 0, or None."""
    if not torch.cuda.is_available():
        return None
    if torch.version.hip:
        arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
        return {"gfx1201": "amd-gfx1201"}.get(arch)
    return {(9, 0): "nvidia-sm90", (12, 0): "nvidia-sm120"}.get(tuple(torch.cuda.get_device_capability(0)))


@pytest.mark.gpu
@pytest.mark.parametrize("declared", ["float32", fm.DType.FLOAT32], ids=["str", "DType"])
def test_packed_float32_projection_matches_the_evaluator(tmp_path, declared):
    torch = pytest.importorskip("torch")
    from flagmega.evaluator import DictWeightResolver, TorchEvaluator
    from flagmega.runtime import load
    from flagmega.runtime.core.module import GeneratedTirCallGraphModule

    target = _executable_target(torch)
    if target not in TARGETS:
        pytest.skip("requires an FP8-capable GPU (NVIDIA SM90/SM120 or AMD gfx1201)")
    generator = torch.Generator().manual_seed(17)
    values = {
        "value": torch.randn(1, K, generator=generator).bfloat16(),
        "weight": (torch.randn(N, K, generator=generator) * 0.5).to(torch.float8_e4m3fn),
        "weight_scale": torch.rand(ceil(N / BLOCK_N), ceil(K / BLOCK_K), generator=generator) + .25,
    }
    module = projection(declared)
    expected = TorchEvaluator(DictWeightResolver({})).run(module, values)[0]
    assert expected.dtype == torch.float32

    lowered = Compiler(CompileOptions(target=target)).compile(module).module
    runtime = load(write_artifact(lowered, tmp_path / "artifact", target=target, emit_executable=True),
                   device="cuda:0")
    output = torch.full((1, N), float("nan"), dtype=torch.float32, device="cuda")
    device_values = {name: value.cuda() for name, value in values.items()}
    # Packing replaced the FP8 weight parameter with its N-major/K-vector
    # packed form; it holds the same bytes, grouped by the packed lanes.
    for node in lowered.nodes:
        if node.op == "builtin.var" and node.id.startswith("weight.packed_for."):
            lanes = tuple(tensor_of(node.type).dtype.lanes)
            device_values[node.id] = device_values["weight"].reshape(N, -1, *lanes)
    arguments = tuple(output if spec["role"] == "result" else device_values[spec["value"]]
                      for spec in runtime.external_arguments)
    GeneratedTirCallGraphModule.prepare(runtime, *arguments)
    GeneratedTirCallGraphModule.run_into(runtime, *arguments)
    torch.cuda.synchronize()
    assert torch.isfinite(output).all(), "every FP32 output scalar must be written"
    torch.testing.assert_close(output.cpu(), expected, rtol=1e-4, atol=1e-4)
