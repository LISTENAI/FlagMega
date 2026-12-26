# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The block_fp8 template's locals never rebind a parameter named after an IR value."""

import ast
from math import ceil

import pytest

from flagmega import ir as fm
from flagmega.artifacts import write_artifact
from flagmega.compiler import Compiler
from flagmega.options import CompileOptions

N, K = 256, 1024
# Editable IR value names become the call's parameter names; each of these is
# also a local of kernels/quantized/block_fp8/_function.py.jinja.
ACTIVATION_NAMES = ("value", "n_mask", "weight_rows", "local_n_offsets", "destination_offsets")


def _fp8_projection(activation, output_lanes):
    """A packable FP8 projection: BF16 activations, FP32 output."""

    class Graph(fm.Module):

        def forward(self):
            value = self.input(activation, fm.tensor_type("bfloat16", (1, K)), id=activation)
            weight = self.input("weight", fm.tensor_type("float8_e4m3fn", (N, K)), id="weight")
            scale = self.input("weight_scale", fm.tensor_type("float32", (ceil(N / 128), ceil(K / 128))),
                               id="weight_scale")
            output = fm.F.math.block_scaled_matmul(value, weight, scale, weight_block_n=128, weight_block_k=128,
                                                   output_lanes=output_lanes, output_data_type="float32",
                                                   name="projection")
            self.function("main", (value, weight, scale), (output, ))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


def _native_projection(activation, encoding):
    row_bytes = K // 256 * {"IQ4_XS": 136, "Q4_K": 144}[encoding]

    class Graph(fm.Module):

        def forward(self):
            value = self.input(activation, fm.tensor_type("bfloat16", (1, K)), id=activation)
            weight = self.input("weight", fm.tensor_type("uint8", (N, row_bytes)), id="weight")
            scale = self.input("weight_scale", fm.tensor_type("float32", (ceil(N / 128), ceil(K / 128))),
                               id="weight_scale")
            output = fm.F.math.block_scaled_matmul(value, weight, scale, weight_block_n=128, weight_block_k=128,
                                                   weight_encoding=encoding, name="projection")
            self.function("main", (value, weight, scale), (output, ))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


def _artifact(tmp_path, module, target):
    lowered = Compiler(CompileOptions(target=target)).compile(module).module
    path = write_artifact(lowered, tmp_path / "artifact", target=target, emit_executable=True)
    source = (path / "generated_kernels.py").read_text()
    assert "# flagmega-kernel: block_fp8/" in source
    return path, source


def _call_function(source):
    """The rendered block_fp8 call function: its parameters and its body's bound names."""
    function = next(node for node in ast.walk(ast.parse(source))
                    if isinstance(node, ast.FunctionDef) and node.name.endswith("_projection"))
    parameters = [argument.arg for argument in function.args.args]
    bound = {target.id for node in ast.walk(function)
             for target in (node.targets if isinstance(node, ast.Assign) else
                            [node.target] if isinstance(node, (ast.For, ast.AugAssign, ast.AnnAssign)) else [])
             if isinstance(target, ast.Name)}
    return parameters, bound


def _assert_no_rebinding(source, activation):
    parameters, bound = _call_function(source)
    assert activation in parameters
    assert not bound & set(parameters), f"locals rebind parameters {sorted(bound & set(parameters))}"


# Pairwise covering matrices cover every (target, output_lanes / encoding) pair
# and every activation name without a redundant 70-compile Cartesian sweep.
FP8_LOCAL_NAME_CASES = [
    ("nvidia-sm90", (), "value"),
    ("nvidia-sm90", (8, ), "n_mask"),
    ("nvidia-sm120", (), "weight_rows"),
    ("nvidia-sm120", (8, ), "local_n_offsets"),
    ("amd-gfx1201", (), "destination_offsets"),
    ("amd-gfx1201", (8, ), "value"),
    ("nvidia-sm90", (), "destination_offsets"),
    ("nvidia-sm120", (8, ), "n_mask"),
    ("amd-gfx1201", (), "weight_rows"),
    ("nvidia-sm120", (), "local_n_offsets"),
]

NATIVE_LOCAL_NAME_CASES = [
    ("nvidia-sm90", "IQ4_XS", "value"),
    ("nvidia-sm90", "Q4_K", "n_mask"),
    ("nvidia-sm120", "IQ4_XS", "weight_rows"),
    ("nvidia-sm120", "Q4_K", "local_n_offsets"),
    ("amd-gfx1201", "IQ4_XS", "destination_offsets"),
    ("amd-gfx1201", "Q4_K", "value"),
    ("amd-gfx1100", "IQ4_XS", "n_mask"),
    ("amd-gfx1100", "Q4_K", "weight_rows"),
    ("nvidia-sm90", "IQ4_XS", "local_n_offsets"),
    ("amd-gfx1100", "Q4_K", "destination_offsets"),
]


@pytest.mark.parametrize(("target", "output_lanes", "activation"), FP8_LOCAL_NAME_CASES)
def test_fp8_projection_locals_never_rebind_a_parameter(tmp_path, target, output_lanes, activation):
    _, source = _artifact(tmp_path, _fp8_projection(activation, output_lanes), target)
    _assert_no_rebinding(source, activation)


@pytest.mark.parametrize(("target", "encoding", "activation"), NATIVE_LOCAL_NAME_CASES)
def test_native_projection_locals_never_rebind_a_parameter(tmp_path, target, encoding, activation):
    _, source = _artifact(tmp_path, _native_projection(activation, encoding), target)
    _assert_no_rebinding(source, activation)


@pytest.mark.gpu
@pytest.mark.nvidia
@pytest.mark.parametrize("activation", ACTIVATION_NAMES)
def test_packed_fp8_projection_with_any_activation_name_compiles_offline_for_sm120(tmp_path, monkeypatch,
                                                                                   activation):
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    flagtree_backend = pytest.importorskip("triton._flagtree_backend")
    from tests.codegen.triton.test_kernel_programs import import_source

    # The explicit offline CUDA target has no active GPU to autodetect.
    monkeypatch.setattr(flagtree_backend, "FLAGTREE_BACKEND", "nvidia")
    path, source = _artifact(tmp_path, _fp8_projection(activation, (8, )), "nvidia-sm120")
    parameters, _ = _call_function(source)
    kernel = import_source(path / "generated_kernels.py").flagmega_main
    types = {activation: "*bf16", "weight_scale": "*fp32"}
    signature = {name: types.get(name, "*fp8e4nv" if name.startswith("weight") else "*fp32")
                 for name in kernel.arg_names}
    assert set(parameters) <= set(signature)
    binary = triton.compile(ASTSource(kernel, signature), target=GPUTarget("cuda", 120, 32),
                            options={"num_warps": 4})
    assert binary.metadata.num_warps == 4


def _cooperative_graph(family, result_name):
    """A cooperative SM90 projection or GLU whose result (a call parameter) is ``result_name``."""
    n, k = 72, 256
    packed = fm.tensor_type(fm.vector_type("float8_e4m3fn", (2, 16)), (n, k // 32))
    scale = fm.tensor_type("float32", (1, 2))
    names = ("weight", "weight_scale") if family == "block_fp8" else ("gate_weight", "up_weight", "gate_scale",
                                                                    "up_scale")

    class Graph(fm.Module):

        def forward(self):
            value = self.input("value", fm.tensor_type("bfloat16", (1, k)), id="value")
            operands = [self.input(name, scale if name.endswith("scale") else packed, id=name) for name in names]
            common = dict(weight_block_n=128, weight_block_k=128, k_pack=2, k_vector=16,
                          activation_quantization="dynamic_fp8_sm90", name=result_name)
            if family == "block_fp8":
                output = fm.F.math.packed_block_scaled_matmul(value, *operands, **common)
            else:
                output = fm.F.nn.packed_matmul_glu(value, *operands, activation="silu", **common)
            sentinel = self.input("sentinel", fm.tensor_type("float32", (128, )), id="sentinel")
            self.function("main", (value, *operands, sentinel), (output, fm.F.math.add(sentinel, sentinel)))

    return Graph(dialect="nn", stage="frozen_constants", entry="main").build()


@pytest.mark.parametrize("family", ["block_fp8", "matmul_glu"])
@pytest.mark.parametrize("result_name", ["projection", "local_n_start", "local_n_offsets"])
def test_cooperative_wgmma_locals_never_rebind_a_parameter(tmp_path, family, result_name):
    if family == "block_fp8":
        from tests.codegen.triton.kernels.block_fp8.test_block_fp8_cooperative_wgmma import compile_projection as build
    else:
        from tests.codegen.triton.kernels.matmul_glu.test_matmul_glu_cooperative_wgmma import compile_glu as build

    module = build(_cooperative_graph(family, result_name))
    path = write_artifact(module, tmp_path / "artifact", target="nvidia-sm90", emit_executable=True)
    source = (path / "generated_kernels.py").read_text()
    assert f"# flagmega-kernel: {family}/cooperative_wgmma" in source
    merge, = (node for node in ast.walk(ast.parse(source))
              if isinstance(node, ast.FunctionDef) and node.name.endswith("__merge"))
    parameters = {argument.arg for argument in merge.args.args}
    bound = {target.id for node in ast.walk(merge)
             for target in (node.targets if isinstance(node, ast.Assign) else
                            [node.target] if isinstance(node, ast.For) else [])
             if isinstance(target, ast.Name)}
    assert result_name in parameters
    assert not bound & parameters, f"locals rebind parameters {sorted(bound & parameters)}"


@pytest.mark.parametrize("family", ["block_fp8", "matmul_glu"])
@pytest.mark.parametrize("renamed", [False, True], ids=["default", "local_n_offsets"])
def test_cpp_row_loop_declares_the_name_its_expressions_use(tmp_path, family, renamed):
    import re

    from flagmega.codegen.cpp.renderer import render_cpp_source_package

    # The projection's activation or the GLU's gate weight takes the local's name.
    if family == "block_fp8":
        activation = "local_n_offsets" if renamed else "value"
        module = _native_projection(activation, "IQ4_XS")
    else:
        from tests.codegen.triton.kernels.matmul_glu.test_native_gguf_local_rows import _module

        activation = "local_n_offsets" if renamed else "gate"
        module = _module("IQ4_XS", gate_name=activation)
    lowered = Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="cpp")).compile(module).module
    render_cpp_source_package(lowered, tmp_path)
    source = (tmp_path / "generated_kernels.cpp").read_text()
    loop, = re.findall(r"for \(ftt::dim_t (\w+) = ftt_thread;", source)
    assert loop != activation
    used = set(re.findall(r"\blocal_n_offsets\w*", source)) - {activation}
    assert used == {loop}, f"expressions use {sorted(used)} but the row loop declares {loop}"
