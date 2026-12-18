# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise the portable GGUF capability contract without a GPU."""

import ast

import pytest

from flagmega import ir as fm
from flagmega.codegen.triton import render_triton_package
from flagmega.compiler import Compiler
from flagmega.errors import IRVerificationError
from flagmega.ir.formats.block_formats import require_block_format_trait
from flagmega.options import CompileOptions


AMD = "amd-gfx1100"
NVIDIA_INSTRUCTIONS = (
    "redux.sync", "shfl.sync", "dp4a", "fma.rn.ftz",
    "tanh.approx", "div.approx.ftz", "rcp.approx.ftz", "prefetch.global.L2", "tl.float8e4nv",
)


def assert_rdna_source(source):
    assert not {instruction for instruction in NVIDIA_INSTRUCTIONS if instruction in source}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "inline_asm_elementwise":
            assert isinstance(node.args[0], ast.Constant)
            assert node.args[0].value.split()[0] in {"v_perm_b32", "v_readfirstlane_b32"}


def projection(family, encoding):
    class Graph(fm.Module):
        def forward(self):
            k = 1024
            n = 128 if family == "interleaved_projection" else 32
            block_k = require_block_format_trait(encoding).superblock_k if encoding else 128
            block_n = 1 if encoding else 16
            x = self.input("x", fm.tensor_type("float32" if encoding and family != "matmul_glu" else "bfloat16", (1, k)))
            width = require_block_format_trait(encoding).row_bytes(k) if encoding else k
            weight_type = fm.tensor_type("uint8" if encoding else "float8_e4m3fn", (n, width))
            scale_type = fm.tensor_type("float32", (n // block_n, k // block_k))
            w = self.input("w", weight_type)
            s = self.input("s", scale_type)
            parameters = [x, w, s]
            attrs = dict(weight_block_n=block_n, weight_block_k=block_k, name="projection")
            if family == "matmul_glu":
                up = self.input("up", weight_type)
                up_scale = self.input("up_scale", scale_type)
                parameters.extend((up, up_scale))
                y = fm.F.nn.matmul_glu(
                    x, w, up, s, up_scale, activation="silu", activation_quantization="dynamic_fp8",
                    gate_weight_encoding=encoding, up_weight_encoding=encoding, **attrs,
                )
            elif family == "gated_block_fp8":
                gate = self.input("gate", fm.tensor_type("float32", (1, 4)))
                parameters.append(gate)
                y = fm.F.nn.gated_block_scaled_matmul(x, w, s, gate, **attrs)
            elif family == "interleaved_projection":
                y = fm.F.nn.interleaved_projection(x, w, s, feature_shape=(2, 32), weight_encoding=encoding, **attrs)
            else:
                y = fm.F.math.block_scaled_matmul(
                    x, w, s, weight_encoding=encoding, activation_quantization="dynamic_fp8",
                    **attrs,
                )
            self.function("main", parameters, (y,))

    return Graph(dialect="high_level", stage="imported", entry="main",
                 metadata={"tokens_per_call": 1}).build()


@pytest.mark.parametrize(("family", "encoding"), [
    *(("block_fp8", encoding) for encoding in ("IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0")),
    ("matmul_glu", "IQ4_XS"),
    ("matmul_glu", "Q4_K"),
    ("gated_block_fp8", "IQ4_XS"),
    ("interleaved_projection", "IQ4_XS"),
])
def test_gguf_uses_portable_simt(tmp_path, family, encoding):
    compiler = Compiler(CompileOptions(target=AMD))
    proposed = compiler.compile(projection(family, encoding), stop_after="propose-tir").module
    point = next(point for point in proposed.selection_points if point.id == "tir.projection")
    suffix = "gguf_simt" if family in ("block_fp8", "matmul_glu") else "simt"
    identity = f"tir.{family}.{suffix}"
    assert proposed.selection_map[point.id].candidate_id == identity
    candidate, = [candidate for candidate in point.candidates if candidate.id == identity]
    assert tuple(candidate.facts.get("requires", ())) == ()
    final = compiler.compile(proposed).module
    package = render_triton_package(final, tmp_path)
    source = (tmp_path / package["source"]).read_text()
    compile(source, package["source"], "exec")
    assert_rdna_source(source)


@pytest.mark.parametrize("family", ["block_fp8", "matmul_glu"])
def test_native_fp8_still_requires_hardware_capability(family):
    module = projection(family, None)
    with pytest.raises(IRVerificationError, match="fp8"):
        Compiler(CompileOptions(target=AMD)).compile(module, stop_after="propose-tir")
    for target in ("amd-gfx1201", "nvidia-sm90"):
        proposed = Compiler(CompileOptions(target=target)).compile(module, stop_after="propose-tir").module
        point = next(point for point in proposed.selection_points if point.id == "tir.projection")
        assert any(candidate.id == f"tir.{family}.simt" and "fp8" in candidate.facts["requires"]
                   for candidate in point.candidates)
        assert all(candidate.id != f"tir.{family}.gguf_simt" for candidate in point.candidates)


def partitioned_bf16_experts(mode):
    class Graph(fm.Module):
        def forward(self):
            args = tuple(self.input(name, fm.tensor_type(dtype, shape)) for name, dtype, shape in (
                ("activations", "bfloat16", (1, 2, 2, 128)),
                ("router_expert_ids", "int32", (1, 2)),
                ("down_input_scale", "float32", (3, 1)),
                ("down_weight", "bfloat16", (3, 2, 16, 128)),
                ("down_proj_scale", "float32", (3, 2, 1, 1)),
            ))
            result = fm.F.nn.partitioned_sparse_experts_down(*args, activation_quantization=mode, name="projection")
            self.function("main", args, (result,))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


def test_partitioned_bf16_experts_require_fp8_for_dynamic_activations():
    module = partitioned_bf16_experts("dynamic_fp8")
    with pytest.raises(IRVerificationError, match="fp8"):
        Compiler(CompileOptions(target=AMD)).compile(module, stop_after="propose-tir")


@pytest.mark.parametrize("target", ("amd-gfx1201", "nvidia-sm90"))
def test_partitioned_bf16_experts_render_dynamic_fp8_activations(tmp_path, target):
    module = partitioned_bf16_experts("dynamic_fp8")
    compiler = Compiler(CompileOptions(target=target))
    proposed = compiler.compile(module, stop_after="propose-tir").module
    point = next(point for point in proposed.selection_points if point.id == "tir.projection")
    candidate = next(candidate for candidate in point.candidates
                     if candidate.id == "tir.partitioned_sparse_experts_down.simt")
    assert "fp8" in candidate.facts["requires"]
    package = render_triton_package(compiler.compile(proposed).module, tmp_path)
    source = (tmp_path / package["source"]).read_text()
    compile(source, package["source"], "exec")
    assert ".to(tl.float8e4nv).to(tl.float32)" in source
    assert "(_fm_activation_quantized * _fm_activation_scale)[None, :]" in source


def test_partitioned_bf16_experts_require_no_fp8(tmp_path):
    module = partitioned_bf16_experts("none")
    compiler = Compiler(CompileOptions(target=AMD))
    proposed = compiler.compile(module, stop_after="propose-tir").module
    point = next(point for point in proposed.selection_points if point.id == "tir.projection")
    candidate, = point.candidates
    assert candidate.id == "tir.partitioned_sparse_experts_down.simt"
    assert not candidate.facts.get("requires")

    package = render_triton_package(compiler.compile(proposed).module, tmp_path)
    source = (tmp_path / package["source"]).read_text()
    compile(source, package["source"], "exec")
    assert_rdna_source(source)
    assert "_fm_activation_quantized" not in source
