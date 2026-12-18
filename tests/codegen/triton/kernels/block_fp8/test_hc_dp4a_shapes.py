# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import importlib.util

import pytest
import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from flagmega import ir
from flagmega.codegen.triton import render_triton_package
from flagmega.runtime.backends.triton.kernels.nvidia.common.iq4_xs_dp4a import iq4_xs_dp4a_rows
from flagmega.compiler import Compiler
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.ir.schemas.execution_mesh import ExecutionMesh
from flagmega.ir.formats.block_scaled import _ggml_q8_1_quantize
from flagmega.ir.formats.quantized import decode_native_rows
from flagmega.selection import apply_plan, override_plan
from tests.codegen.triton.ttgir_checks import assert_no_layout_changes
from tests.codegen.triton.kernels.block_fp8.test_dequantized_runtime import _artifact, _require_sm90, _run
from tests.passes.test_execution_domain_generalization import _projection


CASES = [
    ("IQ4_XS", 260, 8192, 2), ("IQ4_XS", 260, 8192, 4), ("IQ4_XS", 256, 8192, 4),
    ("IQ4_XS", 8192, 256, 32), ("IQ4_XS", 8192, 256, 64),
    ("Q5_K", 260, 8192, 2), ("Q5_K", 260, 8192, 4),
]
FP32_CASES = [
    (n, 8192, tile, warps)
    for n in (260, 256)
    for tile, warps in ((1, 4), (1, 8), (1, 16), (2, 4), (2, 8), (2, 16), (4, 4), (4, 8), (4, 16))
] + [(8192, 256, tile, warps) for tile, warps in ((8, 4), (16, 4), (16, 8), (32, 4), (32, 8), (64, 8))]


def _candidate(graph, encoding, tile):
    compiler = Compiler()
    proposed = compiler.compile(graph, stop_after="propose-tir").module
    point = next(p for p in proposed.selection_points if p.id == "tir.projection")
    key = "iq4_xs_dp4a" if encoding == "IQ4_XS" else "q5_k_dp4a_v4"
    return compiler, proposed, next((c for c in point.candidates if c.parameters.get(key)
                                     and c.parameters.get("iq4_schedule", "pipelined_cs") == "pipelined_cs"
                                     and c.parameters.get("dp4a_tile_n") == tile
                                     and c.parameters.get("dp4a_warps") == 8), None)


def _compile_entry(path, kernel, signature):
    spec = importlib.util.spec_from_file_location("projection_geometry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    entry = getattr(module, kernel.get("entry_symbol", kernel["symbol"]))
    return triton.compile(ASTSource(entry, dict(zip(entry.arg_names, signature, strict=True))),
                          target=GPUTarget("cuda", 90, 32),
                          options={"num_warps": kernel["num_warps"], "enable_fp_fusion": False})


@pytest.mark.nvidia
@pytest.mark.parametrize("encoding,n,k,tile", CASES)
def test_hc_projection_candidate_and_ttgir(tmp_path, encoding, n, k, tile):
    graph = _projection(n, k, encoding=encoding, metadata={"execution_mesh": (1,)})
    compiler, proposed, candidate = _candidate(graph, encoding, tile)
    assert candidate is not None
    selected = apply_plan(proposed, override_plan(proposed, [("tir.projection", candidate.id)]))
    package = render_triton_package(compiler.compile(selected).module, tmp_path)
    kernel, = package["kernels"]
    assert kernel["grid"] == [n // tile, 1, 1]
    assert kernel["num_warps"] == 8
    assert kernel["requires_grid_wide_sync"] is False
    compiled = _compile_entry(tmp_path / package["source"], kernel, ("*fp32", "*u8", "*fp32", "*fp32"))
    ttgir = compiled.asm["ttgir"]
    (tmp_path / "projection.ttgir").write_text(ttgir)
    assert_no_layout_changes(ttgir)


def _projection_operands(encoding, n, k):
    rng = torch.Generator().manual_seed(37)
    size = 136 if encoding == "IQ4_XS" else 176
    packed = torch.randint(0, 256, (n, k // 256, size), dtype=torch.uint8, generator=rng)
    packed[..., :2] = torch.tensor([0, 12], dtype=torch.uint8)
    if encoding == "Q5_K":
        packed[..., 2:4] = torch.tensor([0, 12], dtype=torch.uint8)
    return {"x": torch.randn((1, k), generator=rng), "w": packed.reshape(n, -1),
            "s": torch.ones((n, k // 256))}


def _projection_reference(values, encoding):
    x, weight = (values[name] for name in ("x", "w"))
    codes, scale = _ggml_q8_1_quantize(x, fp32=True)
    # Keep the Q8_1 header's rounding, then accumulate independently in FP64.
    # FP32 Torch GEMV picks an input-size-dependent reduction tree.
    if encoding == "IQ4_XS":
        decoded = decode_native_rows(weight, encoding, logical_k=x.shape[-1])
        activation = (codes.double() * scale.double()).reshape_as(x)
        return (activation @ decoded.double().T).float()
    decoded, minima = decode_native_rows(weight, encoding, logical_k=x.shape[-1], return_group_minima=True)
    narrow = scale.half().double()
    activation = (codes.double() * narrow).reshape_as(x)
    code_sum = codes.sum(dim=-1)
    correction = (code_sum * scale.squeeze(-1)).half().double() - code_sum.double() * narrow.squeeze(-1)
    return (activation @ decoded.double().T - correction @ minima.double().T).float()


@pytest.mark.gpu
@pytest.mark.parametrize("encoding,n,k,tile", CASES)
def test_hc_projection_gpu_parity(tmp_path, encoding, n, k, tile):
    _require_sm90()
    graph = _projection(n, k, encoding=encoding, metadata={"execution_mesh": (1,)})
    values = _projection_operands(encoding, n, k)
    _, _, candidate = _candidate(graph, encoding, tile)
    assert candidate is not None
    expected = _projection_reference(values, encoding)
    actual = _run(_artifact(tmp_path, graph, candidate.id), values, (1, n), "float32")
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)


def _iq4_candidate(schedule, tile, warps):
    return f"tir.block_fp8.iq4_xs_dp4a_{schedule}_t{tile}w{warps}"


@pytest.mark.nvidia
@pytest.mark.parametrize("n,k,tile,warps", FP32_CASES)
def test_hc_fp32_projection_ttgir(tmp_path, n, k, tile, warps):
    graph = _projection(n, k, metadata={"execution_mesh": (1,)})
    compiler = Compiler()
    proposed = compiler.compile(graph, stop_after="propose-tir").module
    point = next(p for p in proposed.selection_points if p.id == "tir.projection")
    candidate = next((c for c in point.candidates if c.id == _iq4_candidate("fp32_simt", tile, warps)), None)
    assert candidate is not None
    assert candidate.parameters["iq4_exact_div"] is True
    selected = apply_plan(proposed, override_plan(proposed, [(point.id, candidate.id)]))
    package = render_triton_package(compiler.compile(selected).module, tmp_path)
    kernel, = package["kernels"]
    compiled = _compile_entry(tmp_path / package["source"], kernel, ("*fp32", "*u8", "*fp32", "*fp32"))
    ttgir = compiled.asm["ttgir"]
    (tmp_path / "projection.ttgir").write_text(ttgir)
    assert_no_layout_changes(ttgir)
    ptx = compiled.asm["ptx"]
    if k == 256 or tile == warps:
        assert compiled.metadata.shared == 0
        assert "bar.sync" not in ptx
    else:
        assert 0 < compiled.metadata.shared <= 512
        assert ptx.count("bar.sync") == 1


@triton.jit
def _aligned_fp32_projection(x, w, y, K: tl.constexpr, TILE: tl.constexpr):
    iq4_xs_dp4a_rows(x, w, y, K, TILE, 4, 8, True, SCHEDULE="fp32_simt")


@pytest.mark.nvidia
@pytest.mark.parametrize("k,tile,vector_loads", [(256, 8, 2), (8192, 4, 4)])
def test_hc_fp32_aligned_vector_loads(k, tile, vector_loads):
    source = ASTSource(_aligned_fp32_projection, signature={"x": "*fp32", "w": "*u8", "y": "*fp32"},
                       constexprs={"K": k, "TILE": tile})
    compiled = triton.compile(source, target=GPUTarget("cuda", 90, 32),
                              options={"num_warps": 4, "enable_fp_fusion": False})
    assert compiled.asm["ptx"].count("ld.global.nc.v4.f32") == vector_loads
    assert_no_layout_changes(compiled.asm["ttgir"])
    assert compiled.metadata.shared == 0


@pytest.mark.gpu
@pytest.mark.parametrize("n,k,tile,warps", FP32_CASES)
def test_hc_fp32_projection_gpu_parity(tmp_path, n, k, tile, warps):
    _require_sm90()
    graph = _projection(n, k, metadata={"execution_mesh": (1,)})
    values = _projection_operands("IQ4_XS", n, k)
    artifact = _artifact(tmp_path / "fp32", graph, _iq4_candidate("fp32_simt", tile, warps))
    actual = _run(artifact, values, (1, n), "float32")
    simt = _run(_artifact(tmp_path / "simt", graph, "tir.block_fp8.simt"), values, (1, n), "float32")
    torch.testing.assert_close(actual, simt, rtol=0, atol=1e-6)
    if k > 256:
        # On these inputs SIMT's FP32 summation exceeds the FP64 tolerance.
        # Scale by a power of two to preserve Q8_1 codes for the FP64 check.
        values["x"] *= 0.5
        actual = _run(artifact, values, (1, n), "float32")
    torch.testing.assert_close(actual, _projection_reference(values, "IQ4_XS"), rtol=0, atol=1e-5)


@pytest.mark.parametrize("n,k,tile,warps", [(8192, 256, 8, 8), (260, 8192, 8, 8)])
def test_hc_fp32_unsupported_geometry(n, k, tile, warps):
    graph = _projection(n, k, metadata={"execution_mesh": (1,)})
    proposed = Compiler().compile(graph, stop_after="propose-tir").module
    point = next(p for p in proposed.selection_points if p.id == "tir.projection")
    assert all(c.id != _iq4_candidate("fp32_simt", tile, warps) for c in point.candidates)


@pytest.mark.gpu
@pytest.mark.parametrize("n,k,tile,warps", [(8192, 256, 8, 4), (260, 8192, 4, 4)])
def test_hc_pipelined_nc_projection(tmp_path, n, k, tile, warps):
    _require_sm90()
    graph = _projection(n, k, metadata={"execution_mesh": (1,)})
    values = _projection_operands("IQ4_XS", n, k)
    nc = _run(_artifact(tmp_path / "nc", graph, _iq4_candidate("pipelined_nc", tile, warps)),
              values, (1, n), "float32")
    cs = _run(_artifact(tmp_path / "cs", graph, _iq4_candidate("pipelined_cs", tile, warps)),
              values, (1, n), "float32")
    torch.testing.assert_close(nc, cs, rtol=0, atol=0)
    torch.testing.assert_close(nc, _projection_reference(values, "IQ4_XS"), rtol=0, atol=1e-5)


SEMANTIC_CASES = [
    ("norm", False), ("norm", True), ("down_gate", False), ("down_gate", True), ("collapse", False),
]


def _semantic_case(kind, extra, count=4, width=2048, *, dynamic=False, output_dtype="float32", tokens=1):
    class Semantic(ir.Module):
        def forward(self):
            f = ir.F
            inputs = []
            mesh = ExecutionMesh.dynamic().to_data() if dynamic else (1,)
            ordinary = {"execution_mesh": mesh, "kernel_program_kind": "ordinary"}

            def arg(name, shape, dtype="float32"):
                value = self.input(name, ir.tensor_type(dtype, shape), id=name)
                inputs.append(value)
                return value

            shape = (tokens, count * width)
            if kind == "norm":
                streams = arg("streams", shape)
                residual = arg("residual", shape) if extra else None
                weight = arg("weight", (shape[-1],), "bfloat16")
                result = f.nn.hc_pre_norm(streams, residual, weight, hc_count=count, epsilon=1e-6,
                                          weight_bias=1.0, output_dtype=output_dtype, metadata=ordinary)
            elif kind == "down_gate":
                down = arg("down", (1, 256 + count if extra else 256))
                result = f.nn.hc_pre_down_gate(down, up_rank=256, metadata=ordinary)
            else:
                norm, up = arg("norm", shape), arg("up", shape)
                result = f.nn.hc_pre_collapse(norm, up, hc_count=count, stream_scale=1 / count, metadata=ordinary)
            outputs = f.tensors.get_items(result, 0, 1) if extra else (result,)
            self.function("main", tuple(inputs), outputs)

    return Semantic(dialect="high_level", stage="decomposed", entry="main").build()


def _semantic_package(path, kind, extra, *, dynamic=False, width=2048, output_dtype="float32", tokens=1):
    graph = _semantic_case(kind, extra, width=width, dynamic=dynamic, output_dtype=output_dtype, tokens=tokens)
    compiled = Compiler().compile(graph).module
    package = render_triton_package(compiled, path)
    kernel, = package["kernels"]
    tasks = 1
    if dynamic:
        family = f"hc_pre_{kind}"
        selected, = (f.dispatch.microkernel for f in compiled.kernel_definitions
                     if f.dispatch.microkernel.family == family)
        tile = selected.parameters["elements_per_program"]
        tasks = tokens * (4 if kind == "norm" else (width + tile - 1) // tile)
    assert kernel["grid"] == [tasks, 1, 1]
    assert kernel["program_kind"] == "ordinary"
    assert kernel["requires_grid_wide_sync"] is False
    return graph, kernel, path / package["source"]


@pytest.mark.nvidia
@pytest.mark.parametrize("kind,extra", SEMANTIC_CASES)
def test_hc_semantic_ops_lower_to_ordinary_kernels(tmp_path, kind, extra):
    graph, kernel, path = _semantic_package(tmp_path, kind, extra)
    type_codes = {ir.DType.FLOAT32: "*fp32", ir.DType.BFLOAT16: "*bf16"}
    fn, = graph.functions
    signature = tuple(type_codes[graph.node_map[node].type.dtype] for node in (*fn.parameters, *fn.outputs))
    compiled = _compile_entry(path, kernel, signature)
    ttgir = compiled.asm["ttgir"]
    (tmp_path / f"{kind}.ttgir").write_text(ttgir)
    assert_no_layout_changes(ttgir)


@pytest.mark.gpu
@pytest.mark.parametrize("kind,extra", SEMANTIC_CASES)
def test_hc_semantic_ops_gpu_parity(tmp_path, kind, extra):
    _require_sm90()
    _check_semantic_gpu_parity(tmp_path, kind, extra, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("width", (512, 1536, 2048, 4096))
@pytest.mark.parametrize("kind,extra,output_dtype", [
    ("norm", False, "float32"), ("norm", True, "float32"),
    ("norm", False, "bfloat16"), ("norm", True, "bfloat16"), ("collapse", False, "float32"),
])
def test_hc_dynamic_semantic_ops_gpu_parity(tmp_path, width, kind, extra, output_dtype):
    _require_sm90()
    _check_semantic_gpu_parity(tmp_path, kind, extra, atol=1e-6, dynamic=True,
                               width=width, output_dtype=output_dtype)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ("norm", "collapse"))
def test_hc_dynamic_multiple_tokens_and_partial_tile(tmp_path, kind):
    _require_sm90()
    _check_semantic_gpu_parity(tmp_path, kind, False, atol=1e-6, dynamic=True,
                               width=640, tokens=3, weight_scale=0.25)


@pytest.mark.gpu
def test_hc_dynamic_wide_norm_uses_chunked_fallback(tmp_path):
    _require_sm90()
    _check_semantic_gpu_parity(tmp_path, "norm", True, atol=1e-6, dynamic=True,
                               width=8192, weight_scale=0.25)


def _check_semantic_gpu_parity(tmp_path, kind, extra, *, atol, weight_scale=1.0, **options):
    graph, kernel, path = _semantic_package(tmp_path, kind, extra, **options)
    fn, = graph.functions
    rng = torch.Generator().manual_seed(835)
    values = {}
    for name in fn.parameters:
        t = graph.node_map[name].type
        value = torch.randn(tuple(d.fixed_value for d in t.shape), generator=rng)
        if name == "weight":
            value *= weight_scale
        values[name] = value.to(getattr(torch, t.dtype.value))
    expected = TorchEvaluator(DictWeightResolver({})).run(graph, values)
    spec = importlib.util.spec_from_file_location("grouped_stream_kernel", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    entry = getattr(module, kernel.get("entry_symbol", kernel["symbol"]))
    outputs = tuple(torch.empty_like(t, device="cuda") for t in expected)
    compiled = entry[tuple(kernel["grid"])](*(v.cuda() for v in values.values()), *outputs,
                                            num_warps=kernel["num_warps"], enable_fp_fusion=False)
    assert compiled.n_spills == 0
    ttgir = compiled.asm["ttgir"]
    (tmp_path / f"{kind}.ttgir").write_text(ttgir)
    assert_no_layout_changes(ttgir)
    for actual, reference in zip(outputs, expected, strict=True):
        torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=atol)
