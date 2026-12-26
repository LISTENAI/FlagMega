# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
import re
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import triton
import triton.language as tl

from flagmega import ir as fm
from flagmega.codegen.triton import render_triton_package
from flagmega.codegen.triton.templates import TritonTemplateRegistry
from flagmega.compiler import Compiler
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.ir.ops.nn.quantized.gated_block_scaled_matmul import GatedBlockScaledMatMul
from flagmega.selection import apply_plan, override_plan
from tests.codegen.triton.kernels.block_fp8.test_dequantized_runtime import _artifact, _require_sm90, _run

VARIANTS = [("tir.gated_block_fp8.iq4_xs_dp4a" + suffix, tile)
            for suffix, tile in (("_row2", 2), ("", 4), ("_row1", 1))]
V2_GEOMETRIES = [
    ("", 4, 4), ("_t8w8", 8, 8), ("_t8w4", 8, 4), ("_t16w8", 16, 8),
    ("_t16w16", 16, 16), ("_t32w16", 32, 16), ("_t32w32", 32, 32),
]
SPLIT_K_GEOMETRIES = [
    ("_t16w32", 16, 32), ("_t8w16", 8, 16), ("_t8w32", 8, 32), ("_t4w16", 4, 16),
]
V2_RUNTIME_VARIANTS = [(False, ""), (True, ""), (True, "_t8w8"), (True, "_t16w16"), (True, "_t32w32")]
V2_RUNTIME_VARIANTS += [(True, suffix) for suffix, _, _ in SPLIT_K_GEOMETRIES]


def _projection(k, *, gated=True):
    class Projection(fm.Module):
        def forward(self):
            value = self.input("value", fm.tensor_type("float32", (1, k)), id="value")
            weight = self.input("weight", fm.tensor_type("uint8", (2048, k // 256 * 136)), id="weight")
            scale = self.input("scale", fm.tensor_type("float32", (2048, k // 256)), id="scale")
            args = (value, weight, scale)
            matmul = fm.F.math.block_scaled_matmul
            if gated:
                gate = self.input("gate", fm.tensor_type("float32", (1, 4)), id="gate")
                args += (gate,)
                matmul = fm.F.nn.gated_block_scaled_matmul
            out = matmul(
                *args, weight_encoding="IQ4_XS", weight_block_n=1, weight_block_k=256,
                activation_quantization="ggml_q8_1_fp32", name="projection", metadata={"execution_mesh": (1,)},
            )
            self.function("main", args, (out,))

    return Projection(dialect="high_level", stage="imported", entry="main", metadata={"tokens_per_call": 1}).build()


def _values(k):
    rng = torch.Generator().manual_seed(1980)
    weight = torch.randint(0, 256, (2048, k // 256, 136), dtype=torch.uint8, generator=rng)
    weight[..., :2] = torch.tensor([0, 4], dtype=torch.uint8)
    return {"value": torch.randn((1, k), generator=rng), "weight": weight.flatten(1),
            "scale": torch.ones((2048, k // 256)), "gate": torch.tensor([[0.2, 0.5, -0.9, 1.0]])}


@lru_cache(maxsize=2)
def _proposed_4096(gated):
    compiler = Compiler()
    return compiler, compiler.compile(_projection(4096, gated=gated), stop_after="propose-tir").module


@pytest.mark.parametrize(("variant", "tile"), VARIANTS)
def test_gated_iq4_disjoint_whole_rows(tmp_path, variant, tile):
    compiler, proposed = _proposed_4096(True)
    selected = apply_plan(proposed, override_plan(proposed, (
        ("tir.projection", variant), ("launch.projection", f"{variant}.maxnreg-40"),
    )))
    package = render_triton_package(compiler.compile(selected).module, tmp_path)
    kernel, = package["kernels"]
    assert kernel["grid"] == [2048 // tile, 1, 1]
    assert kernel["num_warps"] == 4
    assert kernel["maxnreg"] == 40
    assert not kernel["requires_grid_wide_sync"]
    assert "_flagmega_iq4_xs_dp4a_tile(" in (tmp_path / package["source"]).read_text()


def test_gated_iq4_numpy_matches_torch():
    module = _projection(256)
    values = _values(256)
    expected, = TorchEvaluator(DictWeightResolver({})).run(module, values)
    actual = GatedBlockScaledMatMul.materialize_numpy(
        module.node_map["projection"], tuple(value.numpy() for value in values.values()), SimpleNamespace(numpy=np),
    )
    np.testing.assert_allclose(actual, expected.numpy(), rtol=0, atol=1e-5)


@pytest.mark.parametrize(
    ("gated", "suffix", "tile", "warps"),
    [(gated, *geometry) for gated in (False, True) for geometry in V2_GEOMETRIES]
    + [(True, *geometry) for geometry in SPLIT_K_GEOMETRIES],
)
def test_iq4_v2_renders_inline_row_tasks(tmp_path, gated, suffix, tile, warps):
    family = "gated_block_fp8" if gated else "block_fp8"
    variant = f"tir.{family}.iq4_xs_dp4a_v2{suffix}"
    compiler, proposed = _proposed_4096(gated)
    selected = apply_plan(proposed, override_plan(proposed, (
        ("tir.projection", variant), ("launch.projection", f"{variant}.maxnreg-56"),
    )))
    package = render_triton_package(compiler.compile(selected).module, tmp_path)
    kernel, = package["kernels"]
    assert kernel["grid"] == [2048 // tile, 1, 1]
    assert kernel["num_warps"] == warps
    assert kernel["maxnreg"] == 56
    assert not kernel["requires_grid_wide_sync"]
    source = (tmp_path / package["source"]).read_text()
    assert "\n    @triton.jit\n    def _flagmega_iq4_xs_dp4a_v2(" in source
    entry = "_flagmega_iq4_v2_fp32_simt" if gated else "_flagmega_iq4_xs_dp4a_v2"
    assert source.count(f"{entry}(") == 2
    assert "@triton.jit(noinline=True)" not in source
    assert "tl.div_rn(127.0, safe_max)" in source
    assert "tl.div_rn(1.0, inverse)" in source
    assert source.count("libdevice.round(") == 4
    assert "dot += _flagmega_iq4_v2_xor(dot, 1)" in source
    if gated:
        assert '"mul.rn.f32 $0, $1, $2;"' in source
        assert "st.shared.b32" in source
        assert "ld.shared.v4.f32" in source
        assert "@leader div.rn.f32" in source
        assert "ld.global.nc.v2.u32" in source
        assert "stripe_pack: tl.constexpr" in source
        assert "if pair + 1 < pairs:" in source


@triton.jit
def _compare_q8_parameters(
    maxima, expected, actual, reference: tl.constexpr, subwarp: tl.constexpr,
    broadcast: tl.constexpr, pack: tl.constexpr,
):
    lane = tl.arange(0, 32)
    stripe = lane & (pack - 1)
    maximum = tl.load(maxima + tl.program_id(0) * (4 * pack) + (lane >> 3) * pack + stripe)
    inverse, scale = reference(maximum)
    subwarp_inverse, subwarp_scale = subwarp(maximum, lane, pack)
    leader = (lane & 24) + stripe
    offset = tl.program_id(0) * 64 + lane
    tl.store(expected + offset, inverse)
    tl.store(expected + offset + 32, scale)
    tl.store(actual + offset, broadcast(subwarp_inverse, leader))
    tl.store(actual + offset + 32, broadcast(subwarp_scale, leader))


@pytest.mark.gpu
@pytest.mark.parametrize("pack", [1, 2, 4])
def test_gated_iq4_subwarp_q8_parameters_match_reference_bits(tmp_path, pack):
    _require_sm90()
    template = TritonTemplateRegistry().root / "kernels/_shared/ggml/_iq4_xs_dp4a_v2.py.jinja"
    source = tmp_path / "q8_parameters.py"
    source.write_text("import triton\nimport triton.language as tl\n" + template.read_text())
    spec = spec_from_file_location(source.stem, source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    rng = torch.Generator().manual_seed(35)
    random = torch.randint(0, 0x7f800000, (4096,), generator=rng, dtype=torch.int32).view(torch.float32)
    edge_cases = torch.tensor(
        [0, 0x80000000, 1, 0x7fffff, 0x800000, 0x7f7fffff, 0x7f800000, 0x7fc00000,
         0x3f800000, 0x3f800001, 2, 0x7ffffe, 0x800001, 0x7f7ffffe, 0x42fe0000, 0xbf800000],
        dtype=torch.uint32,
    ).view(torch.float32)
    maxima = torch.cat((random, edge_cases)).cuda()
    programs = maxima.numel() // (4 * pack)
    expected = torch.empty(programs * 64, device="cuda")
    actual = torch.empty_like(expected)
    _compare_q8_parameters[(programs,)](
        maxima, expected, actual, module._flagmega_iq4_v2_q8_parameters,
        module._flagmega_iq4_v2_q8_parameters_subwarp, module._flagmega_iq4_v2_shfl_idx_reg,
        pack, num_warps=1,
    )
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.gpu
@pytest.mark.parametrize("k", [256, 512, 2048, 4096])
@pytest.mark.parametrize(("variant", "tile"), VARIANTS)
def test_gated_iq4_gpu_matches_simt_and_evaluator(tmp_path, k, variant, tile):
    _require_sm90()
    module = _projection(k)
    values = _values(k)
    expected, = TorchEvaluator(DictWeightResolver({})).run(module, values)
    baseline = _run(_artifact(tmp_path / "simt", module, "tir.gated_block_fp8.simt"), values, (1, 8192), "float32")
    if k == 256:
        storage = torch.empty(values["weight"].numel() + 1, dtype=torch.uint8, device="cuda")
        unaligned = storage[1:].reshape_as(values["weight"])
        unaligned.copy_(values["weight"])
        values["weight"] = unaligned
    actual = _run(_artifact(tmp_path / "dp4a", module, variant), values, (1, 8192), "float32")
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-4)
    torch.testing.assert_close(actual, baseline, rtol=0, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("gated", "variant"),
    [(gated, f"iq4_xs_dp4a_v2{suffix}") for gated, suffix in V2_RUNTIME_VARIANTS]
    + [(True, "iq4_xs_magic_t16w16")],
)
@pytest.mark.parametrize("unaligned", [False, True])
def test_iq4_v2_gpu_matches_simt_and_evaluator(tmp_path, gated, variant, unaligned):
    _require_sm90()
    module = _projection(4096, gated=gated)
    values = _values(4096)
    if not gated:
        values.pop("gate")
    rng = torch.Generator().manual_seed(4096)
    headers = values["weight"].reshape(2048, 16, 136)[..., :2]
    delta = ((torch.rand(headers.shape[:-1], generator=rng) - 0.5) * 0.0005).half()
    headers.copy_(delta.view(torch.uint8).reshape_as(headers))
    values["value"][0, :32] = values["value"][0, 64:96] = 0

    family = "gated_block_fp8" if gated else "block_fp8"
    shape = (1, 8192 if gated else 2048)
    expected, = TorchEvaluator(DictWeightResolver({})).run(module, values)
    baseline = _run(_artifact(tmp_path / "simt", module, f"tir.{family}.simt"), values, shape, "float32")
    if unaligned:
        for name in ("weight", "value"):
            tensor = values[name]
            storage = torch.empty(tensor.numel() + 1, dtype=tensor.dtype, device="cuda")
            values[name] = storage[1:].reshape_as(tensor)
            values[name].copy_(tensor)
    actual = _run(_artifact(tmp_path / "dp4a", module, f"tir.{family}.{variant}"),
                  values, shape, "float32")
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-4)
    torch.testing.assert_close(actual, baseline, rtol=0, atol=0 if gated else 1e-4)
    if gated:
        assert torch.equal(actual.view(torch.int32), baseline.view(torch.int32))


def test_gated_iq4_magic_float_row_tasks(tmp_path):
    variant = "tir.gated_block_fp8.iq4_xs_magic_t16w16"
    compiler = Compiler()
    proposed = compiler.compile(_projection(4096), stop_after="propose-tir").module
    selected = apply_plan(proposed, override_plan(proposed, (
        ("tir.projection", variant), ("launch.projection", f"{variant}.maxnreg-48"),
    )))
    package = render_triton_package(compiler.compile(selected).module, tmp_path)
    kernel, = package["kernels"]
    assert kernel["grid"] == [128, 1, 1]
    assert kernel["num_warps"] == 16
    assert kernel["maxnreg"] == 48
    source = (tmp_path / package["source"]).read_text()
    assert "0x4b400000" in source and "12583040.0" in source
    assert "_flagmega_iq4_v2_lookup_and_fma_one" in source


@pytest.mark.parametrize(("suffix", "tile", "warps"), V2_GEOMETRIES)
@pytest.mark.parametrize("rounding", [None, "away", "even"])
def test_gated_iq4_int8_selection(tmp_path, suffix, tile, warps, rounding):
    int8 = rounding is not None
    family = "iq4_xs_int8_dp4a" if int8 else "iq4_xs_dp4a_v2"
    rounding_suffix = "_rni" if rounding == "even" else ""
    variant = f"tir.gated_block_fp8.{family}{suffix}{rounding_suffix}"
    compiler = Compiler()
    proposed = compiler.compile(_projection(4096), stop_after="propose-tir").module
    point = next(point for point in proposed.selection_points if point.id == "tir.projection")
    candidate = next((candidate for candidate in point.candidates if candidate.id == variant), None)
    assert candidate is not None, variant
    selected = apply_plan(proposed, override_plan(proposed, (
        ("tir.projection", variant), ("launch.projection", f"{variant}.maxnreg-48"),
    )))
    package = render_triton_package(compiler.compile(selected).module, tmp_path)
    kernel, = package["kernels"]
    assert kernel["grid"] == [2048 // tile, 1, 1]
    assert kernel["num_warps"] == warps
    assert kernel["maxnreg"] == 48
    source = (tmp_path / package["source"]).read_text()
    assert source.count("_flagmega_iq4_xs_dp4a_v2(") == (2 if int8 else 1)
    assert source.count("_flagmega_iq4_v2_fp32_simt(") == (1 if int8 else 2)
    if int8:
        assert f"False, {rounding == 'even'}," in source.split("_flagmega_iq4_xs_dp4a_v2(")[-1]


@triton.jit
def _run_int8_rows(
    value, weight, output, gate, rows: tl.constexpr, tile: tl.constexpr, warps: tl.constexpr,
):
    rows(value, weight, output, gate, tl.program_id(0) * tile, 2048, 4096,
         tile, warps, 8, True, True, EXACT_DIV=False)


@pytest.mark.gpu
@pytest.mark.parametrize(("tile", "warps"), [(t, w) for _, t, w in V2_GEOMETRIES])
def test_gated_iq4_int8_geometry(tmp_path, tile, warps):
    _require_sm90()
    template = TritonTemplateRegistry().root / "kernels/_shared/ggml/_iq4_xs_dp4a_v2.py.jinja"
    source = tmp_path / "int8_rows.py"
    source.write_text("import triton\nimport triton.language as tl\n"
                      "import triton.experimental.tle.language as tle\n"
                      "from triton.language.extra import libdevice\n" + template.read_text())
    spec = spec_from_file_location(source.stem, source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)

    values = _values(4096)
    values["value"][0, :32] = 0
    expected, = TorchEvaluator(DictWeightResolver({})).run(_projection(4096), values)
    actual = torch.empty((1, 8192), device="cuda")
    compiled = _run_int8_rows[(2048 // tile,)](
        values["value"].cuda(), values["weight"].cuda(), actual, values["gate"].cuda(),
        module._flagmega_iq4_xs_dp4a_v2, tile, warps, num_warps=warps,
    )
    similarity = torch.nn.functional.cosine_similarity(actual.cpu().double(), expected.double())
    assert similarity.item() > 0.99999
    assert compiled.n_spills == 0
    assert not re.search(r"\bcall(?:\.uni)?\b", compiled.asm["ptx"], re.IGNORECASE)
    binary = tmp_path / "projection.cubin"
    binary.write_bytes(compiled.asm["cubin"])
    sass = subprocess.check_output([triton.knobs.nvidia.nvdisasm.path, str(binary)], text=True)
    assert not re.search(r"\bCALL(?:\.[A-Z]+)*\s", sass)


@pytest.mark.gpu
@pytest.mark.parametrize("schedule", ["v3", "pipelined_cs"])
@pytest.mark.parametrize(("tile", "warps"), [(4, 4), (8, 4), (16, 4), (8, 8), (16, 8), (16, 16)])
def test_short_iq4_row_tasks_match_simt(tmp_path, schedule, tile, warps):
    _require_sm90()
    k = 512
    module = _projection(k, gated=False)
    values = _values(k)
    del values["gate"]
    suffix = f"_{schedule}_t{tile}w{warps}"
    if schedule == "v3" and warps == 4:
        suffix = "" if tile == 4 else f"_row{tile}"
    actual = _run(_artifact(tmp_path / "dp4a", module, f"tir.block_fp8.iq4_xs_dp4a{suffix}"),
                  values, (1, 2048), "float32")
    baseline = _run(_artifact(tmp_path / "simt", module, "tir.block_fp8.simt"), values, (1, 2048), "float32")
    torch.testing.assert_close(actual, baseline, rtol=0, atol=1e-4)
