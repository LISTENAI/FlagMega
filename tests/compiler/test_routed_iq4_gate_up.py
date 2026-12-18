# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Routed IQ4 gate/up fusion through the SM90 compiler."""
import pytest
import torch

from flagmega import ir
from flagmega.compiler import Compiler
from flagmega.importer.models.qwen4_moe.decoder import feature_slice, linear
from flagmega.ir.ops.core import construction_scope
from tests.codegen.triton.ttgir_checks import assert_no_layout_changes
from tests.devices import is_nvidia_sm90


def _layer_module(*, with_logits=False):
    builder = ir.IRBuilder(dialect="high_level", stage="imported", metadata={"tokens_per_call": 1})
    value_type = ir.tensor_type("float32", (1, 512))
    ids_type = ir.tensor_type("int32", (1, 2))
    bank_type = ir.tensor_type("uint8", (4, 32, 272))
    down_type = ir.tensor_type("float32", (32, 32))
    value = builder.var("value", value_type)
    ids = builder.var("ids", ids_type)
    gate = builder.var("gate", bank_type)
    up = builder.var("up", bank_type)
    down = builder.var("down", down_type)
    with construction_scope(builder):
        flat_gate, flat_up = (ir.F.tensors.reshape(bank, (4, 32 * 272)) for bank in (gate, up))
        results = []
        for route in range(2):
            index = ir.F.tensors.reshape(feature_slice(ids, route, route + 1), (1,))
            g, u = (
                linear(value, ir.F.tensors.reshape(ir.F.nn.embedding(index, bank), (32, 272),
                                                   metadata={"gguf_encoding": "IQ4_XS"}),
                       output_dtype="float32")
                for bank in (flat_gate, flat_up)
            )
            results.append(linear(ir.F.math.mul(ir.F.math.silu(g), u), down))
        result = ir.F.math.add(*results)
    formals = (value, ids, gate, up, down)
    builder.function("layer", formals, (result,), attrs={"reusable": True})
    actuals = tuple(builder.var("arg_" + str(i), node.type) for i, node in enumerate(formals))
    output = builder.call("builtin.call", actuals, result.type, id="invoke", attrs={"callee": "layer"})
    outputs = (output,)
    if with_logits:
        weight = builder.var("logits_weight", ir.tensor_type("uint8", (32, 420)))
        with construction_scope(builder):
            scale = ir.F.builtin.splat_const(ir.tensor_type("float32", (32, 2)), 1.)
            logits = ir.F.math.block_scaled_matmul(
                actuals[0], weight, scale, weight_encoding="Q6_K", weight_block_n=1, weight_block_k=256,
                activation_quantization="ggml_q8_1", name="logits", metadata={"execution_mesh": (1,)},
            )
        actuals += (weight,)
        outputs += (logits,)
    builder.function("main", actuals, outputs)
    return builder.build(entry="main")


def test_routed_gate_up_fuses_before_vectorization():
    source = _layer_module()
    fused = Compiler().compile(source, stop_after="hoist-call-invariants").module
    route, = (node for node in fused.nodes if node.op == "nn.routed_bank_gate_up")
    assert not any(node.op in {"nn.embedding", "math.block_scaled_matmul"} for node in fused.nodes)
    assert len([node for node in fused.nodes if node.op == "tensors.slice" and node.inputs == (route.id,)]) == 2
    assert fused.node_map[route.inputs[2]].type == ir.tensor_type("uint8", (4, 32, 272))
    ir.verify_module(fused)


    from flagmega.evaluator import DictWeightResolver, TorchEvaluator

    rng = torch.Generator().manual_seed(621)
    value = torch.randn((1, 512), generator=rng)
    value[:, :32] = 0
    banks = torch.randint(0, 256, (2, 4, 32, 2, 136), dtype=torch.uint8, generator=rng)
    banks[..., :2] = torch.tensor([0, 2], dtype=torch.uint8)
    down = torch.randn((32, 32), generator=rng)
    args = (value, torch.tensor([[3, 1]], dtype=torch.int32), *banks.flatten(-2).unbind(), down)
    inputs = {f"arg_{i}": value for i, value in enumerate(args)}
    evaluator = TorchEvaluator(DictWeightResolver({}))
    (expected,) = evaluator.run(source, inputs)
    (actual,) = evaluator.run(fused, inputs)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_routed_gate_up_and_logits_keep_independent_launches(tmp_path):
    from flagmega.codegen.triton import render_triton_package
    from flagmega.selection import apply_plan, override_plan

    compiler = Compiler()
    proposed = compiler.compile(_layer_module(with_logits=True), stop_after="propose-tir").module
    selected = apply_plan(proposed, override_plan(proposed, (("tir.logits", "tir.block_fp8.q6_k_dp4a"),)))
    module = compiler.compile(selected).module
    plan = module.metadata["kernel_program_partition"]
    direct, = (p for p in plan if any(call.endswith(".routed_bank_gate_up") for call in p["calls"]))
    direct_call, = direct["calls"]
    variant = "tir.routed_bank_gate_up.dp4a_iq4_xs_v4_t4w4"
    assert module.selection_map[f"tir.{direct_call}"].candidate_id == variant
    assert module.selection_map[f"launch.{direct_call}"].candidate_id == f"{variant}.maxnreg-40"
    logits, = (p for p in plan if p["calls"] == ("logits",))
    assert tuple(direct["grid"]) == (16, 1, 1)
    assert direct["num_warps"] == 4 and direct["maxnreg"] == 40
    assert tuple(logits["grid"]) == (4, 1, 1)
    assert logits["num_warps"] == 2 and logits["maxnreg"] == 64
    packaged = render_triton_package(module, tmp_path)
    assert packaged["kernel_program_schema"] == "flagmega.kernel-programs/v6-structured"
    for name in (direct_call, "logits"):
        launch, = (kernel for kernel in packaged["kernels"] if name in kernel["calls"])
        assert launch["program_kind"] == "ordinary"
        assert not launch["requires_grid_wide_sync"]
    ir.emit_module(module, tmp_path / "scoped.py")
    text = (tmp_path / "scoped.script").read_text()
    assert "T.Transfer(" not in text


@pytest.mark.parametrize(("tile", "warps"), [(4, 4), (8, 4), (16, 8)])
def test_routed_gate_up_accepts_variant_launch_geometry(tile, warps):
    from flagmega.selection import apply_plan, override_plan

    compiler = Compiler()
    proposed = compiler.compile(_layer_module(), stop_after="propose-tir").module
    point, = (p for p in proposed.selection_points if p.id.endswith(".routed_bank_gate_up")
              and p.id.startswith("tir."))
    candidate = f"tir.routed_bank_gate_up.dp4a_iq4_xs_t{tile}w{warps}"
    selected = apply_plan(proposed, override_plan(proposed, (
        (point.id, candidate),
        ("launch." + point.id.removeprefix("tir."), candidate + ".maxnreg-40"),
    )))
    module = compiler.compile(selected).module
    direct, = (p for p in module.metadata["kernel_program_partition"]
               if any(call.endswith(".routed_bank_gate_up") for call in p["calls"]))
    assert tuple(direct["grid"]) == (64 // tile, 1, 1)
    assert direct["num_warps"] == warps and direct["maxnreg"] == 40


def test_routed_gate_up_v3_accepts_one_wave_geometry(tmp_path):
    from flagmega.codegen.triton import render_triton_package
    from flagmega.selection import apply_plan, override_plan

    compiler = Compiler()
    proposed = compiler.compile(_layer_module(), stop_after="propose-tir").module
    point, = (p for p in proposed.selection_points if p.id.startswith("tir.")
              and p.id.endswith(".routed_bank_gate_up"))
    candidate = "tir.routed_bank_gate_up.dp4a_iq4_xs_v3_t32w8"
    selected = apply_plan(proposed, override_plan(proposed, (
        (point.id, candidate),
        ("launch." + point.id.removeprefix("tir."), candidate + ".maxnreg-48"),
    )))
    module = compiler.compile(selected).module
    direct, = (p for p in module.metadata["kernel_program_partition"]
               if any(call.endswith(".routed_bank_gate_up") for call in p["calls"]))
    assert tuple(direct["grid"]) == (2, 1, 1)
    assert direct["num_warps"] == 8 and direct["maxnreg"] == 48
    render_triton_package(module, tmp_path)
    assert any("routed_gate_up_v3(" in path.read_text() for path in tmp_path.rglob("*.py"))


@pytest.mark.gpu
def test_routed_gate_up_fp32_q8_1_codes():
    if not is_nvidia_sm90():
        pytest.skip("requires SM90")
    import triton
    import triton.language as tl

    from flagmega.runtime.backends.triton.kernels.portable.routed_bank_gate_up import _quantize_q8_1
    from flagmega.ir.formats.block_scaled import _ggml_q8_1_quantize

    @triton.jit
    def quantize(source, codes, scales):
        lanes = tl.arange(0, 32)
        positions = tl.program_id(0) * 32 + lanes
        values = tl.load(source + positions)
        code, scale = _quantize_q8_1(values, tl.max(tl.abs(values), 0))
        tl.store(codes + positions, code)
        tl.store(scales + tl.program_id(0) + tl.zeros((32,), tl.int32), scale, lanes == 0)

    rng = torch.Generator().manual_seed(621)
    random = torch.randn((256, 32), generator=rng)
    ties = (torch.arange(-16, 16, dtype=torch.float32) + 0.5) / 128
    ties[0] = 127 / 128
    # Include opposite-sign ties, a zero group, and groups with small FP32 scales.
    groups = torch.cat((random, random * 1e-12, random * 1e-33, ties[None],
                        -ties[None], torch.zeros((1, 32))))
    groups = groups.cuda()
    expected_codes, expected_scales = _ggml_q8_1_quantize(groups.reshape(1, -1), fp32=True)
    codes = torch.empty_like(groups, dtype=torch.int32)
    scales = torch.empty(groups.shape[0], device="cuda")
    quantize[(groups.shape[0],)](groups, codes, scales, num_warps=1, enable_fp_fusion=False)
    torch.testing.assert_close(codes, expected_codes.view_as(codes).int(), rtol=0, atol=0)
    # The refined reciprocal can round the FP32 scale a couple of ULPs away.
    expected_scales = expected_scales.view_as(scales)
    ulps = (scales.view(torch.int32) - expected_scales.view(torch.int32)).abs()
    assert ulps.max().item() <= 2


def _simt_iq4_projection(tmp_path):
    import runpy

    from flagmega.codegen.triton.templates import TritonTemplateRegistry

    template = TritonTemplateRegistry().environment.get_template("kernels/_shared/ggml/_iq4_xs_simt.py.jinja")
    source = template.render(tn=16, gated_iq4=False)
    path = tmp_path / "simt_iq4_projection.py"
    path.write_text(
        "import triton\nimport triton.language as tl\n"
        "from flagmega.runtime.backends.triton.kernels.portable.ggml_dequant import "
        "q8_1_dequantize as _flagmega_ggml_q8_1_dequantize\n"
        + source
        + """
@triton.jit
def project(x, weight, output, K: tl.constexpr):
    row = tl.program_id(0) * 16 + tl.arange(0, 16)
    _flagmega_iq4_xs_linear_local_tile(x, weight, output, row * (K // 256 * 136),
                                      row, row < 4096, K, True, True)

@triton.jit
def silu_mul(gate, up, output):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    g = tl.load(gate + i)
    u = tl.load(up + i)
    tl.store(output + i, (g * tl.sigmoid(g)) * u)
"""
    )
    kernels = runpy.run_path(str(path))
    return kernels["project"], kernels["silu_mul"]


@pytest.mark.gpu
@pytest.mark.parametrize(("k", "offset", "variant"), [
    (256, 0, "v2"), (2048, 1, "v2"),
    (256, 0, "v3"), (256, 1, "v3"), (2048, 0, "v3"), (2048, 1, "v3"),
    *((k, offset, variant) for k in (256, 2048) for offset in (0, 1)
      for variant in ("v4_dp4a", "v4_simt", "v4_simt_t16w16")),
])
def test_routed_gate_up_gpu_matches_iq4_reference(k, offset, variant, tmp_path):
    if not is_nvidia_sm90():
        pytest.skip("requires SM90")
    from flagmega.runtime.backends.triton.kernels.portable.routed_bank_gate_up import routed_gate_up_v2, routed_gate_up_v3, routed_gate_up_v4
    from flagmega.ir.formats.block_scaled import ggml_q8_1_dequantize
    from flagmega.ir.formats.quantized import decode_native_rows

    rng = torch.Generator().manual_seed(621)
    n, routes = 512, 8
    shape = (routes + 1, n, k // 256, 136)
    banks = []
    for _ in range(2):
        packed = torch.randint(0, 256, shape, dtype=torch.uint8, generator=rng)
        packed[..., :2] = torch.tensor([0, 2], dtype=torch.uint8)
        bank = torch.empty(packed.numel() + offset, device="cuda", dtype=torch.uint8)[offset:].view(shape)
        bank.copy_(packed)
        assert bank.data_ptr() % 8 == offset
        banks.append(bank)
    source = torch.randn((1, k), generator=rng).cuda()
    value = torch.empty(k + offset, device="cuda")[offset:].view_as(source)
    value.copy_(source)
    value[:, :32] = 0.
    if variant.startswith("v4"):
        ties = (torch.arange(-16, 16, device="cuda", dtype=torch.float32) + 0.5) / 128
        ties[0] = 127 / 128
        value[:, 32:64] = ties
        value[:, 64:96] = -ties
    ids = torch.arange(routes, 0, -1, device="cuda")
    quantized = ggml_q8_1_dequantize(value, fp32=True).double()
    routed_weights = [bank.index_select(0, ids).reshape(routes * n, -1) for bank in banks]
    # Use FP64 accumulation for the independent oracle and round each projection
    # to FP32. The SIMT check below covers the exact FP32 reduction order.
    gate, up = [
        (quantized @ decode_native_rows(bank, "IQ4_XS", logical_k=k).double().T).float().view(routes, n)
        for bank in routed_weights
    ]
    expected = torch.nn.functional.silu(gate) * up
    output = torch.empty_like(expected)
    if variant == "v2":
        tile, warps = 16, 8
        routed_gate_up_v2[(routes * n // tile,)](
            value, ids, *banks, output, k, n, tile, warps, 4, offset == 0, offset == 0,
            num_warps=warps, maxnreg=64, enable_fp_fusion=False,
        )
    else:
        fp32_simt = variant.startswith("v4_simt")
        tile, warps = (16, 16) if variant == "v4_simt_t16w16" else (32, 8)
        kernel = routed_gate_up_v3 if variant == "v3" else routed_gate_up_v4
        arithmetic = {} if variant == "v3" else {"FP32_SIMT": fp32_simt}
        kernel[(routes * n // tile,)](
            value, ids, *banks, output, k, n, tile, warps,
            offset == 0, offset == 0, offset == 0, ".cs", True, not fp32_simt,
            num_warps=warps, maxnreg=64, enable_fp_fusion=True, **arithmetic,
        )
        project, silu_mul = _simt_iq4_projection(tmp_path)
        for weight, destination in zip(routed_weights, (gate, up), strict=True):
            project[(routes * n // 16,)](value, weight, destination, k, num_warps=4, enable_fp_fusion=True)
        simt = torch.empty_like(output)
        silu_mul[(routes * n // 256,)](gate, up, simt)
        torch.testing.assert_close(output, simt, rtol=0, atol=0 if fp32_simt else 5e-6)
    torch.testing.assert_close(output, expected, rtol=0, atol=5e-6)


@pytest.mark.parametrize(("arithmetic", "warps"), [("dp4a", 8), ("simt", 8), ("simt", 16)])
def test_routed_gate_up_v4_renders_selected_arithmetic(tmp_path, arithmetic, warps):
    from flagmega.codegen.triton import render_triton_package
    from flagmega.selection import apply_plan, override_plan

    compiler = Compiler()
    proposed = compiler.compile(_layer_module(), stop_after="propose-tir").module
    point, = (p for p in proposed.selection_points if p.id.startswith("tir.")
              and p.id.endswith(".routed_bank_gate_up"))
    candidate = f"tir.routed_bank_gate_up.{arithmetic}_iq4_xs_v4_t16w{warps}"
    selected = apply_plan(proposed, override_plan(proposed, (
        (point.id, candidate),
        ("launch." + point.id.removeprefix("tir."), candidate + ".maxnreg-64"),
    )))
    module = compiler.compile(selected).module
    direct, = (p for p in module.metadata["kernel_program_partition"]
               if any(call.endswith(".routed_bank_gate_up") for call in p["calls"]))
    assert tuple(direct["grid"]) == (4, 1, 1)
    assert direct["num_warps"] == warps and direct["maxnreg"] == 64
    render_triton_package(module, tmp_path)
    calls = [line for path in tmp_path.rglob("*.py") for line in path.read_text().splitlines()
             if "routed_gate_up_v4(" in line]
    assert calls
    assert all(f"FP32_SIMT={arithmetic == 'simt'}" in call for call in calls)
    assert all(f"PIPELINE={arithmetic == 'dp4a'}" in call for call in calls)


@pytest.mark.parametrize(("tile", "warps", "cache", "direct"), [
    (4, 4, ".cg", True),
    (8, 4, "", False),
    (16, 16, ".cs", True),
    (32, 8, ".cg", False),
])
def test_routed_gate_up_renders_pipelined_schedule(tmp_path, tile, warps, cache, direct):
    from flagmega.codegen.triton import render_triton_package
    from flagmega.selection import apply_plan, override_plan

    compiler = Compiler()
    proposed = compiler.compile(_layer_module(), stop_after="propose-tir").module
    point, = (p for p in proposed.selection_points if p.id.startswith("tir.")
              and p.id.endswith(".routed_bank_gate_up"))
    variant = f"dp4a_iq4_xs_v4_t{tile}w{warps}"
    if cache != ".cs":
        variant += "_" + (cache[1:] or "default")
    if direct:
        variant += "_no_smem"
    candidate = f"tir.routed_bank_gate_up.{variant}"
    selected = apply_plan(proposed, override_plan(proposed, (
        (point.id, candidate),
        ("launch." + point.id.removeprefix("tir."), candidate + ".maxnreg-56"),
    )))
    module = compiler.compile(selected).module
    render_triton_package(module, tmp_path)
    calls = [line for path in tmp_path.rglob("*.py") for line in path.read_text().splitlines()
             if "routed_gate_up_v4(" in line]
    assert calls
    assert all(f'"{cache}"' in call and "PIPELINE=True" in call and "EXACT_DIV=True" in call
               and f"NO_SMEM={direct}" in call for call in calls)


@pytest.mark.gpu
@pytest.mark.parametrize(("k", "n", "tile", "warps", "offset", "direct"), [
    (2048, 512, 4, 4, 0, False),
    (2048, 512, 8, 4, 0, False),
    (2048, 512, 8, 8, 0, True),
    (2048, 512, 16, 4, 0, False),
    (2048, 512, 16, 8, 0, False),
    (2048, 512, 16, 16, 0, True),
    (2048, 512, 32, 8, 0, False),
    (768, 19, 8, 4, 1, False),
    (256, 17, 4, 4, 1, True),
    (768, 19, 4, 4, 0, True),
])
def test_routed_gate_up_pipeline_matches_simt(k, n, tile, warps, offset, direct):
    if not is_nvidia_sm90():
        pytest.skip("requires SM90")
    from flagmega.runtime.backends.triton.kernels.portable.routed_bank_gate_up import routed_gate_up_v4

    rng = torch.Generator().manual_seed(621)
    routes = 8
    value = torch.empty(k + offset, device="cuda")[offset:]
    value.copy_(torch.randn(k, generator=rng))
    value[:32] = 0
    ids = torch.arange(routes - 1, -1, -1, dtype=torch.int32, device="cuda")
    shape = (2, routes, n, k // 256, 136)
    packed = torch.randint(0, 256, shape, dtype=torch.uint8, generator=rng)
    packed[..., :2] = torch.tensor([0, 2], dtype=torch.uint8)
    banks = torch.empty(packed.numel() + offset, dtype=torch.uint8, device="cuda")[offset:].view(shape)
    banks.copy_(packed)
    output = torch.empty((routes, n), device="cuda")

    # The existing SIMT schedule requires full output tiles.
    padded_n = (n + 15) // 16 * 16
    padded = torch.zeros((2, routes, padded_n, k // 256, 136), dtype=torch.uint8, device="cuda")
    padded[:, :, :n] = banks
    expected = torch.empty((routes, padded_n), device="cuda")
    routed_gate_up_v4[(routes * padded_n // 16,)](
        value, ids, *padded, expected, k, padded_n, 16, 16,
        VECTOR_SOURCE=not offset, PIPELINE=False, FP32_SIMT=True,
        num_warps=16, maxnreg=64,
    )
    compiled = routed_gate_up_v4[(routes * ((n + tile - 1) // tile),)](
        value, ids, *banks, output, k, n, tile, warps,
        not offset, not offset, not offset, ".cs", not direct, True,
        NO_SMEM=direct, num_warps=warps, maxnreg=64,
    )
    torch.testing.assert_close(output, expected[:, :n], atol=5e-6, rtol=1e-5)
    assert "dp4a.s32" in compiled.asm["ptx"]
    assert_no_layout_changes(compiled.asm["ttgir"])
    assert compiled.n_spills == 0
    staged_k = 1 << (k - 1).bit_length()
    assert compiled.metadata.shared == (0 if direct else staged_k + staged_k // 8)
    assert compiled.metadata.shared <= 2560
    assert compiled.asm["ptx"].count("bar.sync") == (0 if direct else 1)
    if direct and not offset:
        assert "ld.global.nc.v4.f32" in compiled.asm["ptx"]
    if not direct:
        assert "st.shared.v2.u32" in compiled.asm["ptx"]
