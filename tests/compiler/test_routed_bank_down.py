# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Test the direct-bank rewrite and its SM90 execution contract."""

from dataclasses import replace

import pytest
import torch

from flagmega import ir
from flagmega.compiler import Compiler
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.importer.models.qwen4_moe.decoder import feature_slice, linear
from flagmega.ir.ops.core import construction_scope
from flagmega.selection import apply_plan, override_plan
from tests.codegen.triton.ttgir_checks import assert_no_layout_changes
from tests.devices import require_nvidia_sm90


def _module(encoding, direct, *, gate_up=False, routes=8, experts=12, width=512, metadata=None):
    if metadata is None:
        metadata = {"tokens_per_call": 1, "qwen4_decode_abi": 1}
    builder = ir.IRBuilder(dialect="high_level", stage="imported", metadata=metadata)
    row_bytes = {"IQ4_XS": 136, "Q5_K": 176}[encoding] * (width // 256)
    bank = builder.var("bank", ir.tensor_type("uint8", (experts, 32, row_bytes)))
    ids = builder.var("ids", ir.tensor_type("int64", (1, routes)))
    scores = builder.var("scores", ir.tensor_type("float32", (1, routes)))
    if gate_up:
        value = builder.var("value", ir.tensor_type("float32", (1, width)))
        gate, up = (builder.var(name, ir.tensor_type("uint8", (experts, 512, 272))) for name in ("gate", "up"))
        values = (value, gate, up)
    else:
        values = (builder.var("value", ir.tensor_type("float32", (routes, width))),) if direct else tuple(
            builder.var(f"value{i}", ir.tensor_type("float32", (1, width))) for i in range(routes)
        )
    with construction_scope(builder):
        flat = ir.F.tensors.reshape(bank, (experts, 32 * row_bytes))
        if gate_up:
            flat_gate, flat_up = (ir.F.tensors.reshape(weight, (experts, 512 * 272)) for weight in (gate, up))
        for route in range(routes):
            index = ir.F.tensors.reshape(feature_slice(ids, route, route + 1), (1,))
            matrix = ir.F.tensors.reshape(ir.F.nn.embedding(index, flat), (32, row_bytes),
                                          metadata={"gguf_encoding": encoding})
            score = ir.F.tensors.broadcast_to(feature_slice(scores, route, route + 1), shape=(1, 32))
            if gate_up:
                g, u = (
                    linear(values[0], ir.F.tensors.reshape(ir.F.nn.embedding(index, weight), (512, 272),
                                                          metadata={"gguf_encoding": "IQ4_XS"}),
                           output_dtype="float32")
                    for weight in (flat_gate, flat_up)
                )
                value = ir.F.math.mul(ir.F.math.silu(g), u)
            elif direct:
                value = ir.F.tensors.slice(values[0], starts=(route,), ends=(route + 1,))
            else:
                value = values[route]
            term = ir.F.math.mul(score, linear(value, matrix, output_dtype="float32"))
            result = term if route == 0 else ir.F.math.add(result, term, name=f"acc{route}")
    formals = (bank, ids, scores, *values)
    builder.function("layer", formals, (result,), attrs={"reusable": True})
    actuals = tuple(builder.var("arg_" + str(i), node.type) for i, node in enumerate(formals))
    output = builder.call("builtin.call", actuals, result.type, id="invoke", attrs={"callee": "layer"})
    builder.function("main", actuals, (output,))
    return builder.build(entry="main")


@pytest.mark.parametrize("encoding", ["IQ4_XS", "Q5_K"])
@pytest.mark.parametrize("direct", [True, False])
def test_routed_bank_down_fusion(encoding, direct):
    source = _module(encoding, direct)
    fused = Compiler().compile(source, stop_after="hoist-call-invariants").module
    down, = (node for node in fused.nodes if node.op == "nn.routed_bank_down")
    values = source.function_map["layer"].parameters[3:]
    if direct:
        assert down.inputs[0] == values[0]
    else:
        packed = fused.node_map[down.inputs[0]]
        assert packed.op == "tensors.concat" and packed.inputs == values
    assert not any(node.op == "nn.embedding" for node in fused.nodes)
    assert fused.node_map[down.inputs[2]].type == source.node_map[source.function_map["layer"].parameters[0]].type
    ir.verify_module(fused)

    generator = torch.Generator().manual_seed(43)
    block_bytes = {"IQ4_XS": 136, "Q5_K": 176}[encoding]
    bank = torch.randint(0, 256, (12, 32, 2, block_bytes), dtype=torch.uint8, generator=generator)
    bank[..., :2] = torch.tensor([0, 0x83 if encoding == "IQ4_XS" else 3], dtype=torch.uint8)
    if encoding == "Q5_K":
        bank[..., 2:4] = torch.tensor([0, 0x83], dtype=torch.uint8)
    value = torch.randn((8, 512), generator=generator)
    ids = torch.tensor([[10, 0, 3, 4, 8, 1, 6, 11]])
    scores = torch.rand((1, 8), generator=generator)
    args = (bank.flatten(-2), ids, scores, *((value,) if direct else value.split(1)))
    inputs = {f"arg_{i}": arg for i, arg in enumerate(args)}
    evaluator = TorchEvaluator(DictWeightResolver({}))
    (expected,) = evaluator.run(source, inputs)
    (actual,) = evaluator.run(fused, inputs)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)


@pytest.mark.parametrize("encoding", ["IQ4_XS", "Q5_K"])
def test_routed_gate_up_feeds_down_without_slices_or_concat(encoding):
    source = _module(encoding, False, gate_up=True)
    fused = Compiler().compile(source, stop_after="hoist-call-invariants").module
    ops = {node.op for node in fused.nodes}
    assert {"nn.routed_bank_gate_up", "nn.routed_bank_down"} <= ops
    assert ops.isdisjoint({"nn.embedding", "tensors.slice", "tensors.concat"}), [
        (node.id, node.op, node.inputs) for node in fused.nodes
        if node.op in {"nn.embedding", "tensors.slice", "tensors.concat"}
    ]
    gate_up, = (node for node in fused.nodes if node.op == "nn.routed_bank_gate_up")
    down, = (node for node in fused.nodes if node.op == "nn.routed_bank_down")
    assert gate_up.type == ir.tensor_type("float32", (8, 512))
    assert down.inputs[0] == gate_up.id
    ir.verify_module(fused)


def _fma(a, b, c):
    return (a.double() * b.double() + c.double()).float()


def _k128_reference(value, bank, ids, scores, encoding):
    lanes = value.reshape(8, -1, 32)
    maximum = lanes.abs().amax(dim=-1, keepdim=True)
    inverse = torch.full_like(maximum, 127) / torch.where(maximum > 0, maximum, 1)
    dx = torch.where(maximum > 0, torch.ones_like(inverse) / inverse, 0)
    normalized = lanes * inverse
    magnitude = normalized.abs()
    integer = magnitude.floor()
    activation_codes = torch.copysign(integer + (magnitude - integer >= 0.5), normalized)
    group = torch.arange(8, device=bank.device)
    terms = []
    for route, expert in enumerate(ids.tolist()):
        blocks = bank[expert].to(torch.int32)
        d = bank[expert, ..., :2].contiguous().view(torch.float16).float()
        if encoding == "IQ4_XS":
            low = (blocks[..., 4 + group // 2] >> (4 * (group % 2))) & 15
            high = ((blocks[..., 2] | (blocks[..., 3] << 8))[..., None] >> (2 * group)) & 3
            scale = (low | (high << 4)) - 32
            packed = blocks[..., 8:].unflatten(-1, (8, 16))
            codes = torch.cat((packed & 15, packed >> 4), dim=-1)
            table = codes.new_tensor([-127, -104, -83, -65, -49, -35, -22, -10,
                                      1, 13, 25, 38, 53, 69, 89, 113])
            weights = table[codes]
        else:
            a, b, c = (blocks[..., offset + group % 4] for offset in (4, 8, 12))
            scale = torch.where(group < 4, a & 63, (c & 15) | ((a >> 2) & 48))
            minimum = torch.where(group < 4, b & 63, (c >> 4) | ((b >> 2) & 48))
            dmin = bank[expert, ..., 2:4].contiguous().view(torch.float16).float()
            packed = blocks[..., 48:].unflatten(-1, (4, 32))[..., group // 2, :]
            high = (blocks[..., None, 16:48] >> group[:, None]) & 1
            weights = ((packed >> (4 * (group % 2))[:, None]) & 15) | (high << 4)
        scale_x = dx[route].reshape(-1, 8)
        if encoding == "IQ4_XS":
            weights = ((d * scale)[..., None] * weights).reshape(-1, value.shape[-1] // 128, 16, 8)
            activations = (activation_codes[route] * dx[route]).reshape(-1, 16, 8)
            columns = _fma(weights[..., 0, :], activations[:, 0], weights[..., 1, :] * activations[:, 1])
            for i in range(2, 16):
                columns = _fma(weights[..., i, :], activations[:, i], columns)
            c0, c1, c2, c3, c4, c5, c6, c7 = columns.unbind(-1)
            chunks = (((c0 + c1) + (c4 + c5)) + ((c2 + c3) + (c6 + c7))).unbind(-1)
        else:
            codes = activation_codes[route].to(torch.int32).unflatten(0, (-1, 8))
            dots = (weights * codes).sum(dim=-1, dtype=torch.int32)
            sum_x = (codes.sum(dim=-1).float() * scale_x).half().float()
            products = _fma(d * scale, dots.float() * scale_x.half().float(), -(dmin * minimum) * sum_x)
            g0, g1, g2, g3 = products.reshape(products.shape[0], -1, 4).unbind(-1)
            chunks = ((g0 + g2) + (g1 + g3)).unbind(-1)
        terms.append(sum(chunks) * scores[route])
    return sum(terms).unsqueeze(0)


@pytest.mark.gpu
@pytest.mark.parametrize("encoding, cap", [("IQ4_XS", 64), ("Q5_K", 48)])
@pytest.mark.parametrize("width", [512, 1024])
@pytest.mark.parametrize("tile", [4, 8, 16])
def test_routed_bank_down_k128_order(encoding, cap, width, tile):
    require_nvidia_sm90()
    from flagmega.runtime.backends.triton.kernels.portable.routed_bank_down import routed_down

    rng = torch.Generator(device="cuda").manual_seed(591)
    q5 = encoding == "Q5_K"
    bank = torch.randint(256, (8, 32, width // 256, 176 if q5 else 136),
                         dtype=torch.uint8, device="cuda", generator=rng)
    bank[..., :2] = bank.new_tensor([0x63, 0x8D])
    if q5:
        bank[..., 2:4] = bank.new_tensor([0, 0x8A])
    value = torch.randn((8, width), device="cuda", generator=rng)
    value[0, :32] = 0
    value[1, 64:96] *= 2.0 ** -45
    value[2, :32] = 0
    value[2, 0] = 2.0 ** -110
    value[3, :31] = (torch.arange(31, device="cuda") - 15.5) / 128
    value[3, 31] = 127 / 128
    ids = torch.arange(7, -1, -1, device="cuda")
    scores = torch.rand(8, device="cuda", generator=rng).softmax(0)
    expected = _k128_reference(value, bank, ids, scores, encoding)
    result = torch.empty_like(expected)
    assert torch.isfinite(expected).all()
    for cache in (0, 1):
        routed_down[(32 // tile,)](
            value, ids, bank, scores, result, width, 32, tile, q5,
            EXACT_DIV=True, FP32_SIMT=not q5, EXACT_REDUCTION=not q5, CACHE=cache,
            num_warps=8, maxnreg=cap, enable_fp_fusion=True,
        )
        torch.testing.assert_close(result, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "encoding, variant, tile, cap, cache, warps, schedule",
    [
        ("IQ4_XS", "dp4a_iq4_xs", 4, None, "", 8, ""),
        ("Q5_K", "dp4a_q5_k", 4, None, "", 8, ""),
        ("IQ4_XS", "fp32_simt_iq4_xs", 4, 48, "", 8, ""),
        ("IQ4_XS", "fp32_simt_iq4_xs", 8, 56, ".cache-cs", 8, ""),
        ("IQ4_XS", "fp32_simt_iq4_xs", 16, 64, ".cache-cg", 8, ""),
        ("Q5_K", "dp4a_q5_k", 4, 48, "", 8, ""),
        ("Q5_K", "dp4a_q5_k", 8, 48, ".cache-cs", 8, ""),
        ("Q5_K", "dp4a_q5_k", 16, 48, ".cache-cg", 8, ""),
        ("IQ4_XS", "simt_iq4_xs_v4", 4, 40, ".cache-cs", 16, ".pre-load"),
        ("IQ4_XS", "dp4a_iq4_xs_v4", 4, 40, ".cache-cs", 16, ".pre-load"),
        ("IQ4_XS", "dp4a_iq4_xs_v4", 4, 48, ".cache-cg", 16, ".pre-load.fast-div"),
        ("Q5_K", "dp4a_q5_k_v4", 16, 64, "", 16, ".pre-load.exact-div"),
        ("Q5_K", "dp4a_q5_k_v4", 8, 56, ".cache-cg", 32, ".exact-div"),
    ],
)
def test_routed_bank_down_structured_program(encoding, variant, tile, cap, cache, warps, schedule, tmp_path):
    from flagmega.codegen.triton import render_triton_package

    compiler = Compiler()
    proposed = compiler.compile(_module(encoding, False), stop_after="propose-tir").module
    if cap is not None:
        geometry = f".tile-n-{tile}" if tile != 4 else ""
        if variant.endswith("_v4"):
            geometry = f".tile-n-{tile}.warps-{warps}"
        candidate = f"tir.routed_bank_down.{variant}{geometry}{schedule}{cache}"
        choices = (("tir.acc7", candidate), ("launch.acc7", f"{candidate}.maxnreg-{cap}"))
        proposed = apply_plan(proposed, override_plan(proposed, choices))
    else:
        selected = proposed.selection_map["tir.acc7"].candidate_id
        expected = "simt_iq4_xs_v4" if encoding == "IQ4_XS" else "dp4a_q5_k_v4"
        assert selected.startswith(f"tir.routed_bank_down.{expected}.")
        candidate = f"tir.routed_bank_down.{variant}"
        proposed = apply_plan(proposed, override_plan(proposed, (("tir.acc7", candidate),)))
    module = compiler.compile(proposed).module
    program, = (p for p in module.metadata["kernel_program_partition"] if "acc7" in p["calls"])
    assert tuple(program["grid"]) == (32 // tile, 1, 1)
    assert program["num_warps"] == warps
    assert program["maxnreg"] == (cap or 64)
    assert program["program_kind"] == "ordinary"
    packaged = render_triton_package(module, tmp_path)
    assert packaged["kernel_program_schema"] == "flagmega.kernel-programs/v6-structured"
    if variant == "fp32_simt_iq4_xs":
        source = (tmp_path / "generated_kernels.py").read_text()
        assert "EXACT_REDUCTION=True" in source
    if variant.endswith("_v4"):
        source = (tmp_path / "generated_kernels.py").read_text()
        assert f"WARPS={warps}" in source
        assert f"PRE_LOAD={'.pre-load' in schedule}" in source
        assert "VECTOR_SOURCE=True" in source
        if variant == "dp4a_iq4_xs_v4":
            assert "IQ4_DP4A=True" in source
            assert f"EXACT_DIV={'.fast-div' not in schedule}" in source
    ir.emit_module(module, tmp_path / "final.py")
    assert "T.Transfer(" not in (tmp_path / "final.script").read_text()


@pytest.mark.gpu
@pytest.mark.parametrize("encoding", ["IQ4_XS", "Q5_K"])
@pytest.mark.parametrize("width", [512, 1024])
@pytest.mark.parametrize("warps, tile, aligned, vector_source, pre_load", [
    (8, 4, True, True, False),
    (16, 4, True, True, True),
    (32, 8, True, True, True),
    (32, 4, False, False, True),
])
def test_routed_bank_down_v4_order(encoding, width, warps, tile, aligned, vector_source, pre_load):
    require_nvidia_sm90()
    from flagmega.runtime.backends.triton.kernels.portable.routed_bank_down import routed_down_v4

    rng = torch.Generator(device="cuda").manual_seed(591)
    q5 = encoding == "Q5_K"
    shape = (8, 32, width // 256, 176 if q5 else 136)
    bank = torch.randint(256, shape, dtype=torch.uint8, device="cuda", generator=rng)
    bank[..., :2] = bank.new_tensor([0x63, 0x8D])
    if q5:
        bank[..., 2:4] = bank.new_tensor([0, 0x8A])
    value = torch.randn((8, width), device="cuda", generator=rng)
    value[0, :32] = 0
    value[1, 64:96] *= 2.0 ** -45
    value[2, :32] = 0
    value[2, 0] = 2.0 ** -110
    value[3, :31] = (torch.arange(31, device="cuda") - 15.5) / 128
    value[3, 31] = 127 / 128
    if not aligned:
        unaligned_bank = torch.empty(bank.numel() + 1, device="cuda", dtype=bank.dtype)[1:].view(shape)
        unaligned_bank.copy_(bank)
        bank = unaligned_bank
    if not vector_source:
        unaligned_value = torch.empty(value.numel() + 1, device="cuda", dtype=value.dtype)[1:].view_as(value)
        unaligned_value.copy_(value)
        value = unaligned_value
    ids = torch.arange(7, -1, -1, device="cuda")
    scores = torch.rand(8, device="cuda", generator=rng).softmax(0)
    expected = _k128_reference(value, bank, ids, scores, encoding)
    result = torch.empty_like(expected)
    compiled = routed_down_v4[(32 // tile,)](
        value, ids, bank, scores, result, width, 32, tile, q5, warps, pre_load,
        ALIGNED=aligned, VECTOR_SOURCE=vector_source, EXACT_DIV=True, CACHE=1,
        VECTOR_RESULT=q5,
        num_warps=warps, maxnreg=64, enable_fp_fusion=True,
    )
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    if q5 and aligned and width == 512:
        assert "dp4a.s32" in compiled.asm["ptx"]
        assert "ld.shared.v2.u32" in compiled.asm["ptx"]
        assert "st.global.v4.f32" in compiled.asm["ptx"]
        assert_no_layout_changes(compiled.asm["ttgir"])
        assert compiled.n_spills == 0
    if not q5:
        quantized = routed_down_v4[(32 // tile,)](
            value, ids, bank, scores, result, width, 32, tile, False, warps, pre_load,
            ALIGNED=aligned, VECTOR_SOURCE=vector_source, EXACT_DIV=True, CACHE=1,
            IQ4_DP4A=True, VECTOR_RESULT=True,
            num_warps=warps, maxnreg=64, enable_fp_fusion=True,
        )
        torch.testing.assert_close(result, expected, atol=2e-6, rtol=1e-5)
        if aligned and width == 512:
            assert "dp4a.s32" in quantized.asm["ptx"]
            assert "st.shared.v2.u32" in quantized.asm["ptx"]
            assert "st.global.v4.f32" in quantized.asm["ptx"]
            assert_no_layout_changes(quantized.asm["ttgir"])
            assert quantized.n_spills == 0


@pytest.mark.gpu
@pytest.mark.parametrize("k, d, ctas, warps, vector, apply_scale", [
    (2048, 2048, 8, 4, True, False),
    (2048, 2048, 32, 4, True, True),
    (67, 65, 8, 4, False, True),
])
def test_gated_residual_inject_vectorization(k, d, ctas, warps, vector, apply_scale):
    require_nvidia_sm90()
    from triton import next_power_of_2

    from flagmega.runtime.backends.triton.kernels.portable.residual_inject import gated_residual_inject

    rng = torch.Generator(device="cuda").manual_seed(82)
    streams, activation, gate_weight, down, routed, gate = (
        torch.randn(size, device="cuda", generator=rng) for size in (4 * d, k, k, d, d, 5)
    )
    gate_weight /= k
    result = torch.empty_like(streams)
    chunk = (4 * d + ctas - 1) // ctas
    compiled = gated_residual_inject[(ctas,)](
        streams, activation, gate_weight, down, routed, gate, result,
        k, d, 4 * d, chunk, warps, min(2048, next_power_of_2(k)),
        min(512, next_power_of_2(chunk)), 1, apply_scale, 0.5, 2.0,
        VECTOR_DOT=vector, VECTOR_OUTPUT=vector, num_warps=warps,
    )
    shared_scale = torch.sigmoid((activation * gate_weight).sum())
    inject_scale = torch.sigmoid(gate[1:] * 0.5) * 2.0 if apply_scale else gate[1:]
    expected = streams.reshape(4, d) + inject_scale[:, None] * (routed + down * shared_scale)
    torch.testing.assert_close(result.reshape(4, d), expected, atol=1e-6, rtol=1e-6)
    ptx = compiled.asm["ptx"]
    vector_loads = sum(ptx.count(f"ld.global.v4.{kind}") for kind in ("b32", "f32"))
    vector_stores = sum(ptx.count(f"st.global.v4.{kind}") for kind in ("b32", "f32"))
    assert vector_loads >= 5 if vector else vector_loads == 0
    assert bool(vector_stores) == vector
    assert_no_layout_changes(compiled.asm["ttgir"])
    assert compiled.n_spills == 0


@pytest.mark.parametrize("direct", [True, False])
def test_routed_bank_down_fuses_four_routes_without_metadata(direct):
    from flagmega.passes.graph.moe.form_routed_bank_down import fuse_routed_bank_down

    module = _module("IQ4_XS", direct, routes=4, experts=64, width=256, metadata={})
    fused = fuse_routed_bank_down(module)
    down, = (node for node in fused.nodes if node.op == "nn.routed_bank_down")
    assert fused.node_map[down.inputs[0]].type == ir.tensor_type("float32", (4, 256))
    assert fused.node_map[down.inputs[2]].type == ir.tensor_type("uint8", (64, 32, 136))
    assert not any(node.op == "nn.embedding" for node in fused.nodes)
    ir.verify_module(fused)


def test_compiler_preserves_unrolled_down_without_a_legal_kernel():
    source = _module("IQ4_XS", True, routes=4, experts=64, width=256, metadata={})
    staged = Compiler().run_stage(replace(source, stage="decomposed"), "fuse-routed-expert-banks").module
    assert staged.nodes == source.nodes
