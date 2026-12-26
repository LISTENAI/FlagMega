# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 residual RMSNorm and Q8 preparation at the compiler and GPU boundaries."""

import json
from pathlib import Path
import runpy

import pytest

from flagmega import cli, ir
from flagmega.codegen.triton.candidates.norm.add_norm_stats import AddNormStatsCandidateProvider
from flagmega.codegen.triton.candidates.core import TritonCandidateContext
from flagmega.codegen.triton.candidates.norm.platforms.nvidia.sm120.norm_q8 import Sm120NormQ8CandidateProvider
from flagmega.ir.types.distributed_inference import broadcast_type
from flagmega.passes.core.constants import freeze_constant_islands
from flagmega.targets.nvidia.sm120.passes.fuse_norm_q8 import fuse_sm120_norm_q8
from flagmega.targets.nvidia.sm120.target import NvidiaSm120Machine

D = 5120
OPTIONS = ("--target", "nvidia-sm120", "--placement", "x=1/b", "--bufferize-opt-level", "fast")
METADATA = dict(scope="text-decoder", model_type="qwen3_5", mode="decode-1",
                tokens_per_call=1, hidden_size=D)
BENCHMARK = (Path(__file__).resolve().parents[4] / "examples/03-qwen3.8-27b/nvidia-rtx5060ti-iq4"
             / "benchmark/kernels/bench_fused_norm_q8_prepare.py")


class NormGraph(ir.Module):
    def __init__(self, *, packed=True, dual=True, bias=0.0, width=D, rows=1, stage="frozen_constants",
                 residual_kind="ftt", standalone=False):
        super().__init__(dialect="high_level", stage=stage, entry="main",
                         metadata={**METADATA, "tokens_per_call": rows})
        self.packed, self.dual, self.bias, self.width = packed, dual, bias, width
        self.rows = rows
        self.residual_kind, self.standalone = residual_kind, standalone

    def forward(self):
        from flagmega.ir import F

        lanes = 8 if self.packed else 1
        bf16 = ir.VectorType(ir.DType.BFLOAT16, (8,)) if self.packed else ir.DType.BFLOAT16
        fp32 = ir.VectorType(ir.DType.FLOAT32, (8,)) if self.packed else ir.DType.FLOAT32
        activation = ir.tensor_type(bf16, (self.rows, self.width // lanes))
        scale = ir.tensor_type(fp32, (self.width // lanes,))
        if self.stage == "frozen_constants":
            placement = ir.Placement((1,), "x", "b")
            activation, scale = (broadcast_type(t, placement) for t in (activation, scale))

        src = self.input("src", activation, id="src")
        addend = self.input("addend", activation, id="addend")
        delta = self.input("delta", activation, id="delta")
        gamma = self.input("gamma", scale, id="gamma")
        arguments = [src, addend, delta, gamma]
        if self.standalone:
            norm_bias = self.input("norm_bias", scale, id="norm_bias")
            arguments.append(norm_bias)
        bias = F.builtin.splat_const(scale, self.bias, name="bias")

        def stats(lhs, rhs, name):
            if self.residual_kind == "vectorized":
                scalar_lhs = F.tensors.bitcast(lhs, dtype="bfloat16")
                scalar_rhs = F.tensors.bitcast(rhs, dtype="bfloat16")
                pack = {"lanes": (8,), "axis": -1}
                value = F.math.vectorized_binary(scalar_lhs, scalar_rhs, binary_op="add", lhs_pack=pack,
                                                  rhs_pack=pack, name=f"{name}_value")
                return value, F.nn.norm_stats(value, axis=-1, use_mean=False, name=f"{name}_stats")
            combined = F.ftt.add_norm_stats(lhs, rhs, axis=1, use_mean=False, name=name)
            return (F.tensors.get_item(combined, 0, name=f"{name}_value"),
                    F.tensors.get_item(combined, 1, name=f"{name}_stats"))

        def prepare(x, ss, name):
            norm = F.nn.norm_apply(x, ss, gamma, bias, axis=-1, epsilon=1e-6, use_mean=False,
                                   output_dtype="bfloat16", name=f"{name}_norm")
            scalar = F.tensors.bitcast(norm, dtype="bfloat16", name=f"{name}_view") if self.packed else norm
            packed = F.math.q8_1_prepare(
                scalar, logical_k=self.width, padded_k=self.width, group_count=self.width // 32,
                source_dtype="bfloat16", source_version_key=f"{name}:current-call", name=f"{name}_q8")
            return scalar, packed

        residual, post_stats = stats(src, addend, "post_add")
        _, post_q8 = prepare(residual, post_stats, "post")
        hidden, layer_stats = stats(delta, residual, "layer_add")
        norm, layer_q8 = prepare(hidden, layer_stats, "layer")
        outputs = [post_q8, layer_q8, hidden, layer_stats]
        if self.dual:
            outputs.append(norm)
        if self.standalone:
            seed = F.nn.norm_stats(src, axis=-1, use_mean=False, name="seed_stats")
            applied = F.nn.norm_apply(src, seed, gamma, norm_bias, axis=-1, epsilon=1e-6, use_mean=False,
                                      output_dtype="bfloat16", name="standalone_norm")
            outputs.extend((seed, applied))
        self.function("main", arguments, outputs)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize(("rows", "width"), [*((row, D) for row in range(1, 7)), (8, 2048)])
def test_fusion_keeps_residual_and_live_norm_output(packed, dual, rows, width):
    original = NormGraph(packed=packed, dual=dual, rows=rows, width=width).build()
    module = fuse_sm120_norm_q8(original)
    assert module.node_map["post_q8.norm_q8"].op == "nn.add_rms_norm_q8_prepare"
    assert "post_add" not in module.node_map
    assert module.node_map["post_add_value"].op == "builtin.get_item"
    assert module.node_map["layer_add"].op == "ftt.add_norm_stats"
    norm = module.node_map["layer_q8.norm_q8" if dual else "layer_q8"]
    assert norm.op == "nn.norm_apply_q8_prepare"
    assert norm.attrs["dual_output"] == dual
    assert [module.node_map[key].type for key in original.function_map["main"].outputs] == [
        original.node_map[key].type for key in original.function_map["main"].outputs]


@pytest.mark.parametrize("residual_kind", ["ftt", "vectorized"])
def test_multirow_residual_fusion_from_ftt_and_absorbed_packs(residual_kind):
    original = NormGraph(rows=6, residual_kind=residual_kind).build()
    module = fuse_sm120_norm_q8(original)
    fused = module.node_map["post_q8.norm_q8"]
    assert fused.op == "nn.add_rms_norm_q8_prepare"
    if residual_kind == "vectorized":
        assert all(module.node_map[key].op == "tensors.bitcast" for key in fused.inputs[:2])
        assert all(node.op != "math.vectorized_binary" for node in module.nodes)
        assert module.node_map["layer_add_value.norm_stats_combine"].op == "ftt.add_norm_stats"
    assert module.node_map["layer_q8.norm_q8"].attrs["dual_output"] is True
    ir.verify_module(module)


@pytest.mark.parametrize("kwargs", [{"bias": 1.0}, {"bias": -0.0}, {"width": 224}])
def test_fusion_excludes_unsupported_bias_and_widths(kwargs):
    original = NormGraph(**kwargs).build()
    assert fuse_sm120_norm_q8(original) is original


def test_fusion_retires_frozen_zero_bias():
    original = freeze_constant_islands(NormGraph().build())
    assert original.node_map["bias"].op == "builtin.const_asset"
    assert original.constant_recipes
    fused = fuse_sm120_norm_q8(original)
    assert "bias" not in fused.node_map
    assert not fused.constant_recipes


def test_stats_provider_keeps_unaligned_widths_on_existing_candidates():
    module = NormGraph(width=224).build()
    context = TritonCandidateContext(module, None, {}, {}, {}, frozenset(), False,
                                     NvidiaSm120Machine().triton_implementation_model())
    node = module.node_map["layer_add"]
    fallback = AddNormStatsCandidateProvider().propose(node, context)
    assert fallback is not None
    assert Sm120NormQ8CandidateProvider().propose(node, context) == fallback


def _cli(capsys, *argv):
    code = cli.main([*map(str, argv), "--json"])
    output = capsys.readouterr()
    assert code == 0, (argv, output.out, output.err)
    return json.loads(output.out)


class EmbeddingNorm(ir.Module):
    def forward(self):
        from flagmega.ir import F

        placement = ir.Placement((1,), "x", "b")
        indices = self.input("indices", broadcast_type(ir.tensor_type("int32", (6,)), placement))
        weight = self.input("weight", broadcast_type(ir.tensor_type("uint8", (16, D // 256 * 136)), placement))
        embedding = F.nn.embedding(indices, weight, weight_encoding="IQ4_XS", padding_idx=5,
                                   output_lanes=(8,), name="embedding")
        stats = F.nn.norm_stats(embedding, axis=-1, use_mean=False, name="embedding_stats")
        self.function("main", (indices, weight), (embedding, stats))


def test_embedding_norm_stats_fuses_into_producer(tmp_path, capsys, monkeypatch):
    source = tmp_path / "frozen.py"
    artifact = tmp_path / "artifact"
    module = EmbeddingNorm(dialect="high_level", stage="frozen_constants", entry="main",
                           metadata={**METADATA, "tokens_per_call": 6}).build()
    ir.emit_module(module, source)
    monkeypatch.delenv("FLAGMEGA_JOB_DIR", raising=False)
    _cli(capsys, "verify", source, "--expect-stage", "frozen_constants", "--expect-dialect", "high_level")
    _cli(capsys, "compile", "--input", source, "--output", artifact, "--emit-executable", *OPTIONS)
    _cli(capsys, "artifact", "verify", artifact)
    analysis = _cli(capsys, "analyze", "--artifact", artifact)["analysis"]
    assert analysis["findings"] == []
    programs = {row["entry_symbol"]: row for row in analysis["facts"]["kernels"]}
    assert [(call["name"], call["semantic_candidate"])
            for call in programs["flagmega_main_program_0"]["calls"]] == [
        ("embedding", "tir.embedding.decode"),
        ("embedding_stats", "tir.norm_stats.local"),
    ]


@pytest.mark.parametrize("left_lanes,right_lanes", [(8, 1), (1, 8)])
def test_dual_rms_norm_fuses_mixed_activation_types(tmp_path, capsys, monkeypatch, left_lanes, right_lanes):
    class DualNorm(ir.Module):
        def forward(self):
            from flagmega.ir import F
            from flagmega.dialects.quantized.iq4_xs_q8_1.ops.add_rms_norm_q8_prepare import SCALES, activation_types

            placement = ir.Placement((1,), "x", "b")
            operands, branches = [], []
            for name, lanes in zip(("left", "right"), (left_lanes, right_lanes), strict=True):
                packed = int(lanes == 8)
                activation = broadcast_type(activation_types(6)[packed], placement)
                scale = broadcast_type(SCALES[packed], placement)
                x = self.input(name, activation, id=name)
                gamma = self.input(name + "_scale", scale, id=name + "_scale")
                operands.extend((x, gamma))
                stats = F.nn.norm_stats(x, axis=-1, use_mean=False, name=name + "_stats")
                zero = F.builtin.splat_const(scale, 0.0)
                norm = F.nn.norm_apply(x, stats, gamma, zero, axis=-1, epsilon=1e-6, use_mean=False,
                                       output_dtype="bfloat16", name=name + "_norm")
                branches.append(F.tensors.bitcast(norm, dtype="bfloat16") if packed else norm)
            concat = F.tensors.concat(*branches, axis=-1, name="concatenated")
            q8 = F.math.q8_1_prepare(concat, logical_k=2 * D, padded_k=2 * D, group_count=2 * D // 32,
                                     source_dtype="bfloat16", source_version_key="nextn", name="q8")
            self.function("main", operands, (q8,))

    original = freeze_constant_islands(DualNorm(dialect="high_level", stage="frozen_constants", entry="main",
                                                metadata={**METADATA, "tokens_per_call": 6}).build())
    fused = fuse_sm120_norm_q8(original)
    node = fused.node_map["q8"]
    assert node.op == "nn.dual_rms_norm_q8_prepare"
    assert node.inputs == ("left", "left_scale", "right", "right_scale")
    assert not fused.constant_recipes
    assert "concatenated" not in fused.node_map
    source = tmp_path / "fused.py"
    artifact = tmp_path / "artifact"
    ir.emit_module(fused, source)
    monkeypatch.delenv("FLAGMEGA_JOB_DIR", raising=False)
    _cli(capsys, "verify", source, "--expect-stage", "frozen_constants", "--expect-dialect", "high_level")
    _cli(capsys, "compile", "--input", source, "--output", artifact, "--emit-executable", *OPTIONS)
    manifest = _cli(capsys, "artifact", "verify", artifact)["artifact"]
    kernel, = manifest["codegen"]["kernels"]
    assert kernel["entry_symbol"] == "flagmega_dual_rms_norm_q8_sm120"
    assert kernel["grid"] == [6, 2, 1]


def test_secondary_program_symbols_are_distinct(tmp_path, capsys, monkeypatch):
    from dataclasses import replace
    from flagmega.rules.neutral.helpers.utility import make_node

    module = NormGraph().build()
    function = module.function_map["main"]
    args = tuple(module.node_map[key] for key in function.parameters)
    roots = tuple(replace(arg, id=f"main_{arg.id}", attrs={"name": f"main_{arg.id}"}) for arg in args)
    first = replace(function, name="decode_linear_0")
    second_input = replace(args[0], id="second_src", attrs={"name": "second_src"})
    second_scale = replace(args[3], id="second_scale", attrs={"name": "second_scale"})
    # Create a second norm program with its own caller ABI.
    stats = make_node("nn.norm_stats", "second_stats", (second_input,), {"axis": -1, "use_mean": False}, {})
    prepare = module.node_map["layer_q8"]
    fused_attrs = {**prepare.attrs, "epsilon": 1e-6, "dual_output": False}
    q8 = make_node("nn.norm_apply_q8_prepare", "second_q8", (second_input, stats, second_scale), fused_attrs, {})
    second = ir.Function("attention", (second_input.id, second_scale.id), (q8.id,))
    first_call = make_node("builtin.call", "first_call", roots,
                           {"callee": first.name, "result_type": ir.TupleType(
                               tuple(module.node_map[key].type for key in first.outputs))}, {})
    second_call = make_node("builtin.call", "second_call", (roots[0], roots[3]),
                            {"callee": second.name, "result_type": q8.type}, {})
    main = ir.Function("main", tuple(root.id for root in roots), (first_call.id, second_call.id))
    source = tmp_path / "functions.py"
    artifact = tmp_path / "artifact"
    ir.emit_module(replace(module, nodes=(*module.nodes, second_input, second_scale, stats, q8,
                                         *roots, first_call, second_call), functions=(first, second, main)), source)
    monkeypatch.delenv("FLAGMEGA_JOB_DIR", raising=False)
    _cli(capsys, "compile", "--input", source, "--output", artifact, "--emit-executable", *OPTIONS)
    manifest = _cli(capsys, "artifact", "verify", artifact)["artifact"]
    names = {row["entry_symbol"] for row in manifest["codegen"]["kernels"]}
    assert {
        "flagmega_main_program_1_norm_apply_q8_decode_linear_0",
        "flagmega_main_program_1_norm_apply_q8_attention",
        "flagmega_main_program_9_add_rms_norm_q8",
    } <= names


@pytest.fixture(scope="module")
def gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires an SM120 GPU")
    return torch


@pytest.mark.gpu
def test_sm120_iq4_embedding_all_codes_and_padding(tmp_path, capsys, gpu):
    from flagmega.runtime import load

    source = tmp_path / "embedding.py"
    artifact = tmp_path / "artifact"
    ir.emit_module(EmbeddingNorm(dialect="high_level", stage="frozen_constants", entry="main",
                                 metadata={**METADATA, "tokens_per_call": 6}).build(), source)
    _cli(capsys, "verify", source, "--expect-stage", "frozen_constants", "--expect-dialect", "high_level")
    _cli(capsys, "compile", "--input", source, "--output", artifact, "--emit-executable", *OPTIONS)
    _cli(capsys, "artifact", "verify", artifact)
    runtime = load(artifact, device="cuda:0")
    torch = gpu
    try:
        codes = torch.arange(16, dtype=torch.uint8, device="cuda")
        weight = torch.zeros((16, D // 256, 136), dtype=torch.uint8, device="cuda")
        weight[..., 1] = 60  # FP16 delta = 1
        weight[..., 2:4] = 0xAA
        weight[..., 4:8] = 0x11  # combined scales = 33, signed scale = 1
        weight[..., 8:] = (codes | ((15 - codes) << 4)).repeat(8)
        ids = torch.arange(6, dtype=torch.int32, device="cuda")
        out = torch.empty((6, D // 8, 8), dtype=torch.bfloat16, device="cuda")
        stats = torch.empty((1, 6, 1), dtype=torch.float32, device="cuda")
        runtime.prepare(ids, weight.view(16, -1), out, stats)
        runtime.run_into(ids, weight.view(16, -1), out, stats)
        entries = runtime._prepared
        assert len(entries) == 1
        kernel = entries[0].compiled_kernel
        assert kernel.n_spills == kernel.metadata.ptxas_spill_load_bytes == kernel.metadata.ptxas_spill_store_bytes == 0
        assert "ttg.convert_layout" not in kernel.asm["ttgir"]
        lut = torch.tensor([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
                           dtype=torch.bfloat16, device="cuda")
        row = torch.cat((lut, lut.flip(0))).repeat(D // 32)
        expected = row.expand(6, -1).clone()
        expected[-1].zero_()
        assert torch.equal(out.view(6, D).view(torch.int16), expected.view(torch.int16))
        assert torch.equal(stats.view(6), expected.float().square().sum(dim=1))
    finally:
        runtime.close()


@pytest.mark.gpu
@pytest.mark.parametrize("rows", [1, 6])
def test_tiny_sm120_artifact(tmp_path, capsys, gpu, rows):
    from flagmega.runtime import load

    source = tmp_path / "frozen.py"
    fused = tmp_path / "fused.py"
    artifact = tmp_path / "artifact"
    module = NormGraph(rows=rows, standalone=rows == 6, residual_kind="vectorized" if rows == 6 else "ftt").build()
    ir.emit_module(freeze_constant_islands(module), source)
    _cli(capsys, "verify", source, "--expect-stage", "frozen_constants", "--expect-dialect", "high_level")
    _cli(capsys, "stage", "fuse-distributed-ops", "--input", source, "--output", fused, *OPTIONS)
    _cli(capsys, "verify", fused, "--expect-stage", "distributed_ops_fused", "--expect-dialect", "high_level")
    _cli(capsys, "resume", "--input", fused, "--output", artifact, "--emit-executable", *OPTIONS)
    manifest = _cli(capsys, "artifact", "verify", artifact)["artifact"]
    analysis = _cli(capsys, "analyze", "--artifact", artifact)
    findings = analysis["analysis"]["findings"]
    assert [(item["rule"], item["location"]["entry_symbol"]) for item in findings] == (
        [("kernel/standalone-reduce", "flagmega_norm_stats_sm120_fast")] if rows == 6 else [])
    kernels = {row["entry_symbol"]: row for row in manifest["codegen"]["kernels"]}
    assert kernels["flagmega_main_program_9_add_rms_norm_q8"]["grid"] == [rows, 1, 1]
    assert kernels["flagmega_main_program_15_add_norm_stats_fast"]["grid"] == [rows, 1, 1]
    assert kernels["flagmega_main_program_1_norm_apply_q8"]["grid"] == ([20, 1, 1] if rows == 1 else [40, 6, 1])
    runtime = load(artifact, device="cuda:0")
    try:
        torch = gpu
        generator = torch.Generator(device="cuda").manual_seed(5120)
        inputs = [torch.randn((rows, 640, 8), generator=generator, device="cuda", dtype=torch.bfloat16)
                  for _ in range(3)]
        inputs.append(torch.randn((640, 8), generator=generator, device="cuda"))
        values = dict(zip(("src", "addend", "delta", "gamma"), inputs, strict=True))
        if rows == 6:
            values["norm_bias"] = torch.randn((640, 8), generator=generator, device="cuda")
        for argument in runtime.external_arguments:
            buffer = runtime.buffer_plan.buffer_map[argument["buffer"]]
            if buffer.id not in values:
                dtype = buffer.dtype
                lanes = dtype.lanes if isinstance(dtype, ir.VectorType) else ()
                scalar = dtype.elem_type if lanes else dtype
                values[buffer.id] = torch.empty((*buffer.shape, *lanes), dtype=getattr(torch, scalar.value),
                                                device="cuda")
        arguments = tuple(values[arg["buffer"]] for arg in runtime.external_arguments)
        runtime.prepare(*arguments)
        for entry in runtime._prepared:
            assert entry.compiled_kernel.n_spills == 0
            assert "ttg.convert_layout" not in entry.compiled_kernel.asm["ttgir"]
        runtime.run_into(*arguments)
        torch.cuda.synchronize()
        output_bindings = runtime.buffer_plan.function_map["main"].outputs
        post_q8, layer_q8, hidden, stats, norm, *standalone = (values[buf] for _, (buf,) in output_bindings)
        expected = (inputs[2] + (inputs[0] + inputs[1]).bfloat16()).bfloat16()
        assert torch.equal(hidden, expected)
        torch.testing.assert_close(stats.reshape(rows), expected.float().square().sum(dim=(1, 2)),
                                   rtol=1e-5, atol=0)
        benchmark = runpy.run_path(str(BENCHMARK))
        bias = torch.zeros_like(inputs[3])
        bf16, q8 = benchmark["_bf16"](), benchmark["_q8"]()
        post_stats = benchmark["_stats"]()
        residual = benchmark["_bf16"]()
        for row in range(rows):
            benchmark["_g001_norm_q8"](hidden[row], stats[:, row], inputs[3], bias, bf16, q8)
            assert benchmark["_bf16_equal"](norm[row].reshape_as(bf16), bf16)
            assert torch.equal(layer_q8[row], q8[0])
            benchmark["_g001_stats"](inputs[0][row], inputs[1][row], residual, post_stats)
            benchmark["_g001_norm_q8"](residual, post_stats, inputs[3], bias, bf16, q8)
            actual, actual_codes = benchmark["_dequantize"](post_q8[row:row + 1])
            reference, reference_codes = benchmark["_dequantize"](q8)
            assert int((actual_codes - reference_codes).abs().max()) <= 1
            assert torch.nn.functional.cosine_similarity(actual.double(), reference.double(), dim=0) > 0.99999
            if standalone:
                seed, applied = standalone
                torch.testing.assert_close(seed[0, row, 0], inputs[0][row].float().square().sum(),
                                           rtol=1e-5, atol=0)
                benchmark["_g001_norm_q8"](inputs[0][row], seed[:, row], inputs[3], values["norm_bias"], bf16, q8)
                assert benchmark["_bf16_equal"](applied[row].reshape_as(bf16), bf16)
        names = [row["entry_symbol"] for row in runtime.codegen["kernels"]]
        for name in ("flagmega_main_program_9_add_rms_norm_q8", "flagmega_main_program_1_norm_apply_q8",
                     "flagmega_main_program_15_add_norm_stats_fast"):
            assert name in names
        if standalone:
            assert "flagmega_norm_stats_sm120_fast" in names
            assert "flagmega_norm_apply_sm120_fast" in names
    finally:
        runtime.close()


@pytest.mark.gpu
def test_kernel_rounding_and_resource_gates(gpu):
    benchmark = runpy.run_path(str(BENCHMARK))
    a, b, c, _ = benchmark["numerical_gates"](a_geometries=((16, True),), c_geometries=((16, 8),), layers=2)
    assert all(resources["n_spills"] == resources["convert_layout"] == 0
               for family in (a, b, c) for resources in family.values())
