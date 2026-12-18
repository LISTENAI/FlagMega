# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from flagmega import ir
from flagmega.analyze import collect_artifact_facts, run_analysis
from flagmega.artifacts import write_artifact
from flagmega.codegen.triton.renderer import RENDERER_VERSION
from flagmega.codegen.triton.tir_package import describe_tir_package, prepare_tir_package
from flagmega.compiler import Compiler
from flagmega.ir.schemas.execution_mesh import ExecutionMesh
from flagmega.options import CompileOptions, parse_placement
from flagmega.runtime import load
from flagmega.runtime.programs.kernel_programs import verified_kernel_programs
from flagmega.runtime.core.module import GeneratedTirCallGraphModule
from flagmega.selection import apply_plan, override_plan
from tests.codegen.triton.ttgir_checks import assert_no_layout_changes
from tests.codegen.triton.kernels.block_fp8.test_dequantized_runtime import _require_sm90
from tests.codegen.triton.kernels.block_fp8.test_hc_dp4a_shapes import _projection_operands


def _hc_graph(encoding, inject, *, extra_reader=False, reuse_result=False):
    class HcBlock(ir.Module):
        def forward(self):
            f = ir.F
            precision, block_bytes, block_k, scale_dtype = {
                "IQ4_XS": ("ggml_q8_1_fp32", 136, 256, "float32"),
                "Q5_K": ("ggml_q8_1_ds4", 176, 256, "float32"),
                "INT8": ("none", 128, 128, "float16"),
            }[encoding]
            count, width, rank = 4, 2048, 256
            packed = count * width
            down_n = rank + count * inject
            arguments = []

            def arg(name, dtype, shape):
                value = self.input(name, ir.tensor_type(dtype, shape), id=name)
                arguments.append(value)
                return value

            def codes(name, rows, width):
                if encoding == "INT8":
                    return self.weight(name, ir.tensor_type("uint8", (rows, width)), source="memory",
                                       key=name, id=name)
                return arg(name, "uint8", (rows, width))

            streams = arg("streams", "float32", (1, packed))
            affine = arg("affine", "float32", (packed,))
            ordinary = {"kernel_program_kind": "ordinary"}
            fixed = {**ordinary, "execution_mesh": (1,)}
            dynamic = {**ordinary, "execution_mesh": ExecutionMesh.dynamic().to_data()}
            norm = f.nn.hc_pre_norm(streams, None, affine, hc_count=count, epsilon=1e-6,
                                    weight_bias=1., output_dtype="float32", metadata=dynamic)
            down = f.math.block_scaled_matmul(
                norm, codes("dw", down_n, packed // block_k * block_bytes),
                arg("ds", scale_dtype, (down_n, packed // block_k)),
                weight_encoding=None if encoding == "INT8" else encoding,
                weight_block_n=1, weight_block_k=block_k, activation_quantization=precision,
                name="reduce_streams", metadata=fixed,
            )
            gate = f.nn.hc_pre_down_gate(down, up_rank=rank, metadata={**fixed, "kernel_num_warps": 4})
            act, *gates = f.tensors.get_items(gate, 0, 1) if inject else (gate,)
            up = (
                f.math.block_scaled_matmul(
                    act, codes("uw", packed, rank),
                    arg("us", "float16", (packed, rank // 128)), weight_block_n=1,
                    weight_block_k=128, activation_quantization="none", name="expand_streams", metadata=fixed,
                ) if encoding == "INT8" else
                f.math.block_scaled_matmul(
                    act, codes("uw", packed, 136), arg("us", "float32", (packed, 1)),
                    weight_encoding="IQ4_XS", weight_block_n=1, weight_block_k=256,
                    activation_quantization="ggml_q8_1_fp32", name="expand_streams", metadata=fixed,
                )
            )
            collapsed = f.nn.hc_pre_collapse(norm, up, hc_count=count, stream_scale=1 / count, metadata=dynamic)
            if reuse_result:
                collapsed = f.math.silu(collapsed, metadata={**fixed, "kernel_num_warps": 4})
            outputs = (collapsed, *gates, *((down,) if extra_reader else ()))
            result = f.builtin.tuple(*outputs) if len(outputs) > 1 else collapsed
            self.function("worker", tuple(arguments), (result,), attrs={"reusable": True})
            operands = tuple(self.input(f"operand_{i}", value.type) for i, value in enumerate(arguments))
            invoke = f.builtin.call(*operands, callee="worker", result_type=result.type)
            result_fields = f.tensors.get_items(invoke, *range(len(outputs))) if len(outputs) > 1 else (invoke,)
            self.function("main", operands, result_fields)

    return HcBlock(dialect="high_level", stage="decomposed", entry="main").build()


def _compile(encoding, inject, *, extra_reader=False, reuse_result=False, reuse_rows=False):
    options = (
        CompileOptions(target="nvidia-sm120", topology="nvidia-rtx5060ti", placement=parse_placement("x=1/b"))
        if encoding == "INT8" else None
    )
    compiler = Compiler(options)
    proposed = compiler.compile(_hc_graph(encoding, inject, extra_reader=extra_reader, reuse_result=reuse_result), stop_after="propose-tir").module
    if encoding == "INT8":
        candidate = "tir.block_fp8.sm120_int8_reuse" if reuse_rows else "tir.block_fp8.sm120_int8"
        choices = [(name, candidate) for name in ("tir.expand_streams", "tir.reduce_streams")]
        return compiler.compile(apply_plan(proposed, override_plan(proposed, choices))).module
    choices = [("tir.expand_streams", "tir.block_fp8.iq4_xs_dp4a_fp32_simt_t32w4"),
               ("tir.reduce_streams", "tir.block_fp8." + {
                   "IQ4_XS": "iq4_xs_dp4a_fp32_simt_t1w8", "Q5_K": "q5_k_dp4a_v4_t2w8",
               }[encoding])]
    return compiler.compile(apply_plan(proposed, override_plan(proposed, choices))).module


def _unfused(module, monkeypatch):
    from flagmega.codegen.triton.programs import kernel_programs

    with monkeypatch.context() as context:
        context.setattr(kernel_programs, "_fuse_structured_hc_epilogues", lambda _, projected: projected, raising=False)
        return describe_tir_package(module)


@pytest.mark.nvidia
@pytest.mark.parametrize("encoding", ("IQ4_XS", "Q5_K"))
@pytest.mark.parametrize("inject", (False, True))
def test_hc_fusion_preserves_symbols_and_runtime_bindings(tmp_path, monkeypatch, encoding, inject):
    module = _compile(encoding, inject)
    old = _unfused(module, monkeypatch)
    new = describe_tir_package(module)
    surviving = [p["symbol"] for p in old["programs"] if p["render_calls"][0]["family"]
                 not in ("hc_pre_down_gate", "hc_pre_collapse")]
    assert [p["symbol"] for p in new["programs"]] == surviving
    assert len(old["kernels"]) == len(new["kernels"]) + 2
    assert [len(l["calls"]) for l in new["kernels"]] == [1, 2, 2]
    gate = new["programs"][1]["render_calls"][0]["fused_down_gate"]
    expand = new["programs"][2]["render_calls"][0]
    assert ("inject_result" in gate) == inject
    assert new["kernels"][2]["grid"] == [256, 1, 1]
    assert "fused_collapse" in expand

    artifact = write_artifact(module, tmp_path / "fused", target="nvidia-sm90", emit_executable=True)
    assert run_analysis(collect_artifact_facts(artifact)).findings == ()
    manifest = json.loads((artifact / "artifact.json").read_text())
    codegen = manifest["codegen"]
    spec = importlib.util.spec_from_file_location("hc_epilogue", artifact / codegen["source"])
    generated = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generated)
    entries = [getattr(generated, kernel["entry_symbol"]) for kernel in codegen["kernels"]]
    verified_kernel_programs(codegen, entries, module)
    for index, (launch, entry) in enumerate(zip(codegen["kernels"], entries, strict=True)):
        # The workspace and all external parameters have pointer ABI.
        signature = {name: "*u8" for name in entry.arg_names}
        compiled = triton.compile(ASTSource(entry, signature), target=GPUTarget("cuda", 90, 32),
                                  options={"num_warps": launch["num_warps"], "enable_fp_fusion": False})
        assert_no_layout_changes(compiled.asm["ttgir"])
        if index == 2:
            assert compiled.metadata.shared == 0
            assert "bar.sync" not in compiled.asm["ptx"]



@pytest.mark.parametrize("encoding", ("IQ4_XS", "INT8"))
def test_hc_fusion_redirects_reused_workspace(monkeypatch, encoding):
    module = _compile(encoding, True, reuse_result=True)
    old = _unfused(module, monkeypatch)
    old_calls = {c["family"]: c for p in old["programs"] for c in p["render_calls"] if c["family"] != "block_fp8"}
    gate = old_calls["hc_pre_down_gate"]
    collapse = old_calls["hc_pre_collapse"]
    _, up = [c for p in old["programs"] for c in p["render_calls"] if c["family"] == "block_fp8"]
    activation = gate["outputs"][0]["buffers"][0]["abi"]
    result = collapse["outputs"][0]["buffers"][0]["abi"]
    assert activation["storage"] == result["storage"] == "workspace"
    assert result["pool_byte_offset"] <= activation["pool_byte_offset"] < result["pool_byte_offset"] + 2048 * 4
    new = describe_tir_package(module)
    reduce, expand = [c for p in new["programs"] for c in p["render_calls"] if c["family"] == "block_fp8"]
    assert reduce["fused_down_gate"]["up_result"] == expand["value"] == up["result"]
    assert "fused_collapse" in expand

    if encoding == "INT8":
        program = next(p for p in prepare_tir_package(new, RENDERER_VERSION)["programs"]
                       if p["render_calls"][0] is expand)
        dot_arg = program["rendered_source"].split("dot = _flagmega_weight_only_int8_dot(", 1)[1].split(",", 1)[0].strip()
        assert up["value_row"] != expand["value"]
        assert dot_arg == expand["value"]


def test_hc_fusion_keeps_observable_intermediate():
    module = _compile("IQ4_XS", True, extra_reader=True)
    calls = [c for p in describe_tir_package(module)["programs"] for c in p["render_calls"]]
    assert any(c["family"] == "hc_pre_down_gate" for c in calls)


def test_int8_hc_down_fusion_unrolls_the_ordered_k_loop():
    module = _compile("INT8", True, reuse_rows=True)
    package = describe_tir_package(module)
    down = next(p for p in package["programs"] if "fused_down_gate" in p["render_calls"][0])
    call = down["render_calls"][0]
    assert down["num_warps"] == 4
    assert call["fused_down_gate"]["k_unroll"] == 4
    assert down["grid"] == [65, 1, 1]
    launches = [launch for launch in package["kernels"] if launch["entry_symbol"] == down["symbol"]]
    assert launches and all(launch["num_warps"] == 4 for launch in launches)


@pytest.mark.gpu
@pytest.mark.parametrize("encoding", ("IQ4_XS", "Q5_K"))
@pytest.mark.parametrize("inject", (False, True))
def test_hc_fusion_gpu_parity(tmp_path, monkeypatch, encoding, inject):
    from flagmega.codegen.triton.programs import kernel_programs

    _require_sm90()
    module = _compile(encoding, inject, reuse_result=inject)
    with monkeypatch.context() as context:
        context.setattr(kernel_programs, "_fuse_structured_hc_epilogues", lambda _, projected: projected)
        compare = write_artifact(module, tmp_path / "standalone", target="nvidia-sm90", emit_executable=True)
        baseline = load(compare, device="cuda:0")
    fused = write_artifact(module, tmp_path / "fused", target="nvidia-sm90", emit_executable=True)
    runtime = load(fused, device="cuda:0")
    rng = torch.Generator().manual_seed(23)
    down = _projection_operands(encoding, 260 if inject else 256, 8192)
    up = _projection_operands("IQ4_XS", 8192, 256)
    values = [torch.randn((1, 8192), generator=rng), torch.full((8192,), -0.9375),
              down["w"], down["s"], up["w"], up["s"]]

    def run(path, model):
        abi = json.loads((path / "artifact.json").read_text())["abi"]
        entry = next(fn for fn in abi["functions"] if fn["name"] == abi["entry"])
        parameters = {spec["node"]: value.cuda() for spec, value in zip(entry["parameters"], values, strict=True)}
        outputs = iter([torch.empty((1, 2048), device="cuda"), torch.empty((1, 4), device="cuda")])
        args = tuple(next(outputs) if spec["role"] == "result" else parameters[spec["value"]]
                     for spec in model.external_arguments)
        GeneratedTirCallGraphModule.prepare(model, *args)
        GeneratedTirCallGraphModule.run_into(model, *args)
        reports = model.resource_report
        assert all(report["spill_bytes"] == 0 for report in (reports if isinstance(reports, (list, tuple)) else (reports,)))
        return [arg.cpu() for arg, spec in zip(args, model.external_arguments, strict=True) if spec["role"] == "result"]

    try:
        with monkeypatch.context() as context:
            context.setattr(kernel_programs, "_fuse_structured_hc_epilogues", lambda _, projected: projected)
            expected = run(compare, baseline)
        actual = run(fused, runtime)
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
    finally:
        baseline.close()
        runtime.close()
