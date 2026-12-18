# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Cover the INT8 scale and activation tails through the Triton CLI."""

import pytest
import torch

from flagmega import ir
from flagmega.cli import main
from flagmega.runtime import load
from flagmega.runtime.backends.triton.runtime import TritonCallGraphRuntime


def _compile(tmp_path, width, block_k, scale_dtype="float32", rows=32, paired_swiglu=False):
    class Projection(ir.Module):
        def forward(self):
            value = self.input("value", ir.tensor_type("float32", (1, width)), id="value")
            weight = self.input("weight", ir.tensor_type("uint8", (rows, width)), id="weight")
            scales = self.input("scales", ir.tensor_type(scale_dtype, (rows, -(-width // block_k))), id="scales")
            result = ir.F.math.block_scaled_matmul(
                value, weight, scales, weight_block_n=1, weight_block_k=block_k,
                activation_quantization="none", output_data_type="float32", paired_swiglu=paired_swiglu,
            )
            self.function("main", (value, weight, scales), (result,))

    source, artifact = tmp_path / "input.py", tmp_path / "artifact"
    module = Projection(dialect="high_level", stage="imported", entry="main").build()
    ir.emit_module(module, source)
    assert main(["compile", "--input", str(source), "--output", str(artifact), "--target", "nvidia-sm120",
                 "--topology", "nvidia-rtx5060ti", "--codegen-backend", "triton", "--emit-executable", "--json"]) == 0
    assert main(["verify", str(artifact / "ir/final.py"), "--expect-stage", "bufferized_tir",
                 "--expect-dialect", "bufferized_tir", "--json"]) == 0
    assert main(["artifact", "verify", str(artifact), "--json"]) == 0
    return artifact


def test_int8_incomplete_scale_block_uses_weight_only_tile(tmp_path):
    artifact = _compile(tmp_path, 137, 128)
    source = (artifact / "generated_kernels.py").read_text()
    assert sum(line.lstrip().startswith("_flagmega_weight_only_int8_tile(") for line in source.splitlines()) == 1
    assert not any(line.lstrip().startswith("_flagmega_block_linear_local_tile(") for line in source.splitlines())


def test_int8_fp16_scales_use_weight_only_tile(tmp_path):
    artifact = _compile(tmp_path, 137, 128, "float16")
    source = (artifact / "generated_kernels.py").read_text()
    assert any(line.lstrip().startswith("_flagmega_weight_only_int8_tile(") for line in source.splitlines())


def test_int8_large_projection_tiles_each_fixed_owner():
    from flagmega.codegen.triton.programs.kernel_programs import int8_gemv_task_geometry

    assert int8_gemv_task_geometry(1, 256, 2048, owners=32) == (16, 4)
    assert int8_gemv_task_geometry(1, 256, 2048, owners=1) is None
    assert int8_gemv_task_geometry(1, 257, 2048, owners=32) is None
    assert int8_gemv_task_geometry(2, 256, 2048, owners=32) is None
    assert int8_gemv_task_geometry(1, 8, 8192, owners=32, shape_tuning=True) == (8, 4)
    assert int8_gemv_task_geometry(1, 8, 8192, owners=32, shape_tuning=True, legacy_hc=True) == (4, 1)
    assert int8_gemv_task_geometry(1, 8, 8192, owners=1, shape_tuning=True) is None
    assert int8_gemv_task_geometry(1, 7, 8192, owners=32, shape_tuning=True) is None


@pytest.mark.parametrize(("width", "block_k", "scale_dtype", "rows", "paired_swiglu"), [
    (11, 128, "float32", 32, False), (137, 128, "float32", 32, False), (513, 128, "float32", 32, False),
    (267, 192, "float32", 32, False), (137, 128, "float16", 32, False), (8192, 128, "float16", 256, False),
    (2048, 128, "float16", 1024, True),
])
@pytest.mark.gpu
def test_int8_scale_blocks_match_fp32_reference(tmp_path, width, block_k, scale_dtype, rows, paired_swiglu):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    artifact = _compile(tmp_path, width, block_k, scale_dtype, rows, paired_swiglu)
    gen = torch.Generator().manual_seed(42)
    value = torch.randn(1, width, generator=gen)
    codes = torch.randint(-128, 128, (rows, width), dtype=torch.int8, generator=gen)
    scales = torch.rand(rows, -(-width // block_k), generator=gen)
    if paired_swiglu:
        scales *= 0.01
    scales = scales.to(getattr(torch, scale_dtype))
    expected = (value.double() @ (codes.double() * scales.repeat_interleave(block_k, 1)[:, :width]).T).float()
    if paired_swiglu:
        gate, up = expected.chunk(2, -1)
        expected = torch.nn.functional.silu(gate) * up

    runtime = load(artifact, device="cuda:0")
    try:
        output = torch.empty_like(expected, device="cuda")
        tensors = dict(value=value.cuda(), weight=codes.view(torch.uint8).cuda(), scales=scales.cuda())
        args = tuple(output if spec["role"] == "result" else tensors[spec["value"]]
                     for spec in runtime.external_arguments)
        TritonCallGraphRuntime.prepare(runtime, *args)
        TritonCallGraphRuntime.run_into(runtime, *args)
        torch.testing.assert_close(output.cpu(), expected, atol=1e-3, rtol=1e-5)
        reports = runtime.resource_report
        if isinstance(reports, dict):
            reports = (reports,)
        assert reports and all(report["spill_bytes"] == 0 for report in reports)
    finally:
        runtime.close()


@pytest.mark.gpu
def test_screened_head_refinement_covers_all_candidates_and_preserves_ties():
    from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.int8_head import project, screened_argmax

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")

    n, k, tile = 1024, 256, 8
    x = torch.ones(k, device="cuda")
    hi = torch.zeros((n, k // 8), dtype=torch.uint32, device="cuda")
    mid = torch.zeros((n, k // 16), dtype=torch.uint32, device="cuda")
    low = torch.zeros_like(mid)
    scales = torch.ones((n, k // 128), dtype=torch.float16, device="cuda")
    logits = torch.full((n,), -1.0, device="cuda")
    candidates = torch.arange(n - 1, -1, -1, dtype=torch.int32, device="cuda")
    count = torch.tensor([n], dtype=torch.int32, device="cuda")
    result = torch.empty_like(count)
    dummy = torch.empty(1, device="cuda")
    kernel = project[(64,)](x, hi, mid, low, scales, logits, dummy, dummy, dummy, candidates, count,
                             n, k, tile, "refine", REFINE_CTAS=64, num_warps=2)
    assert kernel.n_spills == 0
    torch.testing.assert_close(logits, torch.zeros_like(logits), atol=0, rtol=0)
    screened_argmax[(1,)](logits, candidates, count, result, n, num_warps=1)
    assert result.item() == 0
