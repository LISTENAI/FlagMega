# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise packed E2M1 projection and its constant recipe."""

import pytest
import torch

from flagmega import ir
from flagmega.cli import main
from flagmega.runtime import load
from flagmega.runtime.backends.triton.runtime import TritonCallGraphRuntime


@pytest.mark.parametrize("attrs", [{}, {"scale_policy": "mse"}])
def test_nvfp4_pack_known_codes(attrs):
    from types import SimpleNamespace

    from flagmega.ir.ops.nn.quantized.pack_nvfp4_weight import PackNvfp4Weight

    # The FP8 block scale is exactly 1 with the format's implicit 2**-10
    # tensor scale. Low nibbles contain the even K coordinates.
    weight = (torch.tensor([[0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6]])
              * 2**-10).bfloat16()
    codes, scales = PackNvfp4Weight.evaluate(SimpleNamespace(attrs=attrs), (weight,), SimpleNamespace(torch=torch))
    assert codes.tolist() == [[0x10, 0x32, 0x54, 0x76, 0x90, 0xBA, 0xDC, 0xFE]]
    assert scales.tolist() == [[0x38]]


def test_nvfp4_mse_scale_improves_block_reconstruction():
    from types import SimpleNamespace

    from flagmega.dialects.quantized.nvfp4.ops.ops import decode_operands
    from flagmega.ir.ops.nn.quantized.pack_nvfp4_weight import PackNvfp4Weight

    weight = torch.randn((48, 512), generator=torch.Generator().manual_seed(42)).bfloat16()

    def error(policy):
        codes, scales = PackNvfp4Weight.evaluate(
            SimpleNamespace(attrs={"scale_policy": policy}), (weight,), SimpleNamespace(torch=torch),
        )
        return (weight.float() - decode_operands(codes, scales) * 2**-10).square().mean()

    assert error("mse") < error("amax")


@pytest.mark.parametrize(("rows", "width"), [(64, 544), (256, 8192)])
@pytest.mark.gpu
def test_nvfp4_gemv_artifact_matches_decoded_weights(tmp_path, rows, width):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    class Projection(ir.Module):
        def forward(self):
            value = self.input("value", ir.tensor_type("float32", (1, width)), id="value")
            weight = self.input("weight", ir.tensor_type("uint8", (rows, width // 2)), id="weight")
            scales = self.input("scales", ir.tensor_type("uint8", (rows, width // 16)), id="scales")
            result = ir.F.math.block_scaled_matmul(
                value, weight, scales, weight_block_n=1, weight_block_k=16,
                weight_encoding="NVFP4", activation_quantization="none",
            )
            self.function("main", (value, weight, scales), (result,))

    source, artifact = tmp_path / "input.py", tmp_path / "artifact"
    ir.emit_module(Projection(dialect="high_level", stage="imported", entry="main").build(), source)
    assert main(["compile", "--input", str(source), "--output", str(artifact), "--target", "nvidia-sm120",
                 "--topology", "nvidia-rtx5060ti", "--codegen-backend", "triton", "--emit-executable", "--json"]) == 0
    assert main(["verify", str(artifact / "ir/final.py"), "--expect-stage", "bufferized_tir",
                 "--expect-dialect", "bufferized_tir", "--json"]) == 0
    assert main(["artifact", "verify", str(artifact), "--json"]) == 0

    generator = torch.Generator(device="cuda").manual_seed(42)
    value = torch.randn((1, width), generator=generator, device="cuda")
    weight = torch.randint(256, (rows, width // 2), generator=generator, dtype=torch.uint8, device="cuda")
    scale = torch.rand((rows, width // 16), generator=generator, device="cuda").to(torch.float8_e4m3fn)
    lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], device="cuda")
    unpacked = torch.stack((weight & 15, weight >> 4), dim=-1).reshape(rows, width)
    reference = (value @ (lut[unpacked.long()] * scale.float().repeat_interleave(16, dim=-1)).T) * 2**-10
    runtime = load(artifact, device="cuda:0")
    try:
        output = torch.empty_like(reference)
        args = {"weight": weight, "value": value, "scales": scale.view(torch.uint8)}
        abi = tuple(output if spec["role"] == "result" else args[spec["value"]]
                    for spec in runtime.external_arguments)
        TritonCallGraphRuntime.prepare(runtime, *abi)
        TritonCallGraphRuntime.run_into(runtime, *abi)
        torch.testing.assert_close(output, reference)
    finally:
        runtime.close()
