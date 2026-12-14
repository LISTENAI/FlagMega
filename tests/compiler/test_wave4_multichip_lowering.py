# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Executable coverage for native IQ4_XS kernels on a two-chip mesh."""

import pytest

from flagmega import ir
from tests.compiler.test_ordinary_decode_regressions import _cli


@pytest.mark.parametrize("operator", ("swiglu_block_scaled_matmul", "gated_block_scaled_matmul"))
def test_native_iq4_projection_compiles_on_two_chips(tmp_path, operator):
    k, n = 4096, 16384

    class Projection(ir.Module):
        def forward(self):
            value = self.input("value", ir.tensor_type("float32", (1, k)))
            weight_type = ir.tensor_type("uint8", (n, k // 256 * 136))
            scale_type = ir.tensor_type("float32", (n, k // 256))
            weight = self.input("weight", weight_type)
            scale = self.input("scale", scale_type)
            if operator == "swiglu_block_scaled_matmul":
                up_weight = self.input("up_weight", weight_type)
                up_scale = self.input("up_scale", scale_type)
                args = (value, weight, scale, up_weight, up_scale)
            else:
                gates = self.input("gates", ir.tensor_type("float32", (1, 4)))
                args = (value, weight, scale, gates)
            result = getattr(ir.F.nn, operator)(*args, name="projection")
            self.function("main", args, (result,))

    _compile_and_verify(Projection, tmp_path)


def test_native_iq4_routed_bank_compiles_on_two_chips(tmp_path):
    k, n, h, experts, routes = 4096, 4096, 4096, 16, 8

    class RoutedBank(ir.Module):
        def forward(self):
            value = self.input("value", ir.tensor_type("float32", (1, k)))
            ids = self.input("ids", ir.tensor_type("int32", (1, routes)))
            gate_up_type = ir.tensor_type("uint8", (experts, n, k // 256 * 136))
            gate = self.input("gate", gate_up_type)
            up = self.input("up", gate_up_type)
            down = self.input("down", ir.tensor_type("uint8", (experts, h, n // 256 * 136)))
            scores = self.input("scores", ir.tensor_type("float32", (1, routes)))
            launch = {"execution_mesh": "*", "kernel_program_kind": "ordinary"}
            routed = ir.F.nn.routed_bank_gate_up(value, ids, gate, up, name="gate_up", metadata=launch)
            result = ir.F.nn.routed_bank_down(routed, ids, down, scores, name="down_projection", metadata=launch)
            self.function("main", (value, ids, gate, up, down, scores), (result,))

    _compile_and_verify(RoutedBank, tmp_path)


def _compile_and_verify(module_class, tmp_path):
    module = module_class(
        dialect="high_level", stage="imported", entry="main",
        metadata={"scope": "text-decoder", "mode": "decode-1", "tokens_per_call": 1},
    ).build()
    source = ir.emit_module(module, tmp_path / "imported.py")
    _cli("verify", source, "--expect-stage", "imported", "--expect-dialect", "high_level")
    artifact = tmp_path / "artifact"
    _cli("compile", "--input", source, "--target", "nvidia-sm90", "--placement", "cx=2x1/cb",
         "--emit-executable", "--output", artifact)
    _cli("artifact", "verify", artifact)
