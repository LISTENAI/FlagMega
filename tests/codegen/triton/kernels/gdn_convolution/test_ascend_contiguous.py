# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
import json

import pytest

from flagmega import ir
from flagmega.cli import main
from flagmega.ir.ops.nn.recurrent._gdn_state import GatedDeltaNetStateConfig


@pytest.mark.parametrize(("topology", "channels", "tasks"), [
    ("ascend-910c-24aic", 8192, 48),
    ("ascend-910b-20aic", 8192, 40),
    ("ascend-910c-24aic", 120, 1),
])
def test_ascend_contiguous_tasks_use_scalar_group_offsets(tmp_path, topology, channels, tasks):
    config = GatedDeltaNetStateConfig(1, 1, 2, 8, (channels - 16) // 2, 4, 8)

    class Convolution(ir.Module):
        def forward(self):
            qkv = self.input("qkv", ir.tensor_type("bfloat16", (1, channels)))
            weight = self.input("weight", ir.tensor_type("bfloat16", (channels, 1, 4)))
            state = self.input("state", config.ref_type)
            conv = ir.F.nn.gated_delta_net_convolution(qkv, state, weight, conv_kernel_size=4)
            self.function("main", (qkv, weight, state), (ir.F.tensors.get_item(conv, 0), state))

    checkpoint = tmp_path / "convolution.py"
    artifact = tmp_path / "artifact"
    ir.emit_module(Convolution(dialect="high_level", stage="imported", entry="main").build(), checkpoint)
    assert main(["verify", str(checkpoint), "--expect-stage", "imported", "--expect-dialect", "high_level"]) == 0
    assert main(["compile", "--input", str(checkpoint), "--target", "ascend-910", "--topology", topology,
                 "--placement", "x=1/b", "--emit-executable", "--output", str(artifact)]) == 0
    assert main(["artifact", "verify", str(artifact)]) == 0

    package = json.loads((artifact / "artifact.json").read_text())["codegen"]
    assert [kernel["grid"] for kernel in package["kernels"]] == [[tasks, 1, 1]]
    source = ast.parse((artifact / package["source"]).read_text())
    group_assignments = {
        node.targets[0].id: node.value for node in ast.walk(source)
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    assert "state_base" in group_assignments
    # Group divisions may only use scalar shard and tile coordinates or extents.
    divisions = [node for node in ast.walk(source) if isinstance(node, ast.BinOp)
                 and isinstance(node.op, (ast.FloorDiv, ast.Mod))
                 and isinstance(node.right, ast.Constant) and node.right.value == 8]
    for node in divisions:
        assert isinstance(node.op, ast.FloorDiv)
        for operand in ast.walk(node.left):
            assert not isinstance(operand, (ast.Call, ast.Subscript))
            if isinstance(operand, ast.Name):
                assert operand.id in ("channel_start", "active_channels") or operand.id.startswith("shard_coord")
