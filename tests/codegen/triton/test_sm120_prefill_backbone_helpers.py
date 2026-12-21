# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for SM120 prefill Q6_K row-INT8 geometry and NVFP4 grouped tiles."""

import ast
import subprocess
import sys

import pytest

from flagmega import ir
from flagmega.abi.programs.prefill_projection import (
    Q6_K_UNPACK_ROWS,
    q6_k_affine_projection,
    q6_k_prefill_tile,
    q6_k_unpack_tasks,
)


@pytest.mark.parametrize(
    ("width", "k"),
    [(12352, 2048), (12288, 2048), (9856, 2048), (9216, 2048), (2048, 4096)],
)
def test_q6_k_row_int8_geometry_and_unpack_coverage(width, k):
    assert q6_k_affine_projection(width, k, False)
    assert not q6_k_affine_projection(width, k, True)
    assert q6_k_prefill_tile(width, k, False) == (128, 128, 128)
    row_batch = (Q6_K_UNPACK_ROWS * 256) // k
    assert (Q6_K_UNPACK_ROWS * 256) % k == 0
    weight_tasks = -(-width // Q6_K_UNPACK_ROWS) * (k // 256)
    assert weight_tasks == -(-width // row_batch)
    max_tokens = 2048
    total_tasks = q6_k_unpack_tasks(max_tokens, width, k, False)
    assert total_tasks - weight_tasks >= max_tokens


@pytest.mark.parametrize(("width", "k"), [(12352, 2048), (9856, 2048), (2048, 4096)])
def test_q6_k_row_int8_compile_and_verify(tmp_path, width, k):
    rows = ir.DimVar("tokens", 2, 2048)

    class Projection(ir.Module):
        def forward(self):
            value = self.input("value", ir.tensor_type("float32", (rows, k)), id="value")
            weight = self.input("weight", ir.tensor_type("uint8", (width, k // 256 * 210)), id="weight")
            scale = self.input("scale", ir.tensor_type("float32", (width, k // 256)), id="scale")
            result = ir.F.math.block_scaled_matmul(
                value, weight, scale, weight_encoding="Q6_K", weight_block_n=1, weight_block_k=256,
                activation_quantization="ggml_q8_1", paired_swiglu=False, output_data_type="float32",
                name="projection",
            )
            self.function("main", (value, weight, scale), (result,))

    module = Projection(dialect="high_level", stage="imported", entry="main").build()
    ir.verify_module(module)
    checkpoint = tmp_path / "input.py"
    ir.emit_module(module, checkpoint)
    artifact = tmp_path / "artifact"
    for args in (
        ("resume", "--input", checkpoint, "--output", artifact, "--target", "nvidia-sm120", "--emit-executable"),
        ("artifact", "verify", artifact),
    ):
        proc = subprocess.run(
            [sys.executable, "-m", "flagmega", *map(str, args), "--json"],
            capture_output=True, text=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr

    source = (artifact / "generated_kernels.py").read_text()
    assert "AFFINE=True" in source
    assert "_multiply_row_int8" in source
    assert "_store_row_int8" in source
    tree = ast.parse(source)
    assert any(
        isinstance(node, ast.Call) and ast.unparse(node.func) == "q6_k_mma"
        and [ast.literal_eval(arg) for arg in node.args[-5:-2]] == [128, 128, 128]
        for node in ast.walk(tree)
    )


def test_grouped_mma_template_widens_gate_up_bm_for_large_t():
    from pathlib import Path

    from jinja2 import Environment, FileSystemLoader

    root = Path(__file__).resolve().parents[3] / "src/flagmega/codegen/triton"
    env = Environment(loader=FileSystemLoader(str(root)))
    template = env.get_template(
        "kernels/moe/routed_experts_nvfp4_grouped/platforms/nvidia/sm120/grouped_mma.py.jinja"
    )
    rendered = template.render(render_calls=[{
        "family": "routed_experts_nvfp4_grouped",
        "symbol": "gate_up_kernel",
        "signature": "a, b, dim_tokens",
        "jit_entry": "grouped_project",
        "pointers": ["a", "b"],
        "grouped_active_tokens": "dim_tokens",
        "grouped_guard": None,
        "constexprs": {
            "EXPERTS": 256, "TOP_K": 8, "GATE_UP": True,
            "N": 512, "K": 2048, "BM": 32, "BN": 128, "BK": 256,
            "PLANES": 2, "STAGES": 1, "WARPS_M": 1, "WARPS_N": 4,
        },
    }])
    assert "elif dim_tokens >= 1024:" in rendered
    assert "BM=64, BN=64, BK=128, PLANES=1, STAGES=2, WARPS_M=2, WARPS_N=2" in rendered
    ast.parse(rendered)
