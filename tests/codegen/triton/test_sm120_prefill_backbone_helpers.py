# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for SM120 prefill Q6_K row-INT8 geometry and NVFP4 grouped tiles."""

import ast
import os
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


def test_grouped_mma_template_matches_gate_up_grid():
    from pathlib import Path

    from jinja2 import Environment, FileSystemLoader

    from flagmega.codegen.triton.renderers.moe.routed_grouped import grouped_phases

    root = Path(__file__).resolve().parents[3] / "src/flagmega/codegen/triton"
    env = Environment(loader=FileSystemLoader(str(root)))
    template = env.get_template(
        "kernels/moe/routed_experts_nvfp4_grouped/platforms/nvidia/sm120/grouped_mma.py.jinja"
    )
    grid, _, _, constants, _ = grouped_phases(2048, 8, 256, 2048, 512, 0)[4]
    assert grid == (16, 256, 1)
    assert constants["BN"] * grid[0] == 512
    assert constants["SPLIT_M"] == grid[2]
    rendered = template.render(render_calls=[{
        "family": "routed_experts_nvfp4_grouped",
        "symbol": "gate_up_kernel",
        "signature": "a, b, dim_tokens",
        "jit_entry": "grouped_project",
        "pointers": ["a", "b"],
        "grouped_active_tokens": "dim_tokens",
        "grouped_guard": None,
        "cold_stage_phase": 4,
        "constexprs": constants,
    }])
    assert "BM=64, BN=32, PLANES=1, STAGES=2, WARPS_M=2, WARPS_N=2" in rendered
    assert "elif dim_tokens >= 8192:" in rendered
    assert "elif dim_tokens >= 16384:" in rendered
    assert "BM=64, BN=64, PLANES=1, STAGES=2, WARPS_M=2, WARPS_N=2" in rendered
    assert "BM=16, BN=64, PLANES=1, STAGES=2, WARPS_M=1, WARPS_N=4" in rendered
    assert "if tl.program_id(0) < 8:" in rendered
    assert "BK=256, SPLIT_M=1, PAIRED_GATE=True" in rendered
    ast.parse(rendered)
    for count in (1, 63, 64, 65, 2048):
        start, end = 7, 7 + count
        rows = [
            row
            for tile in range(start, end, constants["SPLIT_M"] * constants["BM"])
            for row in range(tile, min(tile + constants["BM"], end))
        ]
        assert rows == list(range(start, end))


def test_prefill_kernels_match_reference_in_interpreter():
    proc = subprocess.run(
        [sys.executable, __file__], env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def _compare_fused_hc8_and_split_stores():
    import runpy
    import tempfile
    from pathlib import Path
    from types import SimpleNamespace

    import numpy as np
    import torch
    import triton.language as tl
    from jinja2 import ChoiceLoader, DictLoader, Environment, FileSystemLoader
    from triton.language.extra import libdevice
    from triton.runtime.interpreter import TensorHandle

    from flagmega.ir.ops.math.pack_int8_projection_weight import PackInt8ProjectionWeight

    def rint(value):
        return tl.tensor(TensorHandle(np.rint(value.handle.data), tl.float32), value.type)

    libdevice.rint = rint
    env = Environment(loader=ChoiceLoader([
        DictLoader({"entrypoints/_common.py.jinja": (
            "{% macro kernel_decorator(call, prefer_inline=False) %}@triton.jit{% endmacro %}"
            "{% macro mesh_coordinates() %}{% endmacro %}"
        )}),
        FileSystemLoader(str(Path(__file__).resolve().parents[3] / "src/flagmega/codegen/triton")),
    ]))

    def render(folder, name, template, call, *, exact_bf16=False):
        source = env.get_template(template).render(render_calls=[{**call, "symbol": name}])
        if exact_bf16:
            # The test operands are exactly representable in BF16. Use FP32
            # for these operations in the interpreter, which treats BF16 as uint16.
            source = source.replace("tl.bfloat16", "tl.float32")
        path = folder / f"{name}.py"
        path.write_text("import triton\nimport triton.language as tl\nfrom triton.language.extra import libdevice\n" + source)
        return runpy.run_path(str(path))[name]

    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        norm = render(folder, "norm", "kernels/residual/hc_pre_norm/local.py.jinja", dict(
            family="hc_pre_norm", signature="streams, weight, result, packed", streams="streams", weight="weight",
            result="result", packed_output="packed", width=2048, packed=8192, tokens=2, hc_count=4,
            block_width=2048, weight_stride=0, epsilon=1e-6, weight_bias=0.0, dynamic_grid=True,
        ))
        rng = torch.Generator().manual_seed(511)
        streams = torch.randn((2, 8192), generator=rng)
        streams[0, :2048] = 0
        affine = torch.randn(8192, generator=rng).bfloat16()
        normalized = torch.empty_like(streams, dtype=torch.bfloat16)
        packed = torch.empty((2, 8208), dtype=torch.uint8)
        norm[(8,)](streams, affine, normalized, packed)
        values = normalized.float().reshape(2, 4, 2048)
        maximum = values.abs().amax(-1)
        scales = torch.where(maximum > 0, maximum / 127, 1.0)
        codes = (values / scales[:, :, None]).round().to(torch.int8)
        assert torch.equal(packed[:, :8192].view(torch.int8), codes.flatten(1))
        assert torch.equal(packed[:, 8192:].view(torch.float32), scales)

        down_gate = render(folder, "down_gate", "kernels/residual/hc_pre_down_gate/local.py.jinja", dict(
            family="hc_pre_down_gate", signature="down, out, injection, packed", down="down", result="out",
            packed_output="packed", inject="injection", rank=260, up_rank=256, down_scale=0.25, tokens=2,
            inject_in_scale=0.25, inject_out_scale=2, tile=512, dynamic_grid=True,
        ))
        down = torch.randn((2, 260), generator=rng)
        down[0, :32] = 0
        head = torch.empty((2, 256))
        head_packed = torch.empty((2, 288), dtype=torch.uint8)
        down_gate[(2,)](down, head, torch.empty((2, 4)), head_packed)
        groups = head.reshape(2, 8, 32)
        scales = (groups.abs().amax(-1) / 127).clamp_min(1e-12)
        assert torch.equal(head_packed[:, 256:].view(torch.float32), scales)
        assert torch.equal(head_packed[:, :256].view(torch.int8), (groups / scales[:, :, None]).round().to(
            torch.int8).flatten(1))

        # Compare complete collapse outputs using either head representation.
        weight = torch.randint(0, 256, (512, 256), generator=rng, dtype=torch.uint8)
        weight_scale = torch.rand((512, 8), generator=rng).half() / 32
        out = [torch.empty((2, 128)) for _ in range(2)]
        for i, activation in enumerate((head, head_packed)):
            collapse = render(folder, f"collapse_{i}",
                              "kernels/residual/hc_pre_collapse/platforms/nvidia/sm120/hc8_up_collapse.py.jinja",
                              dict(family="hc_pre_collapse", variant="sm120_hc8_up_collapse",
                                   signature="norm, head, weight, scale, result", norm="norm", head="head",
                                   weight="weight", scale="scale", result="result", tokens=2, width=128, packed=512,
                                   rank=256, tile_m=16, tile_n=128, block_k=64, hc_count=4, tiles_n=1,
                                   hc8_wide_prefill=True, packed_head=bool(i), stream_scale=0.5))
            collapse[(1,)](normalized[:, :512].contiguous(), activation, weight, weight_scale, out[i])
        assert torch.equal(*out)

        weight = torch.randint(0, 256, (3, 8192), generator=rng, dtype=torch.uint8)
        weight_scale = torch.rand((3, 256), generator=rng).half()
        weight_scale[0] = 0
        packed = PackInt8ProjectionWeight.materialize_numpy(
            SimpleNamespace(attrs={}), (weight.numpy(), weight_scale.numpy()), SimpleNamespace(numpy=np),
        )
        unpack = render(folder, "unpack_weights",
                        "kernels/quantized/block_fp8/platforms/nvidia/sm120/hc8_mma.py.jinja",
                        dict(family="block_fp8", variant="hc8_mma", signature="weight, scale, scratch",
                             hc8_unpack=True, hc8_packed_value=True, n=3, k=8192, weight="weight",
                             scale="scale", dense_weight="scratch", prefill_tile=(64, 64, 128)))
        scratch = torch.empty(3 * 8208, dtype=torch.uint8)
        unpack[(3,)](weight, weight_scale, scratch)
        assert np.array_equal(packed[:, :8192], scratch[:3 * 8192].reshape(3, 8192))
        assert np.array_equal(packed[:, 8192:], scratch[3 * 8192:].reshape(3, 16))

        dense = render(folder, "dense",
                       "kernels/attention/dsa_paged_attention/platforms/nvidia/sm120/paged_flash.py.jinja",
                       dict(family="dsa_paged_attention", variant="sm120_paged_flash", flash_phase="dense",
                            signature="q, gate, result, position, cache, table, tokens", query="q", gate="gate",
                            result="result", position="position", cache="cache", table="table", tokens="tokens",
                            layer=0, block_size=256, cache_strides=(270336, 270336, 135168, 512, 256),
                            scales_offset=131072, kv_quant="int8_g64", dense_query_tile=8, scale_log2=0.1,
                            query_strides=(4096, 256, 1), gate_strides=(4096, 256, 1), result_strides=(4096, 256, 1)),
                       exact_bf16=True)
        tokens, base = 257, 3
        # Use nontrivial physical page order, distinct KV heads, and a partial tile.
        table = torch.tensor([1, 0], dtype=torch.int32)
        cache = torch.zeros((2, 2, 135168), dtype=torch.uint8)
        cache[:, :, 131072:].view(torch.float16).fill_(0.5)
        value = torch.arange(512, dtype=torch.int32) % 9 - 4
        for page in range(2):
            payload = cache[table[page], 1, :131072].view(torch.int8).reshape(256, 2, 256)
            block = value[page * 256:(page + 1) * 256]
            payload[:, :, :] = torch.stack((block, -2 * block), dim=1)[:, :, None]
        q = torch.zeros((tokens, 16, 256), dtype=torch.float32)
        output = torch.full_like(q, float("nan"))
        dense[(2 * -(-tokens // 8),)](q, q, output, torch.tensor(base, dtype=torch.int32), cache, table, tokens)
        lengths = torch.arange(base + 1, base + tokens + 1)
        expected = value.cumsum(0)[lengths - 1].float() / lengths * 0.25
        torch.testing.assert_close(output[:, :8], expected[:, None, None].expand(-1, 8, 256), rtol=0, atol=0)
        torch.testing.assert_close(output[:, 8:], (-2 * expected)[:, None, None].expand(-1, 8, 256), rtol=0, atol=0)

        store = env.get_template("microkernels/quantized/platforms/nvidia/sm120/q6_k_mma.py").render()
        store += """
@triton.jit
def split(X, A, B):
    m = tl.arange(0, 4)
    start = tl.program_id(0) * 32
    n = start + tl.arange(0, 32)
    values = tl.load(X + m[:, None] * 50 + n[None, :], (m[:, None] < 3) & (n[None, :] < 50), 0.)
    _store_projection(None, m, n, values, 3, 50, start, 32, (A, B), ((0, 25), (25, 50)))
"""
        path = folder / "split.py"
        path.write_text(store)
        value = torch.randn((3, 50), generator=rng)
        left, right = (torch.empty((3, 25)) for _ in range(2))
        runpy.run_path(str(path))["split"][(2,)](value, left, right)
        assert torch.equal(left, value[:, :25])
        assert torch.equal(right, value[:, 25:])


if __name__ == "__main__":
    from types import SimpleNamespace

    import numpy as np
    import torch
    import triton
    import triton.language as tl
    from triton.runtime import interpreter as _triton_interp
    from triton.runtime.interpreter import InterpreterBuilder, TensorHandle

    _orig_patch_lang = _triton_interp._patch_lang

    def _patch_lang_numpy2(fn):
        scope = _orig_patch_lang(fn)
        scope.set_attr(tl.tensor, "__index__", lambda self: int(self.handle.data.item()))
        return scope

    _triton_interp._patch_lang = _patch_lang_numpy2

    from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120 import prefill_nvfp4_moe
    from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.q6_k_mma import _store_row_int8
    from flagmega.ir.formats.quantized import decode_native_rows

    def interpret_round(_builder, asm, constraints, values, dtype, is_pure, pack):
        assert asm == "cvt.rni.sat.s8.f32 $0, $1;" and pack == 1
        handle = TensorHandle(np.clip(np.rint(values[0].data), -128, 127).astype(np.int32), tl.int32)
        return SimpleNamespace(get_result=lambda index: handle)

    @triton.jit
    def unpack(weight, scratch, N: tl.constexpr, K: tl.constexpr):
        row = tl.program_id(0) * 2 + tl.arange(0, 2)
        _store_row_int8(weight, scratch, row, row, row < N, N, K, 2, True)

    InterpreterBuilder.create_inline_asm = interpret_round
    n = 3
    for k in (512, 2048, 3072, 4096):
        rng = torch.Generator().manual_seed(67)
        columns = k // 256 * 210
        for offset in (0, 1):
            raw = torch.randint(0, 256, (n * columns + offset,), dtype=torch.uint8, generator=rng)
            weight = raw[offset:].reshape(n, columns)
            blocks = weight.reshape(n, -1, 210)
            blocks[..., 208] = 0
            blocks[..., 209] = 0x3c
            blocks[0, :, 192:208] = 0
            scratch = torch.empty(n * k + n * 4, dtype=torch.uint8)
            unpack[(2,)](weight, scratch, n, k)
            decoded = decode_native_rows(weight, "Q6_K")
            peak = decoded.abs().amax(dim=1, keepdim=True)
            ref = (decoded * torch.where(peak > 0, 127 / peak, 0)).round().to(torch.int8)
            torch.testing.assert_close(scratch[:n * k].view(torch.int8).view(n, k), ref, rtol=0, atol=0)
            torch.testing.assert_close(scratch[n * k:].view(torch.float32), peak[:, 0] / 127, rtol=0, atol=0)

    # The interpreter lacks Blackwell's scaled dot and register layout. Use
    # exact scaled E2M1 operands with a NumPy FP32 dot for the device instruction.
    def fp4(codes):
        table = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
        return table[np.stack((codes & 15, codes >> 4), axis=-1).reshape(codes.shape[0], -1)]

    def interpret_dot(left, left_scale, left_format, right, right_scale, right_format, accum):
        assert left_format == right_format == "e2m1"
        left_scales = left_scale.handle.data
        right_scales = right_scale.handle.data
        # Every valid group has an E4M3 scale of 1 and the masks supply zero.
        assert np.isin(left_scales, [0, 0x38]).all() and np.isin(right_scales, [0, 0x38]).all()
        partial = fp4(left.handle.data) @ fp4(right.handle.data.T).T
        return tl.tensor(TensorHandle(accum.handle.data + partial, tl.float32), accum.type)

    tl.dot_scaled = interpret_dot
    prefill_nvfp4_moe.tle.gpu.set_layout = lambda value, layout: value
    k, n, routes = 2048, 130, 68
    rng = np.random.default_rng(823)
    a, gate, up = [rng.integers(0, 256, (rows, k // 2), dtype=np.uint8) for rows in (routes, n, n)]
    scales = np.full(n * (k // 16), 0x38, dtype=np.uint8)
    bank = np.concatenate([np.concatenate((weight.reshape(-1), scales,
                                          np.array([1 / 256], np.float32).view(np.uint8)))
                           for weight in (gate, up)])
    geometry = torch.zeros(18, dtype=torch.int64)
    geometry[10] = bank.nbytes // 2
    # Pad both components to the 128-byte slot alignment assumed by the kernel.
    component_bytes = int(geometry[10])
    padded = (component_bytes + 127) // 128 * 128
    arena = torch.zeros(padded * 2, dtype=torch.uint8)
    arena[:component_bytes] = torch.from_numpy(bank[:component_bytes])
    arena[padded:padded + component_bytes] = torch.from_numpy(bank[component_bytes:])
    geometry[10] = padded
    order = torch.arange(routes - 1, -1, -1, dtype=torch.int32)
    a_scales = torch.full((routes, k // 16), 0x38, dtype=torch.uint8)
    a_globals = torch.full((routes,), 1 / 32, dtype=torch.float32)
    gate_ref = (fp4(a[::-1]) @ fp4(gate).T) / np.float32(8192)
    up_ref = (fp4(a[::-1]) @ fp4(up).T) / np.float32(8192)
    reference = torch.from_numpy((gate_ref / (np.float32(1) + np.exp(-gate_ref))) * up_ref)
    for dtype in (torch.float32, torch.bfloat16):
        output = torch.empty((routes, n), dtype=dtype)
        prefill_nvfp4_moe.grouped_project[(2, 1, 1)](
            arena, arena, geometry, torch.zeros(2, dtype=torch.int64),
            torch.tensor([0, routes], dtype=torch.int32), order, order,
            torch.from_numpy(a), a_scales, a_globals, output, 0,
            EXPERTS=1, TOP_K=1, N=n, K=k, GATE_UP=True, BM=64, BN=128, BK=256, STAGES=1,
            WARPS_M=2, WARPS_N=4,
        )
        torch.testing.assert_close(output, reference.to(dtype), rtol=0, atol=0)

    _compare_fused_hc8_and_split_stores()


def test_wide_grouped_reuses_one_activation_stripe():
    from flagmega.abi.programs.routed_experts import grouped_workspace_shapes
    from flagmega.codegen.triton.renderers.moe.routed_grouped import grouped_phases

    rows = ir.DimVar("tokens", 17, 16384)
    shapes = grouped_workspace_shapes(rows, 8, 256, 2048, 512)
    assert shapes["activated"] == ("bfloat16", (32768, 512))
    phases = grouped_phases(16384, 8, 256, 2048, 512, 0)
    for index, start in enumerate(range(0, 16384 * 8, 32768)):
        gate, quantize = phases[4 + 2 * index:6 + 2 * index]
        assert gate[3]["STRIPE_START"] == quantize[3]["STRIPE_START"] == start
        assert gate[3]["STRIPE_ROWS"] == quantize[3]["STRIPE_ROWS"] == 32768
        assert tuple(gate[3][key] for key in ("BM", "BN", "BK", "STAGES", "WARPS_M", "WARPS_N")) == (
            64, 64, 128, 2, 2, 2,
        )
    down = phases[12][3]
    assert down["GATE_UP"] is False
    assert tuple(down[key] for key in ("BM", "BN", "BK", "STAGES", "WARPS_M", "WARPS_N")) == (
        64, 128, 256, 2, 2, 2,
    )
