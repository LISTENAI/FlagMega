# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 Q6_K launches share one compiled kernel across prefill lengths."""

import ast
import json
import subprocess
import sys

import pytest
import torch

from flagmega import ir
from flagmega.ir.formats.quantized import decode_native_rows
from flagmega.runtime import load

CANDIDATE = "tir.block_fp8.sm120_q6_k_mma"


def _cli(*args):
    result = subprocess.run([sys.executable, "-m", "flagmega", *map(str, args), "--json"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def _compile(tmp_path, paired, rows=None, dtype="float32", width=None, k=512, split_at=None, value_dtype="float32"):
    rows = ir.DimVar("tokens", 2, 2048) if rows is None else rows
    n = width if width is not None else (128 if rows == 1 else 130)
    class Projection(ir.Module):
        def forward(self):
            value = self.input("value", ir.tensor_type(value_dtype, (rows, k)), id="value")
            weight = self.input("weight", ir.tensor_type("uint8", (n, k // 256 * 210)), id="weight")
            scale = self.input("scale", ir.tensor_type("float32", (n, k // 256)), id="scale")
            result = ir.F.math.block_scaled_matmul(
                value, weight, scale, weight_encoding="Q6_K", weight_block_n=1, weight_block_k=256,
                activation_quantization="ggml_q8_1", paired_swiglu=paired, output_data_type=dtype,
                name="projection", metadata={"execution_mesh": (1,)} if rows == 1 else {},
            )
            outputs = (result,) if split_at is None else tuple(
                ir.F.tensors.slice(result, starts=(begin,), ends=(end,), axes=(1,))
                for begin, end in ((0, split_at), (split_at, n))
            )
            self.function("main", (value, weight, scale), outputs)

    module = Projection(dialect="high_level", stage="imported", entry="main").build()
    ir.verify_module(module)
    tmp_path.mkdir(parents=True, exist_ok=True)
    checkpoint = tmp_path / "input.py"
    ir.emit_module(module, checkpoint)
    _cli("verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
    artifact = tmp_path / "artifact"
    _cli("resume", "--input", checkpoint, "--output", artifact, "--target", "nvidia-sm120", "--emit-executable")
    _cli("verify", artifact / "ir/final.py", "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir")
    _cli("artifact", "verify", artifact)
    return artifact


@pytest.mark.parametrize("paired", [False, True])
def test_dynamic_sm120_q6k_mma_source(tmp_path, paired):
    artifact = _compile(tmp_path, paired)
    manifest = json.loads((artifact / "artifact.json").read_text())
    assert CANDIDATE in json.dumps(manifest)
    tree = ast.parse((artifact / "generated_kernels.py").read_text())
    assert any(isinstance(node, ast.keyword) and node.arg == "do_not_specialize"
               and "dim_tokens" in ast.literal_eval(node.value) for node in ast.walk(tree))
    assert any(isinstance(node, ast.Attribute) and node.attr == "dot" for node in ast.walk(tree))
    mma = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "q6_k_mma")
    assert any(isinstance(node, ast.Call) and ast.unparse(node.func) == "tl.trans"
               and ast.unparse(node.args[0]).startswith("tl.load(weight + row[:, None]") for node in ast.walk(mma))
    assert any(isinstance(node, ast.Call) and ast.unparse(node.func) == "q6_k_unpack"
               and [ast.literal_eval(arg) for arg in node.args[-2:]] == [16, 2048] for node in ast.walk(tree))
    assert any(isinstance(node, ast.Call) and ast.unparse(node.func) == "q6_k_mma"
               and [ast.literal_eval(arg) for arg in node.args[-5:-2]] == [128, 64, 64] for node in ast.walk(tree))
    assert "dynamic_grid_expressions" in json.dumps(manifest)


def test_direct_affine_unpack_grid_uses_active_rows(tmp_path):
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

    artifact = _compile(tmp_path, False, rows=ir.DimVar("tokens", 17, 8192), width=2048)
    kernels = json.loads((artifact / "program_abi.json").read_text())["kernels"]
    unpack, = (launch for launch in kernels if launch["entry_symbol"].endswith("_unpack"))
    recipe = TaskLaunchRecipe.from_data(unpack["launch_recipe"])
    for tokens in (17, 255, 256, 257, 8192):
        assert recipe.resolve(sm_count=36, runtime_dims={"tokens": tokens}) == (256 + (tokens + 3) // 4, 1, 1)


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("rows", [1, 32])
def test_fixed_sm120_q6k_selection(tmp_path, paired, rows):
    manifest = (_compile(tmp_path, paired, rows=rows) / "artifact.json").read_text()
    expected = "tir.block_fp8.q6_k_dp4a_q8" if rows == 1 else CANDIDATE
    assert expected in manifest
    if rows == 1:
        assert CANDIDATE not in manifest


@pytest.mark.parametrize(("paired", "dtype", "value_dtype"), [
    (False, "bfloat16", "float32"), (True, "float32", "float32"), (True, "float32", "bfloat16"),
])
@pytest.mark.gpu
def test_dynamic_sm120_q6k_mma_parity(tmp_path, paired, dtype, value_dtype):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 CUDA is required")
    artifact = _compile(tmp_path, paired, dtype=dtype, value_dtype=value_dtype)
    generator = torch.Generator(device="cuda").manual_seed(621)
    weight = torch.randint(0, 256, (130, 2, 210), generator=generator, device="cuda", dtype=torch.uint8)
    weight[:, 0, 208:] = torch.tensor([0, 20], device="cuda", dtype=torch.uint8)
    weight[:, 1, 208:] = torch.tensor([0, 148], device="cuda", dtype=torch.uint8)
    # External UINT8 tensors can start at an odd byte address.
    storage = torch.empty(weight.numel() + 1, dtype=torch.uint8, device="cuda")
    packed = storage[1:].view(130, 420)
    packed.copy_(weight.flatten(1))
    decoded = decode_native_rows(packed, "Q6_K")
    scale = torch.ones((130, 2), device="cuda")
    old_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    runtime = load(artifact, device="cuda:0")
    try:
        for rows in (3, 32, 128, 513):
            value = torch.randn((rows, 512), generator=generator, device="cuda", dtype=getattr(torch, value_dtype))
            expected = value.float() @ decoded.T
            if paired:
                gate, up = expected.chunk(2, dim=-1)
                expected = torch.nn.functional.silu(gate) * up
            if rows == 3:
                runtime.prepare(value, packed, scale)
            actual = runtime.run(value, packed, scale)
            actual = actual.float()
            assert actual.shape == expected.shape
            assert torch.isfinite(actual).all()
            assert torch.nn.functional.cosine_similarity(actual.flatten(), expected.flatten(), dim=0) >= 0.9999
            assert torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected) < 0.008
            assert len(runtime.resource_report) == 2
            assert all(phase["spill_bytes"] == 0 for phase in runtime.resource_report)
        paths = tuple(tmp_path / f"{name}.pt" for name in ("value", "weight", "scale"))
        for tensor, path in zip((value, packed, scale), paths, strict=True):
            torch.save(tensor, path)
        output_path = tmp_path / "output.pt"
        _cli("artifact", "run", artifact, "--device", "cuda:0", "--output", output_path,
             *(arg for path in paths for arg in ("--input", path)))
        assert torch.equal(torch.load(output_path, weights_only=True).float(), actual.cpu())
    finally:
        runtime.close()
        torch.set_float32_matmul_precision(old_precision)


@pytest.mark.gpu
def test_sm120_q6k_shared_down_projection_has_no_spills(tmp_path):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 CUDA is required")
    artifact = _compile(tmp_path, paired=False, width=2048)
    with load(artifact, device="cuda:0") as runtime:
        value = torch.zeros((32, 512), device="cuda")
        packed = torch.zeros((2048, 420), dtype=torch.uint8, device="cuda")
        scale = torch.ones((2048, 2), device="cuda")
        runtime.prepare(value, packed, scale)
        result = runtime.run(value, packed, scale)
        assert torch.equal(result, torch.zeros_like(result))
        assert len(runtime.resource_report) == 2
        assert all(phase["spill_bytes"] == 0 for phase in runtime.resource_report)


@pytest.mark.gpu
def test_wide_q6k_projection_affine_parity(tmp_path):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 CUDA is required")
    from types import SimpleNamespace

    from flagmega.ir.ops.nn.quantized.pack_q6_k_weight import PackQ6KWeight

    n, k = 2048, 4096
    artifact = _compile(tmp_path, False, width=n, k=k)
    assert "AFFINE=True" in (artifact / "generated_kernels.py").read_text()
    rng = torch.Generator(device="cuda").manual_seed(621)
    source_weight = torch.randn(n, k, device="cuda", generator=rng, dtype=torch.bfloat16) / k**.5
    weight = PackQ6KWeight.evaluate(SimpleNamespace(attrs={}), (source_weight,), SimpleNamespace(torch=torch))
    decoded = decode_native_rows(weight, "Q6_K")
    scale = torch.ones(n, k // 256, device="cuda")
    current_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        with load(artifact, device="cuda:0") as runtime:
            for tokens in (32, 255, 256, 1024):
                x = torch.randn(tokens, k, device="cuda", generator=rng)
                x[0].fill_(0.5)
                x[1].zero_()
                result = runtime.run(x, weight, scale)
                expected = x @ decoded.T
                assert torch.isfinite(result).all()
                assert torch.equal(result[1], expected[1])
                assert torch.linalg.vector_norm(result - expected) / torch.linalg.vector_norm(expected) < .008
                assert torch.nn.functional.cosine_similarity(result.flatten(), expected.flatten(), dim=0) >= .9999
            assert all(phase["spill_bytes"] == 0 for phase in runtime.resource_report)
    finally:
        torch.set_float32_matmul_precision(current_precision)


@pytest.mark.gpu
def test_q6k_6144_affine_unpack_is_exact_with_bounded_registers():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 CUDA is required")
    from flagmega.abi.programs.prefill_projection import q6_k_unpack_tasks
    from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.q6_k_mma import q6_k_unpack

    tokens, n, k = 257, 130, 6144
    rng = torch.Generator(device="cuda").manual_seed(701)
    value = torch.randint(-127, 128, (tokens, k), device="cuda", generator=rng).float()
    value[:, -1] = 127
    value[0].zero_()
    weight = torch.randint(0, 256, (n, k // 256, 210), dtype=torch.uint8, device="cuda", generator=rng)
    weight[..., 192:208] = 1
    weight[..., 208] = 0
    weight[..., 209] = 60  # FP16 block scale 1.0.
    weight[0, ..., 209] = 0
    packed = weight.flatten(1)
    decoded = decode_native_rows(packed, "Q6_K")
    dense_value, dense_weight = (
        torch.empty_like(matrix, dtype=torch.bfloat16) for matrix in (value, decoded)
    )
    kernel = q6_k_unpack[(q6_k_unpack_tasks(tokens, n, k, False),)](
        value, packed, dense_value, dense_weight, tokens, n, k, False, 16, 2048,
        AFFINE=True, MAX_TOKENS=tokens, num_warps=8, enable_fp_fusion=False,
    )
    for matrix, scratch in ((value, dense_value), (decoded, dense_weight)):
        rows = matrix.shape[0]
        scratch = scratch.view(torch.uint8).flatten()
        codes = scratch[:rows * k].view(torch.int8).view(rows, k)
        scales = scratch[rows * k:rows * (k + 4)].view(torch.float32)
        amax = matrix.abs().amax(dim=1)
        inverse = torch.where(amax > 0, 127.0 / amax, 0.0)
        assert torch.equal(codes, (matrix * inverse[:, None]).round().to(torch.int8))
        assert torch.equal(scales, amax / 127.0)
    assert kernel.n_spills == 0
    assert kernel.n_regs < 100


def test_q6k_prefill_writes_column_slices_directly(tmp_path):
    from tests.codegen.triton.test_sm120_gdn_qsa_prefill_dynamic import compile_graph

    rows = ir.DimVar("tokens", 2, 2048)

    class Projection(ir.Module):
        def forward(self):
            x = self.input("x", ir.tensor_type("float32", (rows, 2048)))
            weight = self.input("weight", ir.tensor_type("uint8", (12288, 1680)))
            scales = self.input("scales", ir.tensor_type("float32", (12288, 8)))
            qkvz = ir.F.math.block_scaled_matmul(
                x, weight, scales, weight_encoding="Q6_K", weight_block_n=1, weight_block_k=256,
                activation_quantization="ggml_q8_1", output_data_type="float32",
            )
            qkv = ir.F.tensors.slice(qkvz, starts=(0,), ends=(8192,), axes=(1,))
            z = ir.F.tensors.slice(qkvz, starts=(8192,), ends=(12288,), axes=(1,))
            self.function("main", (x, weight, scales), (qkv, z))

    graph = Projection(dialect="high_level", stage="imported", entry="main").build()
    artifact = compile_graph(tmp_path, graph)
    programs = list((artifact / "program_sources").glob("*.py"))
    assert len(programs) == 2
    assert "SPLIT_RANGES=((0, 8192), (8192, 12288), )" in (artifact / "generated_kernels.py").read_text()



@pytest.mark.gpu
def test_prefill_qkvz_split_store_exact_and_spill_free(tmp_path):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 CUDA is required")
    n, k, cleave = 12288, 2048, 8192
    full = _compile(tmp_path / "full", False, dtype="bfloat16", width=n, k=k)
    split = _compile(tmp_path / "split", False, dtype="bfloat16", width=n, k=k, split_at=cleave)
    rng = torch.Generator(device="cuda").manual_seed(203)
    weights = torch.randint(0, 256, (n, k // 256, 210), dtype=torch.uint8, device="cuda", generator=rng)
    weights[..., 208] = 0
    weights[..., 209] = 20
    scales = torch.ones((n, k // 256), device="cuda")
    with load(full, device="cuda:0") as reference, load(split, device="cuda:0") as candidate:
        for rows in (19, 2048):
            inputs = torch.randn((rows, k), device="cuda", generator=rng), weights.flatten(1), scales
            expected = reference.run(*inputs)
            qkv, z = candidate.run(*inputs)
            assert torch.equal(qkv, expected[:, :cleave])
            assert torch.equal(z, expected[:, cleave:])
        assert len(candidate.resource_report) == 2
        assert all(phase["spill_bytes"] == 0 for phase in candidate.resource_report)


def test_affine_q6k_activation_scratch_scales_with_live_rows(tmp_path):
    artifact = _compile(tmp_path, False, width=2048, k=4096)
    checkpoint = artifact / "ir/final.py"
    receipt = subprocess.run(
        [sys.executable, "-m", "flagmega", "inspect", str(checkpoint), "--json"],
        capture_output=True, text=True, check=True,
    )
    plan = json.loads(receipt.stdout)["metadata"]["buffer_plan"]
    scratch, = [buffer for buffer in plan["buffers"] if buffer["id"].endswith(".workspace.dense_value")]
    assert scratch["shape"] == [2048, 4100]
    assert scratch["logical_shape"][0]["name"] == "tokens"
    assert "BF16_SOURCE=" in (artifact / "generated_kernels.py").read_text()
