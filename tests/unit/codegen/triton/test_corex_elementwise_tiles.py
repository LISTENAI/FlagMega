# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for CoreX single-owner elementwise tile recipes and codegen."""

from __future__ import annotations

import ast
import re
from textwrap import dedent
from types import SimpleNamespace

import pytest

from flagmega.abi.package.runtime_binding import describe_function_runtime_binding
from flagmega.abi.package.vectorization import SCALAR_VECTORIZATION
from flagmega.artifacts import verify_artifact, write_artifact
from flagmega.codegen.triton.layout.single_owner import (
    COREX_OWNER,
    corex_elementwise_recipe,
    corex_g32_diagnostic,
)
from flagmega.codegen.triton.renderers.elementwise.elementwise import _elementwise_call
from flagmega.compiler import Compiler
from flagmega.errors import CodegenError
from flagmega.ir import (
    F,
    SBP,
    DimVar,
    DistributedType,
    DType,
    Module,
    Placement,
    TaskLaunchRecipe,
    VectorType,
    tensor_type,
    verify_module,
)
from flagmega.options import CompileOptions


def _dist(dtype, shape, *, placement=COREX_OWNER, policies=None, partial=None, exclusive=None):
    tensor = tensor_type(dtype, shape)
    axis_policies = tuple(SBP.broadcast() for _ in shape) if policies is None else policies
    return DistributedType(tensor, axis_policies, placement, partial=partial, exclusive=exclusive)


def _read_launches(artifact):
    source = (artifact / "generated_kernels.py").read_text()
    line = next(line for line in source.splitlines() if line.startswith("FLAGMEGA_KERNEL_PROGRAMS = "))
    return ast.literal_eval(line.split(" = ", 1)[1]), source


def _elementwise_calls(artifact):
    launches, source = _read_launches(artifact)
    builds = re.split(r"^def _flagmega_build_(\w+)\(\):\n", source, flags=re.M)
    bodies = dict(zip(builds[1::2], builds[2::2], strict=True))
    for launch in launches:
        entry = launch["entry_symbol"]
        namespace = bodies[entry]
        entry_source = namespace.split(f"    def {entry}(", 1)[1]
        for marker in re.finditer(
            r"# tir.call (\S+) -> elementwise/(mul|add|sigmoid|cast|silu) [^\n]*\n +(_flagmega_\w+)\(",
            entry_source,
        ):
            node, variant, callee = marker.groups()
            body = re.split(
                r"\n    (?=@|def |#|return )",
                namespace.split(f"    def {callee}(", 1)[1],
                maxsplit=1,
            )[0]
            statements = ast.parse(dedent(f"    def {callee}({body}")).body[0].body
            yield node, variant, launch, body, statements


class _SyntheticCorexElementwise(Module):
    def __init__(self, rows):
        super().__init__(
            dialect="high_level",
            stage="imported",
            entry="main",
            metadata={
                "numerical_contract": "qwen4-gguf-w4a16-g32",
                "imported_layer_indices": tuple(range(40)),
            },
        )
        self.rows = rows

    def forward(self):
        x = self.input("x", tensor_type(DType.BFLOAT16, (self.rows, 4, 2048)))
        y = self.input("y", tensor_type(DType.BFLOAT16, (self.rows, 4, 2048)))
        z = self.input("z", tensor_type(DType.BFLOAT16, (self.rows, 2048)))
        small = self.input("small", tensor_type(DType.BFLOAT16, (self.rows, 4)))
        x_f32 = F.tensors.cast(x, DType.FLOAT32, name="hc_cast_in")
        y_f32 = F.tensors.cast(y, DType.FLOAT32, name="hc_cast_scale")
        hc_mul = F.math.mul(x_f32, y_f32, name="hc_mul")
        hc_out = F.tensors.cast(hc_mul, DType.BFLOAT16, name="hc_cast_out")
        added = F.math.add(hc_out, x, name="hc_add")
        sig_wide = F.math.sigmoid(z, name="gate_sigmoid_wide")
        sig_small = F.math.sigmoid(small, name="gate_sigmoid_small")
        cast_wide = F.tensors.cast(z, DType.FLOAT32, name="standalone_cast")
        silu_out = F.math.silu(z, name="out_of_scope_silu")
        self.function("main", (x, y, z, small), (added, sig_wide, sig_small, cast_wide, silu_out))


@pytest.mark.parametrize(
    ("semantic_op", "tile"),
    [("math.mul", 256), ("math.add", 256), ("math.sigmoid", 128), ("tensors.cast", 256)],
)
@pytest.mark.parametrize("width", [2048, 4096, 8192])
def test_corex_elementwise_recipe_decode_scalar(semantic_op, tile, width):
    value = _dist(DType.BFLOAT16, (1, width))
    inputs = (value, value) if semantic_op in {"math.mul", "math.add"} else (value,)
    recipe = corex_elementwise_recipe(semantic_op, value, inputs, SCALAR_VECTORIZATION, tile)
    assert recipe == TaskLaunchRecipe(width, tile, "ordinary")
    assert recipe.resolve(sm_count=1, runtime_dims={"tokens": 1}) == ((width + tile - 1) // tile, 1, 1)


@pytest.mark.parametrize(
    ("semantic_op", "tile"),
    [("math.mul", 256), ("math.add", 256), ("math.sigmoid", 128), ("tensors.cast", 256)],
)
@pytest.mark.parametrize("width", [4, 32, 256, 2048, 4096, 8192])
def test_corex_elementwise_recipe_prefill_scalar(semantic_op, tile, width):
    tokens = DimVar("tokens", 2, 2048)
    value = _dist(DType.BFLOAT16, (tokens, width))
    inputs = (value, value) if semantic_op in {"math.mul", "math.add"} else (value,)
    recipe = corex_elementwise_recipe(semantic_op, value, inputs, SCALAR_VECTORIZATION, tile)
    assert recipe is not None
    assert recipe.program_kind.value == "ordinary"
    assert recipe.tile_size == tile
    for count in (2, 31, 32, 33, 2047, 2048):
        expected = (count * width + tile - 1) // tile
        assert recipe.resolve(sm_count=1, runtime_dims={"tokens": count}) == (expected, 1, 1)


def test_corex_elementwise_recipe_vectorized_fused_and_scalar_const():
    tokens = DimVar("tokens", 2, 2048)
    bf16_vec = _dist(VectorType(DType.BFLOAT16, (8,)), (tokens, 4, 256))
    fp32_vec = _dist(VectorType(DType.FLOAT32, (4,)), (tokens, 4, 512))
    scalar_const = tensor_type(DType.FLOAT32, ())
    broadcast_rhs = _dist(VectorType(DType.BFLOAT16, (8,)), (1, 4, 256))

    typed_bf16 = {"kind": "typed_elements", "axes": (), "lanes": (8,), "lane_count": 8}
    axes_fp32 = {"kind": "axes", "axes": (2,), "lanes": (4,), "lane_count": 4}

    mul_vec = corex_elementwise_recipe("math.mul", bf16_vec, (bf16_vec, broadcast_rhs), typed_bf16, 256)
    assert mul_vec is not None
    assert mul_vec.resolve(sm_count=1, runtime_dims={"tokens": 33}) == ((33 * 8192 + 255) // 256, 1, 1)

    fused_cast_mul = corex_elementwise_recipe("math.mul", fp32_vec, (bf16_vec, scalar_const), axes_fp32, 128)
    assert fused_cast_mul is not None
    assert fused_cast_mul.resolve(sm_count=1, runtime_dims={"tokens": 31}) == ((31 * 8192 + 127) // 128, 1, 1)

    vec_cast = corex_elementwise_recipe("tensors.cast", fp32_vec, (bf16_vec,), axes_fp32, 128)
    assert vec_cast is not None
    assert vec_cast.resolve(sm_count=1, runtime_dims={"tokens": 2048}) == ((2048 * 8192) // 128, 1, 1)


def test_corex_elementwise_recipe_negative_guards():
    tokens = DimVar("tokens", 2, 2048)
    wide = _dist(DType.BFLOAT16, (tokens, 2048))

    # Decode width <= tile remains untiled.
    assert corex_elementwise_recipe(
        "math.sigmoid", _dist(DType.BFLOAT16, (1, 128)), (_dist(DType.BFLOAT16, (1, 128)),),
        SCALAR_VECTORIZATION, 128,
    ) is None
    assert corex_elementwise_recipe(
        "math.mul", _dist(DType.BFLOAT16, (1, 256)), (_dist(DType.BFLOAT16, (1, 256)),) * 2,
        SCALAR_VECTORIZATION, 256,
    ) is None

    # Out-of-scope ops.
    for op in ("math.div", "math.silu", "math.exp", "nn.elu"):
        inputs = (wide, wide) if op == "math.div" else (wide,)
        assert corex_elementwise_recipe(op, wide, inputs, SCALAR_VECTORIZATION, 256) is None

    # Partial, exclusive, multi-CTA, sharded, or undistributed inputs/outputs.
    partial = _dist(DType.BFLOAT16, (tokens, 2048), partial=SBP.partial((0,)))
    exclusive = _dist(DType.BFLOAT16, (tokens, 2048), exclusive=SBP.exclusive((0,)))
    multi_cta = _dist(DType.BFLOAT16, (tokens, 2048), placement=Placement((2,), "x", "b"))
    sharded = _dist(
        DType.BFLOAT16, (tokens, 2048), placement=Placement((2,), "x", "b"),
        policies=(SBP.broadcast(), SBP.split_contiguous((0,))),
    )
    plain_2d = tensor_type(DType.BFLOAT16, (tokens, 2048))
    for bad in (partial, exclusive, multi_cta, sharded, plain_2d):
        assert corex_elementwise_recipe("math.add", bad, (wide, wide), SCALAR_VECTORIZATION, 256) is None
        assert corex_elementwise_recipe("math.add", wide, (wide, bad), SCALAR_VECTORIZATION, 256) is None

    # Dynamic axis-0 lane padding on scalar storage is rejected.
    padded_axis0 = {"kind": "axes", "axes": (0,), "lanes": (8,), "lane_count": 8}
    assert corex_elementwise_recipe("math.add", wide, (wide, wide), padded_axis0, 256) is None

    # Non-token row or rank < 2.
    assert corex_elementwise_recipe(
        "math.add", _dist(DType.BFLOAT16, (2048,)), (_dist(DType.BFLOAT16, (2048,)),) * 2,
        SCALAR_VECTORIZATION, 256,
    ) is None
    bad_rows = _dist(DType.BFLOAT16, (DimVar("batch", 2, 2048), 2048))
    assert corex_elementwise_recipe("math.add", bad_rows, (bad_rows, bad_rows), SCALAR_VECTORIZATION, 256) is None


def test_corex_g32_diagnostic_guards():
    valid_meta = {"numerical_contract": "qwen4-gguf-w4a16-g32", "imported_layer_indices": tuple(range(40))}
    valid = SimpleNamespace(
        target=SimpleNamespace(name="iluvatar-bi-v150", single_cta_diagnostic=True),
        codegen_backend="triton",
        module=SimpleNamespace(metadata=valid_meta),
    )
    assert corex_g32_diagnostic(valid) is True

    # Non-iluvatar target, multi-CTA placement, non-G32 contract, non-40-layer module.
    assert corex_g32_diagnostic(SimpleNamespace(
        target=SimpleNamespace(name="nvidia-sm120", single_cta_diagnostic=True),
        codegen_backend="triton",
        module=SimpleNamespace(metadata=valid_meta),
    )) is False
    assert corex_g32_diagnostic(SimpleNamespace(
        target=SimpleNamespace(name="iluvatar-bi-v150", single_cta_diagnostic=False),
        codegen_backend="triton",
        module=SimpleNamespace(metadata=valid_meta),
    )) is False
    assert corex_g32_diagnostic(SimpleNamespace(
        target=SimpleNamespace(name="iluvatar-bi-v150", single_cta_diagnostic=True),
        codegen_backend="triton",
        module=SimpleNamespace(metadata={**valid_meta, "numerical_contract": "other"}),
    )) is False
    assert corex_g32_diagnostic(SimpleNamespace(
        target=SimpleNamespace(name="iluvatar-bi-v150", single_cta_diagnostic=True),
        codegen_backend="triton",
        module=SimpleNamespace(metadata={**valid_meta, "imported_layer_indices": tuple(range(39))}),
    )) is False


@pytest.mark.parametrize("bucket", ["decode", "prefill"])
def test_corex_elementwise_synthetic_compile_and_admission(bucket, tmp_path):
    rows = 1 if bucket == "decode" else DimVar("tokens", 2, 2048)
    upper = 1 if bucket == "decode" else 2048
    module = _SyntheticCorexElementwise(rows).build()
    compiler = Compiler(
        CompileOptions(
            target="iluvatar-bi-v150",
            placement=COREX_OWNER,
            codegen_backend="triton",
        )
    )
    compiled = compiler.compile(module)
    verify_module(compiled.module, expected_stage="bufferized_tir", expected_dialect="bufferized_tir")
    artifact = write_artifact(
        compiled.module,
        tmp_path / bucket,
        target="iluvatar-bi-v150",
        emit_source=True,
        codegen_backend="triton",
    )
    verify_artifact(artifact)

    launches, source = _read_launches(artifact)
    assert "tle.distributed_barrier" not in source
    assert all(launch["program_kind"] == "ordinary" and launch["requires_grid_wide_sync"] is False
               for launch in launches)

    seen_tiled = set()
    seen_untiled = {}
    for node, variant, launch, body, statements in _elementwise_calls(artifact):
        capacity = int(re.search(r"local_mask = \(local_offsets < (\d+)\)", body)[1])
        tile = int(re.search(r"tl\.arange\(0, (\d+)\)", body)[1])
        if variant == "silu":
            assert "launch_recipe" not in launch
            assert launch["grid"] == [1, 1, 1]
            seen_untiled[node] = variant
            continue
        if capacity <= tile:
            assert bucket == "decode"
            assert "launch_recipe" not in launch
            assert launch["grid"] == [1, 1, 1]
            seen_untiled[node] = variant
            continue
        seen_tiled.add(variant)
        width = capacity // upper
        assert capacity == upper * width
        assert launch["calls"] == [node]
        assert launch["execution_mesh"]["kind"] == "dynamic"
        assert launch["program_kind"] == "ordinary"
        assert launch.get("tasks_per_owner", 1) == 1
        assert launch["requires_grid_wide_sync"] is False
        assert launch["grid"] == [(capacity + tile - 1) // tile, 1, 1]
        recipe = TaskLaunchRecipe.from_data(launch["launch_recipe"])
        assert recipe.tile_size == tile
        for count in (1,) if upper == 1 else (2, 31, 32, 33, 2047, 2048):
            assert recipe.resolve(sm_count=1, runtime_dims={"tokens": count}) == (
                (count * width + tile - 1) // tile, 1, 1,
            )
        assert ast.unparse(statements[3]) == f"local_start = tl.program_id(0) * {tile}"
        assert "tl.range(" not in body
        assert "shard_coord0 == 0" in body
        if bucket == "prefill":
            assert "dim_tokens" in body

    assert {"mul", "add", "sigmoid", "cast"} <= seen_tiled
    assert "silu" in seen_untiled.values()
    if bucket == "decode":
        assert "sigmoid" in seen_untiled.values()
    else:
        assert "sigmoid" not in seen_untiled.values()

    # Renderer admission checks on real compiled bufferized calls.
    binding = describe_function_runtime_binding(compiled.module)
    tiled_calls = [
        call for call in binding["call_abi"]["kernel_calls"]
        if call["family"] == "elementwise" and call["parameters"].get("corex_elementwise_tiles") is True
    ]
    assert tiled_calls
    for call in tiled_calls:
        raw = {**call, "platform": "iluvatar"}
        parameters = dict(raw["parameters"])
        recipe = parameters.pop("task_mapping")
        parameters.pop("corex_elementwise_tiles")
        encoded = _elementwise_call(raw)
        assert encoded.pop("corex_elementwise_tiles") is True
        assert encoded.pop("requires_task_launch") is True
        assert encoded.pop("task_launch_recipe") == recipe
        assert _elementwise_call({**raw, "parameters": parameters}) == encoded

        with pytest.raises(CodegenError, match="CoreX elementwise tiles require a complete ordinary task mapping"):
            _elementwise_call({**raw, "platform": "nvidia"})
        with pytest.raises(CodegenError, match="CoreX elementwise tiles require a complete ordinary task mapping"):
            _elementwise_call({**raw, "parameters": {
                **raw["parameters"], "task_mapping": {**recipe, "tile_size": recipe["tile_size"] // 2},
            }})
        with pytest.raises(CodegenError, match="CoreX elementwise tiles require a complete ordinary task mapping"):
            _elementwise_call({**raw, "parameters": {
                **raw["parameters"], "task_mapping": {**recipe, "work_size": recipe["tile_size"] * 2 + 1},
            }})
        with pytest.raises(CodegenError, match="CoreX elementwise tiles require a complete ordinary task mapping"):
            _elementwise_call({**raw, "parameters": {
                **raw["parameters"], "task_mapping": {**recipe, "program_kind": "persistent"},
            }})
        with pytest.raises(CodegenError, match="CoreX elementwise tiles require a complete ordinary task mapping"):
            _elementwise_call({**raw, "parameters": {**parameters, "corex_elementwise_tiles": True}})
