# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for CoreX single-owner slice tile recipes, lowering, and codegen."""

from __future__ import annotations

import ast
import copy
import re
from textwrap import dedent
from types import SimpleNamespace

import pytest

from flagmega.abi.package.runtime_binding import describe_function_runtime_binding
from flagmega.artifacts import verify_artifact, write_artifact
from flagmega.codegen.triton.layout.single_owner import (
    COREX_OWNER,
    corex_slice_recipe,
)
from flagmega.codegen.triton.lowering import _apply_corex_task_launch
from flagmega.codegen.triton.renderers.tensor.tensor_transform import (
    tensor_transform_call,
    vector_relayout_call,
)
from flagmega.compiler import Compiler
from flagmega.errors import CodegenError, IRVerificationError
from flagmega.ir import (
    F,
    SBP,
    Dimension,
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
from flagmega.ir.schemas.execution_mesh import ExecutionMesh
from flagmega.options import CompileOptions


def _dist(dtype, shape, *, placement=COREX_OWNER, policies=None, partial=None, exclusive=None):
    tensor = tensor_type(dtype, shape)
    axis_policies = tuple(SBP.broadcast() for _ in shape) if policies is None else policies
    return DistributedType(tensor, axis_policies, placement, partial=partial, exclusive=exclusive)


def _read_launches(artifact):
    source = (artifact / "generated_kernels.py").read_text()
    line = next(line for line in source.splitlines() if line.startswith("FLAGMEGA_KERNEL_PROGRAMS = "))
    return ast.literal_eval(line.split(" = ", 1)[1]), source


def _transform_calls(artifact):
    launches, source = _read_launches(artifact)
    builds = re.split(r"^def _flagmega_build_(\w+)\(\):\n", source, flags=re.M)
    bodies = dict(zip(builds[1::2], builds[2::2], strict=True))
    for launch in launches:
        entry = launch["entry_symbol"]
        namespace = bodies[entry]
        entry_source = namespace.split(f"    def {entry}(", 1)[1]
        for marker in re.finditer(
            r"# tir.call (\S+) -> (slice|pad)/local [^\n]*\n +(_flagmega_\w+)\(",
            entry_source,
        ):
            node, family, callee = marker.groups()
            body = re.split(
                r"\n    (?=@|def |#|return )",
                namespace.split(f"    def {callee}(", 1)[1],
                maxsplit=1,
            )[0]
            statements = ast.parse(dedent(f"    def {callee}({body}")).body[0].body
            yield node, family, launch, body, statements


class _SyntheticCorexSlice(Module):
    def __init__(self, rows, *, metadata=None):
        super().__init__(
            dialect="high_level",
            stage="imported",
            entry="main",
            metadata=(
                {
                    "numerical_contract": "qwen4-gguf-w4a16-g32",
                    "imported_layer_indices": tuple(range(40)),
                }
                if metadata is None
                else metadata
            ),
        )
        self.rows = rows

    def forward(self):
        qkvz = self.input("qkvz", tensor_type(DType.BFLOAT16, (self.rows, 12288)))
        qg = self.input("qg", tensor_type(DType.BFLOAT16, (self.rows, 16, 2, 256)))
        down_inject = self.input("down_inject", tensor_type(DType.BFLOAT16, (self.rows, 260)))
        qkv = F.tensors.slice(qkvz, starts=(0,), ends=(8192,), axes=(-1,), name="qkv_slice")
        z = F.tensors.slice(qkvz, starts=(8192,), ends=(12288,), axes=(-1,), name="z_slice")
        query = F.tensors.slice(qg, starts=(0,), ends=(1,), axes=(2,), name="query_slice")
        gate = F.tensors.slice(qg, starts=(1,), ends=(2,), axes=(2,), name="gate_slice")
        down = F.tensors.slice(down_inject, starts=(0,), ends=(256,), axes=(-1,), name="down_slice")
        injection = F.tensors.slice(down_inject, starts=(256,), ends=(260,), axes=(-1,), name="injection_slice")
        padded = F.tensors.pad(down_inject, (0, 4), name="out_of_scope_pad")
        inputs = [qkvz, qg, down_inject]
        outputs = [qkv, z, query, gate, down, injection, padded]
        if self.rows != 1:
            streams = self.input("streams", tensor_type(DType.BFLOAT16, (self.rows, 8192)))
            last_streams = F.tensors.slice(streams, starts=(-1,), ends=(None,), axes=(0,), name="last_streams")
            inputs.append(streams)
            outputs.append(last_streams)
        self.function("main", tuple(inputs), tuple(outputs))


@pytest.mark.parametrize(
    ("source_shape", "result_shape", "expected_work"),
    [
        ((1, 12288), (1, 8192), 8192),
        ((1, 12288), (1, 4096), 4096),
        ((1, 16, 2, 256), (1, 16, 1, 256), 4096),
        ((1, 260), (1, 256), 256),
    ],
)
def test_corex_slice_recipe_decode(source_shape, result_shape, expected_work):
    source = _dist(DType.BFLOAT16, source_shape)
    result = _dist(DType.BFLOAT16, result_shape)
    recipe = corex_slice_recipe("tensors.slice", source, result, 128)
    assert recipe == TaskLaunchRecipe(expected_work, 128, "ordinary")
    assert recipe.resolve(sm_count=1, runtime_dims={"tokens": 1}) == ((expected_work + 127) // 128, 1, 1)


@pytest.mark.parametrize(
    ("source_tail", "result_tail", "width"),
    [
        ((12288,), (8192,), 8192),
        ((12288,), (4096,), 4096),
        ((16, 2, 256), (16, 1, 256), 4096),
        ((260,), (256,), 256),
        ((260,), (4,), 4),
    ],
)
def test_corex_slice_recipe_prefill(source_tail, result_tail, width):
    tokens = DimVar("tokens", 2, 2048)
    source = _dist(DType.BFLOAT16, (tokens, *source_tail))
    result = _dist(DType.BFLOAT16, (tokens, *result_tail))
    recipe = corex_slice_recipe("tensors.slice", source, result, 128)
    assert recipe is not None
    assert recipe.program_kind.value == "ordinary"
    assert recipe.tile_size == 128
    for count in (2, 3, 31, 32, 33, 2047, 2048):
        assert recipe.resolve(sm_count=1, runtime_dims={"tokens": count}) == (
            (count * width + 127) // 128,
            1,
            1,
        )


def test_corex_slice_recipe_dynamic_last_streams_and_vectorized():
    tokens = DimVar("tokens", 2, 2048)
    last_recipe = corex_slice_recipe(
        "tensors.slice",
        _dist(DType.BFLOAT16, (tokens, 8192)),
        _dist(DType.BFLOAT16, (1, 8192)),
        128,
    )
    assert last_recipe == TaskLaunchRecipe(8192, 128, "ordinary")
    assert last_recipe.grid_upper_bound == (64, 1, 1)
    assert last_recipe.resolve(sm_count=1, runtime_dims={"tokens": 37}) == (64, 1, 1)

    vec_dtype = VectorType(DType.BFLOAT16, (8,))
    vec_recipe = corex_slice_recipe(
        "tensors.slice",
        _dist(vec_dtype, (tokens, 1536)),
        _dist(vec_dtype, (tokens, 1024)),
        128,
    )
    assert vec_recipe is not None
    assert vec_recipe.resolve(sm_count=1, runtime_dims={"tokens": 5}) == ((5 * 8192 + 127) // 128, 1, 1)


def test_corex_slice_recipe_negative_guards():
    tokens = DimVar("tokens", 2, 2048)
    good_src = _dist(DType.BFLOAT16, (tokens, 12288))
    good_dst = _dist(DType.BFLOAT16, (tokens, 8192))

    # Decode width <= tile remains untiled.
    assert corex_slice_recipe(
        "tensors.slice", _dist(DType.BFLOAT16, (1, 260)), _dist(DType.BFLOAT16, (1, 4)), 128
    ) is None
    assert corex_slice_recipe(
        "tensors.slice", _dist(DType.BFLOAT16, (1, 256)), _dist(DType.BFLOAT16, (1, 128)), 128
    ) is None

    # Out-of-scope ops and invalid tile values.
    for op in ("tensors.slice_to_shape", "tensors.pad", "tensors.pack", "tensors.unpack", "tensors.concat"):
        assert corex_slice_recipe(op, good_src, good_dst, 128) is None
    for bad_tile in (0, -128, True, 128.0):
        assert corex_slice_recipe("tensors.slice", good_src, good_dst, bad_tile) is None

    # Non-complete view on either source or result.
    bad_views = (
        _dist(DType.BFLOAT16, (tokens, 8192), partial=SBP.partial((0,))),
        _dist(DType.BFLOAT16, (tokens, 8192), exclusive=SBP.exclusive((0,))),
        _dist(DType.BFLOAT16, (tokens, 8192), placement=Placement((2,), "x", "b")),
        _dist(
            DType.BFLOAT16, (tokens, 8192), placement=Placement((2,), "x", "b"),
            policies=(SBP.broadcast(), SBP.split_contiguous((0,))),
        ),
        tensor_type(DType.BFLOAT16, (tokens, 8192)),
    )
    for bad in bad_views:
        assert corex_slice_recipe("tensors.slice", bad, good_dst, 128) is None
        assert corex_slice_recipe("tensors.slice", good_src, bad, 128) is None

    # Dtype mismatch, rank mismatch, rank < 2.
    assert corex_slice_recipe(
        "tensors.slice", _dist(DType.FLOAT32, (tokens, 12288)), good_dst, 128
    ) is None
    assert corex_slice_recipe(
        "tensors.slice", _dist(DType.BFLOAT16, (tokens, 1, 12288)), good_dst, 128
    ) is None
    assert corex_slice_recipe(
        "tensors.slice", _dist(DType.BFLOAT16, (12288,)), _dist(DType.BFLOAT16, (8192,)), 128
    ) is None

    # Non-token rows, fixed-to-dynamic growth, dynamic trailing dims, zero width.
    for bad_rows in (DimVar("batch", 2, 2048), DimVar("tokens", 1, 2048), DimVar("tokens", 2, 1024)):
        assert corex_slice_recipe(
            "tensors.slice", _dist(DType.BFLOAT16, (bad_rows, 12288)), _dist(DType.BFLOAT16, (bad_rows, 8192)), 128
        ) is None
    assert corex_slice_recipe(
        "tensors.slice", _dist(DType.BFLOAT16, (1, 12288)), good_dst, 128
    ) is None
    dyn_tail = DimVar("width", 128, 4096)
    assert corex_slice_recipe(
        "tensors.slice", _dist(DType.BFLOAT16, (tokens, dyn_tail)), good_dst, 128
    ) is None
    assert corex_slice_recipe(
        "tensors.slice", good_src, _dist(DType.BFLOAT16, (tokens, dyn_tail)), 128
    ) is None
    assert corex_slice_recipe(
        "tensors.slice", _dist(DType.BFLOAT16, (tokens, 260)), _dist(DType.BFLOAT16, (tokens, 0)), 128
    ) is None


def test_corex_slice_lowering_guards():
    module = SimpleNamespace(metadata={})
    node = SimpleNamespace(id="slice_0", op="tensors.slice", metadata={})
    target = SimpleNamespace(single_cta_diagnostic=True)
    placement = COREX_OWNER.to_data()
    recipe = TaskLaunchRecipe(8192, 128, "ordinary").to_data()

    launch_metadata = {}
    _apply_corex_task_launch(
        module, node, target, placement, {"corex_tensor_tiles": True, "task_mapping": recipe}, launch_metadata
    )
    assert launch_metadata == {
        "execution_mesh": ExecutionMesh.dynamic().to_data(),
        "kernel_program_kind": "ordinary",
    }

    with pytest.raises(IRVerificationError, match="CoreX output tiles require an ordinary task launch"):
        _apply_corex_task_launch(module, node, target, placement, {"corex_tensor_tiles": True}, {})
    with pytest.raises(IRVerificationError, match="CoreX output tiles require an ordinary task launch"):
        _apply_corex_task_launch(
            module,
            node,
            SimpleNamespace(single_cta_diagnostic=False),
            placement,
            {"corex_tensor_tiles": True, "task_mapping": recipe},
            {},
        )
    with pytest.raises(IRVerificationError, match="CoreX output tiles require an ordinary task launch"):
        _apply_corex_task_launch(
            module,
            SimpleNamespace(id="slice_0", op="tensors.slice", metadata={"kernel_program_kind": "persistent"}),
            target,
            placement,
            {"corex_tensor_tiles": True, "task_mapping": recipe},
            {},
        )
    with pytest.raises(IRVerificationError, match="CoreX output tiles require an ordinary task launch"):
        _apply_corex_task_launch(
            module,
            node,
            target,
            placement,
            {"corex_tensor_tiles": True, "task_mapping": recipe},
            {"kernel_num_warps": 8},
        )

    pad_metadata = {}
    _apply_corex_task_launch(
        module,
        SimpleNamespace(id="pad_0", op="tensors.pad", metadata={}),
        target,
        placement,
        {"corex_tensor_tiles": True, "task_mapping": recipe},
        pad_metadata,
    )
    assert pad_metadata == {}


@pytest.mark.parametrize("bucket", ["decode", "prefill"])
def test_corex_slice_synthetic_compile_and_admission(bucket, tmp_path):
    rows = 1 if bucket == "decode" else DimVar("tokens", 2, 2048)
    upper = 1 if bucket == "decode" else 2048
    module = _SyntheticCorexSlice(rows).build()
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
    assert all(
        launch["program_kind"] == "ordinary" and launch["requires_grid_wide_sync"] is False
        for launch in launches
    )

    tiled_nodes = set()
    untiled_nodes = {}
    for node, family, launch, body, statements in _transform_calls(artifact):
        capacity = int(re.search(r"mask = \(offsets < (\d+)\)", body)[1])
        tile = int(re.search(r"tl\.arange\(0, (\d+)\)", body)[1])
        assert tile == 128
        if family == "pad":
            assert "launch_recipe" not in launch
            assert launch["grid"] == [1, 1, 1]
            assert "for start in tl.range(" in body
            untiled_nodes[node] = family
            continue
        if capacity <= tile:
            assert bucket == "decode"
            assert node == "injection_slice"
            assert "launch_recipe" not in launch
            assert launch["grid"] == [1, 1, 1]
            assert "for start in tl.range(" in body
            untiled_nodes[node] = family
            continue
        tiled_nodes.add(node)
        assert launch["calls"] == [node]
        assert launch["execution_mesh"]["kind"] == "dynamic"
        assert launch["program_kind"] == "ordinary"
        assert launch.get("tasks_per_owner", 1) == 1
        assert launch["requires_grid_wide_sync"] is False
        recipe = TaskLaunchRecipe.from_data(launch["launch_recipe"])
        assert recipe.tile_size == tile
        if isinstance(recipe.work_size, Dimension):
            assert bucket == "prefill"
            width = capacity // upper
            assert capacity == upper * width
            assert launch["grid"] == [(capacity + tile - 1) // tile, 1, 1]
            for count in (2, 3, 31, 32, 33, 2047, 2048):
                assert recipe.resolve(sm_count=1, runtime_dims={"tokens": count}) == (
                    (count * width + tile - 1) // tile,
                    1,
                    1,
                )
            assert "dim_tokens" in body
        else:
            width = recipe.work_size
            assert capacity == width
            assert launch["grid"] == [(width + tile - 1) // tile, 1, 1]
            assert recipe.resolve(sm_count=1, runtime_dims={"tokens": 37}) == (
                (width + tile - 1) // tile,
                1,
                1,
            )
            if node == "last_streams":
                assert bucket == "prefill"
                assert width == 8192
                assert "dim_tokens" in body
                assert "tl.where(" in body
        assert ast.unparse(statements[3]) == f"start = tl.program_id(0) * {tile}"
        assert "tl.range(" not in body
        assert f"offsets = start + tl.arange(0, {tile})" in body
        assert body.count("tl.load(") == 1
        assert body.count("tl.store(") == 1

    expected_tiled = {"qkv_slice", "z_slice", "query_slice", "gate_slice", "down_slice"}
    if bucket == "prefill":
        expected_tiled |= {"injection_slice", "last_streams"}
        assert untiled_nodes == {"out_of_scope_pad": "pad"}
    else:
        assert untiled_nodes == {"injection_slice": "slice", "out_of_scope_pad": "pad"}
    assert tiled_nodes == expected_tiled

    # Renderer admission checks on real compiled bufferized calls.
    binding = describe_function_runtime_binding(compiled.module)
    calls = binding["call_abi"]["kernel_calls"]
    tiled_calls = [
        call for call in calls
        if call["family"] == "slice" and call["parameters"].get("corex_tensor_tiles") is True
    ]
    assert {call["call"] for call in tiled_calls} == expected_tiled
    for call in tiled_calls:
        raw = {**call, "platform": "iluvatar"}
        parameters = dict(raw["parameters"])
        recipe = parameters.pop("task_mapping")
        parameters.pop("corex_tensor_tiles")
        encoded = tensor_transform_call(raw)
        assert encoded.pop("corex_tensor_tiles") is True
        assert encoded.pop("tile_task") is True
        assert encoded.pop("requires_task_launch") is True
        assert encoded.pop("task_launch_recipe") == recipe
        assert tensor_transform_call({**raw, "parameters": parameters}) == encoded

        with pytest.raises(CodegenError, match="CoreX slice tiles require a complete ordinary task mapping"):
            tensor_transform_call({**raw, "platform": "nvidia"})
        with pytest.raises(CodegenError, match="CoreX slice tiles require a complete ordinary task mapping"):
            tensor_transform_call({**raw, "family": "pad"})
        with pytest.raises(CodegenError, match="CoreX slice tiles require a complete ordinary task mapping"):
            tensor_transform_call({**raw, "variant": "other"})
        with pytest.raises(CodegenError, match="CoreX slice tiles require a complete ordinary task mapping"):
            tensor_transform_call({**raw, "semantic_op": "tensors.slice_to_shape"})
        with pytest.raises(CodegenError, match="CoreX slice tiles require a complete ordinary task mapping"):
            tensor_transform_call({**raw, "parameters": {**raw["parameters"], "fixed_tensor_tile": 1024}})
        with pytest.raises(CodegenError, match="CoreX slice tiles require a complete ordinary task mapping"):
            tensor_transform_call({**raw, "parameters": {
                **raw["parameters"], "task_mapping": {**recipe, "tile_size": 64},
            }})
        with pytest.raises(CodegenError, match="CoreX slice tiles require a complete ordinary task mapping"):
            tensor_transform_call({**raw, "parameters": {
                **raw["parameters"], "task_mapping": {**recipe, "work_size": 257},
            }})
        with pytest.raises(CodegenError, match="CoreX slice tiles require a complete ordinary task mapping"):
            tensor_transform_call({**raw, "parameters": {
                **raw["parameters"], "task_mapping": {**recipe, "program_kind": "persistent"},
            }})
        with pytest.raises(CodegenError, match="CoreX slice tiles require a complete ordinary task mapping"):
            tensor_transform_call({**raw, "parameters": {**parameters, "corex_tensor_tiles": True}})

        bad_owner = copy.deepcopy(raw)
        bad_owner["outputs"][0]["buffers"][0]["abi"]["owner_count"] = 2
        with pytest.raises(CodegenError, match="CoreX slice tiles require a complete ordinary task mapping"):
            tensor_transform_call(bad_owner)

        bad_pool = copy.deepcopy(raw)
        bad_pool["inputs"][0]["buffers"][0]["abi"]["pool_scope_stride_bytes"] = 256
        with pytest.raises(CodegenError, match="CoreX slice tiles require a complete ordinary task mapping"):
            tensor_transform_call(bad_pool)

    # Reject corex_tensor_tiles on pad, pack, and unpack.
    pad_call, = [call for call in calls if call["family"] == "pad"]
    with pytest.raises(CodegenError, match="CoreX slice tiles require a complete ordinary task mapping"):
        tensor_transform_call({
            **pad_call,
            "platform": "iluvatar",
            "parameters": {
                **pad_call["parameters"],
                "corex_tensor_tiles": True,
                "task_mapping": TaskLaunchRecipe(8192, 128, "ordinary").to_data(),
            },
        })
    for family, op in (("pack", "tensors.pack"), ("unpack", "tensors.unpack")):
        with pytest.raises(CodegenError, match="CoreX tensor tiles are not supported for Pack/Unpack"):
            vector_relayout_call({
                "semantic_op": op,
                "family": family,
                "variant": "local",
                "platform": "iluvatar",
                "parameters": {"elements_per_program": 128, "corex_tensor_tiles": True},
            })


@pytest.mark.parametrize(
    ("target", "metadata"),
    [
        ("iluvatar-bi-v150", {}),
        (
            "nvidia-sm90",
            {"numerical_contract": "qwen4-gguf-w4a16-g32", "imported_layer_indices": tuple(range(40))},
        ),
    ],
)
def test_corex_slice_tiles_disabled_outside_corex_g32(target, metadata, tmp_path):
    module = _SyntheticCorexSlice(DimVar("tokens", 2, 2048), metadata=metadata).build()
    compiler = Compiler(
        CompileOptions(
            target=target,
            placement=COREX_OWNER,
            codegen_backend="triton",
        )
    )
    compiled = compiler.compile(module)
    verify_module(compiled.module, expected_stage="bufferized_tir", expected_dialect="bufferized_tir")
    artifact = write_artifact(
        compiled.module,
        tmp_path / target,
        target=target,
        emit_source=True,
        codegen_backend="triton",
    )
    verify_artifact(artifact)

    binding = describe_function_runtime_binding(compiled.module)
    slice_calls = [call for call in binding["call_abi"]["kernel_calls"] if call["family"] == "slice"]
    assert slice_calls
    for call in slice_calls:
        assert "corex_tensor_tiles" not in call["parameters"]
        assert "task_mapping" not in call["parameters"]
    source = (artifact / "generated_kernels.py").read_text()
    assert "start = tl.program_id(0) *" not in source
    assert "for start in tl.range(0, " in source
