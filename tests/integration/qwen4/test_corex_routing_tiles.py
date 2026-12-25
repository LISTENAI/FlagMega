# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify CoreX ordinary staged_routing and reduce_sum tiles."""

from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from flagmega.abi.package.runtime_binding import describe_function_runtime_binding
from flagmega.codegen.triton.layout.single_owner import COREX_OWNER, corex_staged_routing_recipe
from flagmega.codegen.triton.renderers.elementwise.reduce_sum import corex_hc_recipe, reduce_sum_call
from flagmega.codegen.triton.renderers.moe.routing import routing_call
from flagmega.errors import CodegenError
from flagmega.ir import Dimension, DType, NoneType, TaskLaunchRecipe, TupleType, VectorType, load_module, tensor_type
from flagmega.ir.core.model import SBP, DistributedType, Placement
from flagmega.ir.types.dim_expr import DimVar
from tests.integration.qwen4.test_corex_full_model_launches import assert_ordinary_tiles, read_launches

_CALL_PATTERN = re.compile(
    r"^(?P<indent> +)# tir\.call (?P<node>\S+) -> (?P<family>staged_routing|reduce_sum)/local \([^\n]+\)\n"
    r"(?:(?P=indent)if (?P<guard>[^\n]+):\n(?P=indent)    |(?P=indent))(?P<callee>_flagmega_\w+)\(",
    flags=re.M,
)


def _corex_tensor(dtype, shape, *, placement=COREX_OWNER, policies=None):
    tensor = tensor_type(dtype, shape)
    if policies is None:
        policies = (SBP.broadcast(),) * tensor.rank
    return DistributedType(tensor, policies, placement)


def test_corex_staged_routing_recipe_contract():
    tokens = DimVar("tokens", 2, 2048)
    attrs = {"k": 8, "axis": -1, "scoring": "softmax", "normalize": True, "scaling": 1.0, "arithmetic": "standard"}
    source = _corex_tensor(DType.FLOAT32, (tokens, 256))
    result = TupleType((_corex_tensor(DType.FLOAT32, (tokens, 8)), _corex_tensor(DType.INT64, (tokens, 8))))
    expected = TaskLaunchRecipe(tokens, 1, "ordinary")
    assert corex_staged_routing_recipe(source, NoneType(), result, attrs) == expected
    assert corex_staged_routing_recipe(source, None, result, attrs) == expected
    bias = _corex_tensor(DType.FLOAT32, (256,))
    assert corex_staged_routing_recipe(source, bias, result, attrs) == expected

    decode_source = _corex_tensor(DType.FLOAT32, (1, 256))
    decode_result = TupleType((_corex_tensor(DType.FLOAT32, (1, 8)), _corex_tensor(DType.INT64, (1, 8))))
    assert corex_staged_routing_recipe(decode_source, NoneType(), decode_result, attrs) is None

    assert corex_staged_routing_recipe(
        source, NoneType(), result, {**attrs, "arithmetic": "exp_grouped_reciprocal"},
    ) is None
    assert corex_staged_routing_recipe(
        _corex_tensor(DType.BFLOAT16, (tokens, 256)), NoneType(), result, attrs,
    ) is None
    assert corex_staged_routing_recipe(
        _corex_tensor(DType.FLOAT32, (tokens, 256), placement=Placement((2,), "x", "b")),
        NoneType(),
        result,
        attrs,
    ) is None
    assert corex_staged_routing_recipe(
        source, _corex_tensor(DType.BFLOAT16, (256,)), result, attrs,
    ) is None
    assert corex_staged_routing_recipe(
        source, NoneType(), _corex_tensor(DType.FLOAT32, (tokens, 8)), attrs,
    ) is None


def test_corex_reduce_sum_recipe_contract():
    tokens = DimVar("tokens", 2, 2048)

    # Site A: 80 HC stream reductions (BF16 or FP32 input, row_tile=128).
    for src_dtype in (DType.BFLOAT16, DType.FLOAT32):
        for dst_dtype in (DType.FLOAT32, DType.BFLOAT16):
            prefill_src = _corex_tensor(src_dtype, (tokens, 4, 2048))
            prefill_dst = _corex_tensor(dst_dtype, (tokens, 2048))
            assert corex_hc_recipe(prefill_src, prefill_dst, {"axes": (1,), "keep_dims": False}) == TaskLaunchRecipe(
                tokens * 2048, 128, "ordinary",
            )
            decode_src = _corex_tensor(src_dtype, (1, 4, 2048))
            decode_dst = _corex_tensor(dst_dtype, (1, 2048))
            assert corex_hc_recipe(decode_src, decode_dst, {"axes": (1,), "keep_dims": False}) == TaskLaunchRecipe(
                2048, 128, "ordinary",
            )

    # Site B: 40 shared_expert_gate dot reductions (prefill tiled, decode untiled).
    gate_src = _corex_tensor(DType.FLOAT32, (tokens, 2048))
    gate_dst = _corex_tensor(DType.FLOAT32, (tokens, 1))
    assert corex_hc_recipe(gate_src, gate_dst, {"axes": (-1,), "keep_dims": True}) == TaskLaunchRecipe(
        tokens, 1, "ordinary",
    )
    assert corex_hc_recipe(
        _corex_tensor(DType.FLOAT32, (1, 2048)),
        _corex_tensor(DType.FLOAT32, (1, 1)),
        {"axes": (-1,), "keep_dims": True},
    ) is None

    # Site C: PLE key*query dot reductions (prefill and decode tiled with row_tile=1).
    for src_dtype in (DType.BFLOAT16, DType.FLOAT32):
        ple_src = _corex_tensor(src_dtype, (tokens, 4, 2048))
        ple_dst = _corex_tensor(DType.FLOAT32, (tokens, 4))
        assert corex_hc_recipe(ple_src, ple_dst, {"axes": (-1,), "keep_dims": False}) == TaskLaunchRecipe(
            tokens * 4, 1, "ordinary",
        )
        assert corex_hc_recipe(
            _corex_tensor(src_dtype, (1, 4, 2048)),
            _corex_tensor(DType.FLOAT32, (1, 4)),
            {"axes": (2,), "keep_dims": False},
        ) == TaskLaunchRecipe(4, 1, "ordinary")

    # Negative cases: short reduction axis, token-axis reduction, empty axes, vector output, non-CoreX placement.
    assert corex_hc_recipe(
        _corex_tensor(DType.FLOAT32, (tokens, 4)),
        _corex_tensor(DType.FLOAT32, (tokens, 1)),
        {"axes": (-1,), "keep_dims": True},
    ) is None
    assert corex_hc_recipe(
        _corex_tensor(DType.FLOAT32, (tokens, 2048)),
        _corex_tensor(DType.FLOAT32, (1, 2048)),
        {"axes": (0,), "keep_dims": True},
    ) is None
    assert corex_hc_recipe(gate_src, gate_src, {"axes": (), "keep_dims": True}) is None
    assert corex_hc_recipe(
        _corex_tensor(VectorType(DType.FLOAT32, (4,)), (tokens, 512)),
        _corex_tensor(VectorType(DType.FLOAT32, (4,)), (tokens, 1)),
        {"axes": (1,), "keep_dims": True},
    ) is None
    assert corex_hc_recipe(
        _corex_tensor(DType.FLOAT32, (tokens, 2048), placement=Placement((2,), "x", "b")),
        _corex_tensor(DType.FLOAT32, (tokens, 1), placement=Placement((2,), "x", "b")),
        {"axes": (1,), "keep_dims": True},
    ) is None


def routing_and_reduce_sum_calls(artifact):
    launches, source = read_launches(artifact)
    builds = re.split(r"^def _flagmega_build_(\w+)\(\):\n", source, flags=re.M)
    bodies = dict(zip(builds[1::2], builds[2::2], strict=True))
    for launch in launches:
        entry = launch["entry_symbol"]
        namespace = bodies[entry]
        entry_source = namespace.split(f"    def {entry}(", 1)[1]
        for marker in _CALL_PATTERN.finditer(entry_source):
            guard = marker.group("guard")
            assert guard in (None, "(shard_coord0 == 0)")
            node = marker.group("node")
            family = marker.group("family")
            callee = marker.group("callee")
            body = re.split(
                r"\n    (?=@|def |#|return )",
                namespace.split(f"    def {callee}(", 1)[1],
                maxsplit=1,
            )[0]
            yield (node, tuple(launch["call_path"])), family, launch, body


def assert_routing_and_reduce_sum_tiles(artifact, bucket):
    launches, source = read_launches(artifact)
    assert "tle.distributed_barrier" not in source
    assert all(
        launch["program_kind"] == "ordinary" and launch["requires_grid_wide_sync"] is False
        for launch in launches
    )

    upper = 2048 if bucket == "prefill" else 1
    all_layers = {f"layer_{index}_call" for index in range(40)}
    routing_layers = set()
    tiled_routing = 0
    untiled_routing = 0
    hc_layers = set()
    gate_layers = set()
    hc_count = 0
    gate_count = 0
    ple_count = 0
    untiled_reduce_sum = 0

    for (node, call_path), family, launch, body in routing_and_reduce_sum_calls(artifact):
        layer = call_path[0] if len(call_path) == 1 and call_path[0].startswith("layer_") else None
        if family == "staged_routing":
            if layer is not None:
                routing_layers.add(layer)
            if bucket == "decode":
                assert "launch_recipe" not in launch
                assert launch["grid"] == [1, 1, 1]
                assert "for _fm_row in tl.range(0, 1):" in body
                untiled_routing += 1
                continue
            assert launch["calls"] == [node]
            recipe = TaskLaunchRecipe.from_data(launch["launch_recipe"])
            assert recipe.tile_size == 1
            assert isinstance(recipe.work_size, Dimension)
            assert recipe.work_size.maximum == 2048
            assert_ordinary_tiles(launch, 2048, 1, lambda tokens: tokens)
            assert "for _fm_row in tl.range(tl.program_id(0), tl.program_id(0) + 1):" in body
            assert "dim_tokens" in body
            assert "shard_coord0 == 0" in body
            tiled_routing += 1
            continue

        if "launch_recipe" not in launch:
            assert launch["grid"] == [1, 1, 1]
            assert "for _fm_row in tl.range(0, " in body
            untiled_reduce_sum += 1
            continue
        assert launch["calls"] == [node]
        recipe = TaskLaunchRecipe.from_data(launch["launch_recipe"])
        tile = recipe.tile_size
        assert tile in (1, 128)
        if isinstance(recipe.work_size, Dimension):
            assert bucket == "prefill"
            outer_factor = recipe.work_size.maximum // upper
            assert recipe.work_size.maximum == upper * outer_factor
            assert_ordinary_tiles(
                launch, upper, tile,
                lambda tokens, factor=outer_factor, t=tile: (tokens * factor + t - 1) // t,
            )
            assert "dim_tokens" in body
        else:
            outer_factor = recipe.work_size
            assert outer_factor > tile
            assert_ordinary_tiles(
                launch, 1, tile,
                lambda _, factor=outer_factor, t=tile: (factor + t - 1) // t,
            )
        assert f"_fm_row_start = tl.program_id(0) * {tile}" in body
        assert f"for _fm_row in tl.range(_fm_row_start, _fm_row_start + {tile}):" in body
        assert "shard_coord0 == 0" in body
        if tile == 128 and outer_factor == 2048:
            hc_count += 1
            if layer is not None:
                hc_layers.add(layer)
        elif tile == 1 and outer_factor == 1:
            gate_count += 1
            if layer is not None:
                gate_layers.add(layer)
        elif tile == 1 and outer_factor == 4:
            ple_count += 1

    assert routing_layers == all_layers
    if bucket == "prefill":
        assert tiled_routing == 40
        assert untiled_routing == 0
    else:
        assert tiled_routing == 0
        assert untiled_routing == 40

    assert hc_layers == all_layers
    assert hc_count >= 80
    if bucket == "prefill":
        assert gate_layers == all_layers
        assert gate_count >= 40
        assert ple_count >= 1
    else:
        assert gate_count == 0
        assert untiled_reduce_sum >= 40


def assert_routing_and_reduce_sum_mapping_admission(checkpoint, bucket):
    module = load_module(checkpoint)
    checked_routing = False
    checked_reduce_sum_tiles = set()
    for function in module.functions:
        binding = describe_function_runtime_binding(module, function_name=function.name)
        for call in binding["call_abi"]["kernel_calls"]:
            if call["family"] == "staged_routing" and call["parameters"].get("corex_staged_routing_tiles") is True:
                if checked_routing:
                    continue
                checked_routing = True
                raw = {**call, "platform": "iluvatar"}
                parameters = dict(raw["parameters"])
                recipe = parameters.pop("task_mapping")
                parameters.pop("corex_staged_routing_tiles")
                tiled = routing_call(raw)
                assert tiled.pop("row_task") is True
                assert tiled.pop("requires_task_launch") is True
                assert tiled.pop("task_launch_recipe") == recipe
                assert routing_call({**raw, "parameters": parameters}) == tiled
                for bad in (
                    {**raw, "platform": "nvidia"},
                    {**raw, "parameters": {**raw["parameters"], "task_mapping": {**recipe, "tile_size": 2}}},
                    {**raw, "parameters": {
                        **raw["parameters"], "task_mapping": {**recipe, "program_kind": "persistent"},
                    }},
                    {**raw, "parameters": {**parameters, "corex_staged_routing_tiles": True}},
                    {**raw, "parameters": {**raw["parameters"], "corex_staged_routing_tiles": False}},
                ):
                    with pytest.raises(CodegenError, match="CoreX staged_routing tiles require a complete ordinary"):
                        routing_call(bad)
                bad_pool = copy.deepcopy(raw)
                bad_pool["outputs"][0]["buffers"][0]["abi"]["pool_scope_stride_bytes"] = 256
                with pytest.raises(CodegenError, match="CoreX staged_routing tiles require a complete ordinary"):
                    routing_call(bad_pool)
                bad_alias = copy.deepcopy(raw)
                bad_alias["outputs"][0]["buffers"][0]["abi"]["physical_buffer"] = (
                    bad_alias["inputs"][0]["buffers"][0]["abi"]["physical_buffer"]
                )
                with pytest.raises(CodegenError, match="CoreX staged_routing tiles require a complete ordinary"):
                    routing_call(bad_alias)
                bad_active = copy.deepcopy(raw)
                bad_active["inputs"][0]["buffers"][0]["abi"].pop("active_shape_data", None)
                with pytest.raises(CodegenError, match="CoreX staged_routing tiles require a complete ordinary"):
                    routing_call(bad_active)
            elif call["family"] == "reduce_sum" and call["parameters"].get("corex_hc_tiles") is True:
                tile = call["parameters"]["task_mapping"]["tile_size"]
                rank = len(call["inputs"][0]["buffers"][0]["abi"]["local_capacity_shape"])
                key = (tile, rank)
                if key in checked_reduce_sum_tiles:
                    continue
                checked_reduce_sum_tiles.add(key)
                raw = {**call, "platform": "iluvatar"}
                parameters = dict(raw["parameters"])
                recipe = parameters.pop("task_mapping")
                parameters.pop("corex_hc_tiles")
                tiled = reduce_sum_call(raw)
                assert tiled.pop("corex_hc_tile") == tile
                assert tiled.pop("requires_task_launch") is True
                assert tiled.pop("task_launch_recipe") == recipe
                assert reduce_sum_call({**raw, "parameters": parameters}) == tiled
                for bad in (
                    {**raw, "platform": "nvidia"},
                    {**raw, "parameters": {**raw["parameters"], "task_mapping": {**recipe, "tile_size": tile * 2}}},
                    {**raw, "parameters": {
                        **raw["parameters"], "task_mapping": {**recipe, "program_kind": "persistent"},
                    }},
                    {**raw, "parameters": {**parameters, "corex_hc_tiles": True}},
                    {**raw, "parameters": {**parameters, "task_mapping": recipe}},
                ):
                    with pytest.raises(CodegenError, match="CoreX HC"):
                        reduce_sum_call(bad)
                bad_pool = copy.deepcopy(raw)
                bad_pool["outputs"][0]["buffers"][0]["abi"]["pool_scope_stride_bytes"] = 256
                with pytest.raises(CodegenError, match="CoreX HC"):
                    reduce_sum_call(bad_pool)
                bad_overlap = copy.deepcopy(raw)
                src_binding = bad_overlap["inputs"][0]["buffers"][0]
                dst_binding = bad_overlap["outputs"][0]["buffers"][0]
                dst_binding["runtime_argument"] = src_binding["runtime_argument"]
                dst_binding["abi"]["pool_byte_offset"] = src_binding["abi"]["pool_byte_offset"]
                if "pool_byte_offset_linear" in src_binding["abi"]:
                    dst_binding["abi"]["pool_byte_offset_linear"] = copy.deepcopy(
                        src_binding["abi"]["pool_byte_offset_linear"],
                    )
                else:
                    dst_binding["abi"].pop("pool_byte_offset_linear", None)
                with pytest.raises(CodegenError, match="CoreX HC"):
                    reduce_sum_call(bad_overlap)

    if bucket == "prefill":
        assert checked_routing
        assert {(128, 3), (1, 2), (1, 3)} <= checked_reduce_sum_tiles
    else:
        assert not checked_routing
        assert (128, 3) in checked_reduce_sum_tiles


@pytest.mark.parametrize("bucket", ["prefill", "decode"])
def test_corex_routing_and_reduce_sum_tiles(bucket, tmp_path, monkeypatch):
    imported = os.environ.get("FLAGMEGA_TEST_QWEN4_IMPORTED_IR")
    if not imported:
        pytest.skip("Set FLAGMEGA_TEST_QWEN4_IMPORTED_IR to the trusted 40-layer G32 imported IR.")
    monkeypatch.setenv("FLAGMEGA_QKV_PIPELINE", "0")
    artifact = tmp_path / bucket
    cli = str(Path(sys.executable).with_name("flagmega"))
    for log, args in (
        ("resume", ("resume", "--input", imported, "--bucket", bucket, "--target", "iluvatar-bi-v150",
                    "--placement", "x=1/b", "--emit-source", "--dump-stages", "none", "--output", str(artifact))),
        ("verify", ("verify", str(artifact / "ir" / "final.py"), "--expect-stage", "bufferized_tir",
                    "--expect-dialect", "bufferized_tir")),
        ("artifact-verify", ("artifact", "verify", str(artifact))),
    ):
        log_path = tmp_path / f"{log}.json"
        with log_path.open("w") as output:
            run = subprocess.run([cli, *args, "--json"], stdout=output, stderr=subprocess.STDOUT, check=False)
        assert run.returncode == 0, (run.args, run.returncode, log_path)
    metadata = json.loads((artifact / "artifact.json").read_text())["metadata"]
    assert metadata["numerical_contract"] == "qwen4-gguf-w4a16-g32"
    assert len(metadata["imported_layer_indices"]) == 40
    assert_routing_and_reduce_sum_tiles(artifact, bucket)
    assert_routing_and_reduce_sum_mapping_admission(artifact / "ir" / "final.py", bucket)
