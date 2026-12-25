# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile real Qwen4 buckets and verify CoreX ordinary norm_stats/norm_apply tiles."""

from __future__ import annotations

import ast
import copy
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from textwrap import dedent

import pytest

from flagmega.abi.package.runtime_binding import describe_function_runtime_binding
from flagmega.codegen.triton.renderers.norm.norm import _norm_apply_call, _norm_stats_call
from flagmega.errors import CodegenError
from flagmega.ir import Dimension, TaskLaunchRecipe, load_module
from tests.integration.qwen4.test_corex_full_model_launches import assert_ordinary_tiles, read_launches


_NORM_CALL_PATTERN = re.compile(
    r"^(?P<indent> +)# tir\.call (?P<node>\S+) -> (?P<family>norm_stats|norm_apply)/local \([^\n]+\)\n"
    r"(?:(?P=indent)if (?P<guard>[^\n]+):\n(?P=indent)    |(?P=indent))(?P<callee>_flagmega_\w+)\(",
    flags=re.M,
)


def norm_calls(artifact):
    launches, source = read_launches(artifact)
    builds = re.split(r"^def _flagmega_build_(\w+)\(\):\n", source, flags=re.M)
    bodies = dict(zip(builds[1::2], builds[2::2], strict=True))
    for launch in launches:
        entry = launch["entry_symbol"]
        namespace = bodies[entry]
        entry_source = namespace.split(f"    def {entry}(", 1)[1]
        for marker in _NORM_CALL_PATTERN.finditer(entry_source):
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
            statements = ast.parse(dedent(f"    def {callee}({body}")).body[0].body
            yield (node, tuple(launch["call_path"])), family, launch, body, statements


def assert_norm_tiles(artifact, bucket):
    launches, source = read_launches(artifact)
    assert "tle.distributed_barrier" not in source
    assert all(
        launch["program_kind"] == "ordinary" and launch["requires_grid_wide_sync"] is False
        for launch in launches
    )

    upper = 2048 if bucket == "prefill" else 1
    stats_layers = defaultdict(set)
    apply_layers = defaultdict(set)
    untiled_apply = 0
    stats_count = 0
    apply_count = 0

    for (node, call_path), family, launch, body, statements in norm_calls(artifact):
        if family == "norm_stats":
            stats_count += 1
            if "launch_recipe" not in launch:
                assert launch["grid"] == [1, 1, 1]
                assert "for norm_outer_index in tl.range(0, 1):" in body
                continue
            assert launch["calls"] == [node]
            recipe = TaskLaunchRecipe.from_data(launch["launch_recipe"])
            assert recipe.tile_size == 1
            if isinstance(recipe.work_size, Dimension):
                assert bucket == "prefill"
                outer_factor = recipe.work_size.maximum // upper
                assert recipe.work_size.maximum == upper * outer_factor
                assert_ordinary_tiles(launch, upper, 1, lambda tokens, factor=outer_factor: tokens * factor)
                assert "dim_tokens" in body
            else:
                outer_factor = recipe.work_size
                assert outer_factor > 1
                assert_ordinary_tiles(launch, 1, 1, lambda _, factor=outer_factor: factor)
            assert ast.unparse(statements[3]) == "norm_outer_index = tl.program_id(0)"
            assert "for norm_outer_index" not in body
            assert body.count("tl.range(") == 1
            assert "tl.sum(norm_square_sum, axis=0)" in body
            assert "shard_coord0 == 0" in body
            if len(call_path) == 1 and call_path[0].startswith("layer_"):
                stats_layers[outer_factor].add(call_path[0])
            continue

        apply_count += 1
        capacity = int(re.search(r"norm_apply_local_offsets < (\d+)", body)[1])
        tile = int(re.search(r"tl\.arange\(0, (\d+)\)", body)[1])
        if "launch_recipe" not in launch:
            assert launch["grid"] == [1, 1, 1]
            assert capacity <= tile <= 1024, (node, capacity, tile)
            assert "for norm_apply_start in tl.range(" in body
            untiled_apply += 1
            continue
        assert launch["calls"] == [node]
        recipe = TaskLaunchRecipe.from_data(launch["launch_recipe"])
        assert recipe.tile_size == tile == 1024
        if isinstance(recipe.work_size, Dimension):
            assert bucket == "prefill"
            width = capacity // upper
            assert capacity == upper * width
            assert_ordinary_tiles(
                launch, upper, tile,
                lambda tokens, width=width, tile=tile: (tokens * width + tile - 1) // tile,
            )
            assert "dim_tokens" in body
        else:
            width = recipe.work_size
            assert width > tile
            assert capacity == width
            assert_ordinary_tiles(
                launch, 1, tile,
                lambda _, width=width, tile=tile: (width + tile - 1) // tile,
            )
        assert ast.unparse(statements[3]) == f"norm_apply_start = tl.program_id(0) * {tile}"
        assert "tl.range(" not in body
        assert f"norm_apply_start + tl.arange(0, {tile})" in body
        assert "shard_coord0 == 0" in body
        if len(call_path) == 1 and call_path[0].startswith("layer_"):
            apply_layers[width].add(call_path[0])

    all_layers = {f"layer_{index}_call" for index in range(40)}
    full_layers = {f"layer_{index}_call" for index in range(3, 40, 4)}
    assert stats_count >= 110
    assert apply_count >= 110
    assert all_layers <= stats_layers[4]
    assert full_layers <= stats_layers[16]
    assert full_layers <= stats_layers[2]
    assert all_layers <= apply_layers[8192]
    assert full_layers <= apply_layers[4096]
    if bucket == "prefill":
        assert full_layers <= apply_layers[512]
    else:
        assert untiled_apply > 0


def assert_norm_mapping_admission(checkpoint):
    module = load_module(checkpoint)
    checked_stats = False
    checked_apply = set()
    for function in module.functions:
        binding = describe_function_runtime_binding(module, function_name=function.name)
        for call in binding["call_abi"]["kernel_calls"]:
            if call["family"] == "norm_stats" and call["parameters"].get("corex_norm_stats_tiles") is True:
                if checked_stats:
                    continue
                checked_stats = True
                raw = {**call, "platform": "iluvatar"}
                parameters = dict(raw["parameters"])
                recipe = parameters.pop("task_mapping")
                parameters.pop("corex_norm_stats_tiles")
                tiled = _norm_stats_call(raw)
                assert tiled.pop("corex_norm_stats_tiles") is True
                assert tiled.pop("requires_task_launch") is True
                assert tiled.pop("task_launch_recipe") == recipe
                assert _norm_stats_call({**raw, "parameters": parameters}) == tiled
                for bad in (
                    {**raw, "platform": "nvidia"},
                    {**raw, "parameters": {**raw["parameters"], "task_mapping": {**recipe, "tile_size": 2}}},
                    {**raw, "parameters": {
                        **raw["parameters"], "task_mapping": {**recipe, "program_kind": "persistent"},
                    }},
                    {**raw, "parameters": {**parameters, "corex_norm_stats_tiles": True}},
                    {**raw, "parameters": {**parameters, "task_mapping": recipe}},
                ):
                    with pytest.raises(CodegenError, match="CoreX norm_stats tiles require a complete ordinary"):
                        _norm_stats_call(bad)
                bad_pool = copy.deepcopy(raw)
                bad_pool["outputs"][0]["buffers"][0]["abi"]["pool_scope_stride_bytes"] = 256
                with pytest.raises(CodegenError, match="CoreX norm_stats tiles require a complete ordinary"):
                    _norm_stats_call(bad_pool)
            elif call["family"] == "norm_apply" and call["parameters"].get("corex_norm_apply_tiles") is True:
                src_phys = call["inputs"][0]["buffers"][0]["abi"]["physical_buffer"]
                dst_phys = call["outputs"][0]["buffers"][0]["abi"]["physical_buffer"]
                key = src_phys == dst_phys
                if key in checked_apply:
                    continue
                checked_apply.add(key)
                raw = {**call, "platform": "iluvatar"}
                parameters = dict(raw["parameters"])
                recipe = parameters.pop("task_mapping")
                parameters.pop("corex_norm_apply_tiles")
                tiled = _norm_apply_call(raw)
                assert tiled.pop("corex_norm_apply_tiles") is True
                assert tiled.pop("requires_task_launch") is True
                assert tiled.pop("task_launch_recipe") == recipe
                assert _norm_apply_call({**raw, "parameters": parameters}) == tiled
                for bad in (
                    {**raw, "platform": "nvidia"},
                    {**raw, "parameters": {**raw["parameters"], "task_mapping": {**recipe, "tile_size": 512}}},
                    {**raw, "parameters": {
                        **raw["parameters"], "task_mapping": {**recipe, "program_kind": "persistent"},
                    }},
                    {**raw, "parameters": {**parameters, "corex_norm_apply_tiles": True}},
                    {**raw, "parameters": {**parameters, "task_mapping": recipe}},
                ):
                    with pytest.raises(CodegenError, match="CoreX norm_apply tiles require a complete ordinary"):
                        _norm_apply_call(bad)
                bad_pool = copy.deepcopy(raw)
                bad_pool["outputs"][0]["buffers"][0]["abi"]["pool_scope_stride_bytes"] = 256
                with pytest.raises(CodegenError, match="CoreX norm_apply tiles require a complete ordinary"):
                    _norm_apply_call(bad_pool)
                bad_stats_alias = copy.deepcopy(raw)
                bad_stats_alias["outputs"][0]["buffers"][0]["abi"]["physical_buffer"] = (
                    bad_stats_alias["inputs"][1]["buffers"][0]["abi"]["physical_buffer"]
                )
                with pytest.raises(CodegenError, match="CoreX norm_apply tiles require a complete ordinary"):
                    _norm_apply_call(bad_stats_alias)
    assert checked_stats
    assert checked_apply


@pytest.mark.parametrize("bucket", ["prefill", "decode"])
def test_corex_norm_tiles(bucket, tmp_path, monkeypatch):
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
    assert_norm_tiles(artifact, bucket)
    assert_norm_mapping_admission(artifact / "ir" / "final.py")
