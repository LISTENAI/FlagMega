# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile real Qwen4 buckets and verify CoreX ordinary elementwise tiles."""

from __future__ import annotations

import ast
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
from flagmega.codegen.triton.renderers.elementwise.elementwise import _elementwise_call
from flagmega.errors import CodegenError
from flagmega.ir import Dimension, TaskLaunchRecipe, load_module
from tests.integration.qwen4.test_corex_full_model_launches import assert_ordinary_tiles, read_launches


def elementwise_calls(artifact):
    launches, source = read_launches(artifact)
    builds = re.split(r"^def _flagmega_build_(\w+)\(\):\n", source, flags=re.M)
    bodies = dict(zip(builds[1::2], builds[2::2], strict=True))
    for launch in launches:
        entry = launch["entry_symbol"]
        namespace = bodies[entry]
        entry_source = namespace.split(f"    def {entry}(", 1)[1]
        for marker in re.finditer(
            r"# tir.call (\S+) -> elementwise/(mul|add|sigmoid|cast) [^\n]*\n +(_flagmega_\w+)\(",
            entry_source,
        ):
            node, variant, callee = marker.groups()
            body = re.split(
                r"\n    (?=@|def |#|return )",
                namespace.split(f"    def {callee}(", 1)[1],
                maxsplit=1,
            )[0]
            statements = ast.parse(dedent(f"    def {callee}({body}")).body[0].body
            yield (node, tuple(launch["call_path"])), variant, launch, body, statements


def assert_elementwise_tiles(artifact, bucket):
    launches, source = read_launches(artifact)
    assert "tle.distributed_barrier" not in source
    assert all(launch["program_kind"] == "ordinary" and launch["requires_grid_wide_sync"] is False
               for launch in launches)

    tiled_layers = defaultdict(set)
    hc_mul_layers = set()
    fused_mul_cast_layers = set()
    untiled_small = 0
    for (node, call_path), variant, launch, body, statements in elementwise_calls(artifact):
        capacity = int(re.search(r"local_mask = \(local_offsets < (\d+)\)", body)[1])
        tile = int(re.search(r"tl\.arange\(0, (\d+)\)", body)[1])
        if "launch_recipe" not in launch:
            assert launch["grid"] == [1, 1, 1]
            assert capacity <= tile, (node, variant, capacity, tile)
            untiled_small += 1
            continue
        assert launch["calls"] == [node]
        recipe = TaskLaunchRecipe.from_data(launch["launch_recipe"])
        assert recipe.tile_size == tile
        if isinstance(recipe.work_size, Dimension):
            assert bucket == "prefill"
            width = capacity // 2048
            assert capacity == 2048 * width
            assert_ordinary_tiles(
                launch, 2048, tile,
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
        assert ast.unparse(statements[3]) == f"local_start = tl.program_id(0) * {tile}"
        assert "tl.range(" not in body
        assert f"local_offsets = local_start + tl.arange(0, {tile})" in body
        assert "shard_coord0 == 0" in body
        if len(call_path) == 1 and call_path[0].startswith("layer_"):
            tiled_layers[variant].add(call_path[0])
            if variant == "mul" and width == 8192:
                hc_mul_layers.add(call_path[0])
            if variant == "mul" and ".to(tl." in body:
                fused_mul_cast_layers.add(call_path[0])

    all_layers = {f"layer_{index}_call" for index in range(40)}
    for variant in ("mul", "add", "sigmoid"):
        assert tiled_layers[variant] == all_layers, (variant, len(tiled_layers[variant]))
    assert hc_mul_layers == all_layers, len(hc_mul_layers)
    assert fused_mul_cast_layers == all_layers, len(fused_mul_cast_layers)
    if bucket == "decode":
        assert untiled_small > 0


def assert_elementwise_mapping_admission(checkpoint):
    module = load_module(checkpoint)
    checked = set()
    for function in module.functions:
        binding = describe_function_runtime_binding(module, function_name=function.name)
        for call in binding["call_abi"]["kernel_calls"]:
            if call["family"] != "elementwise" or call["parameters"].get("corex_elementwise_tiles") is not True:
                continue
            variant = call["variant"]
            if variant in checked:
                continue
            checked.add(variant)
            raw = {**call, "platform": "iluvatar"}
            parameters = dict(raw["parameters"])
            recipe = parameters.pop("task_mapping")
            parameters.pop("corex_elementwise_tiles")
            tiled = _elementwise_call(raw)
            assert tiled.pop("corex_elementwise_tiles") is True
            assert tiled.pop("requires_task_launch") is True
            assert tiled.pop("task_launch_recipe") == recipe
            assert _elementwise_call({**raw, "parameters": parameters}) == tiled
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
    assert {"mul", "add", "sigmoid"} <= checked


@pytest.mark.parametrize("bucket", ["prefill", "decode"])
def test_corex_elementwise_tiles(bucket, tmp_path, monkeypatch):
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
    assert_elementwise_tiles(artifact, bucket)
    assert_elementwise_mapping_admission(artifact / "ir" / "final.py")
