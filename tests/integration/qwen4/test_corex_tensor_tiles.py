# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile real Qwen4 buckets and check ordinary local tensor tile coverage."""

import ast
import copy
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from textwrap import dedent

import pytest

from flagmega.abi.package.runtime_binding import describe_function_runtime_binding
from flagmega.codegen.triton.renderers.tensor.tensor_transform import tensor_transform_call
from flagmega.errors import CodegenError
from flagmega.ir import Dimension, TaskLaunchRecipe, load_module
from tests.integration.qwen4.test_corex_full_model_launches import assert_ordinary_tiles, read_launches


def tensor_calls(artifact):
    launches, source = read_launches(artifact)
    builds = re.split(r"^def _flagmega_build_(\w+)\(\):\n", source, flags=re.M)
    bodies = dict(zip(builds[1::2], builds[2::2], strict=True))
    for launch in launches:
        entry = launch["entry_symbol"]
        namespace = bodies[entry]
        marker = re.search(
            r"# tir.call (\S+) -> (broadcast_to|concat)/local [^\n]*\n +(_flagmega_\w+)\(",
            namespace.split(f"    def {entry}(", 1)[1],
        )
        if marker is not None:
            node, family, callee = marker.groups()
            body = namespace.split(f"    def {callee}(", 1)[1].partition("\n    #")[0]
            statements = ast.parse(dedent(f"    def {callee}({body}")).body[0].body
            yield (node, tuple(launch["call_path"])), family, launch, body, statements


def assert_tensor_tiles(artifact, bucket):
    upper = 1 if bucket == "decode" else 2048
    counts = Counter()
    for (node, _), family, launch, body, statements in tensor_calls(artifact):
        capacity = int(re.search(r"_fm_offsets < (\d+)", body)[1])
        width = capacity // upper
        counts[family, width] += 1
        assert launch["calls"] == [node]
        assert_ordinary_tiles(launch, upper, 128, lambda tokens, width=width: (tokens * width + 127) // 128)
        assert ast.unparse(statements[3]) == "_fm_start = tl.program_id(0) * 128"
        assert "tl.range(" not in body
        copies = 4 if family == "concat" else 1
        assert body.count("_fm_offsets = _fm_start + tl.arange(0, 128)") == copies
        assert body.count(f"_fm_offsets < {capacity}") == copies
        assert body.count("mask=_fm_mask, other=0.0") == body.count("tl.load(")
        assert body.count("tl.store(") == copies
        assert body.count("mask=_fm_mask & ((shard_coord0 == 0))") == copies
        if bucket == "prefill":
            assert body.count(f"_fm_offsets // {width} < dim_tokens") == copies
        if family == "concat":
            assert body.count("tl.load(") == copies
            for start in (2048, 4096, 6144):
                assert re.search(rf"_fm_offsets(?: % 2048)? \+ {start}\)", body)
    assert counts == (
        {("broadcast_to", 8192): 82, ("concat", 2048): 81} if bucket == "decode" else
        {("broadcast_to", 8192): 165, ("broadcast_to", 2048): 120, ("broadcast_to", 256): 80,
         ("broadcast_to", 4): 161, ("concat", 2048): 81}
    )


def slice_calls(artifact):
    launches, source = read_launches(artifact)
    builds = re.split(r"^def _flagmega_build_(\w+)\(\):\n", source, flags=re.M)
    bodies = dict(zip(builds[1::2], builds[2::2], strict=True))
    for launch in launches:
        entry = launch["entry_symbol"]
        namespace = bodies[entry]
        entry_source = namespace.split(f"    def {entry}(", 1)[1]
        for marker in re.finditer(
            r"# tir.call (\S+) -> slice/local [^\n]*\n +(_flagmega_\w+)\(",
            entry_source,
        ):
            node, callee = marker.groups()
            body = re.split(
                r"\n    (?=@|def |#|return )",
                namespace.split(f"    def {callee}(", 1)[1],
                maxsplit=1,
            )[0]
            statements = ast.parse(dedent(f"    def {callee}({body}")).body[0].body
            yield (node, tuple(launch["call_path"])), launch, body, statements


def assert_slice_tiles(artifact, bucket):
    upper = 1 if bucket == "decode" else 2048
    tiled_dynamic_layers = defaultdict(set)
    tiled_fixed_layers = defaultdict(set)
    fixed_main_widths = Counter()
    untiled = 0
    for (node, call_path), launch, body, statements in slice_calls(artifact):
        capacity = int(re.search(r"mask = \(offsets < (\d+)\)", body)[1])
        tile = int(re.search(r"tl\.arange\(0, (\d+)\)", body)[1])
        assert tile == 128
        if "launch_recipe" not in launch:
            assert launch["grid"] == [1, 1, 1]
            assert capacity <= tile, (node, capacity, tile)
            assert "for start in tl.range(" in body
            untiled += 1
            continue
        assert launch["calls"] == [node]
        recipe = TaskLaunchRecipe.from_data(launch["launch_recipe"])
        assert recipe.tile_size == tile
        if isinstance(recipe.work_size, Dimension):
            assert bucket == "prefill"
            width = capacity // upper
            assert capacity == upper * width
            assert_ordinary_tiles(
                launch, upper, tile,
                lambda tokens, width=width, tile=tile: (tokens * width + tile - 1) // tile,
            )
            assert "dim_tokens" in body
            if len(call_path) == 1 and call_path[0].startswith("layer_"):
                tiled_dynamic_layers[width].add(call_path[0])
        else:
            width = recipe.work_size
            assert width > tile
            assert capacity == width
            assert_ordinary_tiles(
                launch, 1, tile,
                lambda _, width=width, tile=tile: (width + tile - 1) // tile,
            )
            if len(call_path) == 1 and call_path[0].startswith("layer_"):
                tiled_fixed_layers[width].add(call_path[0])
            elif not call_path:
                fixed_main_widths[width] += 1
                if bucket == "prefill":
                    assert "dim_tokens" in body
        assert ast.unparse(statements[3]) == f"start = tl.program_id(0) * {tile}"
        assert "tl.range(" not in body
        assert f"offsets = start + tl.arange(0, {tile})" in body
        assert body.count("tl.load(") == 1
        assert body.count("tl.store(") == 1

    all_layers = {f"layer_{index}_call" for index in range(40)}
    linear_layers = {f"layer_{index}_call" for index in range(40) if index % 4 != 3}
    full_layers = {f"layer_{index}_call" for index in range(3, 40, 4)}
    if bucket == "prefill":
        assert untiled == 0
        assert tiled_dynamic_layers[8192] == linear_layers
        assert tiled_dynamic_layers[4096] == all_layers
        assert all_layers <= tiled_dynamic_layers[256]
        assert all_layers <= tiled_dynamic_layers[4]
        assert fixed_main_widths[8192] >= 1
    else:
        assert full_layers <= tiled_fixed_layers[4096]


def assert_slice_mapping_admission(checkpoint):
    module = load_module(checkpoint)
    checked = set()
    for function in module.functions:
        binding = describe_function_runtime_binding(module, function_name=function.name)
        for call in binding["call_abi"]["kernel_calls"]:
            if call["family"] != "slice" or call["parameters"].get("corex_tensor_tiles") is not True:
                continue
            key = (function.name == module.entry, isinstance(call["parameters"]["task_mapping"]["work_size"], dict))
            if key in checked:
                continue
            checked.add(key)
            raw = {**call, "platform": "iluvatar"}
            parameters = dict(raw["parameters"])
            recipe = parameters.pop("task_mapping")
            parameters.pop("corex_tensor_tiles")
            tiled = tensor_transform_call(raw)
            assert tiled.pop("corex_tensor_tiles") is True
            assert tiled.pop("tile_task") is True
            assert tiled.pop("requires_task_launch") is True
            assert tiled.pop("task_launch_recipe") == recipe
            assert tensor_transform_call({**raw, "parameters": parameters}) == tiled
            with pytest.raises(CodegenError, match="CoreX slice tiles require a complete ordinary task mapping"):
                tensor_transform_call({**raw, "platform": "nvidia"})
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
            bad_pool = copy.deepcopy(raw)
            bad_pool["outputs"][0]["buffers"][0]["abi"]["pool_scope_stride_bytes"] = 256
            with pytest.raises(CodegenError, match="CoreX slice tiles require a complete ordinary task mapping"):
                tensor_transform_call(bad_pool)
    assert checked


@pytest.mark.parametrize("bucket", ["prefill", "decode"])
def test_corex_tensor_tiles(bucket, tmp_path, monkeypatch):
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
    assert_tensor_tiles(artifact, bucket)
    assert_slice_tiles(artifact, bucket)
    assert_slice_mapping_admission(artifact / "ir" / "final.py")
