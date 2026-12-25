# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile-only coverage of the real G32 checkpoint's HC and GDN launches."""

import ast
import json
import os
import re
import subprocess
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path
from textwrap import dedent

import pytest

from flagmega.abi.package.package_descriptor import describe_execution_package
from flagmega.abi.package.runtime_binding import describe_function_runtime_binding
from flagmega.abi.programs.contracts import program_source_records
from flagmega.artifacts.triton_source import verify_triton_source
from flagmega.codegen.triton.renderers.recurrent.gdn import _gdn_recurrent_call
from flagmega.errors import CodegenError
from flagmega.ir import TaskLaunchRecipe, load_module
from flagmega.ir.types.dim_expr import DimVar
from flagmega.runtime.hal.base import BaseDeviceHal
from flagmega.runtime.hal.iluvatar.hal import IluvatarDeviceHal

from tests.integration.qwen4.test_corex_full_model_launches import (
    assert_ordinary_tiles,
    assert_router_coverage,
    read_launches,
)


def assert_recurrent_binding(checkpoint, bucket):
    module = load_module(checkpoint)
    binding = describe_function_runtime_binding(module, function_name="decode_linear_gguf_0")
    call, = (call for call in binding["call_abi"]["kernel_calls"] if call["family"] == "gdn_recurrent")
    raw = {**call, "platform": "iluvatar", "corex_dynamic": bucket == "prefill"}
    tiled = _gdn_recurrent_call(raw)
    assert tiled.pop("corex_gdn_tiles") is True
    assert tiled.pop("requires_task_launch") is True
    assert tiled.pop("task_launch_recipe") == call["parameters"]["task_mapping"]
    serial = {
        **raw,
        "implementation": "tir.gdn_recurrent.persistent",
        "parameters": {key: value for key, value in raw["parameters"].items()
                       if key not in {"corex_gdn_tiles", "task_mapping"}},
    }
    serial = _gdn_recurrent_call(serial)
    if bucket == "decode":
        assert tiled.pop("active_rows") == "dim_tokens"
        assert "active_rows" not in serial
        for field in ("qkv", "projection_input", "z_offset", "result_offset"):
            assert "recurrent_token" in tiled.pop(field)
            assert "recurrent_token" not in serial.pop(field)
    assert serial == tiled
    assert tiled["local_capacity"] == 4096 and tiled["value_tile"] == 4

    for attr, value in (
        ("value_head_order", "grouped"), ("round_normalized_qk", True), ("round_beta", False),
        ("round_core", True), ("gate_math_mode", "fast"), ("norm_math_mode", "fast"),
        ("qk_norm_epsilon", 1e-12), ("epsilon", 1e-5),
    ):
        with pytest.raises(CodegenError, match="ordinary single-owner tile launch"):
            _gdn_recurrent_call({**raw, "semantic_attrs": {**raw["semantic_attrs"], attr: value}})
    with pytest.raises(CodegenError, match="ordinary single-owner tile launch"):
        _gdn_recurrent_call({**raw, "platform": "nvidia"})

    for parameter, value, message in (
        ("task_mapping", {**raw["parameters"]["task_mapping"], "work_size": 33}, "single-owner tile launch"),
        ("tile_state", (128, 8), "four-value tiles"),
    ):
        with pytest.raises(CodegenError, match=message):
            _gdn_recurrent_call({**raw, "parameters": {**raw["parameters"], parameter: value}})

    broken = deepcopy(raw)
    result, = next(output["buffers"] for output in broken["outputs"] if output["formal"] == "result_0")
    result["abi"]["distributed_type"]["placement"]["name"] = "y"
    with pytest.raises(CodegenError, match="ordinary single-owner tile launch"):
        _gdn_recurrent_call(broken)

    broken = deepcopy(raw)
    result, = next(output["buffers"] for output in broken["outputs"] if output["formal"] == "result_0")
    result["abi"]["active_shape_expressions"] = (*result["abi"]["active_shape_expressions"][:-1], "4095")
    with pytest.raises(CodegenError, match="complete contiguous CHIP view"):
        _gdn_recurrent_call(broken)

    broken = deepcopy(raw)
    state_out = next(output for output in broken["outputs"] if output["formal"] == "result_1")
    state_out["buffers"][1]["abi"]["physical_buffer"] += ":different"
    with pytest.raises(CodegenError, match="retain their input aliases"):
        _gdn_recurrent_call(broken)

    broken = deepcopy(raw)
    scratch, = next(workspace["buffers"] for workspace in broken["workspaces"]
                    if workspace["formal"] == "core_scratch")
    z, = next(operand["buffers"] for operand in broken["inputs"] if operand["formal"] == "z")
    assert scratch["runtime_argument"] == z["runtime_argument"]
    scratch["abi"]["pool_byte_offset"] = z["abi"]["pool_byte_offset"]
    if "pool_byte_offset_linear" in z["abi"]:
        scratch["abi"]["pool_byte_offset_linear"] = deepcopy(z["abi"]["pool_byte_offset_linear"])
    else:
        scratch["abi"].pop("pool_byte_offset_linear", None)
    with pytest.raises(CodegenError, match="overlaps another live view"):
        _gdn_recurrent_call(broken)


def assert_safeguard_coverage(artifact, bucket):
    launches, source = read_launches(artifact)
    module = load_module(artifact / "ir" / "final.py")
    hal = IluvatarDeviceHal()
    target = "iluvatar-bi-v150"
    builds = re.split(r"^def _flagmega_build_(\w+)\(\):\n", source, flags=re.M)
    bodies = dict(zip(builds[1::2], builds[2::2], strict=True))
    upper = 2048 if bucket == "prefill" else 1
    all_layers = {f"layer_{index}_call" for index in range(40)}
    counts = Counter()
    gate_layers = set()
    gdn_order = []
    for launch in launches:
        entry = launch["entry_symbol"]
        namespace = bodies[entry]
        marker = re.search(
            r"# tir.call (\S+) -> (reduce_sum/local|gdn_convolution/persistent|gdn_recurrent/persistent)"
            r" [^\n]*\n +(_flagmega_\w+)\(", namespace.split(f"    def {entry}(", 1)[1],
        )
        args = (module, target, None, launch, tuple(launch["grid"]))
        contract = hal.build_resource_contract(launch, target)
        expected_contract, expected_options = BaseDeviceHal.triton_program_options(hal, *args, contract, None)
        if marker is not None and marker[2] == "gdn_recurrent/persistent":
            # Use the same backend default as the R16 serial recurrence.
            assert "enable_fp_fusion" not in expected_options
        assert hal.triton_program_options(*args, contract, None) == (expected_contract, expected_options), (
            launch["symbol"], launch["calls"], launch["call_path"],
        )
        if marker is None:
            continue
        node, family, callee = marker.groups()
        assert launch["calls"] == [node]
        body = namespace.split(f"    def {callee}(", 1)[1].partition("\n    #")[0]
        if family == "reduce_sum/local":
            if "tl.range(0, 2048, " in body:
                callee_body = re.split(r"\n    (?=@|def |#|return )", body, maxsplit=1)[0]
                assert "tle." not in callee_body
                assert "tl.atomic" not in callee_body
                assert "_fm_accumulator = tl.full((), 0, tl.float32)" in callee_body
                assert "for _fm_start in tl.range(0, 2048, 256):" in callee_body
                assert "_fm_offsets = _fm_start + tl.arange(0, 256)" in callee_body
                assert "_fm_mask = (_fm_offsets < 2048) & (" in callee_body
                assert ", mask=_fm_mask, other=0.0).to(tl.float32)" in callee_body
                assert "_fm_accumulator += tl.sum(_fm_values, 0)" in callee_body
                assert "shard_coord0 == 0" in callee_body
                assert callee_body.count("tl.range(") == 2
                assert callee_body.count("tl.load(") == 1
                assert callee_body.count("tl.sum(") == 1
                assert callee_body.count("tl.store(") == 1
                row_loop = callee_body.index("for _fm_row in tl.range(")
                acc_init = callee_body.index("_fm_accumulator = tl.full((), 0, tl.float32)", row_loop)
                reduce_loop = callee_body.index("for _fm_start in tl.range(0, 2048, 256):", acc_init)
                load = callee_body.index("tl.load(", reduce_loop)
                fold = callee_body.index("_fm_accumulator += tl.sum(_fm_values, 0)", load)
                store = callee_body.index("tl.store(", fold)
                assert row_loop < acc_init < reduce_loop < load < fold < store
                call_path = launch["call_path"]
                layer = call_path[0] if len(call_path) == 1 and call_path[0].startswith("layer_") else None
                if layer is not None:
                    assert layer not in gate_layers
                    gate_layers.add(layer)
                    if bucket == "prefill":
                        assert_ordinary_tiles(launch, upper, 1, lambda rows: rows)
                        assert TaskLaunchRecipe.from_data(launch["launch_recipe"]) == TaskLaunchRecipe(
                            DimVar("tokens", 2, 2048), 1, "ordinary",
                        )
                        assert "_fm_row_start = tl.program_id(0) * 1" in callee_body
                        assert "for _fm_row in tl.range(_fm_row_start, _fm_row_start + 1):" in callee_body
                        assert "dim_tokens" in callee_body
                        counts["shared_gate_tiled"] += 1
                    else:
                        assert launch["program_kind"] == "ordinary"
                        assert launch["requires_grid_wide_sync"] is False
                        assert launch["data_placement"] == {"name": "x", "hierarchy": [1], "hierarchy_levels": "b"}
                        assert launch.get("tasks_per_owner", 1) == 1
                        assert launch["grid"] == [1, 1, 1]
                        assert "launch_recipe" not in launch
                        assert "_fm_row_start" not in callee_body
                        assert "for _fm_row in tl.range(0, 1):" in callee_body
                        counts["shared_gate_fixed"] += 1
                else:
                    assert_ordinary_tiles(launch, upper, 1, lambda rows: rows * 4)
                    expected_work = DimVar("tokens", 2, 2048) * 4 if bucket == "prefill" else 4
                    assert TaskLaunchRecipe.from_data(launch["launch_recipe"]) == TaskLaunchRecipe(
                        expected_work, 1, "ordinary",
                    )
                    assert "_fm_row_start = tl.program_id(0) * 1" in callee_body
                    assert "for _fm_row in tl.range(_fm_row_start, _fm_row_start + 1):" in callee_body
                    if bucket == "prefill":
                        assert "dim_tokens" in callee_body
                    counts["ple"] += 1
                continue
            # n345 reduces the final single-row mixer in both buckets.
            assert_ordinary_tiles(launch, 1 if node == "n345" else upper, 128, lambda rows: rows * 16)
            assert "_fm_row_start = tl.program_id(0) * 128" in body
            assert "tl.range(_fm_row_start, _fm_row_start + 128)" in body
            assert "tl.range(0, 4, 4)" in body and "tl.sum(_fm_values, 0)" in body
            assert "_fm_sum_pre_0" in body and body.count("tl.store(") == 1
            counts["hc"] += 1
        elif family == "gdn_convolution/persistent":
            assert_ordinary_tiles(launch, upper, 1, lambda _: 64)
            assert "channel_start = tl.program_id(0) * 128" in body
            assert "local_channels < (8192)" in body
            assert f"for token_index in range({'dim_tokens' if upper > 1 else '1'}):" in body
            assert "_flagmega_gdn_convolution_local_tile(" in body
            assert re.search(r"_layer_id\)\.to\(tl.int64\) \* 49152", body)
            gdn_order.append("conv")
        else:
            assert_ordinary_tiles(launch, upper, 1, lambda _: 32)
            assert launch["num_warps"] == 4
            assert re.search(rf"^    @triton\.jit\s+def {callee}\(", namespace, flags=re.M)
            wrapper = re.search(
                rf"^    @triton\.jit\(do_not_specialize=(\[[^\n]+\])\)\n"
                rf"    def {entry}\(\n(.*?)^    \):", namespace, flags=re.M | re.S,
            )
            assert "dim_tokens" in ast.literal_eval(wrapper[1])
            formals = [line.strip().rstrip(",") for line in wrapper[2].splitlines()]
            scan_index = formals.index("dim_tokens")
            assert wrapper[0] in (artifact / "program_sources" / f"{entry}.py").read_text()
            scan_binding = launch["argument_bindings"][scan_index]
            if upper == 1:
                assert scan_binding == {"kind": "immediate", "dtype": "int32", "value": 1}
                assert scan_index not in launch["dynamic_argument_indices"]
            else:
                assert scan_binding["kind"] == "argument"
                assert scan_index in launch["dynamic_argument_indices"]
            assert re.search(rf"{callee}\([^\n]+, dim_tokens\)\n", namespace[wrapper.end():])
            row = re.search(
                rf"^    @triton\.jit\(noinline=True\)\n"
                rf"    def {callee}_row\(([^\n]+)\):\n(.*?)"
                rf"^    @triton\.jit\n    def {callee}\(([^\n]+)\):\n",
                namespace, flags=re.M | re.S,
            )
            assert row is not None, f"{callee} must define a noinline row function before the scan"
            assert row[1] == f"{row[3]}, recurrent_token"
            scan = f"for recurrent_token in tl.range(0, dim_tokens):\n    {callee}_row({row[1]})"
            scan_body = dedent(body.partition("\n")[2]).strip()
            assert scan_body == scan
            body = row[2]
            statements = ast.parse(dedent(body)).body
            core_loop, publish, norm_loop, reuse = statements[-4:]
            assert isinstance(core_loop, ast.For) and core_loop.target.id == "recurrent_start"
            assert isinstance(norm_loop, ast.For) and norm_loop.target.id == "recurrent_norm_start"
            barrier = ast.dump(ast.parse("tl.debug_barrier()").body[0])
            assert ast.dump(publish) == ast.dump(reuse) == barrier
            assert "recurrent_head_start = tl.program_id(0) * 128" in body
            assert "_flagmega_task_index" not in body
            for loop in ("recurrent_start", "recurrent_norm_start"):
                assert re.search(rf"for {loop} in tl.range\(\s*0, 128, 4\s*\)", body)
                assert f"local_values = recurrent_head_start + {loop} + tl.arange(0, 4)" in body
            assert body.count("local_values < (4096)") == 2
            assert body.count("global_values = (local_values)") == 2
            assert "value_heads = tl.program_id(0).to(tl.int64)" in body
            assert body.count("2048, 128,") == 2
            assert 'GATE_MATH_MODE="accurate"' in body
            assert re.search(r"True, 1e-06,\s+False, False,", body)
            assert "recurrent_norm_mask, 128, 9.999999974752427e-07," in body
            assert 'OUTPUT_GATE="sigmoid"' in body
            assert "COMPLETE_HEAD_SCRATCH=True" in body
            assert "shard_coord0 = tl.full((), 0, tl.int64)" in body
            helper = namespace.split("    def _flagmega_gdn_recurrent_local_norm_tile(", 1)[1]
            helper = helper.partition("\n    @")[0]
            assert "COMPLETE_HEAD_SCRATCH: tl.constexpr = False" in helper
            assert "head_core = tl.load(head_ptr).to(tl.float32)" in helper
            assert "head_core = tl.load(head_ptr, mask=active[:, None] & head_mask[None, :], other=0.0)" in helper
            assert "tl.sum(head_core * head_core, axis=1) / VALUE_DIM + EPS" in helper
            assert "tl.store(destination + result_offsets, result, mask=active)" in helper
            assert "TILED_VALUE_HEADS=True" in body
            assert "uniform_head=" not in body and "UNIFORM_HEAD=" not in body
            assert re.search(r"_layer_id\)\.to\(tl.int64\) \* 2097152", body)
            indent = " " * 8
            core = body.index("_flagmega_gdn_recurrent_local_core_tile(")
            fence = body.index(f"\n{indent}tl.debug_barrier()\n", core)
            norm = body.index("_flagmega_gdn_recurrent_local_norm_tile(", fence)
            assert body.count("tl.debug_barrier()") == 2
            assert "for recurrent_token" not in body
            for reset in ("cached_heads = tl.full((), -1, tl.int64)",
                          "beta = tl.zeros((), tl.float32)", "decay = tl.zeros((), tl.float32)"):
                assert body.index(reset) < body.index("for recurrent_start")
            assert body.index(f"\n{indent}tl.debug_barrier()\n", norm) > norm
            assert body[:core].count("((recurrent_token)) * 2048") == 2
            assert "((recurrent_token)) * 8192" in body[core:fence]
            assert body[norm:].count("((recurrent_token)) * 4096 + ((local_values)) * 1") == 2
            gdn_order.append("rec")
    assert gate_layers == all_layers
    expected_counts = (
        {"hc": 81, "shared_gate_tiled": 40, "ple": 1}
        if bucket == "prefill"
        else {"hc": 81, "shared_gate_fixed": 40, "ple": 1}
    )
    assert counts == expected_counts
    assert gdn_order == ["conv", "rec"] * 30


@pytest.mark.parametrize("bucket", ["prefill", "decode"])
def test_corex_long_prompt_safeguards(bucket, tmp_path, monkeypatch):
    imported = os.environ.get("FLAGMEGA_TEST_QWEN4_IMPORTED_IR")
    if not imported:
        pytest.skip("Set FLAGMEGA_TEST_QWEN4_IMPORTED_IR to the trusted 40-layer G32 imported IR.")
    monkeypatch.setenv("FLAGMEGA_QKV_PIPELINE", "0")
    artifact = tmp_path / bucket
    work = tmp_path / "work"
    cli = str(Path(sys.executable).with_name("flagmega"))

    def run_cli(log_name, *args):
        log_path = tmp_path / f"{log_name}.json"
        with log_path.open("w") as log:
            completed = subprocess.run([cli, *args, "--json"], stdout=log, stderr=subprocess.STDOUT, check=False)
        assert completed.returncode == 0, (completed.args, completed.returncode, log_path)

    run_cli("resume", "resume", "--input", imported, "--bucket", bucket, "--target", "iluvatar-bi-v150",
            "--placement", "x=1/b", "--emit-source", "--dump-stages", "none", "--output", str(artifact),
            "--work-dir", str(work), "--dump-flags", "codegen")
    metadata = json.loads((artifact / "artifact.json").read_text())["metadata"]
    assert metadata["numerical_contract"] == "qwen4-gguf-w4a16-g32"
    assert len(metadata["imported_layer_indices"]) == 40
    run_cli("verify", "verify", str(artifact / "ir" / "final.py"),
            "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir")
    run_cli("artifact-verify", "artifact", "verify", str(artifact))
    checkpoint = artifact / "ir" / "final.py"
    codegen = json.loads((work / "CodeGen" / "package.json").read_text())
    module = load_module(checkpoint)
    # Source-only manifests omit executable metadata. Check the actual executable
    # source contract using the renderer's descriptor without packing weights.
    verify_triton_source(artifact, codegen, program_source_records(codegen), module,
                         describe_execution_package(module, pool_function_arguments=True))
    recurrence = re.findall(
        r"^( +)microkernel=T\.microkernel_selection\(\n"
        r" +implementation='(tir\.gdn_recurrent\.[^']+)',\n(.*?)^\1\),$",
        checkpoint.read_text(), flags=re.M | re.S,
    )
    assert recurrence
    assert all(candidate == "tir.gdn_recurrent.corex_tiles" and "'task_mapping':" in parameters
               for _, candidate, parameters in recurrence)
    assert_safeguard_coverage(artifact, bucket)
    assert_recurrent_binding(checkpoint, bucket)
    assert_router_coverage(artifact, bucket)
