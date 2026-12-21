# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys

import pytest

from flagmega import ir
from flagmega.abi.package.call_abi import describe_local_buffer_abi
from flagmega.abi.package.package_descriptor import describe_execution_package
from flagmega.abi.package.runtime_binding import describe_function_runtime_binding
from flagmega.errors import IRSchemaError
from flagmega.ir.schemas.shape_bucket import DECLARATION_SCHEMA_V2
from flagmega.ir.types.local_shard import aggregate_active_elements, max_chip_active_elements

TOKENS = ir.DimVar("tokens", 2, 64)


def _cli(*args):
    result = subprocess.run([sys.executable, "-m", "flagmega", *map(str, args), "--json"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("enabled", [True, False], ids=["interval-bucket", "unbucketed"])
def test_symbolic_midend(tmp_path, enabled):
    class Model(ir.Module):
        def forward(self):
            value = self.input("value", ir.tensor_type("bfloat16", (TOKENS, 128)), id="value")
            scale = self.input("scale", ir.tensor_type("bfloat16", (128,)))
            weight = self.input("weight", ir.tensor_type("bfloat16", (128, 128)))
            norm = ir.F.nn.rms_norm(value, scale, epsilon=1e-5, name="norm")
            product = ir.F.math.matmul(norm, weight, transpose_b=True, name="product")
            activation = ir.F.math.silu(product, name="activation")
            result = ir.F.math.add(activation, value, name="result")
            self.function("main", (value, scale, weight), (result,))

    declaration = {"enable": False}
    if enabled:
        declaration = {
            "schema": DECLARATION_SCHEMA_V2,
            "enable": True,
            "buckets": [{"id": "prefill", "ranges": {"tokens": [2, 64]}}],
        }
    source = Model(dialect="high_level", stage="imported", entry="main",
                   metadata={"shape_bucket": declaration}).build()
    checkpoint = ir.emit_module(source, tmp_path / "imported.py")
    output = tmp_path / "compile"
    _cli("compile", "--input", checkpoint, "--target", "nvidia-sm90", "--output", output,
         "--work-dir", tmp_path / "stages", "--emit-every-stage", "--stop-after", "lower-transfer-pipeline-regions")
    report = json.loads((tmp_path / "stages" / "stages.json").read_text())
    passes = [entry["name"] for group in report["stages"] for entry in group["passes"]]
    required = [
        "AutoVectorize", "AutoPacking", "AutoDistributed", "ProposeTIRCandidates", "LowerSelectedTIR",
        "Bufferize", "MaterializeExecutionFunctions", "PlanMemorySynchronization", "LowerTransferPipelineRegions",
    ]
    positions = [passes.index(name) for name in required]
    assert positions == sorted(positions)
    for group in report["stages"]:
        if group["after_checkpoint"] is not None:
            stage = ir.load_module(f'{group["after_checkpoint"]}/main.py')
            ir.verify_module(stage)
            assert ir.logical_type(stage.node_map["value"].type).shape[0] == TOKENS
            for result in stage.function_map["main"].outputs:
                assert ir.logical_type(stage.node_map[result].type).shape[0] == TOKENS
    path = output / "ir" / "final.py"
    _cli("verify", path, "--expect-stage", "bufferized_tir", "--expect-dialect", "bufferized_tir")
    module = ir.load_module(path)
    ir.verify_module(module, expected_stage="bufferized_tir", expected_dialect="bufferized_tir")
    plan = ir.verify_buffer_plan(module)
    [result_id] = module.function_map["main"].outputs
    dynamic_buffers = []
    for node_id in ("norm", "product.vectorized.compute", "result.vectorized.compute", result_id):
        tensor = ir.logical_type(module.node_map[node_id].type)
        assert isinstance(tensor, ir.TensorType)
        assert tensor.shape[0] == TOKENS
        buffer = plan.buffer_map[node_id]
        assert buffer.shape[0] == 64
        assert buffer.logical_shape == tensor.shape
        assert type(buffer).from_data(buffer.to_data(), {buffer.physical_id: buffer.mem_span.buffer}) == buffer
        dynamic_buffers.append(buffer)
    reloaded = ir.load_module(ir.emit_module(module, tmp_path / "round_trip.py"))
    round_trip_plan = ir.verify_buffer_plan(reloaded)
    for buffer in dynamic_buffers:
        assert round_trip_plan.buffer_map[buffer.id] == buffer
    local = describe_local_buffer_abi(plan.buffer_map[result_id])
    assert local["active_shape_expressions"] == ("tokens", "128")
    assert local["logical_shape_data"][0] == TOKENS.to_data()

    binding = describe_function_runtime_binding(module)
    package_binding = describe_execution_package(module).to_data()["runtime_bindings"]["main"]
    assert package_binding["runtime_dim_symbols"] == binding["runtime_dim_symbols"]
    assert package_binding["external_dim_bindings"] == binding["external_dim_bindings"]
    assert binding["runtime_dim_symbols"] == ["tokens"]
    assert binding["dim_bounds"] == {"tokens": [2, 64]}
    external = {(edge["role"], edge["value"]): edge for edge in binding["external_dim_bindings"]}
    for role, value_id in (("parameter", "value"), ("result", result_id)):
        edge = external[role, value_id]
        assert edge["logical_shape"][0] == TOKENS.to_data()
        assert tuple(edge["capacity_shape"]) == (64, 128)
        assert tuple(edge["strides"]) == (128, 1)
    launches = binding["call_abi"]["program_launches"]
    [launch] = [launch for launch in launches if "dynamic_grid_expressions" in launch]
    grid_x, grid_y, grid_z = launch["dynamic_grid_expressions"]
    assert [grid_y, grid_z] == [1, 1]
    recipe = ir.TaskLaunchRecipe.from_data(launch["launch_recipe"])
    assert ir.Dimension.from_data(grid_x) == recipe.task_count
    assert tuple(launch["grid"]) == recipe.grid_upper_bound
    assert recipe.resolve(sm_count=128, runtime_dims={"tokens": 7}) == (4, 1, 1)


@pytest.mark.parametrize("recipe_type", [ir.TaskLaunchRecipe, ir.StagedTaskLaunchRecipe])
def test_symbolic_launch_recipe(recipe_type):
    options = {"token_rows": TOKENS} if recipe_type is ir.StagedTaskLaunchRecipe else {}
    recipe = recipe_type(TOKENS, 2, ir.KernelProgramKind.ORDINARY, **options)
    assert ir.TaskLaunchRecipe.from_data(recipe.to_data()) == recipe
    assert recipe.grid_upper_bound == (32, 1, 1)
    for tokens, count in ((2, 1), (7, 4), (64, 32)):
        assert recipe.resolve(sm_count=4, runtime_dims={"tokens": tokens}) == (count, 1, 1)
    with pytest.raises(IRSchemaError):
        recipe.resolve(sm_count=4)
    persistent = ir.TaskLaunchRecipe(TOKENS, 1, ir.KernelProgramKind.PERSISTENT, ctas_per_sm=2)
    assert persistent.resolve(sm_count=4, max_ctas=5, runtime_dims={"tokens": 64}) == (5, 1, 1)
    assert persistent.resolve(sm_count=4, max_ctas=5, runtime_dims={"tokens": 2}) == (2, 1, 1)


def test_dynamic_sharding_and_element_costs():
    tensor = ir.tensor_type("bfloat16", (TOKENS, 128))
    mesh = ir.Placement((2,), "x", "c")
    broadcast = ir.SBP.broadcast()
    for policy in (broadcast, ir.SBP.split_contiguous((0,), 32), ir.SBP.split_block_cyclic((0,), 8)):
        assert ir.is_distributable(tensor, (policy, broadcast), mesh)
    assert not ir.is_distributable(tensor, (ir.SBP.split_contiguous((0,)), broadcast), mesh)
    assert ir.is_distributable(ir.tensor_type("bfloat16", (64, 128)),
                                (ir.SBP.split_contiguous((0,)), broadcast), mesh)
    distributed = ir.DistributedType(tensor, (broadcast, broadcast), mesh)
    assert aggregate_active_elements(distributed) == 11 * 128 * 2
    assert max_chip_active_elements(distributed) == 11 * 128
    assert aggregate_active_elements(distributed, dim_bindings={"tokens": 7}) == 7 * 128 * 2
    assert max_chip_active_elements(distributed, dim_bindings={"tokens": 7}) == 7 * 128
    ragged = ir.DistributedType(tensor, (ir.SBP.split_contiguous((0,), 32), broadcast), mesh)
    assert aggregate_active_elements(ragged, dim_bindings={"tokens": 33}) == 33 * 128
    assert max_chip_active_elements(ragged, dim_bindings={"tokens": 33}) == 32 * 128
    derived = ir.DistributedType(ir.tensor_type("bfloat16", (TOKENS + 1, 128)), (broadcast, broadcast), mesh)
    assert max_chip_active_elements(derived) == 12 * 128
    assert max_chip_active_elements(derived, dim_bindings={"tokens": 7}) == 8 * 128
