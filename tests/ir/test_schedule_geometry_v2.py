# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

import pytest

from flagmega.errors import IRSchemaError
from flagmega.ir import KernelProgramKind, LaunchGeometry, TaskLaunchRecipe
from flagmega.targets.nvidia.sm120.target import Sm120Capability


def test_schedule_geometry_and_staged_mapping_round_trip():
    from flagmega import SCHEDULE_GEOMETRY_SCHEMA, STAGED_TASK_LAUNCH_SCHEMA, ScheduleGeometry, StagedTaskLaunchRecipe

    recipe = StagedTaskLaunchRecipe(
        512, 16, KernelProgramKind.PERSISTENT, 64, 2, tile_k=256, split_factor=4,
        consumer_warps=8, producer_warps=4, producer_registers=32, register_budget=64,
        transport_kind="tma", stage_capacity=3, stage_bytes=1024, prefetch_window=2,
    )
    assert recipe.to_data()["schema"] == STAGED_TASK_LAUNCH_SCHEMA
    assert TaskLaunchRecipe.from_data(recipe.to_data()) == recipe
    assert recipe.resolve(sm_count=12) == (24, 1, 1)
    geometry = ScheduleGeometry(
        task_mapping=recipe.to_data(), tile_n=16, tile_k=256, split_factor=4,
        consumer_warps=8, producer_warps=4, producer_registers=32,
        transport_kind="tma", stage_capacity=3, prefetch_window=2,
    )
    assert isinstance(geometry, LaunchGeometry)
    assert geometry.to_data()["schema"] == SCHEDULE_GEOMETRY_SCHEMA
    assert LaunchGeometry.from_data(geometry.to_data()) == geometry
    assert ScheduleGeometry.from_data(geometry.to_data()) == geometry
    assert hash(geometry) == hash(LaunchGeometry.from_data(geometry.to_data()))
    assert geometry.variant == (
        "ctas-64-tile-n-16-tile-k-256-split-4-cwarps-8-pwarps-4-pregs-32-transport-tma-stages-3-prefetch-2"
    )
    assert LaunchGeometry(task_mapping=recipe).to_data()["schema"] == SCHEDULE_GEOMETRY_SCHEMA


def test_v1_schedule_geometry_compatibility():
    from flagmega import ScheduleGeometry

    payload = {
        "schema": "flagmega.launch-geometry/v1", "num_warps": 4, "maxnreg": None,
        "task_mapping": None, "base_candidate": None,
    }
    assert LaunchGeometry(num_warps=4).to_data() == payload
    assert ScheduleGeometry.from_data(payload).to_data() == payload
    assert ScheduleGeometry(num_warps=4).to_data()["schema"] == "flagmega.launch-geometry/v2"


def test_v2_rejects_experiment_task_recipes():
    from flagmega import ScheduleGeometry
    from flagmega.abi.formats.iq4_xs_q8_1.launch_recipes import PersistentRowLaunchRecipe

    recipe = PersistentRowLaunchRecipe(17408, 1, KernelProgramKind.PERSISTENT, 36, 1)
    with pytest.raises(IRSchemaError, match="base independent-task mapping"):
        ScheduleGeometry(task_mapping=recipe, tile_n=1)
    with pytest.raises(IRSchemaError, match="base independent-task mapping"):
        ScheduleGeometry(task_mapping=recipe.to_data(), tile_n=1)


def test_retired_prefetch_recipe_is_rejected():
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

    with pytest.raises(IRSchemaError, match="unsupported independent-task launch recipe"):
        TaskLaunchRecipe.from_data({"schema": "flagmega.r038-global-prefetch-row/v1"})


def test_stage_resource_validation():
    from flagmega import ScheduleGeometry, StagedTaskLaunchRecipe

    capability = Sm120Capability()
    recipe = StagedTaskLaunchRecipe(
        512, 16, KernelProgramKind.PERSISTENT, 64, 2, consumer_warps=8, producer_warps=4,
        register_budget=64, producer_registers=32, transport_kind="cp_async", stage_capacity=3, stage_bytes=1024,
    )
    recipe.validate_against_capability(capability)
    ScheduleGeometry(task_mapping=recipe).validate_resources(capability)
    with pytest.raises(IRSchemaError, match="register"):
        replace(recipe, register_budget=192).validate_against_capability(capability)
    with pytest.raises(IRSchemaError, match="threads"):
        replace(recipe, consumer_warps=32).validate_against_capability(capability)
    with pytest.raises(IRSchemaError, match="shared memory"):
        replace(recipe, stage_bytes=40000).validate_against_capability(capability)
    with pytest.raises(IRSchemaError, match="stage_capacity"):
        replace(recipe, stage_capacity=1)
    with pytest.raises(IRSchemaError, match="register"):
        ScheduleGeometry(task_mapping=recipe, maxnreg=192).validate_resources(capability)
