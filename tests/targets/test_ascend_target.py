# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import pytest

from flagmega import targets
from flagmega.ir import Placement
from flagmega.optimize.generalization_gate import evaluate_generalization_gate


@pytest.mark.parametrize(("preset", "count", "grid"), [
    ("ASCEND_910C_24AIC", 24, (6, 4)),
    ("ASCEND_910B_24AIC", 24, (6, 4)),
    ("ASCEND_910B_20AIC", 20, (4, 4)),
])
def test_ascend_topology_rebinds_target(preset, count, grid):
    original = targets.get_target("ascend-910")
    profile = getattr(targets, preset)
    target = original.with_topology(profile.profile_id)
    assert isinstance(target, targets.Ascend910Target)
    assert (target.codegen_platform, target.codegen_architecture) == ("ascend", "c220")
    assert target.machine.topology == profile
    assert target.capability.cube_core_num == count
    assert target.capability.vector_core_num == 2 * count
    assert targets.Ascend910Capability.from_data(target.capability.to_data()) == target.capability
    assert not target.capability.features
    assert target.options.placements == (Placement(grid, "yx", "bb"),)
    assert target.machine.distributed_operation_cost_model().physical_sm_count == count
    assert target.tir_selection_policy.workspace_annotator == target.machine.annotate_workspaces
    explicit = Placement((1,), "x", "b")
    assert target.with_placement(explicit).with_topology(original.machine.topology).options.placements == (explicit,)


def test_detect_ascend_topology(monkeypatch):
    import torch

    props = SimpleNamespace(major=None, minor=None, cube_core_num=24, vector_core_num=48,
                            L2_cache_size=201_326_592, name="Ascend910_9382")
    monkeypatch.setattr(torch, "npu", SimpleNamespace(
        is_available=lambda: True, get_device_properties=lambda device: props,
    ), raising=False)
    profile = targets.detect_device_topology(expected_platform="ascend")
    assert profile == targets.ASCEND_910C_24AIC
    assert (profile.l2_cache_bytes, profile.dram_bandwidth_gbps, profile.clock_mhz) == (
        201_326_592, 1555.0, 1600,
    )


def test_generalization_gate_compiles_ascend_topologies():
    result = evaluate_generalization_gate(Path(__file__).resolve().parents[2])
    assert result["ok"], result
    cases = [case for case in result["heterogeneous_compile"]["cases"] if case["target"] == "ascend-910"]
    assert len(cases) == 4
    assert {case["topology"] for case in cases} == {"ascend-910c-24aic", "ascend-910b-20aic"}
    assert all(case["ok"] and case["stage"] == "packaged_tir" for case in cases)
