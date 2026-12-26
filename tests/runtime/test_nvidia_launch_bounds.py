# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Assembler occupancy assumptions must agree with the residency contract."""

import pytest

from flagmega.errors import ArtifactError
from flagmega.runtime.hal.nvidia.launch import compilation_options
from flagmega.runtime.hal.nvidia.residency import apply_program_compile_options
from flagmega.runtime.core.prepared import ResourceContract


@pytest.mark.parametrize("warps,blocks", [(4, 1), (8, 1), (4, 2), (4, 4)])
def test_compilation_uses_contract_launch_bounds(warps, blocks):
    contract = ResourceContract(compute_num_warps=warps, resident_blocks_per_sm=blocks)
    options = compilation_options(contract)
    assert options["num_warps"] == warps
    assert options["ptx_options"] == f"--minnctapersm={blocks}"
    assert contract.forbid_spills


@pytest.mark.parametrize("target", ["nvidia-sm90", "iluvatar-bi-v150", "amd-gfx1100"])
def test_strict_numerical_contract_preserves_separate_rounding(target):
    contract = ResourceContract(compute_num_warps=4, resident_blocks_per_sm=1)
    strict = compilation_options(contract, target, floating_point_contract="strict")
    assert strict["enable_fp_fusion"] is False
    assert "enable_fp_fusion" not in compilation_options(contract, target)


@pytest.mark.parametrize("declared", [
    {"enable_fp_fusion": False},
    {"num_stages": 1},
    {"num_stages": 2, "enable_fp_fusion": True},
])
def test_checked_program_compile_options_accept_simple_options(declared):
    options = {"num_warps": 4}
    apply_program_compile_options(None, {"compile_options": declared}, "nvidia-sm120", options)
    assert options == {"num_warps": 4, **declared}


@pytest.mark.parametrize("declared", [
    {},
    {"enable_fp_fusion": False, "unknown": 1},
    {"enable_fp_fusion": 0},
    {"num_stages": True},
    {"num_stages": 0},
    {"num_stages": 1, "enable_fp_fusion": "false"},
])
def test_checked_program_compile_options_reject_invalid_simple_options(declared):
    with pytest.raises(ArtifactError, match="Invalid checked program compile options"):
        apply_program_compile_options(None, {"compile_options": declared}, "nvidia-sm120", {})
