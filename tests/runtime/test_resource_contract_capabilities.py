# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import pytest

from flagmega.errors import ArtifactError
from flagmega.runtime.core.module import ResourceContract, _resource_contract


@pytest.mark.parametrize(("target", "capacity"), [
    ("nvidia-sm120", 101376), ("nvidia-sm89", 101376), ("nvidia-sm90", 227328),
    ("iluvatar-bi-v150", 131072), ("amd-gfx1100", 65536), ("amd-gfx1201", 65536),
    ("unknown", 227328), ("", 227328), (None, 227328), ("amd-unknown", 227328),
])
def test_runtime_uses_registered_shared_memory_capacity(target, capacity):
    contract = _resource_contract({"num_warps": 4}, target)
    assert contract.shared_memory_capacity_bytes == capacity
    if target in (None, "", "unknown", "amd-unknown"):
        assert capacity == ResourceContract.shared_memory_capacity_bytes
    if target == "iluvatar-bi-v150":
        assert contract.warp_size == 64
        assert contract.spill_tolerance_bytes == 128
        assert not contract.cooperative_launch_admission
    if target and target.startswith("amd-"):
        assert not contract.forbid_spills
        assert not contract.reports_ptxas_resource_fields
        assert contract.registers_per_thread_limit == 256


@pytest.mark.parametrize("target", ["nvidia-sm120", "nvidia-sm89", "amd-gfx1100", "iluvatar-bi-v150"])
def test_diagnostic_resources_are_sm90_only(target):
    with pytest.raises(ArtifactError, match="require the NVIDIA SM90"):
        _resource_contract({"num_warps": 4}, target, diagnostic_resources=object())
