# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical catalogs must bound shared transfer rings on each target."""

import pytest

from flagmega.targets import AmdGfx1100Target, AmdGfx1201Target, NvidiaSm89Target, NvidiaSm120Target
from flagmega.targets.portable_triton_implementations import portable_triton_implementation_model
from flagmega.targets.topology import bound_transfer_pipeline_to_shared_memory


@pytest.mark.parametrize("target_type", [NvidiaSm89Target, NvidiaSm120Target, AmdGfx1100Target, AmdGfx1201Target])
def test_shrinkable_transfer_rings_fit(target_type):
    machine = target_type().machine
    catalog = machine.triton_implementation_model()
    original = portable_triton_implementation_model()
    shrinkable = [
        impl for impl in original.implementations
        if impl.transfer_pipeline is not None
        and bound_transfer_pipeline_to_shared_memory(impl, machine.capability).transfer_pipeline.capacity
        < impl.transfer_pipeline.capacity
    ]
    assert shrinkable
    for before in shrinkable:
        after = catalog.implementation(before.id)
        assert after.transfer_pipeline.capacity < before.transfer_pipeline.capacity
        assert sum(s.maximum_nbytes for s in after.shared_workspaces) <= machine.capability.max_shared_memory_bytes


@pytest.mark.parametrize("target_type", [NvidiaSm89Target, NvidiaSm120Target, AmdGfx1100Target, AmdGfx1201Target])
def test_non_shrinkable_transfer_ring_is_infeasible(target_type):
    from math import inf

    from flagmega import ir
    from flagmega.codegen.triton.cost_model import CostContext, score_implementation, shared_memory_legal_candidates

    target = target_type()
    oversized = target.triton_implementation_model.implementation("tir.gdn_recurrent.state_smem_pipeline_k512_v32")
    assert oversized.transfer_pipeline.capacity == 2
    assert sum(workspace.maximum_nbytes for workspace in oversized.shared_workspaces) == 131072
    candidate = ir.Candidate(oversized.id, {}, {})
    fallback = ir.Candidate("tir.gdn_recurrent.persistent", {}, {})
    assert score_implementation(CostContext(None, target, None, (candidate,)), oversized) == inf
    assert shared_memory_legal_candidates(target, (candidate, fallback)) == (fallback,)
