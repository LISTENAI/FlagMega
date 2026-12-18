# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The same legal candidates react to chip-wide resources."""

from tests.compiler_host import compiler_for_target

from dataclasses import replace

import pytest

from flagmega.codegen.triton.cost_model import CostContext, Workload, score_implementation
from flagmega.codegen.triton.programs.kernel_programs import greedy_sample_phase_geometry
from flagmega.compiler import Compiler
from flagmega.targets import H800_SXM_132SM, H20_SXM_78SM, RTX_5060TI_36SM, NvidiaSm90Target
from flagmega.codegen.triton.catalogs.attention.dsa_paged_attention import dsa_gqa_split_kv_geometry
from tests.passes.test_execution_domain_generalization import _projection

TOPOLOGIES = (RTX_5060TI_36SM, H20_SXM_78SM, H800_SXM_132SM)


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_l2_residency_changes_large_projection_cost(topology):
    compiler = compiler_for_target(NvidiaSm90Target(topology=topology))
    module = compiler.compile(_projection(4352, 2304), stop_after="propose-tir").module
    point = next(point for point in module.selection_points if point.id == "tir.projection")
    context = CostContext(module, compiler.target, module.node_map[point.owner], point.candidates)
    implementation = context.target.triton_implementation_model.implementation("tir.block_fp8.simt")
    work = Workload(40_000_000, 4, 0)
    actual = score_implementation(context, implementation, workload=work)
    no_reuse = replace(context, target=NvidiaSm90Target(topology=replace(topology, l2_cache_bytes=1)))
    streaming = score_implementation(no_reuse, implementation, workload=work)
    if topology is RTX_5060TI_36SM:
        assert actual == streaming
    else:
        assert actual < streaming


def test_topology_changes_tile_costs_and_attention_coverage():
    scores, argmax, attention = [], [], []
    for topology in TOPOLOGIES:
        compiler = compiler_for_target(NvidiaSm90Target(topology=topology))
        module = compiler.compile(_projection(2048, 4096, metadata={"execution_mesh": (1,)}),
                                  stop_after="propose-tir").module
        point = next(point for point in module.selection_points if point.id == "tir.projection")
        context = CostContext(module, compiler.target, module.node_map[point.owner], point.candidates)
        model = context.target.triton_implementation_model
        estimates = tuple(score_implementation(context, model.implementation(candidate.id))
                          for candidate in point.candidates
                          if candidate.parameters.get("iq4_schedule") == "pipelined_cs"
                          and candidate.parameters.get("iq4_exact_div") is True)
        assert estimates
        scores.append(tuple(cost / min(estimates) for cost in estimates))
        argmax.append(greedy_sample_phase_geometry(248320, 1024, 256, topology.sm_count)[0])
        attention.append(dsa_gqa_split_kv_geometry(
            num_query_heads=32, num_kv_heads=4, head_dim=128, topk_width=2048, sm_count=topology.sm_count,
        ).num_splits)
    assert len(set(scores)) == len(TOPOLOGIES)
    assert argmax == sorted(argmax) and argmax[0] < argmax[-1]
    assert attention == sorted(attention) and attention[0] < attention[-1]
