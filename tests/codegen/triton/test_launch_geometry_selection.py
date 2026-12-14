# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Per-kernel launch geometry selection over a fixed data distribution."""

from dataclasses import replace

import pytest

from flagmega import ir as fm
from flagmega.codegen.triton.programs.execution_programs import plan_execution_programs, selected_task_recipe
from flagmega.codegen.triton.programs.kernel_dispatch import selected_kernel_nodes
from flagmega.codegen.triton.selection import TritonTirSelectionPolicy
from flagmega.errors import IRSchemaError, IRVerificationError
from flagmega.ir.launch_recipe import TASK_LAUNCH_SCHEMA
from flagmega.selection import apply_plan, override_plan
from flagmega.targets import NvidiaSm90Target


def _block_fp8_module() -> fm.IRModule:
    builder = fm.IRBuilder(dialect="high_level", stage="distributed")
    activation = fm.tensor_type("bfloat16", (1, 128))
    weight = fm.tensor_type("float8_e4m3fn", (128, 128))
    scale = fm.tensor_type("float32", (1, 1))
    lhs = builder.var("lhs", activation, id="lhs")
    rhs = builder.weight("rhs", weight, source="weights", key="rhs", id="rhs")
    rhs_scale = builder.weight("rhs_scale", scale, source="weights", key="rhs_scale", id="rhs_scale")
    result = builder.call(
        "math.block_scaled_matmul",
        (lhs, rhs, rhs_scale),
        activation,
        id="result",
        attrs={"weight_block_n": 128, "weight_block_k": 128},
    )
    builder.function("main", (lhs, ), (result, ))
    return builder.build(entry="main")


def _dynamic_block_fp8_module() -> fm.IRModule:
    module = _block_fp8_module()
    return replace(
        module,
        nodes=tuple(
            replace(node, metadata={**node.metadata, "execution_mesh": fm.ExecutionMesh.dynamic()})
            if node.id == "result" else node
            for node in module.nodes),
    )


def _target(hook=None) -> NvidiaSm90Target:
    target = NvidiaSm90Target(
        tir_selection_policy=TritonTirSelectionPolicy(
            lambda node, candidates, module, *, mesh_hierarchy: candidates))
    if hook is not None:
        target.launch_geometry_candidates = hook
    return target


def _point(module, point_id):
    return next(point for point in module.selection_points if point.id == point_id)


def _kernel(module, node_id):
    return next(node for node in selected_kernel_nodes(module) if node.id == node_id)


def _annotate_candidate_parameters(module, point_id, candidate_id, parameters):
    points = []
    for point in module.selection_points:
        if point.id != point_id:
            points.append(point)
            continue
        points.append(
            replace(
                point,
                candidates=tuple(
                    replace(candidate, parameters={
                        **candidate.parameters,
                        **parameters
                    }) if candidate.id == candidate_id else candidate
                    for candidate in point.candidates),
            ))
    return replace(module, selection_points=tuple(points))


def _author_launch_point(module, node_id, candidate_id, geometry):
    point = fm.SelectionPoint(
        f"launch.{node_id}",
        "launch",
        (
            fm.Candidate("default", {}, {"owner": "implementation"}),
            fm.Candidate(candidate_id, {"geometry": geometry.to_data()}, {"owner": "authored"}),
        ),
        "default",
        owner=node_id,
    )
    return replace(module, selection_points=(*module.selection_points, point))


TASK_MAPPING = {
    "schema": TASK_LAUNCH_SCHEMA,
    "work_size": 1024,
    "tile_size": 1,
    "program_kind": "persistent",
    "max_ctas": 64,
    "ctas_per_sm": 2,
}

COMPACT_TASK_MAPPING = {
    "schema": TASK_LAUNCH_SCHEMA,
    "program_kind": "persistent",
    "max_ctas": 64,
    "ctas_per_sm": 2,
}

COMPACT_SCHEDULE = {
    "contract": {
        "kind": "scalar"
    },
    "lowering": "test",
    "physical": {
        "elements_per_program": 1
    },
}


def test_launch_geometry_round_trips_and_names_its_variant():
    geometry = fm.LaunchGeometry(num_warps=8, maxnreg=64, base_candidate="tir.x")

    assert fm.LaunchGeometry.from_data(geometry.to_data()) == geometry
    assert geometry.variant == "warps-8-maxnreg-64"
    assert geometry.candidate_id("tir.x") == "tir.x.warps-8-maxnreg-64"


def test_task_mapping_geometry_round_trips():
    geometry = fm.LaunchGeometry(task_mapping=TASK_MAPPING, base_candidate="tir.x")

    assert fm.LaunchGeometry.from_data(geometry.to_data()) == geometry
    assert geometry.variant == "ctas-64"


def test_compact_task_mapping_geometry_round_trips():
    geometry = fm.LaunchGeometry(task_mapping=COMPACT_TASK_MAPPING, base_candidate="tir.x")

    assert fm.LaunchGeometry.from_data(geometry.to_data()) == geometry
    assert geometry.variant == "ctas-64"


@pytest.mark.parametrize(
    "values",
    (
        {},
        {
            "num_warps": 3
        },
        {
            "num_warps": True
        },
        {
            "maxnreg": 12
        },
        {
            "maxnreg": 264
        },
        {
            "maxnreg": 64.0
        },
        {
            "task_mapping": {
                **TASK_MAPPING, "max_ctas": None
            }
        },
        {
            "task_mapping": {
                **COMPACT_TASK_MAPPING, "max_ctas": None
            }
        },
        {
            "task_mapping": {
                **COMPACT_TASK_MAPPING, "program_kind": "ordinary"
            }
        },
        {
            "base_candidate": ""
        },
    ),
)
def test_launch_geometry_rejects_invalid_values(values):
    with pytest.raises(IRSchemaError):
        fm.LaunchGeometry(**values)


def test_target_variants_create_a_launch_selection_point():
    target = _target(lambda module, node, candidates, default: (
        fm.LaunchGeometry(num_warps=8, base_candidate=default), ))

    module = target.propose_tir(_block_fp8_module())

    tir_point = _point(module, "tir.result")
    launch_point = _point(module, "launch.result")
    assert launch_point.kind == "launch"
    assert launch_point.owner == "result"
    assert launch_point.default_candidate == "default"
    assert [candidate.id for candidate in launch_point.candidates] == [
        "default", f"{tir_point.default_candidate}.warps-8"
    ]
    assert module.selection_map["launch.result"].candidate_id == "default"


def test_a_target_without_variants_creates_no_launch_point():
    module = _target().propose_tir(_block_fp8_module())

    assert not [point for point in module.selection_points if point.kind == "launch"]


def test_default_launch_selection_does_not_change_lowered_kernel_metadata():
    target = _target(lambda module, node, candidates, default: (
        fm.LaunchGeometry(num_warps=8, base_candidate=default), ))

    lowered = target.lower_to_tir(target.propose_tir(_block_fp8_module()))

    assert "kernel_num_warps" not in _kernel(lowered, "result").metadata
    assert "kernel_maxnreg" not in _kernel(lowered, "result").metadata


def test_selected_warps_geometry_sets_the_kernel_num_warps_override():
    target = _target(lambda module, node, candidates, default: (
        fm.LaunchGeometry(num_warps=8, base_candidate=default), ))
    proposed = target.propose_tir(_block_fp8_module())
    launch_point = _point(proposed, "launch.result")
    selected = apply_plan(
        proposed,
        override_plan(proposed, (("launch.result", launch_point.candidates[1].id), )),
    )

    lowered = target.lower_to_tir(selected)

    assert _kernel(lowered, "result").metadata["kernel_num_warps"] == 8


def test_selected_maxnreg_geometry_sets_the_kernel_register_cap():
    target = _target(lambda module, node, candidates, default: (
        fm.LaunchGeometry(maxnreg=64, base_candidate=default), ))
    proposed = target.propose_tir(_block_fp8_module())
    launch_point = _point(proposed, "launch.result")
    selected = apply_plan(
        proposed,
        override_plan(proposed, (("launch.result", launch_point.candidates[1].id), )),
    )

    lowered = target.lower_to_tir(selected)

    assert _kernel(lowered, "result").metadata["kernel_maxnreg"] == 64


def test_geometry_bound_to_another_tir_candidate_is_rejected():
    target = _target(lambda module, node, candidates, default: (
        fm.LaunchGeometry(num_warps=8, base_candidate="some.other.candidate"), ))
    proposed = target.propose_tir(_block_fp8_module())
    launch_point = _point(proposed, "launch.result")
    selected = apply_plan(
        proposed,
        override_plan(proposed, (("launch.result", launch_point.candidates[1].id), )),
    )

    with pytest.raises(IRVerificationError, match="proposed for candidate"):
        target.lower_to_tir(selected)


def test_geometry_conflicting_with_existing_kernel_metadata_is_rejected():
    target = _target(lambda module, node, candidates, default: (
        fm.LaunchGeometry(num_warps=8, base_candidate=default), ))
    module = _block_fp8_module()
    module = replace(
        module,
        nodes=tuple(
            replace(node, metadata={**node.metadata, "kernel_num_warps": 4})
            if node.id == "result" else node for node in module.nodes),
    )
    proposed = target.propose_tir(module)
    launch_point = _point(proposed, "launch.result")
    selected = apply_plan(
        proposed,
        override_plan(proposed, (("launch.result", launch_point.candidates[1].id), )),
    )

    with pytest.raises(IRVerificationError, match="conflict"):
        target.lower_to_tir(selected)


def test_generic_hook_offers_only_legal_warp_counts_and_register_caps():
    target = _target()
    module = _block_fp8_module()
    candidate = fm.Candidate(
        "tir.x",
        {"compute_num_warps": 8},
        {"launch_geometry": {
            "num_warps": (4, 8, 16),
            "maxnreg": (64, )
        }},
    )

    variants = target.launch_geometry_candidates(module, module.node_map["result"], (candidate, ), "tir.x")

    assert [(value.num_warps, value.maxnreg) for value in variants] == [
        (8, None),
        (16, None),
        (None, 64),
    ]


def test_generic_hook_offers_smaller_cta_caps_under_a_dynamic_mesh():
    target = _target()
    module = _dynamic_block_fp8_module()
    candidate = fm.Candidate("tir.x", {"task_mapping": TASK_MAPPING}, {})

    variants = target.launch_geometry_candidates(module, module.node_map["result"], (candidate, ), "tir.x")

    assert [value.task_mapping["max_ctas"] for value in variants] == [32, 16, 8, 4, 1024]


def test_generic_hook_offers_caps_for_a_compact_task_mapping():
    target = _target()
    module = _dynamic_block_fp8_module()
    candidate = fm.Candidate(
        "tir.x",
        {"task_mapping": COMPACT_TASK_MAPPING, "vector_schedule": COMPACT_SCHEDULE},
        {},
    )

    variants = target.launch_geometry_candidates(module, module.node_map["result"], (candidate, ), "tir.x")

    assert [dict(value.task_mapping) for value in variants] == [
        {**COMPACT_TASK_MAPPING, "max_ctas": cap} for cap in (32, 16, 8, 4, 128)
    ]


def test_generic_hook_ignores_task_mappings_outside_a_dynamic_mesh():
    target = _target()
    module = _block_fp8_module()
    candidate = fm.Candidate("tir.x", {"task_mapping": TASK_MAPPING}, {})

    assert target.launch_geometry_candidates(module, module.node_map["result"], (candidate, ), "tir.x") == ()


def test_selected_cta_cap_geometry_changes_the_launch_recipe():
    target = _target(lambda module, node, candidates, default: (
        fm.LaunchGeometry(
            task_mapping={
                **TASK_MAPPING, "max_ctas": 32
            },
            base_candidate=default,
        ), ))
    module = _dynamic_block_fp8_module()
    proposed = target.propose_tir(module)
    tir_point = _point(proposed, "tir.result")
    proposed = _annotate_candidate_parameters(proposed, "tir.result", tir_point.default_candidate,
                                              {"task_mapping": TASK_MAPPING})
    launch_point = _point(proposed, "launch.result")
    selected = apply_plan(
        proposed,
        override_plan(proposed, (("launch.result", launch_point.candidates[1].id), )),
    )

    lowered = target.lower_to_tir(selected)

    recipe = selected_task_recipe(_kernel(lowered, "result"))
    assert recipe is not None
    assert recipe.grid_upper_bound == (32, 1, 1)


def test_selected_cta_cap_reaches_the_execution_program_grid():
    target = _target(lambda module, node, candidates, default: (
        fm.LaunchGeometry(
            task_mapping={
                **TASK_MAPPING, "max_ctas": 32
            },
            base_candidate=default,
        ), ))
    base = _dynamic_block_fp8_module()
    module = replace(
        base,
        metadata={
            **base.metadata,
            "auto_distribution": {
                "placement": fm.Placement((8, 16), "yx", "bb").to_data()
            },
        },
    )
    proposed = target.propose_tir(module)
    tir_point = _point(proposed, "tir.result")
    proposed = _annotate_candidate_parameters(proposed, "tir.result", tir_point.default_candidate,
                                              {"task_mapping": TASK_MAPPING})
    launch_point = _point(proposed, "launch.result")
    selected = apply_plan(
        proposed,
        override_plan(proposed, (("launch.result", launch_point.candidates[1].id), )),
    )

    lowered = target.lower_to_tir(selected)
    planned = plan_execution_programs(lowered, target, selected_kernel_nodes(lowered))

    programs = planned.metadata["kernel_program_partition"]
    assert [tuple(program["grid"]) for program in programs] == [(32, 1, 1)]


def test_selected_compact_cta_cap_keeps_the_compact_mapping():
    target = _target(lambda module, node, candidates, default: (
        fm.LaunchGeometry(
            task_mapping={
                **COMPACT_TASK_MAPPING, "max_ctas": 32
            },
            base_candidate=default,
        ), ))
    proposed = target.propose_tir(_dynamic_block_fp8_module())
    tir_point = _point(proposed, "tir.result")
    proposed = _annotate_candidate_parameters(
        proposed, "tir.result", tir_point.default_candidate, {
            "task_mapping": COMPACT_TASK_MAPPING,
            "vector_schedule": COMPACT_SCHEDULE,
        })
    launch_point = _point(proposed, "launch.result")
    selected = apply_plan(
        proposed,
        override_plan(proposed, (("launch.result", launch_point.candidates[1].id), )),
    )

    lowered = target.lower_to_tir(selected)

    kernel = _kernel(lowered, "result")
    assert kernel.attrs["parameters"]["task_mapping"] == {
        **COMPACT_TASK_MAPPING, "max_ctas": 32
    }
    recipe = selected_task_recipe(kernel)
    assert recipe is not None
    assert recipe.grid_upper_bound == (32, 1, 1)


def test_default_launch_selection_keeps_the_original_task_mapping():
    target = _target(lambda module, node, candidates, default: (
        fm.LaunchGeometry(
            task_mapping={
                **TASK_MAPPING, "max_ctas": 32
            },
            base_candidate=default,
        ), ))
    proposed = target.propose_tir(_dynamic_block_fp8_module())
    tir_point = _point(proposed, "tir.result")
    proposed = _annotate_candidate_parameters(proposed, "tir.result", tir_point.default_candidate,
                                              {"task_mapping": TASK_MAPPING})

    lowered = target.lower_to_tir(proposed)

    recipe = selected_task_recipe(_kernel(lowered, "result"))
    assert recipe is not None
    assert recipe.grid_upper_bound == (64, 1, 1)


def test_selected_launch_geometry_does_not_change_data_ownership():
    target = _target(lambda module, node, candidates, default: (
        fm.LaunchGeometry(num_warps=8, base_candidate=default), ))
    base = _dynamic_block_fp8_module()
    module = replace(
        base,
        metadata={
            **base.metadata,
            "auto_distribution": {
                "placement": fm.Placement((8, 16), "yx", "bb").to_data()
            },
        },
    )
    proposed = target.propose_tir(module)
    launch_point = _point(proposed, "launch.result")
    selected = apply_plan(
        proposed,
        override_plan(proposed, (("launch.result", launch_point.candidates[1].id), )),
    )

    default_lowered = target.lower_to_tir(proposed)
    selected_lowered = target.lower_to_tir(selected)

    assert (selected_lowered.metadata["tir_distribution"]
            == default_lowered.metadata["tir_distribution"])
    assert (_kernel(selected_lowered, "result").attrs["parameters"]["distribution"]
            == _kernel(default_lowered, "result").attrs["parameters"]["distribution"])


def test_an_authored_geometry_is_selected_and_applied():
    target = _target()
    proposed = target.propose_tir(_block_fp8_module())
    tir_point = _point(proposed, "tir.result")
    proposed = _annotate_candidate_parameters(
        proposed, "tir.result", tir_point.default_candidate, {"compute_num_warps": 8})
    geometry = fm.LaunchGeometry(num_warps=16, base_candidate=tir_point.default_candidate)
    proposed = _author_launch_point(proposed, "result", "authored.warps-16", geometry)

    selected = apply_plan(
        proposed, override_plan(proposed, (("launch.result", "authored.warps-16"), )))

    lowered = target.lower_to_tir(selected)

    assert _kernel(lowered, "result").metadata["kernel_num_warps"] == 16


def test_an_authored_warp_count_below_the_candidate_minimum_is_rejected():
    target = _target()
    proposed = target.propose_tir(_block_fp8_module())
    tir_point = _point(proposed, "tir.result")
    proposed = _annotate_candidate_parameters(
        proposed, "tir.result", tir_point.default_candidate, {"compute_num_warps": 8})
    geometry = fm.LaunchGeometry(num_warps=4, base_candidate=tir_point.default_candidate)
    proposed = _author_launch_point(proposed, "result", "authored.warps-4", geometry)

    selected = apply_plan(
        proposed, override_plan(proposed, (("launch.result", "authored.warps-4"), )))

    with pytest.raises(IRVerificationError, match="below the 8 required"):
        target.lower_to_tir(selected)
