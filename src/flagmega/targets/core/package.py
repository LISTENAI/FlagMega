# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Model-independent Call graph package planning for selected TIR call graphs."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.abi.package.distributed_abi import kernel_execution_kind
from flagmega.abi.package.package_plan import PACKAGE_PLAN_SCHEMA
from flagmega.abi.programs.launch import target_kernel_programs
from flagmega.errors import IRVerificationError


def plan_call_graph_package(
    module,
    kernel_nodes,
    profile,
    capability,
) -> dict[str, object]:
    """Freeze the selected kernel-call closure without interpreting a model.

    Importers own model structure. The target owns implementation selection
    and launch resources. Code generation receives only selected
    ``PrimFunction`` calls, so package planning must never reconstruct a model
    from architecture names, graph node names, or weight roles.
    """

    if not kernel_nodes:
        raise IRVerificationError(
            "Call graph package planning requires at least one selected TIR call.",
            stage=module.stage,
        )

    calls: list[dict[str, object]] = []
    templates: list[dict[str, str]] = []
    seen_templates: set[tuple[str, str]] = set()
    for node in kernel_nodes:
        parameters = node.attrs.get("parameters")
        facts = node.attrs.get("facts", {})
        if not isinstance(parameters, Mapping) or not isinstance(facts, Mapping):
            raise IRVerificationError(
                f"Selected TIR call {node.id!r} has no implementation contract.",
                stage=module.stage,
                node_id=node.id,
            )
        family = str(parameters.get("family", ""))
        variant = str(parameters.get("variant", ""))
        if not family or not variant:
            raise IRVerificationError(
                f"Selected TIR call {node.id!r} has no family/variant identity.",
                stage=module.stage,
                node_id=node.id,
            )
        # ``lower_to_tir`` asks for a provisional plan before semantic
        # candidates are materialized as PrimFunctions. Later package stages
        # replace this empty value with the real callee symbol.
        callee = str(node.attrs.get("callee", ""))
        semantic_op = str(node.attrs.get("semantic_op", ""))
        calls.append({
            "call": node.id,
            "callee": callee,
            "semantic_op": semantic_op,
            "implementation": str(node.attrs.get("candidate", "")),
            "family": family,
            "variant": variant,
            "execution_kind": kernel_execution_kind(semantic_op, facts).value,
            "requires": tuple(str(value) for value in facts.get("requires", ())),
        })
        identity = (family, variant)
        if identity not in seen_templates:
            seen_templates.add(identity)
            templates.append({"kernel": family, "variant": variant})

    launch = module.metadata.get("launch_contract")
    if not isinstance(launch, Mapping):
        raise IRVerificationError(
            "Call graph package planning requires a target launch contract.",
            stage=module.stage,
        )
    grid_mesh = launch.get("grid_mesh")
    hierarchy: tuple[int, ...] = ()
    levels = ""
    if isinstance(grid_mesh, Mapping):
        raw_hierarchy = grid_mesh.get("hierarchy", ())
        if isinstance(raw_hierarchy, (tuple, list)):
            hierarchy = tuple(int(value) for value in raw_hierarchy)
        levels = str(grid_mesh.get("hierarchy_levels", ""))
    cooperative = bool(launch.get("cooperative_grid", False))
    if cooperative and (not hierarchy or any(value <= 0 for value in hierarchy)):
        raise IRVerificationError(
            "A cooperative package requires a positive physical mesh.",
            stage=module.stage,
        )
    if cooperative:
        if levels and len(levels) != len(hierarchy):
            raise IRVerificationError(
                "A cooperative package has mismatched grid-mesh levels.",
                stage=module.stage,
            )
        # Chip/node axes select the torchrun/FlagCX owner.  They are not
        # CUDA CTAs and must not be multiplied into the per-rank launch grid.
        # Only physical block axes participate in cooperative CUDA launch.
        grid_hierarchy = tuple(
            extent
            for extent, level in zip(hierarchy, levels, strict=True)
            if level == "b"
        ) if levels else hierarchy
        if not grid_hierarchy or any(value <= 0 for value in grid_hierarchy):
            raise IRVerificationError(
                "A cooperative package requires at least one physical block axis.",
                stage=module.stage,
            )
        owner_count = prod(grid_hierarchy, start=1)
    else:
        owner_count = 1
    num_warps = launch.get("num_warps")
    if isinstance(num_warps, bool) or not isinstance(num_warps, int) or num_warps <= 0:
        raise IRVerificationError(
            f"package launch has invalid num_warps {num_warps!r}.",
            stage=module.stage,
        )

    programs = target_kernel_programs(module, capability)
    return {
        "schema": PACKAGE_PLAN_SCHEMA,
        "kind": "tir_call_graph",
        "profile": profile,
        "calls": tuple(calls),
        "kernel_templates": tuple(templates),
        "launch": {
            "grid": (owner_count, 1, 1),
            "num_warps": num_warps,
            "cooperative_grid": cooperative,
            "mesh_hierarchy": hierarchy,
        },
        **({"programs": programs} if programs is not None else {}),
    }


__all__ = ["PACKAGE_PLAN_SCHEMA", "plan_call_graph_package"]
