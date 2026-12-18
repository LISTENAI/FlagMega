# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM90 selected-kernel workspace ABI policy."""

from flagmega.contracts.tir_backend import default_tir_backend
from flagmega.ir import Candidate, IRModule, Node


def attach_workspace_requirements(
    node: Node,
    candidates: tuple[Candidate, ...],
    module: IRModule,
    *,
    mesh_hierarchy: tuple[int, ...],
    topology=None,
) -> tuple[Candidate, ...]:
    return default_tir_backend().annotate_workspaces(
        node, candidates, module, mesh_hierarchy=mesh_hierarchy, topology=topology,
    )
