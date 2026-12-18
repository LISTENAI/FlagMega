# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Constrain a selected transfer pipeline to a shared-memory budget."""

from dataclasses import replace

from flagmega.ir import DimConst


def bound_transfer_pipeline_to_shared_memory(
    implementation, capability,
):
    """Reduce resizable rings to the deepest pipeline that can fit in shared memory."""
    pipeline = implementation.transfer_pipeline
    workspaces = implementation.shared_workspaces
    if pipeline is None or pipeline.capacity is None or pipeline.capacity < 3 or not workspaces:
        return implementation
    budget = capability.max_shared_memory_bytes
    total_bytes = sum(workspace.maximum_nbytes for workspace in workspaces)
    if total_bytes <= budget:
        return implementation

    capacity = pipeline.capacity
    is_ring = tuple(bool(workspace.type.shape and workspace.type.shape[0] == DimConst(capacity))
                    for workspace in workspaces)
    ring_bytes = sum(workspace.maximum_nbytes for workspace, ring in zip(workspaces, is_ring, strict=False) if ring)
    if not ring_bytes:
        return implementation
    fixed_bytes = total_bytes - ring_bytes
    stage_bytes = ring_bytes // capacity
    depth = min(capacity - 1, (budget - fixed_bytes) // stage_bytes)
    logical_stages = implementation.parameters.get("num_stages")
    if (type(logical_stages) is int and 0 < logical_stages < capacity
            and capacity == 1 << (logical_stages - 1).bit_length() and depth >= 2):
        # Keep the storage alignment of catalogs that pad their logical ring
        # depth to a power of two.
        depth = 1 << (depth.bit_length() - 1)
    if depth < 2:
        # Keep the original resource contract for the target's legality checks.
        return implementation

    resized = tuple(
        replace(workspace, type=replace(workspace.type, shape=(DimConst(depth), *workspace.type.shape[1:])))
        if ring else workspace
        for workspace, ring in zip(workspaces, is_ring, strict=False)
    )
    parameters = dict(implementation.parameters)
    if "num_stages" in parameters or implementation.family == "dense_matmul":
        parameters["num_stages"] = depth
    return replace(implementation, parameters=parameters, shared_workspaces=resized,
                   transfer_pipeline=replace(pipeline, capacity=depth))
