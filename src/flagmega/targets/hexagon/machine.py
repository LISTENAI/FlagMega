# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical machine policies shared by every Hexagon cDSP target.

The DSP is one participant: a 1x1 grid, no device mesh. Launch planning,
packaging, verification and the memory-space table are the ones the portable
GPU targets use; only the values that differ on a DSP are overridden here.
"""

from __future__ import annotations

from dataclasses import replace

from flagmega.contracts.tir_backend import default_tir_backend
from flagmega.dialects.ftt.rules.promote_packing import FttPackingPolicy
from flagmega.errors import IRVerificationError
from flagmega.ir import IRModule, Placement
from flagmega.passes.distributed.cost.operation_cost import DistributedOperationCostModel
from flagmega.passes.distributed.cost.reshard_cost import DistributedReshardCostModel
from flagmega.targets.core.selection import CapabilitySelectionPolicy
from flagmega.targets.ftt.options import FttTargetOptions
from flagmega.targets.hexagon.capability import HexagonCapability
from flagmega.targets.nvidia.launch import sm90_launch_parameters
from flagmega.targets.nvidia.memory import sm90_bufferization_options
from flagmega.targets.nvidia.package import sm90_codegen_package_plan
from flagmega.targets.nvidia.shared_layout import verify_shared_workspaces
from flagmega.targets.nvidia.verifier import verify_sm90_module
from flagmega.targets.nvidia.workspaces import attach_workspace_requirements

# `block_local_data` is shared DDR (a dmabuf) on the cDSP; VTCM is `shared`. First-fit
# allocates the exact peak, about 96 MiB for a 512-token chunk of a four-stream model.
_BLOCK_LOCAL_DATA_BYTES = 512 << 20
_PLANNED_STAGES = frozenset({
    "selected_tir", "canonicalized_tir", "microkernel_candidates", "selected_microkernels", "packaged_tir",
    "memory_placed_tir", "allocated_tir", "scheduled_tir", "synchronized_tir", "bufferized_tir",
})


def hexagon_implementation_model(capability: HexagonCapability):
    """The portable catalog restricted to what the C++ (FTT) backend renders here."""
    return default_tir_backend().catalog("hexagon", capability)


class HexagonPackingPolicy(FttPackingPolicy):
    """Dense projections keep their logical layout: no template reads a k-major
    layout packed for 128-byte vectors."""

    def candidate_points(self, module, **options):
        return tuple(
            replace(point, default_candidate="packing.logical")
            if module.node_map[point.owner].op in ("math.vectorized_matmul", "math.matmul", "nn.dense_matmul_glu")
            else point
            for point in super().candidate_points(module, **options)
        )


class HexagonMachine:
    """Physical services of one cDSP, parameterized by its capability."""

    codegen_platform = "hexagon"
    # The elementwise, norm and reduction kernels render the PLE graph; there is no fused PLE kernel.
    forms_parallel_ple = False

    def __init__(self, capability: HexagonCapability, *, implementation_model=None) -> None:
        self.capability = capability
        self.codegen_architecture = capability.arch
        self.name = capability.target_name
        self.policy_version = f"{capability.target_name}-machine/v1"
        if implementation_model is not None:
            verify_shared_workspaces(implementation_model)
        self._implementation_model = implementation_model

    def default_ftt_options(self) -> FttTargetOptions:
        vector = self.capability.hvx_vector_bytes
        return FttTargetOptions(placements=(Placement((1, 1), "yx", "bb"),), vector_lane_bytes=vector,
                                vector_max_axes=1, packing_vector_bytes=vector, packing_k_pack=2)

    def triton_implementation_model(self, supplied=None):
        if supplied is not None:
            return supplied
        if self._implementation_model is None:
            self._implementation_model = hexagon_implementation_model(self.capability)
        return self._implementation_model

    def bufferization_options(self):
        options = sm90_bufferization_options(self.capability)
        return replace(options, memory_spaces=tuple(
            replace(space, maximum_bytes=_BLOCK_LOCAL_DATA_BYTES) if space.name == "block_local_data" else space
            for space in options.memory_spaces))

    def distributed_reshard_cost_model(self):
        operation_cost = self.distributed_operation_cost_model()
        return DistributedReshardCostModel(
            grid_synchronization_cost=operation_cost.grid_synchronization_cycles,
            operation_cost_model=operation_cost,
        )

    def distributed_operation_cost_model(self):
        # With one participant no placement competes with another, so these only
        # order equivalent plans. They are not measured DSP throughputs.
        return DistributedOperationCostModel(
            block_local_read_bytes_per_cycle=1024,
            block_local_write_bytes_per_cycle=1024,
            block_local_latency_cycles=20,
            elementwise_elements_per_cycle=64,
            simt_fma_per_cycle=32,
            chip_global_read_bytes_per_cycle=1024,
            chip_global_write_bytes_per_cycle=1024,
            chip_global_latency_cycles=300,
            block_synchronization_cycles=25,
            grid_synchronization_cycles=2200,
            identity=f"{self.name}-target-op-cost/v1",
        )

    def selection_policy(self, options: FttTargetOptions):
        del options
        return CapabilitySelectionPolicy()

    def annotate_workspaces(self, node, candidates, module, *, mesh_hierarchy):
        return attach_workspace_requirements(node, candidates, module, mesh_hierarchy=mesh_hierarchy)

    def plan_launch(self, module, kernel_nodes) -> dict[str, object]:
        return sm90_launch_parameters(module, kernel_nodes)

    def plan_codegen_package(self, module, kernel_nodes, options: FttTargetOptions) -> dict[str, object]:
        return sm90_codegen_package_plan(module, kernel_nodes, self.capability, options)

    def verify(self, module: IRModule, *, target_name: str, target_backend: str, policy_version: str,
               target_options: FttTargetOptions, implementation_model) -> None:
        if module.stage in _PLANNED_STAGES:
            expected = {"target_backend": target_backend, "target_machine": self.name,
                        "target_machine_policy": self.policy_version}
            mismatches = {name: (value, module.metadata.get(name)) for name, value in expected.items()
                          if module.metadata.get(name) != value}
            if mismatches:
                raise IRVerificationError(
                    f"Hexagon backend/machine identity differs from the active target: {mismatches}.",
                    stage=module.stage)
        verify_sm90_module(module, self.capability, target_name=target_name, policy_version=policy_version,
                           target_options=target_options, implementation_model=implementation_model)


__all__ = ["HexagonMachine", "HexagonPackingPolicy", "hexagon_implementation_model"]
