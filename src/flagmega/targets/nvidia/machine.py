# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA SM90 physical target-machine profile.

This module contains machine choices only.  It does not register graph rewrite,
packing, vectorization, or distribution rules.
"""

from __future__ import annotations

from dataclasses import replace

from flagmega.contracts.tir_backend import default_tir_backend
from flagmega.errors import IRVerificationError
from flagmega.ir import IRModule
from flagmega.passes.distributed.cost.reshard_cost import DistributedReshardCostModel
from flagmega.targets.core.selection import CapabilitySelectionPolicy
from flagmega.targets.core.topology import (
    H800_SXM_132SM,
    RTX_4090_128SM,
    DeviceTopologyProfile,
    bound_transfer_pipeline_to_shared_memory,
    cost_model_from_topology,
    default_cooperative_placement,
    resolve_device_topology,
)
from flagmega.targets.ftt.options import FttTargetOptions
from flagmega.targets.nvidia.capability import Sm89Capability, Sm90Capability
from flagmega.targets.nvidia.launch import sm90_launch_parameters
from flagmega.targets.nvidia.memory import sm90_bufferization_options
from flagmega.targets.nvidia.package import sm90_codegen_package_plan
from flagmega.targets.nvidia.shared_layout import verify_shared_workspaces
from flagmega.targets.nvidia.verifier import verify_sm90_module
from flagmega.targets.nvidia.workspaces import attach_workspace_requirements


class NvidiaSm90Machine:
    """Physical services for an SM90 device, independent of FTT graph rules."""

    name = "nvidia-sm90"
    policy_version = "nvidia-sm90-machine/v4"
    codegen_platform = "nvidia"
    codegen_architecture = "sm90"
    forms_interleaved_projection = True

    def __init__(
        self,
        capability: Sm90Capability | None = None,
        *,
        topology: DeviceTopologyProfile | str | None = None,
        implementation_model=None,
    ) -> None:
        self.capability = capability or Sm90Capability()
        self.topology = resolve_device_topology(topology, default=H800_SXM_132SM, expected_platform="nvidia")
        if implementation_model is not None:
            verify_shared_workspaces(implementation_model)
        self._implementation_model = implementation_model

    def default_ftt_options(self) -> FttTargetOptions:
        # These are an editable backend configuration selected for this
        # machine profile, not constants embedded in any rule implementation.
        return FttTargetOptions(
            placements=(default_cooperative_placement(self.topology),),
            vector_lane_bytes=16,
            vector_max_axes=1,
            packing_vector_bytes=16,
            packing_k_pack=2,
        )

    def triton_implementation_model(self, supplied=None):
        return supplied or self._implementation_model or default_tir_backend().catalog(
            "nvidia-sm90",
            hopper_decode=self.codegen_architecture == "sm90"
        )

    def bufferization_options(self):
        return sm90_bufferization_options(self.capability)

    def memory_synchronization_protocol(self, module):
        from collections.abc import Mapping

        from flagmega.ir.bufferization.synchronization_protocol import MemorySynchronizationProtocol
        # Derived machines such as COREX own a different lowering protocol.
        if self.codegen_platform != "nvidia":
            return None
        package = module.metadata.get("codegen_package_plan")
        if not isinstance(package, Mapping) or not isinstance(package.get("launch"), Mapping):
            return None
        cooperative = bool(package["launch"].get("cooperative_grid", False))
        # Matches TLE lowerGridBarrier's CTA arrival/acquire pair; a local
        # entry uses _common.stage_barrier's one debug_barrier instead.
        return MemorySynchronizationProtocol(
            "nvidia-sm90/tle-cooperative-grid/v1" if cooperative else "nvidia-sm90/local-entry/v1",
            2 if cooperative else 1,
        )

    def distributed_reshard_cost_model(self):
        operation_cost = self.distributed_operation_cost_model()
        return DistributedReshardCostModel(
            grid_synchronization_cost=operation_cost.grid_synchronization_cycles,
            operation_cost_model=operation_cost,
        )

    def distributed_operation_cost_model(self):
        return cost_model_from_topology(self.topology)

    def selection_policy(self, options: FttTargetOptions):
        del options
        return CapabilitySelectionPolicy()

    def annotate_workspaces(self, node, candidates, module, *, mesh_hierarchy):
        return attach_workspace_requirements(
            node,
            candidates,
            module,
            mesh_hierarchy=mesh_hierarchy,
            topology=getattr(self, "topology", None),
        )

    def plan_launch(self, module, kernel_nodes) -> dict[str, object]:
        return sm90_launch_parameters(module, kernel_nodes)

    def plan_codegen_package(
        self,
        module,
        kernel_nodes,
        options: FttTargetOptions,
    ) -> dict[str, object]:
        return sm90_codegen_package_plan(
            module,
            kernel_nodes,
            self.capability,
            options,
        )

    def verify(
        self,
        module: IRModule,
        *,
        target_name: str,
        target_backend: str,
        policy_version: str,
        target_options: FttTargetOptions,
        implementation_model,
    ) -> None:
        if module.stage in {
            "selected_tir",
            "canonicalized_tir",
            "microkernel_candidates",
            "selected_microkernels",
            "packaged_tir",
            "memory_placed_tir",
            "allocated_tir",
            "scheduled_tir",
            "synchronized_tir",
            "bufferized_tir",
        }:
            expected = {
                "target_backend": target_backend,
                "target_machine": self.name,
                "target_machine_policy": self.policy_version,
            }
            mismatches = {
                name: (value, module.metadata.get(name))
                for name, value in expected.items()
                if module.metadata.get(name) != value
            }
            if mismatches:
                raise IRVerificationError(
                    f"SM90 backend/machine identity differs from the active target: {mismatches}.",
                    stage=module.stage,
                )
        verify_sm90_module(
            module,
            self.capability,
            target_name=target_name,
            policy_version=policy_version,
            target_options=target_options,
            implementation_model=implementation_model,
        )


class NvidiaSm89Machine(NvidiaSm90Machine):
    """Ada (sm_89) physical services -- reuses every SM90 graph service with an
    Ada capability (no TMA/wgmma), so selection picks portable GEMV kernels."""

    name = "nvidia-sm89"
    policy_version = "nvidia-sm89-machine/v4"
    codegen_platform = "nvidia"
    codegen_architecture = "sm89"

    def __init__(
        self, capability=None, *, topology: DeviceTopologyProfile | str | None = None, implementation_model=None,
    ) -> None:
        super().__init__(
            capability or Sm89Capability(),
            topology=resolve_device_topology(topology, default=RTX_4090_128SM, expected_platform="nvidia"),
            implementation_model=implementation_model,
        )

    def triton_implementation_model(self, supplied=None):
        model = supplied or self._implementation_model or default_tir_backend().ordinary_catalog()
        bounded = tuple(bound_transfer_pipeline_to_shared_memory(impl, self.capability)
                        for impl in model.implementations)
        return replace(model, implementations=bounded)


__all__ = ["NvidiaSm90Machine", "NvidiaSm89Machine"]
