# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Vendor-neutral FTT geometry services shared by SM90-derived machines.

These members are geometry-driven (launch, package, bufferization, workspace
annotation, selection, reshard cost, and the TIR identity/legality check) and
are identical across the NVIDIA, Iluvatar, and CPU aarch64 machine profiles.
Holding them in one neutral base lets each vendor keep only its own identity,
capability, implementation catalog, and operation-cost model, instead of one
vendor's machine becoming another vendor's namespace.

The geometry helpers stay in their NVIDIA modules (they are general). They are
imported lazily inside each method: ``nvidia.machine`` imports this base, and the
NVIDIA package ``__init__`` eagerly imports ``machine``, so a module-level NVIDIA
import here would close a cycle whenever this base is imported first (e.g. via
the CPU target). The helper bodies are otherwise the verbatim SM90 geometry.
"""

from __future__ import annotations

from flagmega.errors import IRVerificationError
from flagmega.ir import IRModule
from flagmega.passes.distributed.cost.reshard_cost import DistributedReshardCostModel
from flagmega.targets.core.selection import CapabilitySelectionPolicy
from flagmega.targets.ftt.options import FttTargetOptions


class FttGeometryMachine:
    """Geometry-driven physical services shared by SM90-derived target machines.

    Subclasses supply their own ``name``/``policy_version``/``codegen_platform``/
    ``codegen_architecture``, ``capability``, ``__init__``, ``default_ftt_options``,
    ``triton_implementation_model``, and ``distributed_operation_cost_model``.
    This base deliberately does not define ``topology`` or
    ``memory_synchronization_protocol``: a machine without a topology annotates
    workspaces with ``None``, and each foreign machine declares its own
    no-protocol (``None``) synchronization contract rather than inheriting the
    NVIDIA guard; PyFTT still falls back to no protocol for any machine that
    declares none.
    """

    forms_interleaved_projection = True

    def bufferization_options(self):
        from flagmega.targets.nvidia.memory import sm90_bufferization_options
        return sm90_bufferization_options(self.capability)

    def distributed_reshard_cost_model(self):
        operation_cost = self.distributed_operation_cost_model()
        return DistributedReshardCostModel(
            grid_synchronization_cost=operation_cost.grid_synchronization_cycles,
            operation_cost_model=operation_cost,
        )

    def selection_policy(self, options: FttTargetOptions):
        del options
        return CapabilitySelectionPolicy()

    def annotate_workspaces(self, node, candidates, module, *, mesh_hierarchy):
        from flagmega.targets.nvidia.workspaces import attach_workspace_requirements
        return attach_workspace_requirements(
            node,
            candidates,
            module,
            mesh_hierarchy=mesh_hierarchy,
            topology=getattr(self, "topology", None),
        )

    def plan_launch(self, module, kernel_nodes) -> dict[str, object]:
        from flagmega.targets.nvidia.launch import sm90_launch_parameters
        return sm90_launch_parameters(module, kernel_nodes)

    def plan_codegen_package(
        self,
        module,
        kernel_nodes,
        options: FttTargetOptions,
    ) -> dict[str, object]:
        from flagmega.targets.nvidia.package import sm90_codegen_package_plan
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
        from flagmega.targets.nvidia.verifier import verify_sm90_module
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


__all__ = ["FttGeometryMachine"]