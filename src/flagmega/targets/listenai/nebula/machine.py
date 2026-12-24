# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-core-safe policies for ListenAI Nebula compilation."""

from dataclasses import replace

from flagmega.contracts.tir_backend import default_tir_backend
from flagmega.errors import IRVerificationError
from flagmega.ir import Placement
from flagmega.ir.bufferization import MemorySharingScope
from flagmega.passes.distributed.cost.operation_cost import DistributedOperationCostModel
from flagmega.passes.distributed.cost.reshard_cost import DistributedReshardCostModel
from flagmega.passes.tir.bufferize.plan_builder import BufferizationOptions
from flagmega.targets.core.package import plan_call_graph_package
from flagmega.targets.core.selection import CapabilitySelectionPolicy
from flagmega.targets.ftt.options import FttTargetOptions
from flagmega.targets.listenai.nebula.capability import ListenAINebulaCapability


class ListenAINebulaMachine:
    name = "listenai-nebula"
    policy_version = "listenai-nebula-machine/v1"
    codegen_platform = "listenai"
    codegen_architecture = "nebula"

    def __init__(self, capability: ListenAINebulaCapability | None = None):
        self.capability = capability or ListenAINebulaCapability()

    def default_ftt_options(self) -> FttTargetOptions:
        return FttTargetOptions((Placement((1,), "x", "b"),), 1, 1, 1, 1)

    def triton_implementation_model(self, supplied=None):
        return supplied or default_tir_backend().catalog("listenai", self.capability)

    def bufferization_options(self):
        options = BufferizationOptions.generic(alignment=16)
        # The one-core ListenAI execution model publishes tensors between
        # sequential native programs through NPU-visible SRAM. Generic FTT
        # options model workspace as CTA-private, which cannot legally cross
        # the token-embedding-to-layer program boundary in a full decode.
        memory_spaces = tuple(
            replace(space, sharing_scope=MemorySharingScope.CHIP)
            if space.name == options.workspace else space
            for space in options.memory_spaces
        )
        return replace(options, memory_spaces=memory_spaces, block_local=None)

    def distributed_operation_cost_model(self):
        return DistributedOperationCostModel(identity="listenai-nebula-single-owner/v1")

    def distributed_reshard_cost_model(self):
        return DistributedReshardCostModel(operation_cost_model=self.distributed_operation_cost_model())

    def selection_policy(self, options):
        return CapabilitySelectionPolicy()

    def annotate_workspaces(self, node, candidates, module, *, mesh_hierarchy):
        return default_tir_backend().annotate_workspaces(
            node,
            candidates,
            module,
            mesh_hierarchy=mesh_hierarchy,
        )

    def plan_launch(self, module, kernels):
        return {"num_warps": 1}

    def plan_codegen_package(self, module, kernels, options):
        return plan_call_graph_package(module, kernels, self.capability.package_profile, self.capability)

    def verify(self, module, *, target_name, target_backend, policy_version, target_options, implementation_model):
        expected = {
            "target": target_name,
            "target_backend": target_backend,
            "target_machine": self.name,
            "target_machine_policy": self.policy_version,
        }
        for key, value in expected.items():
            if key in module.metadata and module.metadata[key] != value:
                raise IRVerificationError(f"ListenAI target identity mismatch for {key}.", stage=module.stage)
        launch = module.metadata.get("launch_contract", {})
        if launch.get("cooperative_grid"):
            raise IRVerificationError("ListenAI does not support cooperative grid launches.", stage=module.stage)
