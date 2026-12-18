# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical-machine boundary for FTT backends.

An FTT backend owns graph rules and compilation stages.  A target machine owns
only physical capabilities, implementation variants, memory spaces, launch
geometry, package composition, and final legality checks.  Keeping this
boundary explicit separates graph policy from target-machine services and
prevents a machine generation from becoming the namespace of semantic rules.
"""

from __future__ import annotations

from typing import Protocol

from flagmega.contracts.target import TargetMachine
from flagmega.ir import IRModule
from flagmega.targets.core.topology import DeviceTopologyProfile
from flagmega.targets.ftt.options import FttTargetOptions


class FttTargetMachine(TargetMachine, Protocol):
    """Services supplied by one physical target-machine profile."""

    name: str
    policy_version: str
    codegen_platform: str
    codegen_architecture: str
    capability: object
    topology: DeviceTopologyProfile

    def default_ftt_options(self) -> FttTargetOptions: ...

    def triton_implementation_model(self, supplied=None): ...

    def bufferization_options(self): ...

    def distributed_reshard_cost_model(self): ...

    def distributed_operation_cost_model(self): ...

    def selection_policy(self, options: FttTargetOptions): ...

    def annotate_workspaces(self, node, candidates, module, *, mesh_hierarchy): ...

    def plan_launch(self, module, kernel_nodes) -> dict[str, object]: ...

    def plan_codegen_package(
        self,
        module,
        kernel_nodes,
        options: FttTargetOptions,
    ) -> dict[str, object]: ...

    def verify(
        self,
        module: IRModule,
        *,
        target_name: str,
        target_backend: str,
        policy_version: str,
        target_options: FttTargetOptions,
        implementation_model,
    ) -> None: ...


__all__ = ["FttTargetMachine"]
