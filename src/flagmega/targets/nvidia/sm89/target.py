# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PyFTT facade for an NVIDIA Ada (sm_89, e.g. RTX 4090) machine.

Reuses every SM90 graph/codegen service with an Ada capability (no TMA/wgmma),
so the selection filter picks the portable packed_k_major_gemv kernels -- the
same portable path RDNA uses. Demonstrates that the FlagMega distribution recipe
is architecture-agnostic across Hopper / Ada / RDNA."""

from __future__ import annotations

from flagmega.ir import Placement
from flagmega.targets.core.topology import (
    DeviceTopologyProfile,
    _reconfigure_topology_target,
)
from flagmega.targets.ftt.options import FttTargetOptions
from flagmega.targets.ftt.pyftt import PyFttTarget
from flagmega.targets.nvidia import Sm89Capability
from flagmega.targets.nvidia.machine import NvidiaSm89Machine


class NvidiaSm89Target(PyFttTarget):
    name = "nvidia-sm89"
    policy_version = "pyftt-nvidia-sm89/v31"
    codegen_platform = "nvidia"
    codegen_architecture = "sm89"

    def __init__(
        self,
        capability: Sm89Capability | None = None,
        *,
        topology: DeviceTopologyProfile | str | None = None,
        options: FttTargetOptions | None = None,
        vectorization_policy=None,
        distribution_policy=None,
        selection_policy=None,
        bufferization_policy=None,
        packing_policy=None,
        tir_selection_policy=None,
        tir_lowering_policy=None,
        microkernel_selection_policy=None,
        triton_implementation_model=None,
        codegen_backend=None,
        bufferize_opt_level=None,
    ) -> None:
        self._explicit_placement = options is not None
        machine = NvidiaSm89Machine(
            capability, topology=topology, implementation_model=triton_implementation_model,
        )
        active_options = options or machine.default_ftt_options()
        super().__init__(
            machine,
            target_name=self.name,
            policy_version=self.policy_version,
            options=active_options,
            vectorization_policy=vectorization_policy,
            distribution_policy=distribution_policy,
            selection_policy=selection_policy,
            bufferization_policy=bufferization_policy,
            packing_policy=packing_policy,
            tir_selection_policy=tir_selection_policy,
            tir_lowering_policy=tir_lowering_policy,
            microkernel_selection_policy=microkernel_selection_policy,
            triton_implementation_model=triton_implementation_model,
            codegen_backend=codegen_backend,
            bufferize_opt_level=bufferize_opt_level,
        )

    def with_placement(self, placement: Placement) -> NvidiaSm89Target:
        if not isinstance(placement, Placement):
            raise TypeError("placement must be a Placement")
        return _reconfigure_topology_target(self, self.machine.topology, placement=placement)

    def with_topology(self, topology: DeviceTopologyProfile | str) -> NvidiaSm89Target:
        return _reconfigure_topology_target(self, topology)
