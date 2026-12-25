# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA SM90 physical target-machine profile.

This module contains machine choices only.  It does not register graph rewrite,
packing, vectorization, or distribution rules.
"""

from __future__ import annotations

from dataclasses import replace

from flagmega.contracts.tir_backend import default_tir_backend
from flagmega.targets.core.geometry import FttGeometryMachine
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
from flagmega.targets.nvidia.shared_layout import verify_shared_workspaces


class NvidiaSm90Machine(FttGeometryMachine):
    """Physical services for an SM90 device, independent of FTT graph rules."""

    name = "nvidia-sm90"
    policy_version = "nvidia-sm90-machine/v4"
    codegen_platform = "nvidia"
    codegen_architecture = "sm90"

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

    def distributed_operation_cost_model(self):
        return cost_model_from_topology(self.topology)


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