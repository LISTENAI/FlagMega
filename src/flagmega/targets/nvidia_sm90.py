# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility facade for PyFTT configured with an SM90 machine."""

from __future__ import annotations

from dataclasses import replace

from flagmega.targets.pyftt import PyFttTarget
from flagmega.targets.ftt_options import FttTargetOptions
from flagmega.ir import Placement
from flagmega.targets.nvidia import Sm90Capability
from flagmega.targets.nvidia.machine import NvidiaSm90Machine
from flagmega.targets.topology import (
    DeviceTopologyProfile,
    _rebind_nvidia_tir_selection_policy,
    _reconfigure_nvidia_target,
)


class NvidiaSm90Target(PyFttTarget):
    """Legacy target spelling; graph policies are owned by :class:`PyFttTarget`."""

    name = "nvidia-sm90"
    policy_version = "pyftt-nvidia-sm90/v31"
    codegen_platform = "nvidia"
    codegen_architecture = "sm90"

    def __init__(
        self,
        capability: Sm90Capability | None = None,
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
    ) -> None:
        self._explicit_placement = options is not None
        machine = NvidiaSm90Machine(
            capability,
            topology=topology,
            implementation_model=triton_implementation_model,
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
        )

    def form_dsa_attention(self, module):
        from flagmega.passes.graph.attention.form_dsa_attention import form_dsa_attention_blocks

        if (getattr(self, "codegen_backend", None) in (None, "triton")
                and any(impl.variant == "gqa_split_kv"
                        for impl in self.triton_implementation_model.find("dsa_paged_attention", mode="decode"))
                and self.triton_implementation_model.find("rms_norm_rope", mode="decode")):
            return form_dsa_attention_blocks(module)
        return module

    def register_iq4_q8_preparation_passes(self, registry) -> None:
        super().register_iq4_q8_preparation_passes(registry)
        candidates = getattr(self.tir_selection_policy, "registry", None)
        if candidates is not None and candidates.provider_for("math.q8_1_prepare") is not None:
            registry.add("InsertIQ4Q8Preparation", "insert-iq4-q8-preparation")
        registry.add("FormHyperInject", "form-hyper-inject")
        registry.add("FormDsaAttention", "form-dsa-attention")
        registry.add("FormInterleavedProjection", "form-interleaved-projection")
        if getattr(self, "codegen_backend", None) in (None, "triton"):
            registry.add("FormDenseLinear", "form-dense-linear")
            registry.add("FuseRoutedExpertBanks", "fuse-routed-expert-banks")
            registry.add("FormHcPre", "form-hc-pre")
            registry.add("FuseSharedExpertAndInject", "fuse-shared-expert-and-inject")

    def with_placement(self, placement: Placement) -> "NvidiaSm90Target":
        """Return the same SM90 policy with one explicit physical placement.

        Placement is a target configuration, so it is applied before
        distribution proposal and participates in candidate identities.  The
        target is rebuilt instead of mutating its distribution policy after
        the pipeline has started.
        """
        if not isinstance(placement, Placement):
            raise TypeError("placement must be a Placement")
        options = replace(self.options, placements=(placement,))
        configured = type(self)(
            self.machine.capability,
            topology=self.machine.topology,
            options=options,
            triton_implementation_model=self.triton_implementation_model,
        )
        return _rebind_nvidia_tir_selection_policy(self, configured)

    def with_topology(self, topology: DeviceTopologyProfile | str) -> "NvidiaSm90Target":
        return _reconfigure_nvidia_target(self, topology)
