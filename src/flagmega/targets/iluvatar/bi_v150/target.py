# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Iluvatar BI-V150 compiler target."""

from __future__ import annotations

from flagmega.contracts.target import ModuleProfile
from flagmega.contracts.tir_backend import default_tir_backend
from flagmega.targets.ftt.options import FttTargetOptions
from flagmega.targets.ftt.pyftt import PyFttTarget
from flagmega.targets.iluvatar.capability import IluvatarBiV150Capability
from flagmega.targets.iluvatar.machine import IluvatarBiV150Machine, IluvatarTargetConfig


def iluvatar_triton_implementation_model(*, config: IluvatarTargetConfig | None = None):
    active = IluvatarTargetConfig.from_env_or_defaults() if config is None else config
    return default_tir_backend().catalog("iluvatar", IluvatarBiV150Capability(), active)


class _IluvatarTargetConfiguration:
    def with_config(self, config: IluvatarTargetConfig):
        target = type(self)(
            self.machine.capability,
            config=config,
            options=self.options,
            vectorization_policy=self.vectorization_policy,
            distribution_policy=self.distribution_policy,
            selection_policy=self.selection_policy,
            bufferization_policy=self.bufferization_policy,
            packing_policy=self.packing_policy,
            tir_selection_policy=self.tir_selection_policy,
            tir_lowering_policy=self.tir_lowering_policy,
            microkernel_selection_policy=self.microkernel_selection_policy,
            triton_implementation_model=(
                self.triton_implementation_model if self._explicit_implementation_model else None
            ),
        )
        if hasattr(self, "codegen_backend"):
            target.codegen_backend = self.codegen_backend
        return target

    def for_profile(self, profile: ModuleProfile):
        if self._explicit_config or self._explicit_implementation_model:
            return self
        config = IluvatarTargetConfig.from_env_or_defaults()
        return self.with_config(config) if config != self.machine.config else self


class IluvatarBiV150Target(_IluvatarTargetConfiguration, PyFttTarget):
    """FlagMega PyFTT target selecting COREX-compatible Triton kernels."""

    name = "iluvatar-bi-v150"
    policy_version = "pyftt-iluvatar-bi-v150/v1"

    def __init__(
        self, capability: IluvatarBiV150Capability | None = None, *,
        options: FttTargetOptions | None = None,
        config: IluvatarTargetConfig | None = None, triton_implementation_model=None,
        module_profile: ModuleProfile | None = None, **kwargs,
    ):
        self._explicit_config = config is not None
        self._explicit_implementation_model = triton_implementation_model is not None
        if module_profile is not None and config is None:
            config = IluvatarTargetConfig.from_env_or_defaults()
        machine = IluvatarBiV150Machine(capability, config=config, implementation_model=triton_implementation_model)
        super().__init__(machine, target_name=self.name, policy_version=self.policy_version,
                         options=options or machine.default_ftt_options(),
                         triton_implementation_model=triton_implementation_model, **kwargs)
