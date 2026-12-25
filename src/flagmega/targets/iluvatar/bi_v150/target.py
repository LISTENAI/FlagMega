# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Iluvatar BI-V150 compiler target."""

from __future__ import annotations

from dataclasses import replace

from flagmega.contracts.target import ModuleProfile
from flagmega.contracts.tir_backend import default_tir_backend
from flagmega.ir import Placement, RefType, logical_type
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh
from flagmega.ir.schemas.states.paged_attention import is_ragged_paged_type, paged_attention_state_config_from_type
from flagmega.targets.ftt.options import FttTargetOptions
from flagmega.targets.ftt.pyftt import PyFttTarget
from flagmega.targets.iluvatar.capability import IluvatarBiV150Capability
from flagmega.targets.iluvatar.machine import IluvatarBiV150Machine, IluvatarTargetConfig


def iluvatar_triton_implementation_model(*, config: IluvatarTargetConfig | None = None):
    active = IluvatarTargetConfig.from_env_or_defaults() if config is None else config
    return default_tir_backend().catalog("iluvatar", IluvatarBiV150Capability(), active)


class _IluvatarTargetConfiguration:
    def with_config(self, config: IluvatarTargetConfig):
        return self._with_config_and_options(config, self.options)

    def with_placement(self, placement: Placement):
        options = replace(self.options, placements=(placement,))
        return self._with_config_and_options(self.machine.config, options, rebind_distribution=True)

    def _with_config_and_options(self, config, options, *, rebind_distribution=False):
        target = type(self)(
            self.machine.capability,
            config=config,
            options=options,
            vectorization_policy=self.vectorization_policy,
            distribution_policy=None if rebind_distribution else self.distribution_policy,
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

    machine_type = IluvatarBiV150Machine
    name = "iluvatar-bi-v150"
    policy_version = "pyftt-iluvatar-bi-v150/v1"

    def prepare_distribution_domains(self, module):
        module = super().prepare_distribution_domains(module)
        catalog = self.implementation_catalog()
        if catalog is None or module.metadata.get("kernel_program_kind") not in (None, "ordinary"):
            return module
        if self.single_cta_diagnostic:
            if (not all(len(placement.hierarchy) == 1 for placement in self.options.placements)
                    or not catalog.find("qsa_indexer", mode="decode", single_owner_ordinary=True)):
                return module

            def decode_qsa(node):
                if (node.op != "nn.qsa_indexer" or effective_execution_mesh(module, node) is not None
                        or node.metadata.get("kernel_program_kind") not in (None, "ordinary")):
                    return node
                if logical_type(node.type).shape[0].value != 1:
                    return node
                state_type = module.node_map[node.inputs[1]].type
                if not isinstance(state_type, RefType) or is_ragged_paged_type(state_type):
                    return node
                if paged_attention_state_config_from_type(state_type).pooled_ratio is not None:
                    return node
                return replace(
                    node,
                    metadata={
                        **node.metadata,
                        "execution_mesh": ExecutionMesh.fixed((1,)).to_data(),
                        "kernel_program_kind": "ordinary",
                    },
                )

            return replace(module, nodes=tuple(map(decode_qsa, module.nodes)))
        if not catalog.find("ple_gate", mode="prefill"):
            return module

        # The tiled prefill gate uses a CHIP-local tensor and an independent
        # 1-D grid. Cut its data domain before distribution on a multi-CTA mesh.
        def prefill_gate(node):
            if (node.op != "nn.ple_gate" or effective_execution_mesh(module, node) is not None
                    or node.metadata.get("kernel_program_kind") not in (None, "ordinary")):
                return node
            rows, width = node.type.shape
            if rows.minimum is None or rows.minimum < 2 or rows.maximum is None or not width.is_fixed:
                return node
            return replace(node, metadata={**node.metadata, "execution_mesh": ExecutionMesh.dynamic().to_data(),
                                           "kernel_program_kind": "ordinary"})

        return replace(module, nodes=tuple(map(prefill_gate, module.nodes)))

    @property
    def single_cta_diagnostic(self) -> bool:
        return self.codegen_backend in (None, "triton") and all(
            placement.hierarchy_levels == "b" * len(placement.hierarchy)
            and all(extent == 1 for extent in placement.hierarchy)
            for placement in self.options.placements
        )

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
        machine = self.machine_type(capability, config=config, implementation_model=triton_implementation_model)
        super().__init__(machine, target_name=self.name, policy_version=self.policy_version,
                         options=options or machine.default_ftt_options(),
                         triton_implementation_model=triton_implementation_model, **kwargs)
