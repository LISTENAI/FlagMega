# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PyFTT facade for Ascend 910 machines."""

from dataclasses import replace

from flagmega.ir import ExecutionMesh, Placement
from flagmega.ir.execution_mesh import node_execution_mesh
from flagmega.targets.ascend import Ascend910Capability, Ascend910Machine
from flagmega.targets.ftt_options import FttTargetOptions
from flagmega.targets.pyftt import PyFttTarget
from flagmega.targets.topology import DeviceTopologyProfile, _reconfigure_topology_target


class Ascend910Target(PyFttTarget):
    name = "ascend-910"
    policy_version = "pyftt-ascend-910/v1"
    codegen_platform = "ascend"
    codegen_architecture = "c220"
    ordinary_decode = True

    def __init__(
        self, capability: Ascend910Capability | None = None, *,
        topology: DeviceTopologyProfile | str | None = None,
        options: FttTargetOptions | None = None, triton_implementation_model=None, **policies,
    ) -> None:
        self._explicit_placement = options is not None
        machine = Ascend910Machine(capability, topology=topology, implementation_model=triton_implementation_model)
        super().__init__(
            machine, target_name=self.name, policy_version=self.policy_version, options=options,
            triton_implementation_model=triton_implementation_model, **policies,
        )

    def with_placement(self, placement: Placement) -> "Ascend910Target":
        if not isinstance(placement, Placement):
            raise TypeError("placement must be a Placement")
        return _reconfigure_topology_target(self, self.machine.topology, placement=placement)

    def with_topology(self, topology: DeviceTopologyProfile | str) -> "Ascend910Target":
        return _reconfigure_topology_target(self, topology)

    def _ordinary_domains(self, module):
        mesh = ExecutionMesh.fixed((1,), axes=("b",)).to_data()
        nodes = tuple(
            replace(node, metadata={
                **node.metadata, "execution_mesh": mesh, "kernel_program_kind": "ordinary",
            })
            if node_execution_mesh(node) is None
            and node.metadata.get("kernel_program_kind") in (None, "ordinary")
            and not node.op.startswith("builtin.")
            else node for node in module.nodes
        )
        return replace(module, nodes=nodes)

    def propose_distribution(self, module):
        return super().propose_distribution(self._ordinary_domains(module))

    def auto_distribute(self, module):
        return super().auto_distribute(self._ordinary_domains(module))

    def form_dsa_attention(self, module):
        from flagmega.passes.graph.attention.form_dsa_attention import form_dsa_attention_blocks

        catalog = self.triton_implementation_model
        if (getattr(self, "codegen_backend", None) in (None, "triton")
                and catalog.find("rms_norm_rope", mode="decode")
                and any(impl.variant == "gqa_split_kv"
                        for impl in catalog.find("dsa_paged_attention", mode="decode"))):
            return form_dsa_attention_blocks(module, extended=True)
        return module

    def pack_sibling_projections(self, module):
        from flagmega.passes.graph.matmul.pack_sibling_projections import pack_sibling_projections

        if getattr(self, "codegen_backend", None) in (None, "triton"):
            return pack_sibling_projections(module)
        return module

    def register_iq4_q8_preparation_passes(self, registry) -> None:
        if getattr(self, "codegen_backend", None) not in (None, "triton"):
            return
        registry.add("FormHyperInject", "form-hyper-inject")
        registry.add("FormDsaAttention", "form-dsa-attention")
        registry.add("FormInterleavedProjection", "form-interleaved-projection")
        registry.add("FormDenseLinear", "form-dense-linear")
        registry.add("FuseRoutedExpertBanks", "fuse-routed-expert-banks")
        registry.add("FormHcPre", "form-hc-pre")
        registry.add("FuseSharedExpertAndInject", "fuse-shared-expert-and-inject")
