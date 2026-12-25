# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagMega target for the FlagTree ListenAI Nebula backend."""

from dataclasses import replace

from flagmega.ir import ExecutionMesh
from flagmega.ir.schemas.execution_mesh import node_execution_mesh
from flagmega.targets.ftt.pyftt import PyFttTarget
from flagmega.targets.listenai.nebula.capability import ListenAINebulaCapability
from flagmega.targets.listenai.nebula.machine import ListenAINebulaMachine


class ListenAINebulaTarget(PyFttTarget):
    name = "listenai-nebula"
    policy_version = "pyftt-listenai-nebula/v1"
    ordinary_decode = True

    def __init__(self, capability: ListenAINebulaCapability | None = None, *,
                 options=None, triton_implementation_model=None, **policies):
        machine = ListenAINebulaMachine(capability)
        super().__init__(
            machine,
            target_name=self.name,
            policy_version=self.policy_version,
            options=options,
            triton_implementation_model=triton_implementation_model,
            **policies,
        )

    def prepare_distribution_domains(self, module):
        """Pin ListenAI's single-owner sampler to its one-core execution domain.

        The catalog's scalar argmax implementation is legal only when the
        complete vocabulary has one execution owner.  Imported graphs can
        leave that domain implicit, so this target-local preparation supplies
        the fixed row-major singleton mesh needed by candidate selection.  An
        explicit node mesh always wins, and no module-wide metadata is added.
        """
        mesh = ExecutionMesh.fixed((1,), axes=("b",)).to_data()
        nodes = tuple(
            replace(node, metadata={**node.metadata, "execution_mesh": mesh})
            if node.op == "nn.greedy_sample" and node_execution_mesh(node) is None
            else node
            for node in module.nodes
        )
        prepared = module if nodes == module.nodes else replace(module, nodes=nodes)
        return super().prepare_distribution_domains(prepared)
