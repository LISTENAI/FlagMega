# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagMega target for the FlagTree ListenAI Nebula backend."""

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
