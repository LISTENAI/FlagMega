# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""ESP32-P4 baseline target and graph policy."""

from flagmega.errors import CodegenError
from flagmega.targets.espressif.esp32p4.machine import EspressifEsp32p4Machine
from flagmega.targets.ftt.pyftt import PyFttTarget


class EspressifEsp32p4Target(PyFttTarget):
    name = "espressif-esp32p4"
    policy_version = "espressif-esp32p4-ftt/v1"

    def __init__(self, capability=None, *, options=None, codegen_backend=None,
                 bufferize_opt_level=None, triton_implementation_model=None):
        if codegen_backend not in (None, "cpp"):
            raise CodegenError("ESP32-P4 requires the C++ backend.")
        super().__init__(
            EspressifEsp32p4Machine(capability), target_name=self.name, policy_version=self.policy_version,
            options=options, codegen_backend="cpp", bufferize_opt_level=bufferize_opt_level,
            triton_implementation_model=triton_implementation_model,
        )

    def implementation_catalog(self, backend_name=None):
        if backend_name in (None, "cpp", "triton"):
            return self.triton_implementation_model
        return None

    def pre_post_ops_rules(self):
        return ()
