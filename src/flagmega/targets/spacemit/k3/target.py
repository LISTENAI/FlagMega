# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SpacemiT K3 baseline target and graph policy."""

from flagmega.contracts.tir_backend import default_tir_backend
from flagmega.errors import CodegenError
from flagmega.targets.ftt.pyftt import PyFttTarget
from flagmega.targets.spacemit.k3.machine import SpacemitK3Machine


class SpacemitK3Target(PyFttTarget):
    name = "spacemit-k3"
    policy_version = "spacemit-k3-ftt/v1"
    specializes_buckets_before_fusion = True

    def __init__(self, capability=None, *, options=None, codegen_backend=None,
                 bufferize_opt_level=None, triton_implementation_model=None):
        if codegen_backend not in (None, "cpp"):
            raise CodegenError("SpacemiT K3 requires the C++ backend.")
        super().__init__(
            SpacemitK3Machine(capability), target_name=self.name, policy_version=self.policy_version,
            options=options, codegen_backend="cpp", bufferize_opt_level=bufferize_opt_level,
            triton_implementation_model=triton_implementation_model,
            tir_selection_policy=default_tir_backend().selection_policy(self.name),
        )

    def implementation_catalog(self, backend_name=None):
        if backend_name in (None, "cpp", "triton"):
            return self.triton_implementation_model
        return None

    def plan_execution_programs(self, module, kernels):
        if "kernel_program_partition" in module.metadata:
            raise CodegenError("SpacemiT K3 uses a serial call graph and cannot schedule explicit device programs.",
                               stage=module.stage)
        return module

    def pre_post_ops_rules(self):
        return ()

    def prepare_constant_cse(self, module):
        from flagmega.targets.spacemit.k3.passes.pack_weights import pack_k3_weights

        return pack_k3_weights(module)
