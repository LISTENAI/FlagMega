# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Identity of backend launch facts persisted beside the execution ABI."""

from dataclasses import dataclass

from flagmega.abi.native.program_abi import identity
from flagmega.abi.package.package_descriptor import ExecutionPackageDescriptor
from flagmega.abi.package.package_plan import plain_package_value
from flagmega.errors import ArtifactError

SECTION_NAME = "abi.programs"
SECTION_KIND = "abi.programs/v1"
DIGEST_FIELD = "launch_contract_sha256"
_FIELDS = (
    "kind", "kernel_program_schema", "kernels", "program_execution", "cpp_programs",
    "cpp_codegen_config", "cpp_counter_epoch_plan", "program_profile", "q8_schedule",
    "native_runner", "hexagon_execution_plan", "hexagon_launch_flags",
    "sequence_launch_plan", "runtime_binding", "signature_arguments", "dynamic_argument_indices",
    "num_warps", "block_threads", "grid", "function_offset_tables",
    "device_context_abi", "distributed_device_dptr", "counter_slots", "counter_slot_argument",
    "host_tensor_descriptor_specs", "device_window_storage", "persistent_window_resources",
    "readonly_device_layout", "triton_readonly_device_layout", "launch_scratch", "launch_admission",
)


@dataclass(frozen=True)
class VerifiedExecutionPackage:
    abi: ExecutionPackageDescriptor
    launch_contract_sha256: str


def launch_facts(codegen, semantic_hash):
    return {"schema": SECTION_KIND, "semantic_hash": semantic_hash,
            **{key: plain_package_value(codegen[key]) for key in _FIELDS if key in codegen}}


def launch_identity(codegen, semantic_hash):
    return identity(launch_facts(codegen, semantic_hash))


def verify_launch_identity(codegen, module, *, package=None, message):
    digest = codegen.get(DIGEST_FIELD)
    expected = package.launch_contract_sha256 if package is not None else None
    if (not isinstance(digest, str) or digest != launch_identity(codegen, module.semantic_hash)
            or (package is not None and digest != expected)):
        raise ArtifactError(message)
