# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU execution-policy contract shared by the target, codegen and runtime.

The cpu-worker/v1 team size and the int8 weight contract are part of the native
ABI, not a codegen backend detail: the target declares them, the renderer bakes
them into the artifact manifest, and the runtime validates them at load. They
live here so all three layers can depend on one definition.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping

from flagmega.weight_quantization import INT8_WEIGHT_QUANTIZATION

CPU_EXECUTION_POLICY = "emulated-grid/v1"
CPU_WORKER_EXECUTION_POLICY = "cpu-worker/v1"
CPU_MAX_WORKER_COUNT = 1024

# The compiler family, contraction flag and BF16 dot path are part of the
# numerical contract baked into the artifact, so the verification lives here
# with the policy rather than in the codegen backend that produces it.
CPU_NUMERICS_FLAGS = ("-ffp-contract=off",)
CPU_COMPILER_FAMILIES = ("clang", "gcc")
CPU_HARDWARE_DOT = "hardware"
CPU_REFERENCE_DOT = "rno"
CPU_DOT_MODELS = (CPU_HARDWARE_DOT, CPU_REFERENCE_DOT)
CPU_NEON_RNO_DOT = "neon-rno"
CPU_SCALAR_RNO_DOT = "scalar"
CPU_SVE_RNO_DOT = "sve-bfdot-rno"
CPU_NEON_LANE_DOT = "neon-fmla"
CPU_SVE_LANE_DOT = "sve-bfdot"
CPU_BF16_DOTS = (
    CPU_NEON_RNO_DOT,
    CPU_SCALAR_RNO_DOT,
    CPU_SVE_RNO_DOT,
    CPU_NEON_LANE_DOT,
    CPU_SVE_LANE_DOT,
)
CPU_GENERIC_DOTS = (CPU_NEON_RNO_DOT, CPU_NEON_LANE_DOT)
# An SVE2/BF16 build without the SVE dot runs the NEON lane dot.
CPU_SVE_DOTS = (CPU_SCALAR_RNO_DOT, CPU_SVE_RNO_DOT, CPU_NEON_LANE_DOT, CPU_SVE_LANE_DOT)


# A host core count is the worker default: the GEMV kernels hand out row groups
# dynamically, so a big.LITTLE host is not held back by its little cores.
DEFAULT_CPU_EXECUTION_POLICY = CPU_WORKER_EXECUTION_POLICY


def default_cpu_worker_count() -> int:
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        count = os.cpu_count() or 1
    return max(1, min(count, CPU_MAX_WORKER_COUNT))


def validate_cpu_execution_policy(
    policy: str, worker_count: int | None
) -> tuple[str, int]:
    if policy not in {CPU_EXECUTION_POLICY, CPU_WORKER_EXECUTION_POLICY}:
        raise ValueError(f"Unsupported CPU execution policy {policy!r}.")
    if policy == CPU_EXECUTION_POLICY:
        if worker_count not in (None, 0):
            raise ValueError("worker_count requires execution_policy='cpu-worker/v1'.")
        return policy, 0
    if worker_count is None:
        worker_count = 1
    if type(worker_count) is not int or not 1 <= worker_count <= CPU_MAX_WORKER_COUNT:
        raise ValueError(
            f"worker_count must be an integer between 1 and {CPU_MAX_WORKER_COUNT}."
        )
    return policy, worker_count


def validate_weight_quantization_contract(
    quantization: object, policy: str
) -> str | None:
    """Return the declared weight quantization, checked against the policy."""

    if quantization in (None, "bf16"):
        return None
    if quantization != INT8_WEIGHT_QUANTIZATION:
        raise ValueError(f"Unsupported weight quantization {quantization!r}.")
    if policy != CPU_WORKER_EXECUTION_POLICY:
        raise ValueError("int8 weights require the cpu-worker/v1 execution policy.")
    return INT8_WEIGHT_QUANTIZATION


def codegen_content_sha256(codegen: Mapping[str, object]) -> str:
    stable = {
        key: value for key, value in codegen.items()
        if key != "codegen_content_sha256"
    }
    provenance = codegen.get("build_provenance")
    if isinstance(provenance, Mapping):
        stable["build_provenance"] = {
            key: value for key, value in provenance.items()
            if key not in {
                "started_UTC", "completed_UTC", "stdout", "stderr",
                "actual_exit_code",
            }
        }
    encoded = json.dumps(
        stable, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_cpp_codegen_content(codegen: Mapping[str, object], *, target: str) -> None:
    declared_hash = codegen.get("codegen_content_sha256")
    if declared_hash is not None and declared_hash != codegen_content_sha256(codegen):
        raise ValueError("C++ codegen content hash does not match its descriptor and build contract.")
    if target != "cpu-aarch64":
        return
    if not isinstance(declared_hash, str) or len(declared_hash) != 64:
        raise ValueError("CPU Artifact requires a codegen content hash; rebuild it with the current backend.")
    contract = codegen.get("cpu_execution")
    if not isinstance(contract, Mapping):
        raise ValueError("CPU Artifact is missing its execution and ISA contract; rebuild it with the current backend.")
    if contract.get("schema") != "flagmega.cpu-execution/v1":
        raise ValueError("Unsupported CPU Artifact execution contract schema.")
    policy = contract.get("execution_policy")
    if policy not in {CPU_EXECUTION_POLICY, CPU_WORKER_EXECUTION_POLICY}:
        raise ValueError(f"Unsupported CPU Artifact execution policy {policy!r}.")
    try:
        _, worker_count = validate_cpu_execution_policy(
            policy, contract.get("worker_count")
        )
    except ValueError as error:
        raise ValueError(f"Invalid CPU Artifact worker contract: {error}") from error
    if contract.get("worker_count") not in (None, worker_count):
        raise ValueError("CPU Artifact worker_count is inconsistent with its execution policy.")
    if policy == CPU_WORKER_EXECUTION_POLICY and contract.get("worker_count") != worker_count:
        raise ValueError("CPU worker Artifact requires an explicit worker_count.")
    if contract.get("target_architecture") != "aarch64":
        raise ValueError("CPU Artifact target architecture must be aarch64.")
    quantization = validate_weight_quantization_contract(
        contract.get("weight_quantization"), policy
    )
    if quantization != contract.get("weight_quantization"):
        raise ValueError(
            "CPU Artifact weight quantization is inconsistent with its execution policy."
        )
    required_isa = contract.get("required_isa")
    if required_isa not in ([], ["sve2", "svebf16"]):
        raise ValueError("CPU Artifact declares an unsupported ISA requirement set.")
    _verify_cpu_build_contract(contract, codegen, required_isa)


def _verify_cpu_build_contract(contract, codegen, required_isa):
    # The compiler family and the contraction flag are part of the numerical
    # contract: a rebuilt Artifact that changes either one has to be treated as
    # a new kernel, not a reload of the validated one.
    if contract.get("compiler_family") not in CPU_COMPILER_FAMILIES:
        raise ValueError("CPU Artifact does not name a clang or gcc compiler family; "
                         "rebuild it with the current backend.")
    if contract.get("fp_contract") != "off":
        raise ValueError("CPU Artifact was built with floating-point contraction; rebuild it with the current backend.")
    bf16_dot = contract.get("bf16_dot")
    if bf16_dot not in CPU_BF16_DOTS:
        raise ValueError("CPU Artifact declares an unsupported BF16 dot path.")
    # The dot path names the code in the library, so it has to agree with the
    # ISA the library was compiled for.
    if bf16_dot not in (CPU_SVE_DOTS if required_isa else CPU_GENERIC_DOTS):
        raise ValueError(
            "CPU Artifact declares SVE2/BF16 but not an SVE dot path."
            if required_isa else
            "CPU Artifact declares an SVE dot path but portable ARM64."
        )
    provenance = codegen.get("build_provenance")
    argv = provenance.get("argv") if isinstance(provenance, Mapping) else None
    if not isinstance(argv, list) or not argv or any(not isinstance(value, str) for value in argv):
        raise ValueError("CPU Artifact requires the complete C++ compiler command.")
    if any(flag not in argv for flag in CPU_NUMERICS_FLAGS):
        raise ValueError("CPU Artifact was not compiled without floating-point contraction; "
                         "rebuild it with the current backend.")
    compiler = provenance.get("compiler") if isinstance(provenance, Mapping) else None
    version = str(compiler.get("version", "")) if isinstance(compiler, Mapping) else ""
    family = contract.get("compiler_family")
    if (family == "clang") != ("clang" in version.lower()):
        raise ValueError("CPU Artifact compiler family does not match its build provenance.")
    # Dynamic int8 activations are part of the numerical contract: the manifest
    # mode and the -DFTT_CPU_INT8_ACTIVATIONS macro in the build command must
    # agree, so a tampered manifest cannot relabel a BF16 build as int8.
    activation_quantization = contract.get("activation_quantization")
    if activation_quantization not in (None, "dynamic_int8"):
        raise ValueError("CPU Artifact declares an unsupported activation quantization mode.")
    if (activation_quantization == "dynamic_int8") != ("-DFTT_CPU_INT8_ACTIVATIONS" in argv):
        raise ValueError("CPU Artifact activation quantization is inconsistent with its build command; "
                         "rebuild it with the current backend.")