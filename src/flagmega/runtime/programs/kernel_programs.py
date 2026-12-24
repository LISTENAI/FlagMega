# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind imported entry functions to the verified physical program ABI."""

from flagmega.abi.package.launch_attestation import verify_launch_identity
from flagmega.abi.package.package_descriptor import describe_execution_package
from flagmega.abi.package.package_plan import plain_package_value
from flagmega.abi.programs.contracts import verify_source_program_literals
from flagmega.abi.programs.shared_validation import SharedProgramBindings
from flagmega.abi.programs.validation import verify_runtime_binding, verify_triton_programs
from flagmega.errors import ArtifactError, CodegenError, IRVerificationError


def verified_kernel_programs(
    codegen, kernels, module, *, package=None, allow_launch_options=True, trust_verified=False,
):
    message = _launch_error(codegen, module)
    try:
        abi = package.abi if package is not None else describe_execution_package(
            module,
            pool_function_arguments=module.metadata["codegen_template_target"]["platform"] not in {
                "ascend", "listenai",
            },
        )
        if not trust_verified:
            verify_runtime_binding(codegen.get("runtime_binding"), abi.runtime_bindings[module.entry], message=message)
        launches = verify_triton_programs(codegen, module, abi, allow_launch_options=allow_launch_options)
        if not trust_verified and any("entry_function" in spec for spec in launches):
            shared = SharedProgramBindings(module, abi, codegen)
            for spec, kernel in zip(launches, kernels, strict=True):
                shared.verify(spec, kernel.arg_names)
    except (KeyError, TypeError, ValueError, CodegenError, IRVerificationError) as error:
        raise ArtifactError(message) from error
    if len(launches) != len(kernels):
        raise ArtifactError("Kernel program entries differ from the source or TIR partition.")
    direct_proxies = bool(kernels) and all(getattr(kernel, "is_direct_cubin_proxy", False) for kernel in kernels)
    if trust_verified or direct_proxies:
        entries = {}
        for spec, kernel in zip(launches, kernels, strict=True):
            function = getattr(kernel, "fn", kernel)
            entry = spec.get("entry_symbol", spec["symbol"])
            if getattr(function, "__name__", None) != entry or entries.setdefault(entry, kernel) is not kernel:
                raise ArtifactError("Kernel calls must resolve their verified physical entry definition.")
        if direct_proxies and not trust_verified:
            verify_launch_identity(codegen, module, package=package, message=message)
        return launches
    verify_source_program_literals(codegen, codegen["kernels"], kernels)
    _verify_shared_entries(codegen, launches, kernels)
    verify_launch_identity(codegen, module, package=package, message=message)
    return launches


def _launch_error(codegen, module):
    if "program_execution" in codegen:
        return "Structured invocations or physical bindings differ from the typed TIR plan."
    if (codegen.get("kernel_program_schema") == "flagmega.kernel-programs/v4-functions"
            or module.metadata.get("expert_bank") is not None):
        return "Shared GPU entry bindings differ from the typed physical call ABI."
    return "Program launch resources or options differ from the typed program plan."


def _verify_shared_entries(codegen, launches, kernels):
    entries = {}
    has_exec = "program_execution" in codegen
    expected_exec = plain_package_value(codegen["program_execution"]) if has_exec else None
    verified_exec_ids: set[int] = set()
    for spec, kernel in zip(launches, kernels, strict=True):
        function = getattr(kernel, "fn", kernel)
        entry = spec.get("entry_symbol", spec["symbol"])
        if getattr(function, "__name__", None) != entry or entries.setdefault(entry, kernel) is not kernel:
            raise ArtifactError("Kernel calls must resolve their verified physical entry definition.")
        if has_exec:
            actual = getattr(function, "__globals__", {}).get("FLAGMEGA_PROGRAM_EXECUTION")
            actual_id = id(actual)
            if actual_id not in verified_exec_ids:
                if plain_package_value(actual) != expected_exec:
                    raise ArtifactError("Structured invocation resources differ from the verified source.")
                verified_exec_ids.add(actual_id)


def verified_option_programs(codegen, kernels, module, *, package=None):
    return verified_kernel_programs(codegen, kernels, module, package=package, allow_launch_options=True)
