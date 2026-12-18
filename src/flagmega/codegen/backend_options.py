# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate the built-in backend options shared by the compiler and artifact writer."""

from flagmega.abi.diagnostics.trace_schema import validate_cpp_operator_profile_option, validate_triton_trace_option
from flagmega.abi.native.config import validate_cpp_max_registers
from flagmega.codegen.readonly_layout_policy import validate_option as validate_readonly_layout_option


def validate_builtin_options(backend_options, *, target, backend, emit_executable):
    context = dict(target=target, codegen_backend=backend, emit_executable=emit_executable)
    validate_cpp_max_registers(backend_options.get("cpp_max_registers"), **context)
    validate_cpp_operator_profile_option(backend_options.get("cpp_operator_profile"), **context)
    validate_triton_trace_option(backend_options.get("triton_trace"), **context)
    readonly = backend_options.get("readonly_layout_policy")
    if readonly is not None:
        validate_readonly_layout_option(readonly, **context)
