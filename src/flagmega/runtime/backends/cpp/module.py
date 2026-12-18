# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility exports for the generated C++ call-graph runtime."""

from flagmega.runtime.backends.cpp.library import _CppPackageLibrary as _CppPackageLibrary
from flagmega.runtime.backends.cpp.runtime import CppCallGraphRuntime as GeneratedCppTirCallGraphModule
from flagmega.runtime.backends.cpp.runtime import _cpp_program_stream as _cpp_program_stream
from flagmega.runtime.backends.cpp.runtime import _device_pointer as _device_pointer
from flagmega.runtime.backends.cpp.runtime import create_cpp_tir_runtime as create_cpp_tir_runtime

__all__ = ["GeneratedCppTirCallGraphModule", "create_cpp_tir_runtime"]
