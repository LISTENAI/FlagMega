# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Peer runtime implementations for generated call graphs."""

from flagmega.runtime.backends.cpp.runtime import CppCallGraphRuntime as CppCallGraphRuntime
from flagmega.runtime.backends.triton.runtime import TritonCallGraphRuntime as TritonCallGraphRuntime
