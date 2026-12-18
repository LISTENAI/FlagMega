# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega.codegen.triton.microkernels import (
    PackedQKVMicroKernelProvider,
    TIRMicroKernelProviderRegistry,
)
from flagmega.errors import CodegenError


def test_registry_has_one_reviewed_owner_per_semantic_tir_op():
    registry = TIRMicroKernelProviderRegistry()
    registry.add(PackedQKVMicroKernelProvider())

    assert registry.op_names == frozenset({
        "ftt.packed_qkv_parallel_linear_fused_rhs",
        "ftt.rms_packed_qkv_parallel_linear_fused_rhs",
    })
    for op in registry.op_names:
        assert isinstance(registry.provider_for(op), PackedQKVMicroKernelProvider)

    with pytest.raises(CodegenError, match="duplicates semantic op ownership"):
        registry.add(PackedQKVMicroKernelProvider())
