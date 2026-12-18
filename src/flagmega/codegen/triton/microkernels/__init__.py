# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target-neutral semantic-TIR to target-microkernel selection."""

from .attention.attention_primitives import AttentionPrimitiveMicroKernelProvider
from .attention.paged_attention_split import PagedAttentionSplitMicroKernelProvider
from .attention.qkv_rope_with_cache import QKVRoPEWithCacheMicroKernelProvider
from .core import (
    TIRMicroKernelContext,
    TIRMicroKernelProposal,
    TIRMicroKernelProvider,
    TIRMicroKernelProviderRegistry,
)
from .matmul.packed_qkv import PackedQKVMicroKernelProvider
from .norm.gather_reduce_norm_apply import GatherReduceNormApplyMicroKernelProvider
from .selection import TritonMicroKernelSelectionPolicy


def default_triton_microkernel_registry() -> TIRMicroKernelProviderRegistry:
    registry = TIRMicroKernelProviderRegistry()
    registry.add(PackedQKVMicroKernelProvider())
    registry.add(AttentionPrimitiveMicroKernelProvider())
    registry.add(PagedAttentionSplitMicroKernelProvider())
    registry.add(QKVRoPEWithCacheMicroKernelProvider())
    registry.add(GatherReduceNormApplyMicroKernelProvider())
    return registry


__all__ = [
    "AttentionPrimitiveMicroKernelProvider",
    "PackedQKVMicroKernelProvider",
    "PagedAttentionSplitMicroKernelProvider",
    "QKVRoPEWithCacheMicroKernelProvider",
    "GatherReduceNormApplyMicroKernelProvider",
    "TIRMicroKernelContext",
    "TIRMicroKernelProposal",
    "TIRMicroKernelProvider",
    "TIRMicroKernelProviderRegistry",
    "TritonMicroKernelSelectionPolicy",
    "default_triton_microkernel_registry",
]
