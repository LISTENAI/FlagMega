# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA Shared storage contracts, separate from graph rules and SAT.

nncase's TritonTIRMicroKernelSelector uses 1024-byte NVMMA Shared alignment.
This is the complete 128B-swizzle period, not the 128-byte transfer width:
NVMMASharedEncodingAttr::getAlignment() is 128 * getMaxPhase(). A workspace
can be rebound at any legal SAT offset, so an index XOR cannot substitute
for this physical storage invariant.
"""

from flagmega.dialects.hardware.nvidia.sm90.ops.shared_layout import (
    NVMMA_SHARED_ALIGNMENT_BYTES as NVMMA_SHARED_ALIGNMENT_BYTES,
)
from flagmega.dialects.hardware.nvidia.sm90.ops.shared_layout import (
    align_shared_workspaces as align_shared_workspaces,
)
from flagmega.dialects.hardware.nvidia.sm90.ops.shared_layout import (
    verify_shared_workspaces as verify_shared_workspaces,
)
