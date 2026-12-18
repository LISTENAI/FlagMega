# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target support for block-scaled numerical profiles."""

from flagmega.ir.formats.block_scaled import Q8_1_RNE, is_reciprocal_fp8_quantization
from flagmega.ir.ops.compute_profile import compute_profile_supports_target


def block_scaled_precision_supports_target(attrs, platform, architecture):
    if attrs.get("weight_encoding") == "NVFP4":
        return platform == "nvidia" and architecture == "sm120"
    if attrs.get("weight_encoding") == "NVFP4":
        return platform == "nvidia" and architecture == "sm120"
    if not compute_profile_supports_target(attrs, platform, architecture):
        return False
    if attrs.get("activation_quantization") == Q8_1_RNE:
        # Implemented by RDNA native IQ4_XS templates only.
        return platform == "amd"
    return (not is_reciprocal_fp8_quantization(attrs.get("activation_quantization"))
            or (platform == "nvidia" and architecture == "sm90"))
