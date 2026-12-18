# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable implementations shared by the target catalogs."""

from flagmega.codegen.triton.catalogs.attention.portable import (
    portable_attention_implementations as portable_attention_implementations,
)
from flagmega.codegen.triton.catalogs.attention.portable import (
    portable_attention_preferences as portable_attention_preferences,
)
from flagmega.codegen.triton.catalogs.elementwise.portable import (
    portable_router_elementwise_implementations as portable_router_elementwise_implementations,
)
from flagmega.codegen.triton.catalogs.moe.portable import (
    portable_sparse_experts_implementations as portable_sparse_experts_implementations,
)
from flagmega.codegen.triton.catalogs.moe.portable import (
    portable_staged_routing_implementations as portable_staged_routing_implementations,
)
from flagmega.codegen.triton.catalogs.norm.portable import (
    portable_normalization_implementations as portable_normalization_implementations,
)
from flagmega.codegen.triton.catalogs.norm.portable import (
    portable_normalization_preferences as portable_normalization_preferences,
)
from flagmega.codegen.triton.catalogs.recurrent.portable import (
    portable_kda_implementations as portable_kda_implementations,
)
from flagmega.codegen.triton.catalogs.residual.portable import (
    portable_mhc_implementations as portable_mhc_implementations,
)
from flagmega.codegen.triton.catalogs.tensor.portable import (
    portable_axis_reduction_implementations as portable_axis_reduction_implementations,
)
from flagmega.codegen.triton.catalogs.tensor.portable import (
    portable_gather_implementations as portable_gather_implementations,
)
from flagmega.codegen.triton.catalogs.tensor.portable import (
    portable_local_reduction_implementations as portable_local_reduction_implementations,
)
from flagmega.codegen.triton.catalogs.tensor.portable import (
    portable_local_reduction_preferences as portable_local_reduction_preferences,
)
from flagmega.codegen.triton.catalogs.tensor.portable import (
    portable_tensor_transform_implementations as portable_tensor_transform_implementations,
)

__all__ = [
    "portable_sparse_experts_implementations",
    "portable_axis_reduction_implementations",
    "portable_tensor_transform_implementations",
    "portable_gather_implementations",
    "portable_staged_routing_implementations",
    "portable_kda_implementations",
    "portable_mhc_implementations",
    "portable_router_elementwise_implementations",
    "portable_attention_implementations",
    "portable_attention_preferences",
    "portable_local_reduction_implementations",
    "portable_local_reduction_preferences",
    "portable_normalization_implementations",
    "portable_normalization_preferences",
]
