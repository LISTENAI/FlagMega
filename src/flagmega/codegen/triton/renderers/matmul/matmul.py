# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility exports for the split implementation."""

from flagmega.codegen.triton.renderers.matmul.dense import (
    _configure_projection_argmax as _configure_projection_argmax,
)
from flagmega.codegen.triton.renderers.matmul.gemv import (
    _bf16_row_vector_width as _bf16_row_vector_width,
)
from flagmega.codegen.triton.renderers.matmul.gemv import (
    _configure_dense_lhs_staging as _configure_dense_lhs_staging,
)
from flagmega.codegen.triton.renderers.matmul.gemv import (
    _dense_matmul_mma_call as _dense_matmul_mma_call,
)
from flagmega.codegen.triton.renderers.matmul.gemv import (
    _split_n_gemv_call as _split_n_gemv_call,
)
from flagmega.codegen.triton.renderers.matmul.gemv import (
    _split_wmma_call as _split_wmma_call,
)
from flagmega.codegen.triton.renderers.matmul.gemv import (
    _warp_gemv_call as _warp_gemv_call,
)
from flagmega.codegen.triton.renderers.matmul.glu import (
    _dense_matmul_glu_call as _dense_matmul_glu_call,
)
from flagmega.codegen.triton.renderers.matmul.glu import (
    _explicit_rms_glu_stage as _explicit_rms_glu_stage,
)
from flagmega.codegen.triton.renderers.matmul.norm_stats import (
    _dense_matmul_call as _dense_matmul_call,
)
from flagmega.codegen.triton.renderers.matmul.norm_stats import (
    _dense_matmul_norm_stats_call as _dense_matmul_norm_stats_call,
)
from flagmega.codegen.triton.renderers.matmul.qkv import (
    _qkv_parallel_linear_call as _qkv_parallel_linear_call,
)
from flagmega.codegen.triton.renderers.matmul.weight_access import (
    _dense_weight_access as _dense_weight_access,
)
from flagmega.codegen.triton.renderers.matmul.weight_access import (
    _k_major_n8_k16_k_contiguity as _k_major_n8_k16_k_contiguity,
)
from flagmega.codegen.triton.renderers.matmul.weight_access import (
    _verify_k_major_n8_k16_weight as _verify_k_major_n8_k16_weight,
)
