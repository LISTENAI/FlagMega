# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.codegen.triton.renderers.residual.gated_residual_inject import gated_residual_inject_call
from flagmega.codegen.triton.renderers.residual.hc_pre import (
    hc_pre_collapse_call,
    hc_pre_down_gate_call,
    hc_pre_norm_call,
)
from flagmega.codegen.triton.renderers.residual.hyper_inject import hyper_inject_call
from flagmega.codegen.triton.renderers.residual.mhc import mhc_post_call, mhc_pre_call
from flagmega.codegen.triton.renderers.residual.token_rows import TOKEN_ROWS_VARIANTS, token_rows_call

__all__ = [
    "TOKEN_ROWS_VARIANTS",
    "gated_residual_inject_call",
    "hc_pre_collapse_call",
    "hc_pre_down_gate_call",
    "hc_pre_norm_call",
    "hyper_inject_call",
    "mhc_post_call",
    "mhc_pre_call",
    "token_rows_call",
]
