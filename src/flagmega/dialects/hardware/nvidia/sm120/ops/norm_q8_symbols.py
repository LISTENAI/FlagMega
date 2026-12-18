# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fused residual RMSNorm and Q8_1 activation preparation."""

ENTRY_SYMBOLS = {
    ("dual_rms_norm_q8", "sm120_fused"): "flagmega_dual_rms_norm_q8_sm120",
    ("add_rms_norm_q8", "sm120_fused"): "flagmega_main_program_9_add_rms_norm_q8",
    ("norm_apply_q8", "sm120_fused"): "flagmega_main_program_1_norm_apply_q8",
    ("add_norm_stats", "sm120_fast"): "flagmega_main_program_15_add_norm_stats_fast",
    ("norm_stats", "sm120_fast"): "flagmega_norm_stats_sm120_fast",
    ("norm_apply", "sm120_fast"): "flagmega_norm_apply_sm120_fast",
}


def native_norm_entry(parameters):
    return ENTRY_SYMBOLS.get((parameters.get("family"), parameters.get("variant")))
