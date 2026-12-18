# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.codegen.triton.renderers.recurrent.delta_rule import delta_rule_coefficients_call
from flagmega.codegen.triton.renderers.recurrent.delta_rule_block import delta_rule_block_update_call
from flagmega.codegen.triton.renderers.recurrent.delta_rule_chunk import (
    delta_rule_chunk_fixup_call,
    delta_rule_chunk_transfer_call,
)
from flagmega.codegen.triton.renderers.recurrent.delta_rule_decay import delta_rule_log_prefix_call
from flagmega.codegen.triton.renderers.recurrent.delta_rule_gates import delta_rule_gates_call
from flagmega.codegen.triton.renderers.recurrent.kda import (
    kda_convolution_call,
    kda_gated_recurrent_call,
    kda_recurrent_call,
)
from flagmega.codegen.triton.renderers.recurrent.kda_input_projection import kda_input_projection_call

from .gdn import (
    _gdn_convolution_call,
    _gdn_fused_q8_call,
    _gdn_recurrent_call,
)
from .ple import (
    _ple_gate_call,
    _ple_gated_norm_call,
    _ple_grouped_gate_call,
    _ple_short_conv_call,
)

__all__ = [
    "_gdn_convolution_call",
    "_gdn_fused_q8_call",
    "_gdn_recurrent_call",
    "_ple_gate_call",
    "_ple_gated_norm_call",
    "_ple_grouped_gate_call",
    "_ple_short_conv_call",
    "delta_rule_block_update_call",
    "delta_rule_chunk_fixup_call",
    "delta_rule_chunk_transfer_call",
    "delta_rule_coefficients_call",
    "delta_rule_gates_call",
    "delta_rule_log_prefix_call",
    "kda_convolution_call",
    "kda_gated_recurrent_call",
    "kda_input_projection_call",
    "kda_recurrent_call",
]
