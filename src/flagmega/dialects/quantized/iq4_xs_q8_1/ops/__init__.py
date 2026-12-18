# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""IQ4_XS and Q8_1 operator registration."""

from flagmega.dialects.quantized.iq4_xs_q8_1.ops import add_rms_norm_q8_prepare as add_rms_norm_q8_prepare
from flagmega.dialects.quantized.iq4_xs_q8_1.ops import dual_rms_norm_q8_prepare as dual_rms_norm_q8_prepare
from flagmega.dialects.quantized.iq4_xs_q8_1.ops import gdn_fused_q8 as gdn_fused_q8
from flagmega.dialects.quantized.iq4_xs_q8_1.ops import glu as glu
from flagmega.dialects.quantized.iq4_xs_q8_1.ops import interleaved_projection as interleaved_projection
from flagmega.dialects.quantized.iq4_xs_q8_1.ops import matmul as matmul
from flagmega.dialects.quantized.iq4_xs_q8_1.ops import norm_apply_q8_prepare as norm_apply_q8_prepare
from flagmega.dialects.quantized.iq4_xs_q8_1.ops import q8_1_prepare as q8_1_prepare
from flagmega.ir.core.verify import register_retired_metadata_key

_REJECTED_METADATA_KEY = "r004_native_model_request"
register_retired_metadata_key(_REJECTED_METADATA_KEY)
