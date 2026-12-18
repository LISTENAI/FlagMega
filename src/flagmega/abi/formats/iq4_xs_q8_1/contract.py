# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Versioned descriptors for IQ4/Q8 graph contracts."""

from flagmega.errors import CodegenError
from flagmega.ir.formats.iq4_xs_q8_1 import ABI as ABI
from flagmega.ir.formats.iq4_xs_q8_1 import INTERFACE as INTERFACE
from flagmega.ir.formats.iq4_xs_q8_1 import NUM as NUM
from flagmega.ir.formats.iq4_xs_q8_1 import NUMERICAL_PROFILE as NUMERICAL_PROFILE
from flagmega.ir.formats.iq4_xs_q8_1 import OPS as OPS
from flagmega.ir.formats.iq4_xs_q8_1 import PLAN as PLAN
from flagmega.ir.formats.iq4_xs_q8_1 import SCHEMA as SCHEMA

FAMILIES = ("q8_1_prepare", "iq4_q8_projection", "iq4_q8_glu", "iq4_q8_interleaved")
MLP_DOWN_VARIANT = "sm120_mlp_down_v1"
MLP_DOWN_MULTIROW_VARIANT = "sm120_mlp_down_m6_v1"

def parameter_alignments(family, attrs):
    """Graph's TIR materializer applies these kernel-owned ABI requirements."""
    if family not in FAMILIES:
        raise CodegenError("IQ4/Q8 call: unknown alignment family")
    if family == FAMILIES[0]:
        if attrs.get("source_dtype") not in {"bfloat16", "float32"}:
            raise CodegenError("IQ4/Q8 call: unknown source dtype")
        return {"value": 2 if attrs["source_dtype"] == "bfloat16" else 4, "result": 4}
    output = 4 if attrs.get("output_data_type") == "float32" else 2
    weights = ("gate_weight", "up_weight") if family == FAMILIES[2] else ("weight",)
    result = {"q8": 4, **{name: 4 for name in weights}, **{name + "_scale": 4 for name in weights}}
    result.update({"result_0": 2, "result_1": 2} if family == FAMILIES[3] else {"result": output})
    return result


WIDE_ALIGNED_VARIANTS = frozenset({
    "q8_r006_consumer_barrier_v3", "r006_glu_persistent_v1", "r006_glu_transport_t1",
    "r006_glu_transport_t2", "r006_glu_transport_t3", "r047_glu_occupancy_v1",
    "iq4_q8_glu_wpr_v1", "iq4_q8_glu_wpr_m_v1",
})


def selected_parameter_alignments(family, attrs, parameters):
    """Read the native alignment requirements of a selected IQ4/Q8 call."""
    alignments = parameter_alignments(family, attrs)
    variant = parameters.get("variant")
    if variant in {"warp_row_v1", "warp_row_m_v1"}:
        alignments["weight"] = 8
        if parameters.get("rows_per_warp") in (2, 4):
            alignments.update({name: 4 for name in alignments if name.startswith("result")})
    elif variant in {"lm_head_warp_row_v1", "lm_head_warp_row_m_v1"}:
        alignments["weight"] = 16
    elif variant in WIDE_ALIGNED_VARIANTS:
        alignments.update({name: 16 for name in ("weight", "gate_weight", "up_weight") if name in alignments})
    elif variant in {MLP_DOWN_VARIANT, MLP_DOWN_MULTIROW_VARIANT}:
        alignments["weight"] = 8
    return alignments


ORDINARY_VARIANTS = frozenset({
    "iq4_q8_glu_wpr_m_v1",
    "iq4_q8_glu_wpr_v1",
    "lm_head_warp_row_m_v1",
    "lm_head_warp_row_v1",
    "q8_prepare_w8_v1",
    "sm120_mlp_down_m6_v1",
    "sm120_mlp_down_v1",
    "sm120_q8_prepare_m6_v1",
    "sm120_q8_prepare_v1",
    "warp_row_m_v1",
    "warp_row_v1",
})


def supports_projection_shape(n, k, mode, *, rows=1, head_dim=256):
    return (
        type(rows) is int and 1 <= rows <= 6
        and type(n) is int and n > 0 and type(k) is int and k > 0 and k % 1024 == 0
        and (mode == 0 or mode == 2 and type(head_dim) is int and head_dim > 0
             and head_dim % 8 == 0 and n % (2 * head_dim) == 0)
    )


FUSED_NORM_OPS = frozenset({
    "nn.dual_rms_norm_q8_prepare", "nn.add_rms_norm_q8_prepare", "nn.norm_apply_q8_prepare",
})
