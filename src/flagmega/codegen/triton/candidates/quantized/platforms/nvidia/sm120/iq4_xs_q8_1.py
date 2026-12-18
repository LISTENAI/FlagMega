# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shape dispatch for the ordinary SM120 IQ4 decode kernels."""

from flagmega.codegen.triton.candidates.core import TritonCandidateProposal
from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import glu_wpr as glu
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import lm_head as lm_head
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import mlp_down as down
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import projection as baseline
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import warp_row as warp_row
from flagmega.dialects.quantized.iq4_xs_q8_1.ops.common import OPS
from flagmega.ir.types.distributed_inference import tensor_of


def variant(family, k, n=None, dtype=None, *, rows=1, head_dim=256):
    if type(rows) is not int or not 1 <= rows <= 6 or type(k) is not int or k <= 0:
        return None
    if family != "q8_1_prepare" and k % 1024:
        return None
    if family == "iq4_q8_glu":
        return glu.variant_for(family, rows) if n is not None and n * (k // 256 * 17) < 2**31 else None
    if family == "q8_1_prepare":
        if k == down.K:
            return down.variant_for(family, rows)
        if k == 10240 or (rows > 1 and k in warp_row.MULTIROW_PREPARE_CONFIGS):
            return warp_row.variant_for(family, rows)
        if k in warp_row.PREPARE_WARPS:
            return glu.PREPARE_VARIANT
        return warp_row.variant_for(family, rows) if warp_row.supports_shape(family, n, k, rows=rows) else None
    if family == "iq4_q8_projection" and (k, n) == (down.K, down.N):
        return down.variant_for(family, rows)
    if family not in warp_row.FAMILIES[1:] or n is None:
        return None
    if family == lm_head.FAMILY and lm_head.applicable_shape(n, k, dtype, rows):
        return lm_head.variant_for(rows)
    return (warp_row.variant_for(family, rows)
            if warp_row.supports_shape(family, n, k, dtype, rows=rows, head_dim=head_dim) else None)


def implementations():
    family = lm_head.FAMILY
    base = TritonImplementation(
        f"tir.{family}.{baseline.VARIANT}", family, baseline.VARIANT,
        baseline.implementation_parameters(family), {"architecture": "sm120"})
    return (*glu.implementations(), *down.implementations(), *warp_row.implementations(),
            *lm_head.implementations(base))


class Sm120Iq4Q8CandidateProvider:
    op_names = frozenset(OPS)

    def propose(self, node, context):
        attrs = node.attrs
        family = OPS[node.op]
        if context.codegen_backend not in (None, "triton"):
            return None
        k = attrs["logical_k"]
        rows = tensor_of(context.module.node_map[node.inputs[0]].type).shape[0].fixed_value
        selected = variant(family, k, attrs.get("logical_n"), attrs.get("output_data_type"), rows=rows,
                           head_dim=attrs.get("feature_shape", (0, 256))[1])
        implementation = context.implementation_model.implementation(f"tir.{family}.{selected}")
        if implementation is None:
            return None
        metadata = {}
        if selected in warp_row.VARIANTS:
            metadata = warp_row.parameters(family, attrs, rows=rows, variant=selected)
        elif selected in down.MULTIROW_VARIANTS.values():
            metadata = down.parameters(family, rows)
        elif selected in glu.WPR_VARIANTS:
            metadata["task_mapping"] = glu.recipe(family, attrs, rows=rows).to_data()
        candidate = context.configure_implementation(implementation, semantic_parameters=metadata)
        return TritonCandidateProposal((candidate,), candidate.id)
