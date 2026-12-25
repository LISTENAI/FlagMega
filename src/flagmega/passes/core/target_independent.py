# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Implemented target-independent semantic decompositions."""

from __future__ import annotations

from flagmega.ir import IRModule, verify_module
from flagmega.passes.core.rewriter import DataflowPass
from flagmega.passes.graph.matmul.form_interleaved_projection import form_interleaved_projection
from flagmega.passes.graph.recurrent.form_gated_delta_net import decompose_gated_delta_net
from flagmega.passes.graph.tensor.fuse_static_tensor_blocks import fuse_static_tensor_blocks
from flagmega.rules.neutral import (
    decompose_layer_norm_rule,
    decompose_rms_norm_rope_rule,
    decompose_rms_norm_rule,
    decompose_sparse_experts_rule,
    fuse_norm_apply_cast_rule,
    fuse_norm_apply_input_cast_rule,
    fuse_wide_glu_rule,
)
from flagmega.rules.neutral.algebraic.fold_cast import fold_cast_rule
from flagmega.rules.neutral.algebraic.fold_matmul_cast import fold_matmul_cast_rule
from flagmega.rules.neutral.algebraic.fold_router_input_cast import fold_router_input_cast_rule
from flagmega.rules.neutral.algebraic.fold_singleton_gather import fold_singleton_gather_rule
from flagmega.rules.neutral.fusion.form_paged_attention_kv_cache_pair import form_paged_attention_kv_cache_pair_rule
from flagmega.rules.neutral.fusion.form_qkv_rope_with_cache import form_qkv_rope_with_cache_rule
from flagmega.rules.neutral.fusion.fuse_concat_sequence_attention import fuse_concat_sequence_attention_rule
from flagmega.rules.neutral.fusion.fuse_norm_stats_input_cast import fuse_norm_stats_input_cast_rule


def decompose_complex_ops(
    module: IRModule, *, interleaved_projection: bool = True, rms_norm_rope: bool = True,
) -> IRModule:
    """Expose independently optimizable semantic stages without target policy.

    ``interleaved_projection=False`` keeps a head-interleaved projection as a
    plain block-scaled MatMul plus its field views, for targets without an
    interleaved-projection kernel.
    """

    rules = (
        fold_cast_rule(), fold_router_input_cast_rule(), fold_singleton_gather_rule(),
        decompose_layer_norm_rule(), decompose_rms_norm_rule(),
        *((decompose_rms_norm_rope_rule(),) if not rms_norm_rope else ()),
        fuse_wide_glu_rule(), decompose_sparse_experts_rule(),
        fuse_norm_apply_cast_rule(), form_qkv_rope_with_cache_rule(),
        form_paged_attention_kv_cache_pair_rule(), fuse_concat_sequence_attention_rule(),
    )
    current = DataflowPass("DecomposeComplexOps", rules).run(verify_module(module))
    # Form larger semantic regions before canonicalizing their remaining
    # output conversions; local precision changes must not hide those regions.
    current = decompose_gated_delta_net(current)
    if interleaved_projection:
        current = form_interleaved_projection(current)
    current = fuse_static_tensor_blocks(current)
    # Infer a private MatMul's wider result before a consumer records that
    # widening as its own conversion boundary.
    return DataflowPass("FoldOutputConversions", (
        fold_cast_rule(), fold_matmul_cast_rule(), fuse_norm_stats_input_cast_rule(), fuse_norm_apply_input_cast_rule(),
    )).run(current)


__all__ = ["decompose_complex_ops"]
