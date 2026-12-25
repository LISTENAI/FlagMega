# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target-independent semantic rewrite rules."""

from flagmega.rules.neutral.algebraic.fold_bind_norm_stats import fold_bind_norm_stats_rule
from flagmega.rules.neutral.algebraic.fold_bitcast_bitcast import fold_bitcast_bitcast_rule
from flagmega.rules.neutral.algebraic.fold_cast import fold_cast_rule
from flagmega.rules.neutral.algebraic.fold_get_item_tuple import fold_get_item_tuple_rule
from flagmega.rules.neutral.algebraic.fold_pack_bitcast import fold_pack_bitcast_rule
from flagmega.rules.neutral.algebraic.fold_pack_reshape import fold_pack_reshape_rule
from flagmega.rules.neutral.algebraic.fold_pack_transpose import fold_pack_transpose_rule
from flagmega.rules.neutral.algebraic.fuse_pre_post_ops import pre_post_ops_rules
from flagmega.rules.neutral.algebraic.promote_auto_packing import (
    auto_packing_neutral_rules,
    post_boundary_auto_packing_neutral_rules,
)
from flagmega.rules.neutral.algebraic.rewrite_unpack_to_bitcast import unpack_to_bitcast_rule
from flagmega.rules.neutral.fusion.decompose_layer_norm import decompose_layer_norm_rule
from flagmega.rules.neutral.fusion.decompose_rms_norm import decompose_rms_norm_rule
from flagmega.rules.neutral.fusion.decompose_rms_norm_rope import decompose_rms_norm_rope_rule
from flagmega.rules.neutral.fusion.decompose_sparse_experts import decompose_sparse_experts_rule
from flagmega.rules.neutral.fusion.fuse_norm_apply_cast import fuse_norm_apply_cast_rule
from flagmega.rules.neutral.fusion.fuse_norm_apply_input_cast import fuse_norm_apply_input_cast_rule
from flagmega.rules.neutral.fusion.fuse_norm_stats_apply import fuse_norm_stats_apply_rule
from flagmega.rules.neutral.fusion.fuse_wide_glu import fuse_wide_glu_rule

__all__ = [
    "fold_cast_rule",
    "pre_post_ops_rules",
    "auto_packing_neutral_rules",
    "decompose_layer_norm_rule",
    "decompose_rms_norm_rule",
    "decompose_rms_norm_rope_rule",
    "decompose_sparse_experts_rule",
    "fuse_norm_stats_apply_rule",
    "fuse_wide_glu_rule",
    "fuse_norm_apply_cast_rule",
    "fuse_norm_apply_input_cast_rule",
    "fold_bind_norm_stats_rule",
    "fold_bitcast_bitcast_rule",
    "fold_get_item_tuple_rule",
    "fold_pack_bitcast_rule",
    "fold_pack_reshape_rule",
    "fold_pack_transpose_rule",
    "post_boundary_auto_packing_neutral_rules",
    "unpack_to_bitcast_rule",
]
