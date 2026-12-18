# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pack/de-vectorize propagation rules."""

from flagmega.dialects.ftt.rules.vectorize.propagation.binary import binary_propagation_rules
from flagmega.dialects.ftt.rules.vectorize.propagation.broadcast import broadcast_propagation_rules
from flagmega.dialects.ftt.rules.vectorize.propagation.cast import cast_propagation_rules
from flagmega.dialects.ftt.rules.vectorize.propagation.concat import concat_propagation_rules
from flagmega.dialects.ftt.rules.vectorize.propagation.fold import fold_boundary_rules
from flagmega.dialects.ftt.rules.vectorize.propagation.layout import layout_propagation_rules
from flagmega.dialects.ftt.rules.vectorize.propagation.reshape import reshape_propagation_rules
from flagmega.dialects.ftt.rules.vectorize.propagation.rope import rope_propagation_rules
from flagmega.dialects.ftt.rules.vectorize.propagation.slice import slice_propagation_rules
from flagmega.dialects.ftt.rules.vectorize.propagation.sparse_experts import sparse_experts_propagation_rules
from flagmega.dialects.ftt.rules.vectorize.propagation.unary import unary_propagation_rules


def propagation_rules():
    return (
        *binary_propagation_rules(),
        *cast_propagation_rules(),
        *unary_propagation_rules(),
        *concat_propagation_rules(),
        *layout_propagation_rules(),
        *slice_propagation_rules(),
        *broadcast_propagation_rules(),
        *reshape_propagation_rules(),
        *rope_propagation_rules(),
        *sparse_experts_propagation_rules(),
        *fold_boundary_rules(),
    )


__all__ = [
    "binary_propagation_rules",
    "cast_propagation_rules",
    "concat_propagation_rules",
    "fold_boundary_rules",
    "layout_propagation_rules",
    "propagation_rules",
    "reshape_propagation_rules",
    "rope_propagation_rules",
    "sparse_experts_propagation_rules",
    "slice_propagation_rules",
    "broadcast_propagation_rules",
    "unary_propagation_rules",
]
