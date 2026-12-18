# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Choose the Q8 graph rewrite using target implementation contracts."""

from flagmega.passes.graph.quantized.insert_iq4_xs_q8_1_preparation import insert_iq4_q8_preparation
from flagmega.targets.nvidia.sm120.passes.fuse_gdn_q8 import fuse_sm120_gdn_q8
from flagmega.targets.nvidia.sm120.passes.fuse_gqa_decode import fuse_sm120_gqa_decode


def prepare_iq4_q8(module, catalog, *, ordinary_decode=False):
    if catalog is None:
        return insert_iq4_q8_preparation(module)
    if ordinary_decode and catalog.iq4_q8_variant is not None:
        def qualified_variant(family, k, n, dtype, *, rows, head_dim):
            variant = catalog.iq4_q8_variant(family, k, n, dtype, rows=rows, head_dim=head_dim)
            return variant if catalog.implementation(f"tir.{family}.{variant}") is not None else None

        module = fuse_sm120_gqa_decode(module)
        module = insert_iq4_q8_preparation(module, qualified_variant=qualified_variant)
        return fuse_sm120_gdn_q8(module)
    if module.metadata.get("iq4_q8_share_same_source") is True:
        return insert_iq4_q8_preparation(module, projection_shapes=catalog.iq4_q8_projection_shapes)
    return insert_iq4_q8_preparation(module)
