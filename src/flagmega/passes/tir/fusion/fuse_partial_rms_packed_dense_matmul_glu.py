# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Keep owner-local RMS statistics and fuse their consumer with packed GLU."""
from flagmega.passes.tir.fusion.fuse_rms_packed_dense_glu import fuse_rms_packed_dense_glu


def fuse_partial_rms_packed_dense_matmul_glu(module, *, partial_group_size=None, admit=None):
    return fuse_rms_packed_dense_glu(
        module, partial_group_size=partial_group_size, retain_partial=True, admit=admit
    )


__all__ = ['fuse_partial_rms_packed_dense_matmul_glu']
