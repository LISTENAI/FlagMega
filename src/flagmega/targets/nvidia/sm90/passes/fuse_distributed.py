# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hopper distributed kernel fusions."""

from flagmega.dialects.hardware.nvidia.sm90.ops.dense_projection import (
    dense_glu_implementation_applicable,
    supports_rms_partial_placement,
)
from flagmega.passes.tir.fusion.fuse_distributed_ops import fuse_distributed_ops
from flagmega.passes.tir.fusion.fuse_rms_packed_qkv import fuse_rms_packed_qkv


def fuse_sm90_distributed_ops(module, target):
    from flagmega.passes.tir.fusion.fuse_partial_rms_packed_dense_matmul_glu import (
        fuse_partial_rms_packed_dense_matmul_glu,
    )

    model = target.implementation_catalog()

    def admit(glu, norm, partial):
        if partial is not None and not supports_rms_partial_placement(partial.type, glu.type.placement):
            return False
        fusion = "explicit_rms" if partial is None else "explicit_partial_rms"
        return any(
            norm.attrs.get("math_mode", "fast") in impl.contract.get("norm_math_modes", ())
            and dense_glu_implementation_applicable(glu, module, impl)
            for impl in model.find("dense_matmul_glu", fusion=fusion, packed_layout=glu.attrs["packed_layout"])
        )

    module = fuse_partial_rms_packed_dense_matmul_glu(module, admit=admit)
    module = fuse_distributed_ops(module, fusion_rules=target.pre_post_ops_rules(), fuse_qkv_cache_front=True)
    rms_tiles = {
        impl.contract["required_local_reduction_extent"]
        for impl in model.find("qkv_parallel_linear")
        if impl.parameters.get("stage_rms")
    }
    if rms_tiles:
        module = fuse_rms_packed_qkv(module, local_k_tiles=rms_tiles)
    return module
