# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Norm implementation descriptors for the portable catalog."""

from flagmega.codegen.triton.catalogs.specification import _implementation


def tile_implementations():
    return (
        _implementation(
            "tir.rms_norm.local",
            "rms_norm",
            "local",
            {"block_size": 128},
            contract={"schedule": "local", "fuse_consumer": False},
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.norm_stats.local",
            "norm_stats",
            "local",
            {"block_size": 128},
            contract={"supports_mean": True, "axis_kind": "suffix"},
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.norm_apply.local",
            "norm_apply",
            "local",
            {"block_size": 1024},
            contract={
                "supports_mean": True,
                "axis_kind": "suffix",
                "bias_mode": "tensor",
            },
            facts={"portable_triton": True},
        ),
        _implementation(
            "tir.gated_norm_apply.local",
            "gated_norm_apply",
            "local",
            {"block_size": 1024},
            contract={
                "supports_mean": True,
                "axis_kind": "suffix",
                "bias_mode": "tensor",
                "activations": ("sigmoid", "silu", "swish"),
            },
            facts={"portable_triton": True},
        ),
    )
