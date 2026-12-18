# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Embedding implementation descriptors for the portable catalog."""

from flagmega.codegen.triton.catalogs.specification import _implementation


def tile_implementations():
    return (
        _implementation(
            "tir.embedding.decode",
            "embedding",
            "decode",
            {"elements_per_program": 16},
            contract={"mode": "decode"},
            facts={"portable_triton": True},
        ),
    )
