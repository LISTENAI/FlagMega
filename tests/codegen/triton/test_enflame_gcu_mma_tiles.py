# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""GCU400 dense_matmul GMM tile selection from 9.13 atoms and DSM budget."""

import pytest

from flagmega.codegen.triton.renderers.matmul.gemv import _select_gcu_dsm_tiles

_PARAMS = {"tile_m": 256, "tile_n": 256, "block_k": 256,
           "dsm_budget_bytes": 256 * 1024}


def _select(local_m, local_n, local_k, *, dtype="bfloat16", itemsize=2, **overrides):
    return _select_gcu_dsm_tiles(
        local_m, local_n, local_k,
        parameters={**_PARAMS, **overrides},
        scalar_dtype=dtype,
        scalar_itemsize=itemsize,
    )


def test_gcu_dense_mma_catalog_declares_dsm_budget():
    from flagmega.codegen.triton.catalogs.platforms.enflame.gcu400 import (
        _gcu_dense_mma_implementation,
    )

    implementation = _gcu_dense_mma_implementation()
    assert implementation.parameters["tile_m"] == 256
    assert implementation.parameters["tile_n"] == 256
    assert implementation.parameters["block_k"] == 256
    assert implementation.parameters["dsm_budget_bytes"] == 256 * 1024


@pytest.mark.parametrize(("local_m", "local_n", "local_k", "expected"), [
    # Large shape picks the official 256x256x256 tile: exactly 256 KiB DSM.
    (1024, 1024, 1024, (256, 256, 256, 262144)),
    # Shape-capped N/K: powers of two are used directly.
    (1024, 128, 1024, (256, 128, 256, 196608)),
    # Non-power-of-two extents round up to the next power of two.
    (17, 100, 48, (32, 128, 64, 20480)),
    # Small power-of-two extents are honored (M still counts as padded 32 in DSM).
    (8, 32, 16, (8, 32, 16, 2048)),
    (33, 256, 2048, (64, 256, 256, 163840)),
])
def test_gcu_dsm_tile_selection_bf16(local_m, local_n, local_k, expected):
    assert _select(local_m, local_n, local_k) == expected


def test_gcu_dsm_tile_selection_fp32_obeys_budget():
    # fp32 bpe=4: 256x256x256 would be 512 KiB, so K drops to 128 (256 KiB).
    assert _select(1024, 1024, 1024, dtype="float32", itemsize=4) == (
        256, 256, 128, 262144,
    )


def test_gcu_dsm_tile_selection_keeps_large_output_tile_under_tight_budget():
    # At 128 KiB, 256x256x128 (128 KiB) beats 128x128x256 (128 KiB).
    assert _select(1024, 1024, 1024, dsm_budget_bytes=128 * 1024) == (
        256, 256, 128, 131072,
    )
