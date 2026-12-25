# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Activation rows that no producer published are quantized once, by all CTAs of the AMD grid together."""

import pytest

from flagmega.codegen.cpp.platforms.amd import package as amd


def _private(**extra):
    call = {"symbol": "proj", "family": "block_fp8", "variant": "simt", "k": 4096, "local_m": 8,
            "activation_quantization": "ggml_q8_1", **extra}
    sizes = {}
    amd._quantize_rows_once({"render_calls": [call]}, lambda name, nbytes: sizes.setdefault(name, nbytes) and 128)
    return call.get("cpp_q8_private"), sizes


def test_unpublished_rows_get_a_region_of_their_own():
    assert _private() == (128, {"q8_proj": 8 * 4096 * 5 // 4})


@pytest.mark.parametrize("extra", (
    {"cpp_q8_source": 0},
    {"local_m": 2},
    {"activation_quantization": "none"},
    {"cpp_gate": {}},
))
def test_other_projections_keep_their_activation_path(extra):
    assert _private(**extra) == (None, {})
