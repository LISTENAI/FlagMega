# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression checks for SM120 Qwen4 GDN decode tiling."""


def test_sm120_gdn_rebuild_preserves_the_selected_channel_grid():
    from flagmega.codegen.triton.programs.kernel_programs import _tile_decode_elementwise

    program = {
        "render_calls": [{"family": "gdn_convolution", "variant": "persistent", "local_capacity": 8192, "tokens": 1}],
        "entry_events": ["invoke"], "device_functions": [], "pipeline_schedule": None,
    }
    launch = {"grid": [1, 1, 1], "requires_grid_wide_sync": False, "program_kind": "ordinary",
              "execution_mesh": {"shape": [1]}}

    assert _tile_decode_elementwise(program, launch, tile_gdn_convolution=False) == (program, launch)
    tiled_program, tiled_launch = _tile_decode_elementwise(program, launch, tile_gdn_convolution=True)
    assert tiled_launch["grid"] == [32, 1, 1]
    assert tiled_program["render_calls"][0]["channel_tile_cta"] is True
