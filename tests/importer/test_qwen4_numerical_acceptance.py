# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression checks for the Example 04 NVFP4 numerical gate."""

import math
from pathlib import Path
import runpy

import pytest


@pytest.fixture
def numerics(monkeypatch):
    example = (Path(__file__).resolve().parents[2]
               / "examples/04-qwen4-35b-a3b/nvidia-rtx5060ti-nvfp4/benchmark")
    monkeypatch.syspath_prepend(str(example))
    return runpy.run_path(str(example / "numerics.py"))


@pytest.mark.parametrize(("aggregate", "worst_prompt", "passes"), [
    (100.0, 100.0, True),
    (101.0, 102.0, True),
    (101.01, 100.0, False),
    (100.0, 102.01, False),
])
def test_ppl_requires_both_relative_limits(numerics, aggregate, worst_prompt, passes):
    def evaluation(aggregate, worst_prompt):
        prompts = {
            str(length): {"target_tokens": length - 1, "mean_nll": 4.6,
                          "ppl": worst_prompt if length == 32 else 100.0}
            for length in (32, 128, 1024)
        }
        return {"finite": True, "prompts": prompts,
                "aggregate": {"target_tokens": 1181, "mean_nll": 4.6, "ppl": aggregate}}

    result = numerics["compare_perplexity"](evaluation(aggregate, worst_prompt), evaluation(100.0, 100.0))
    assert result["pass"] is passes


@pytest.mark.parametrize(("cosine", "top1_agreement", "passes"), [
    (0.9529, True, True),
    (0.9499, True, False),
    (1.8 / 1.81, False, False),
])
def test_wave1_cosine(numerics, monkeypatch, tmp_path, cosine, top1_agreement, passes):
    import torch

    if top1_agreement:
        reference = torch.tensor([1.0, 0.0], dtype=torch.float32)
        logits = torch.tensor([cosine, math.sqrt(1 - cosine**2)], dtype=torch.float32)
    else:
        reference = torch.tensor([1.0, 0.9], dtype=torch.float32)
        logits = reference.flip(0)
    reference_path = tmp_path / "first_logits_wave1.pt"
    torch.save({128: reference}, reference_path)
    wave1_cosine = numerics["wave1_cosine"]
    monkeypatch.setitem(wave1_cosine.__globals__, "WAVE1_LOGITS", reference_path)

    result = wave1_cosine(torch, logits)

    assert result["cosine"] == pytest.approx(cosine)
    assert result["top1_agreement"] is top1_agreement
    assert result["pass"] is passes


@pytest.mark.parametrize("matched", [4, 3])
def test_first_token_agreement(numerics, matched):
    first_tokens = {"32": 10, "128": 20, "1024": 30, "2048": 40}
    rows = {
        length: {"generated_token_ids": [token if index < matched else token + 1]}
        for index, (length, token) in enumerate(first_tokens.items())
    }

    result = numerics["first_token_agreement"](rows, {"first_tokens": first_tokens})

    assert result["matched"] == matched
    assert result["required"] == 4
    assert result["pass"] is (matched == 4)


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
