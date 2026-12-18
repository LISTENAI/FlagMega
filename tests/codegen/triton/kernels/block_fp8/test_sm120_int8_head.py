# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import pytest


@pytest.mark.gpu
@pytest.mark.parametrize("seeded", (False, True))
@pytest.mark.parametrize("block_k", (128, 32))
def test_three_plane_head_prunes_and_refines_tied_maximum(seeded, block_k):
    import torch
    from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.int8_head import (
        compact, max_blocks, project, screened_argmax, select_seeds,
    )

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120")

    n, k, tile, ctas = 32, 2048, 8, 4
    device = "cuda"
    activation = torch.ones(k, device=device)
    scales = torch.ones((n, k // block_k), device=device, dtype=torch.float16)
    if block_k == 32:
        scales.copy_(torch.tensor([0.25, 0.5, 1, 2], device=device).repeat(k // 128))
    scale_sum = scales[0].float().sum().item() * block_k
    weights = torch.full((n, k), 56, device=device, dtype=torch.int8)
    weights[:8] = 16
    weights[8:16] = 48
    weights[24:] = 63

    def plane(bits, shift):
        group = 32 // bits
        offsets = torch.arange(group, device=device) * bits
        fields = (weights.to(torch.int64).reshape(n, -1, group) >> shift) & ((1 << bits) - 1)
        return (fields << offsets).sum(dim=-1).to(torch.uint32)

    hi, mid, lo = plane(4, 4), plane(2, 2), plane(2, 0)
    logits, upper, expected = (torch.empty(n, device=device) for _ in range(3))
    lower = torch.empty(ctas, device=device)
    threshold = torch.empty(1, device=device)
    candidates = torch.empty(n, device=device, dtype=torch.int32)
    count, result = (torch.empty(1, device=device, dtype=torch.int32) for _ in range(2))

    def step(mode, codes=hi, output=logits, grid_stride=ctas, indices=candidates, total=count):
        compiled = project[(ctas,)](activation, codes, mid, lo, scales, output, upper, lower,
                         threshold, indices, total, n, k, tile, mode, grid_stride, SCALE_BLOCK_K=block_k, num_warps=2)
        if block_k == 32:
            assert "ttg.convert_layout" not in compiled.asm["ttgir"]
            assert compiled.n_spills == 0

    step("full", weights, expected)
    reference = ((weights.float() * scales.float().repeat_interleave(block_k, 1)) * activation).sum(1)
    torch.testing.assert_close(expected, reference, atol=0, rtol=0)
    step("screen4")
    assert logits[8].item() == logits[24].item() == 55.5 * scale_sum
    if seeded:
        select_seeds[(ctas,)](logits, candidates, n, tile)
        step("seed")
    max_blocks[(1,)](lower, threshold, count, ctas, ctas, True)
    if seeded:
        assert threshold.item() == expected.max().item()
    compact[(1,)](upper, threshold, candidates, count, n, n)
    assert count.item() == 24
    step("tighten")
    if seeded:
        finalists = torch.empty_like(candidates)
        final_count = torch.empty_like(count)
        max_blocks[(1,)](lower, threshold, final_count, ctas, ctas, True)
        compact[(1,)](upper, threshold, finalists, final_count, n, n, candidates, count)
        assert final_count.item() == 8
        step("refine", indices=finalists, total=final_count)
    else:
        finalists, final_count = candidates, count
        max_blocks[(1,)](lower, threshold, count, ctas, ctas)
        step("refine_tightened")
    screened_argmax[(1,)](logits, finalists, final_count, result, n, num_warps=1)
    assert logits[8].item() == 49.5 * scale_sum
    torch.testing.assert_close(logits[24:], expected[24:], atol=0, rtol=0)
    assert result.item() == logits.argmax().item() == expected.argmax().item() == 24
