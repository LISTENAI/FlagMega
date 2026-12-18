#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare tuned INT8 GEMV against lossless 6+2-bit greedy screening."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import triton as tr
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.int8_head import compact, max_blocks, project


def pack(weights):
    n, k = weights.shape
    planes = tuple(np.empty((n, k // group), dtype=np.uint32) for group in (8, 16, 16))
    for start in range(0, n, 1024):
        end = min(n, start + 1024)
        w = weights[start:end]
        for plane, bits, shift in zip(planes, (4, 2, 2), (4, 2, 0), strict=True):
            group = 32 // bits
            codes = (w.reshape(end - start, k // group, group) >> shift) & ((1 << bits) - 1)
            plane[start:end] = np.bitwise_or.reduce(codes.astype(np.uint32) << (np.arange(group, dtype=np.uint32) * bits),
                                                    axis=-1)
        for bit in range(8):
            plane = planes[0 if bit >= 4 else 1 if bit >= 2 else 2][start:end]
            group = 8 if bit >= 4 else 16
            field = bit % (32 // group)
            recovered = ((plane[:, :, None] >> (field + np.arange(group) * (32 // group))) & 1).reshape(w.shape)
            np.testing.assert_array_equal(recovered, (w >> bit) & 1)
    return planes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("diagnostics", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.artifact / "artifact.json").read_text())
    entries = json.loads((args.artifact / manifest["rdata"]["index"]).read_text())["entries"]
    matrix, scale = [next(row for row in entries if row["key"].startswith("lm_head.weight." + field))
                     for field in ("codes", "scales")]
    n, k = matrix["shape"]
    image = args.artifact / manifest["rdata"]["image"]
    weights = np.memmap(image, dtype=np.uint8, mode="r", offset=matrix["offset"], shape=(n, k))
    scales = np.memmap(image, dtype=np.float16, mode="r", offset=scale["offset"], shape=(n, k // 128))
    w = torch.from_numpy(weights.copy()).cuda().view(torch.int8)
    hi, mid, low = (torch.from_numpy(plane).cuda() for plane in pack(weights))
    s = torch.from_numpy(scales.copy()).cuda()
    snapshots = torch.load(args.diagnostics, weights_only=True)
    x = snapshots["127", "head"][:k * 4].view(torch.float32).contiguous().cuda()
    expected = snapshots["127", "logits"].flatten().cuda()
    ref, output, upper = (torch.empty(n, device="cuda") for _ in range(3))
    candidates = torch.empty(n, device="cuda", dtype=torch.int32)
    count = torch.empty(1, device="cuda", dtype=torch.int32)
    tile = 8
    lower = torch.empty(tr.cdiv(n, tile), device="cuda")
    partial = torch.empty(tr.cdiv(lower.numel(), 1024), device="cuda")
    threshold = torch.empty(1, device="cuda")

    def full():
        return project[(tr.cdiv(n, tile),)](x, w, mid, low, s, ref, upper, lower, threshold, candidates, count,
                                            n, k, tile, "full", num_warps=2)

    def screen():
        project[(tr.cdiv(n, tile),)](x, hi, mid, low, s, output, upper, lower, threshold, candidates, count,
                                    n, k, tile, "screen", num_warps=2)
        max_blocks[(partial.numel(),)](lower, partial, count, lower.numel(), 1024)
        max_blocks[(1,)](partial, threshold, count, partial.numel(), tr.next_power_of_2(partial.numel()), True)
        compact[(tr.cdiv(n, 1024),)](upper, threshold, candidates, count, n, 1024)

    def screened():
        screen()
        project[(tr.cdiv(n, tile),)](x, hi, mid, low, s, output, upper, lower, threshold, candidates, count,
                                    n, k, tile, "refine", num_warps=2)

    kernel = full()
    screen()
    survivors = count.item()
    assert survivors >= 1
    assert torch.all(ref <= upper).item()
    assert torch.nn.functional.cosine_similarity(ref, expected, dim=0).item() > .9999
    midpoint_cosine = torch.nn.functional.cosine_similarity(output, ref, dim=0).item()
    screened()
    assert output.argmax().item() == ref.argmax().item()
    active = candidates[:survivors].long()
    torch.testing.assert_close(output[active], ref[active], atol=0, rtol=0)
    milliseconds = {name: [tr.testing.do_bench_cudagraph(fn, rep=50) for _ in range(2)]
                    for name, fn in (("full", full), ("screen", screen), ("screened", screened))}
    print(json.dumps({"shape": [n, k], "survivors": survivors, "midpoint_cosine": midpoint_cosine,
                      "exact_greedy": True, "full_spills": kernel.n_spills, "runs_ms": milliseconds}))


if __name__ == "__main__":
    main()
