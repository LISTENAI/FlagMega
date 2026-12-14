"""Audit or time the SM120 packed frame convolution used by the compiler."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
from time import perf_counter

import triton
import triton.language as tl

from flagmega.codegen.triton.families.static_tensor import conv_tile
from flagmega.codegen.triton.microkernels.recurrent.implicit_gemm_conv import implicit_gemm_conv
from offline_probe import compile_case, compile_sm120, passes, require_sm120, verify_loaded_kernel

BF16_MMA = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
SHAPES = (
    (64, 64, 64, 64, 1, 1),
    (64, 64, 64, 1152, 3, 3),
    (64, 64, 1152, 1152, 1, 1),
    (64, 64, 1152, 1152, 3, 3),
    (64, 64, 1152, 3456, 1, 1),
    (128, 128, 1152, 1152, 3, 3),
    (256, 256, 576, 576, 3, 3),
    (256, 256, 1152, 576, 1, 1),
    (256, 256, 1152, 576, 3, 3),
    (256, 256, 1152, 1152, 3, 3),
    (512, 512, 288, 288, 3, 3),
    (512, 512, 576, 288, 1, 1),
    (512, 512, 576, 288, 3, 3),
    (512, 512, 576, 576, 3, 3),
    (1024, 1024, 144, 4, 3, 3),
    (1024, 1024, 144, 144, 3, 3),
    (1024, 1024, 288, 144, 1, 1),
    (1024, 1024, 288, 144, 3, 3),
    (1024, 1024, 288, 288, 3, 3),
)
DOMINANT = tuple(SHAPES[i] for i in (5, 6, 10, 15, 18, 3, 16, 14))
POINTERS = dict.fromkeys(("X", "W", "B", "R", "O"), "*bf16")
PTXAS_OPTIONS = {"ptx_options": "--minnctapersm=1"}


@triton.jit
def conv_kernel(
    X, W, B, R, O, H: tl.constexpr, WIDTH: tl.constexpr, C: tl.constexpr, N: tl.constexpr,
    KH: tl.constexpr, KW: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    STAGES: tl.constexpr, GROUP_M: tl.constexpr, WM: tl.constexpr, WN: tl.constexpr, RESIDUAL: tl.constexpr,
):
    implicit_gemm_conv(X, W, B, R, O, tl.program_id(0), True,
                       H, WIDTH, C, N, KH, KW, BM, BN, BK, STAGES, GROUP_M, WM, WN, RESIDUAL)


@dataclass(frozen=True)
class Tile:
    bm: int
    bn: int
    bk: int
    num_warps: int
    stages: int
    group_m: int
    wm: int
    wn: int

    @classmethod
    def for_shape(cls, shape):
        return cls(**conv_tile(*shape[2:]))

    def constants(self, shape, residual):
        h, w, c, n, kh, kw = shape
        return dict(H=h, WIDTH=w, C=c, N=n, KH=kh, KW=kw, BM=self.bm, BN=self.bn, BK=self.bk,
                    STAGES=self.stages, GROUP_M=self.group_m, WM=self.wm, WN=self.wn, RESIDUAL=residual)


def tiles(shape):
    default = Tile.for_shape(shape)
    eight = replace(default, bm=128, num_warps=8, wm=4, wn=2)
    return tuple(dict.fromkeys((
        default,
        replace(default, bk=16), replace(default, bk=32), replace(default, bk=64),
        replace(default, stages=2), replace(default, stages=3), replace(default, stages=4),
        replace(default, group_m=1), replace(default, group_m=8),
        replace(default, bm=128, wm=4, wn=1), eight, replace(eight, wm=2, wn=4),
        *(replace(default, bn=bn, wm=wm, wn=4 // wm) for bn, wm in ((16, 4), (32, 2), (64, 2), (128, 1))
          if shape[3] > 16),
    )))


def offline(shapes, jobs):
    def probe(case):
        shape, tile, residual = case
        constants = tile.constants(shape, residual)
        default = Tile.for_shape(shape)
        label = "conv-" + "-".join(map(str, (*shape, *vars(tile).values(), int(residual))))
        record = {"shape": list(shape), "tile": vars(tile), "residual": residual, "selected": tile == default}
        try:
            result = compile_case(conv_kernel, POINTERS, constants, tile.num_warps, 3, label,
                                  options=PTXAS_OPTIONS)
        except Exception as exc:
            return dict(record, ok=False, error=str(exc))
        return dict(result, **record, ok=passes(result) and BF16_MMA in result["mma"])

    # Cover the plain and fused epilogues for every selected tile. Search
    # alternatives on the epilogue used for the main residual convolutions.
    cases = [(shape, tile, residual) for shape in shapes for tile in tiles(shape)
             for residual in ((False, True) if tile == Tile.for_shape(shape) else (shape[3] > 16,))]
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        records = list(executor.map(probe, cases))
    return {"target": ["cuda", 120, 64], "shape_count": len(shapes), "cases": records,
            "ok": all(row["ok"] for row in records if row["selected"])}


def shortlist(shape, table, candidates):
    default = Tile.for_shape(shape)
    residual = shape[3] > 16
    selected = [default]
    alternative = next((Tile(**row["tile"]) for row in table if row["shape"] == list(shape)
                        and row["residual"] == residual and row["ok"] and not row["selected"]
                        and row["tile"]["bk"] != default.bk), None)
    if alternative and candidates > 1:
        selected.append(alternative)
    selected.extend(Tile(**row["tile"]) for row in table if row["shape"] == list(shape)
                     and row["residual"] == residual and row["ok"] and not row["selected"]
                     and row["tile"]["stages"] != default.stages)
    return selected[:candidates]


def validate_and_time(shape, table, repeats, candidates):
    import torch
    import torch.nn.functional as F

    h, w, c, n, kh, kw = shape
    dtype = torch.bfloat16
    x = torch.randn((h, w, c), device="cuda", dtype=dtype)
    weight = torch.randn((n, c, kh, kw), device="cuda", dtype=dtype) / (kh * kw * c)**0.5
    packed = weight.permute(2, 3, 1, 0).contiguous()
    bias = torch.rand(n, device="cuda", dtype=dtype)
    out = torch.empty((h, w, n), device="cuda", dtype=dtype)
    residual = torch.randn_like(out) if n > 16 else None
    ref = F.conv2d(x.permute(2, 0, 1)[None], weight, bias, padding=(kh // 2, kw // 2))[0].permute(1, 2, 0)
    if residual is not None:
        ref = (ref.float() + residual.float()).bfloat16()

    results = []
    for tile in shortlist(shape, table, candidates):
        grid = (triton.cdiv(h * w, tile.bm) * triton.cdiv(n, tile.bn), 1, 1)
        constants = tile.constants(shape, residual is not None)
        kernel = compile_sm120(conv_kernel, POINTERS, constants, tile.num_warps, 3,
                               options=PTXAS_OPTIONS, warp_size=32)
        runner = kernel[grid]
        arguments = (x, packed, bias, out if residual is None else residual, out, *constants.values())

        def launch():
            runner(*arguments)

        launch()
        verify_loaded_kernel(kernel)
        if BF16_MMA not in kernel.asm["ptx"]:
            raise RuntimeError(f"Missing BF16 MMA in {shape}, {tile}")
        torch.testing.assert_close(out, ref, rtol=0.02, atol=0.015)
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        timing = []
        start.record()
        end.record()
        end.synchronize()
        for _ in range(repeats):
            start.record()
            launch()
            end.record()
            end.synchronize()
            timing.append(start.elapsed_time(end))
        entry = {"shape": list(shape), "tile": vars(tile), "runs_ms": timing, "numerics": "pass"}
        results.append(entry)
        print(json.dumps(entry), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline", action="store_true", help="Audit the selected and alternate tiles for all 19 shapes")
    mode.add_argument("--sweep", action="store_true", help="Time a short list of offline-qualified CUDA tiles")
    parser.add_argument("--all-shapes", action="store_true", help="Extend the GPU sweep to all convolution shapes")
    parser.add_argument("--shape", nargs=6, type=int, metavar=("H", "W", "C", "N", "KH", "KW"))
    parser.add_argument("--offline-table", type=Path, help="Use this offline table to select GPU alternatives")
    parser.add_argument("--output", type=Path, default=Path(os.getenv("FLAGMEGA_JOB_DIR", ".")) / "conv_sweep.json")
    parser.add_argument("--skip-prime", action="store_true", help="Skip building the GPU sweep cache offline")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--candidates", type=int, default=3)
    parser.add_argument("--runs", type=int, default=2)
    args = parser.parse_args()
    if min(args.candidates, args.runs, args.jobs) < 1:
        parser.error("Candidates, runs and jobs must be positive.")
    shapes = (tuple(args.shape),) if args.shape else SHAPES if args.offline or args.all_shapes else DOMINANT
    if args.offline:
        report = offline(shapes, args.jobs)
        if report["ok"] and not args.skip_prime:
            # The offline audit uses the requested target warp size of 64.
            # Build the short list for the NVIDIA launcher's 32-thread warp as
            # well, so GPU execution can load these cubins from compiler cache.
            def prime(case):
                shape, tile = case
                return compile_sm120(conv_kernel, POINTERS, tile.constants(shape, shape[3] > 16),
                                     tile.num_warps, 3, options=PTXAS_OPTIONS, warp_size=32)

            cases = [(shape, tile) for shape in shapes for tile in shortlist(shape, report["cases"], args.candidates)]
            with ThreadPoolExecutor(max_workers=args.jobs) as executor:
                for kernel in executor.map(prime, cases):
                    if kernel.asm["ttgir"].count("ttg.convert_layout") or kernel.metadata.shared > 101376:
                        raise RuntimeError("The CUDA launcher specialization differs from its offline audit.")
            report["triton_cache_dir"] = triton.knobs.cache.dir
            report["primed_cases"] = len(cases)
    else:
        import torch

        require_sm120()
        if torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5060 Ti":
            raise RuntimeError("This sweep requires an RTX 5060 Ti.")
        offline_report = json.loads(args.offline_table.read_text()) if args.offline_table else {}
        table = offline_report.get("cases", [])
        start = perf_counter()
        with torch.inference_mode(), triton.knobs.cache.scope():
            triton.knobs.cache.dir = offline_report.get("triton_cache_dir", triton.knobs.cache.dir)
            runs = [run for shape in shapes for run in validate_and_time(shape, table, args.runs, args.candidates)]
        report = {"gpu": torch.cuda.get_device_name(), "triton": triton.__version__,
                  "wall_seconds": perf_counter() - start, "runs": runs, "ok": True}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not report["ok"]:
        raise SystemExit("A selected tile failed offline verification. See " + str(args.output))


if __name__ == "__main__":
    main()
