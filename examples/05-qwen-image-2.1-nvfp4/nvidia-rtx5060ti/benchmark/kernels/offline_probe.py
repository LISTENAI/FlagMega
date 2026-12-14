"""CPU-only Triton cubin and resource verification."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import re

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


BF16_MMA = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"


def instruction_counts(ptx):
    return {"cp_async_cg": ptx.count("cp.async.cg"), "stmatrix": ptx.count("stmatrix"),
            "ldmatrix": ptx.count("ldmatrix"), "fma_rn_f32": ptx.count("fma.rn.f32")}


def compile_sm120(fn, signature, constants, warps, stages, *, options=None, warp_size=64, pointer_alignment=16):
    signature = {**signature, **dict.fromkeys(constants, "constexpr")}
    src = ASTSource(fn, signature, constants, attrs={(i,): [["tt.divisibility", pointer_alignment]]
                    for i, name in enumerate(fn.arg_names) if signature[name].startswith("*")})
    return triton.compile(src, target=GPUTarget("cuda", 120, warp_size),
                          options={"num_warps": warps, "num_stages": stages, **(options or {})})


def compile_with_ptxas_log(compile_kernel):
    output = StringIO()
    # A cache hit bypasses ptxas and produces no resource report.
    with triton.knobs.compilation.scope(), triton.knobs.nvidia.scope(), redirect_stdout(output):
        triton.knobs.compilation.always_compile = True
        triton.knobs.nvidia.dump_ptxas_log = True
        kernel = compile_kernel()
    return kernel, output.getvalue()


def compile_case(fn, signature, constants, warps, stages, label, *, options=None, warp_size=64,
                 verbose=True, enable_fp_fusion=True, pointer_alignment=16):
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Hide CUDA devices for offline compilation"
    root = Path(os.environ["FLAGMEGA_JOB_DIR"]) / "offline"
    root.mkdir(parents=True, exist_ok=True)
    k, log = compile_with_ptxas_log(lambda: compile_sm120(
        fn, signature, constants, warps, stages, warp_size=warp_size,
        pointer_alignment=pointer_alignment, options={"enable_fp_fusion": enable_fp_fusion, **(options or {})},
    ))
    ptx = k.asm["ptx"]
    ttgir = k.asm["ttgir"]
    directory = root / label
    directory.mkdir(exist_ok=True)
    for suffix in ("ttgir", "ptx", "cubin"):
        data = k.asm[suffix]
        (directory / f"kernel.{suffix}").write_bytes(data if isinstance(data, bytes) else data.encode())
    (directory / "ptxas.log").write_text(log)
    spills = [(int(a), int(b)) for a, b in re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", log)]
    regs = [int(n) for n in re.findall(r"Used (\d+) registers", log)]
    assert spills and regs, log
    result = dict(case=label, constants=constants, warps=warps, stages=stages,
                  registers=max(regs), spill_stores=sum(a for a,b in spills),
                  spill_loads=sum(b for a,b in spills), shared=k.metadata.shared,
                  convert_layout=ttgir.count("ttg.convert_layout"),
                  global_scratch_size=k.metadata.global_scratch_size,
                  bf16_mma=BF16_MMA in ptx,
                  **instruction_counts(ptx),
                  mma=sorted(set(re.findall(r"mma\.sync[^\s;]+", ptx))),
                  quant=sorted(set(re.findall(r"cvt\.rn\.satfinite\.e[24]m[13]x2\.f32", ptx))),
                  vector_load="ld.global.v4" in ptx,
                  mma_layouts=[list(map(int, pair)) for pair in re.findall(
                      r"#ttg.nvidia_mma<[^\n]*warpsPerCTA = \[([0-9]+), ([0-9]+)\]", ttgir)],
                  cubin_bytes=len(k.asm["cubin"]))
    if verbose:
        print(json.dumps(result), flush=True)
    return result


def passes(result):
    return (result["spill_stores"] == result["spill_loads"] == result["convert_layout"] == 0
            and result["shared"] <= 101376 and result["cubin_bytes"] > 0)


def verify_cases(cases):
    """Run all cases and fail the process if any offline contract fails."""
    import traceback
    failed = []
    for fn, signature, constants, warps, stages, label, instructions in cases:
        try:
            result = compile_case(fn, signature, constants, warps, stages, label)
            emitted = result["mma"] + result["quant"]
            if not passes(result) or not all(i in emitted for i in instructions):
                failed.append(label)
        except Exception:
            traceback.print_exc()
            failed.append(label)
    if failed:
        raise SystemExit(f"Offline gate failed: {failed}")


def benchmark(fn, label, runs=2):
    """Call only after GPU parity succeeds, and print every measured run."""
    from triton.testing import do_bench_cudagraph
    for run in range(runs):
        ms = do_bench_cudagraph(fn, rep=100, return_mode="median")
        print(json.dumps(dict(case=label, run=run + 1, milliseconds=ms)), flush=True)


def require_sm120():
    import torch
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("GPU parity/benchmark requires SM120")
    print(json.dumps(dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                          triton=triton.__version__)), flush=True)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def verify_loaded_kernel(kernel):
    """Guard the actual GPU specialization before benchmarking."""
    assert kernel.n_spills == 0, kernel.n_spills
    assert kernel.metadata.shared <= 101376, kernel.metadata.shared
    assert kernel.asm["ttgir"].count("ttg.convert_layout") == 0
