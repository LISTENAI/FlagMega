# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""No-graph MR100 BF16 dense A/B benchmark: R39 Triton vs C++ fm_dense."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

M = 2048
BASE_OFFSET = 1017274880
OFFSETS_INIT = (0, BASE_OFFSET, 0, 0, 0)
RDATA_BYTES = 2 * 1024 * 1024 * 1024
WORKSPACE_BYTES = 320 * 1024 * 1024
NUM_WARPS = 4
CFGS = tuple(range(3))
REF_ROWS = (0, 1, 127, 512, 1023, 1024, 1537, 2047)
# (shape_id, name, prefix, prog_id, k, n, delta, x_stride, y_stride)
CASES = (
    (0, "qkvz", "3f01af7bc", 18, 2048, 12288, 478422016, 17024, 19072),
    (1, "hc", "b7cb81f94", 48, 256, 8192, 474227712, 16640, 32768),
    (2, "attn_out", "b4c8baa52", 29, 4096, 2048, 453256192, 19072, 8448),
)


def _jfloat(val: float) -> float | None:
    return float(val) if math.isfinite(val) else None


def _load_program(artifact_dir: Path, prefix: str, prog_id: int) -> tuple[Any, str]:
    matches = sorted((artifact_dir / "programs").glob(f"{prefix}*.py"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected 1 match for {prefix}*.py, got {len(matches)}")
    path = matches[0]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != path.stem:
        raise RuntimeError(f"SHA256 mismatch for {path}: {digest} != {path.stem}")
    mod_name = f"r39_dense_{path.stem[:16]}"
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    sym = f"flagmega_main_program_{prog_id}"
    if not hasattr(module, sym):
        raise RuntimeError(f"Missing symbol {sym} in {path}")
    return getattr(module, sym), digest


def _load_rdata_index(artifact_dir: Path) -> dict[tuple[int, int], str]:
    entries = json.loads((artifact_dir / "assets" / "rdata.index.json").read_text(encoding="utf-8"))["entries"]
    if not isinstance(entries, (dict, list)):
        raise RuntimeError(f"Unsupported rdata.index.json entries: {type(entries).__name__}")
    indexed: dict[tuple[int, int], str] = {}
    items = entries.items() if isinstance(entries, dict) else enumerate(entries)
    for key, rec in items:
        if not isinstance(rec, dict):
            continue
        off = rec.get("offset", rec.get("byte_offset"))
        sz = next((rec[k] for k in ("nbytes", "byte_size", "size", "num_bytes", "size_bytes", "length") if k in rec), None)
        if off is not None and sz is not None:
            label = str(key) if isinstance(entries, dict) else str(rec.get("name") or rec.get("symbol") or rec.get("key") or f"entry_{key}")
            indexed[(int(off), int(sz))] = label
    return indexed


def _time_cuda(fn: Any, device: torch.device) -> float:
    torch.cuda.synchronize(device)
    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0.record()
    fn()
    t1.record()
    t1.synchronize()
    return float(t0.elapsed_time(t1))


def _guard(t_cpu: torch.Tensor) -> dict[str, Any]:
    nan_n, inf_n = int(torch.isnan(t_cpu).sum().item()), int(torch.isinf(t_cpu).sum().item())
    finite = nan_n == 0 and inf_n == 0
    all_zero = int((t_cpu == 0).sum().item()) == int(t_cpu.numel())
    rms = math.sqrt(float(t_cpu.to(torch.float64).square().mean().item())) if finite else float("nan")
    passed = finite and not all_zero and math.isfinite(rms) and rms > 0.0
    return {"finite": finite, "nan": nan_n, "inf": inf_n, "all_zero": all_zero, "rms": _jfloat(rms), "passed": passed}


def _compare(cand_cpu: torch.Tensor, ref_cpu: torch.Tensor) -> dict[str, Any]:
    numel = int(cand_cpu.numel())
    a64, b64 = cand_cpu.to(torch.float64), ref_cpu.to(torch.float64)
    same = (cand_cpu.view(torch.int16) == ref_cpu.view(torch.int16)) if cand_cpu.dtype == ref_cpu.dtype == torch.bfloat16 else (a64 == b64)
    bit_match = int(same.sum().item())
    diff = a64 - b64
    max_abs = float(diff.abs().max().item())
    d_sq, a_sq, b_sq = float(diff.square().sum().item()), float(a64.square().sum().item()), float(b64.square().sum().item())
    d_n, a_n, b_n = (math.sqrt(v) if v >= 0.0 else float("nan") for v in (d_sq, a_sq, b_sq))
    rel_l2 = (d_n / b_n) if b_n > 0.0 else (0.0 if d_n == 0.0 else float("nan"))
    cos = (float((a64 * b64).sum().item()) / (a_n * b_n)) if (a_n * b_n) > 0.0 else float("nan")
    return {"numel": numel, "bit_match": bit_match, "bit_match_frac": float(bit_match / numel) if numel > 0 else 0.0, "max_abs": _jfloat(max_abs), "rel_l2": _jfloat(rel_l2), "cos": _jfloat(cos)}


def _run_cfg(
    cfg: int,
    name: str,
    prog_id: int,
    digest: str,
    rdata_entry: str,
    k: int,
    n: int,
    shape_seed: int,
    grid: tuple[int, int, int],
    kernel: Any,
    w_gpu: torch.Tensor,
    ws_x: torch.Tensor,
    ws_y: torch.Tensor,
    x_cpu: torch.Tensor,
    x_gpu: torch.Tensor,
    cpp_y: torch.Tensor,
    ref_f32: torch.Tensor,
    g_r: dict[str, Any],
    env: dict[str, Any],
) -> dict[str, Any]:
    device = env["device"]
    x_gpu.copy_(x_cpu)

    def run_triton() -> None:
        kernel[grid](
            env["dummy"],
            env["dummy"],
            0,
            M,
            env["offsets"],
            env["rdata"],
            env["workspace"],
            0,
            num_warps=NUM_WARPS,
        )

    def run_cpp() -> None:
        stream = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
        rc = int(
            env["fm_dense"](
                cfg,
                k,
                n,
                ctypes.c_void_p(x_gpu.data_ptr()),
                ctypes.c_void_p(w_gpu.data_ptr()),
                ctypes.c_void_p(cpp_y.data_ptr()),
                stream,
            )
        )
        if rc != 0:
            raise RuntimeError(f"fm_dense(cfg={cfg}) failed with rc={rc}")

    for _ in range(env["warmup"]):
        ws_x.copy_(x_gpu)
        run_triton()
        run_cpp()
    torch.cuda.synchronize(device)
    triton_ms: list[float] = []
    cpp_ms: list[float] = []
    orders: list[str] = []
    for idx in range(env["pairs"]):
        if idx % 2 == 0:
            orders.append("AB")
            ws_x.copy_(x_gpu)
            triton_ms.append(_time_cuda(run_triton, device))
            cpp_ms.append(_time_cuda(run_cpp, device))
        else:
            orders.append("BA")
            cpp_ms.append(_time_cuda(run_cpp, device))
            ws_x.copy_(x_gpu)
            triton_ms.append(_time_cuda(run_triton, device))
    ws_y.fill_(float("nan"))
    ws_x.copy_(x_gpu)
    run_triton()
    cpp_y.fill_(float("nan"))
    run_cpp()
    torch.cuda.synchronize(device)
    triton_cpu = ws_y.detach().cpu().clone()
    cpp_cpu = cpp_y.detach().cpu().clone()
    ref_idx = env["ref_idx"]
    g_t = _guard(triton_cpu)
    g_c = _guard(cpp_cpu)
    cmp_full = _compare(cpp_cpu, triton_cpu)
    cmp_t_ref = _compare(triton_cpu.index_select(0, ref_idx), ref_f32)
    cmp_c_ref = _compare(cpp_cpu.index_select(0, ref_idx), ref_f32)
    stats_ok = all(
        c[f] is not None
        for c in (cmp_full, cmp_t_ref, cmp_c_ref)
        for f in ("max_abs", "rel_l2", "cos")
    )
    case_ok = g_t["passed"] and g_c["passed"] and g_r["passed"] and stats_ok
    t_med = float(statistics.median(triton_ms))
    c_med = float(statistics.median(cpp_ms))
    return {
        "cfg": cfg,
        "name": name,
        "program": f"flagmega_main_program_{prog_id}",
        "sha256": digest,
        "rdata_entry": rdata_entry,
        "shape": [M, k, n],
        "shape_seed": shape_seed,
        "grid": list(grid),
        "timing": {
            "orders": orders,
            "triton_ms": triton_ms,
            "cpp_ms": cpp_ms,
            "triton_median_ms": t_med,
            "cpp_median_ms": c_med,
            "speedup_vs_triton": _jfloat(t_med / c_med if c_med > 0.0 else float("nan")),
        },
        "guards": {"triton": g_t, "cpp": g_c, "cpu_ref": g_r},
        "cpp_vs_triton": cmp_full,
        "triton_vs_cpu_ref": cmp_t_ref,
        "cpp_vs_cpu_ref": cmp_c_ref,
        "passed": case_ok,
    }


def _run_shape(case: tuple[int, str, str, int, int, int, int, int, int], env: dict[str, Any]) -> list[dict[str, Any]]:
    shape_id, name, prefix, prog_id, k, n, delta, x_stride, y_stride = case
    device = env["device"]
    kernel, digest = _load_program(env["artifact_dir"], prefix, prog_id)
    offset = BASE_OFFSET + delta
    nbytes = k * n * 2
    if (offset, nbytes) not in env["rdata_index"]:
        raise RuntimeError(f"rdata.index.json missing ({offset}, {nbytes}) for {name}")
    rdata_entry = env["rdata_index"][(offset, nbytes)]
    w_np = np.fromfile(str(env["rdata_path"]), dtype=np.uint8, count=nbytes, offset=offset)
    if w_np.size != nbytes:
        raise RuntimeError(f"Short read for {name}: got {w_np.size}, expected {nbytes}")
    w_gpu = env["rdata"][offset : offset + nbytes]
    w_gpu.copy_(torch.from_numpy(w_np))
    x_off = 16384 + M * x_stride
    y_off = 16384 + M * y_stride
    ws_x = env["ws_bf16"][x_off : x_off + M * k].view(M, k)
    ws_y = env["ws_bf16"][y_off : y_off + M * n].view(M, n)
    if not (w_gpu.is_contiguous() and ws_x.is_contiguous() and ws_y.is_contiguous()):
        raise RuntimeError(f"Non-contiguous GPU buffer for {name}")
    shape_seed = env["seed"] + shape_id
    gen = torch.Generator(device="cpu").manual_seed(shape_seed)
    x_cpu = torch.randn((M, k), generator=gen, dtype=torch.float32).to(torch.bfloat16).contiguous()
    x_gpu = torch.empty((M, k), dtype=torch.bfloat16, device=device)
    cpp_y = torch.empty((M, n), dtype=torch.bfloat16, device=device)
    grid = ((M // 2) * (n // 64), 1, 1)
    ref_idx = env["ref_idx"]
    w_f32 = torch.from_numpy(w_np).view(torch.bfloat16).view(k // 16, n, 16).permute(0, 2, 1).reshape(k, n).to(torch.float32)
    ref_f32 = x_cpu.index_select(0, ref_idx).to(torch.float32) @ w_f32
    g_r = _guard(ref_f32)
    return [
        _run_cfg(
            cfg=cfg,
            name=name,
            prog_id=prog_id,
            digest=digest,
            rdata_entry=rdata_entry,
            k=k,
            n=n,
            shape_seed=shape_seed,
            grid=grid,
            kernel=kernel,
            w_gpu=w_gpu,
            ws_x=ws_x,
            ws_y=ws_y,
            x_cpu=x_cpu,
            x_gpu=x_gpu,
            cpp_y=cpp_y,
            ref_f32=ref_f32,
            g_r=g_r,
            env=env,
        )
        for cfg in CFGS
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="MR100 BF16 dense benchmark: R39 Triton vs C++ fm_dense.")
    parser.add_argument("--artifact", type=Path, default=Path("real39"))
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=7)
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()
    if args.warmup < 1 or args.pairs < 7:
        parser.error("--warmup must be >= 1 and --pairs must be >= 7")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    artifact_dir, lib_path = args.artifact.resolve(), args.lib.resolve()
    rdata_path = artifact_dir / "assets" / "rdata.bin"
    if not lib_path.is_file() or not rdata_path.is_file():
        raise FileNotFoundError(f"Missing --lib ({lib_path}) or rdata.bin ({rdata_path})")
    fm_dense = ctypes.CDLL(str(lib_path)).fm_dense
    fm_dense.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    fm_dense.restype = ctypes.c_int
    workspace = torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device=device)
    env = {
        "artifact_dir": artifact_dir, "rdata_path": rdata_path, "rdata_index": _load_rdata_index(artifact_dir), "fm_dense": fm_dense,
        "rdata": torch.empty(RDATA_BYTES, dtype=torch.uint8, device=device), "workspace": workspace, "ws_bf16": workspace.view(torch.bfloat16),
        "offsets": torch.tensor(OFFSETS_INIT, dtype=torch.int64, device=device), "dummy": torch.empty(1, dtype=torch.int64, device=device),
        "ref_idx": torch.tensor(REF_ROWS, dtype=torch.int64), "warmup": args.warmup, "pairs": args.pairs, "seed": args.seed, "device": device,
    }
    cases_out: list[dict[str, Any]] = []
    for case in CASES:
        cases_out.extend(_run_shape(case, env))
    all_passed = all(c["passed"] for c in cases_out)
    summary: dict[str, dict[str, Any]] = {}
    for cfg in CFGS:
        grp = [c for c in cases_out if c["cfg"] == cfg]
        t_sum = float(sum(c["timing"]["triton_median_ms"] for c in grp))
        c_sum = float(sum(c["timing"]["cpp_median_ms"] for c in grp))
        summary[str(cfg)] = {
            "cfg": cfg,
            "num_cases": len(grp),
            "all_passed": all(c["passed"] for c in grp),
            "triton_sum_median_ms": t_sum,
            "cpp_sum_median_ms": c_sum,
            "speedup_vs_triton": _jfloat(t_sum / c_sum if c_sum > 0.0 else float("nan")),
        }
    report = {
        "device": torch.cuda.get_device_name(device),
        "artifact": str(artifact_dir),
        "lib": str(lib_path),
        "m": M,
        "warmup": args.warmup,
        "pairs": args.pairs,
        "seed": args.seed,
        "cfgs": list(CFGS),
        "ref_rows": list(REF_ROWS),
        "all_passed": all_passed,
        "summary": summary,
        "cases": cases_out,
    }
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
