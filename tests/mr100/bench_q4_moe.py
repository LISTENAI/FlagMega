# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Standalone MR100 Q4_0 MoE operator A/B benchmark against unedited R39 Triton kernels."""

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
import torch.nn.functional as F

NUM_TOKENS = 2048
TOP_K = 8
NUM_ROWS = NUM_TOKENS * TOP_K
HIDDEN_DIM = 2048
INTER_DIM = 512
NUM_EXPERTS = 256

Q4_0_BLOCK_ELEMS = 32
Q4_0_BLOCK_BYTES = 18

RDATA_TOTAL_BYTES = 23598791680
WORKSPACE_BYTES = 320 * 1024 * 1024
OFFSETS_INIT = (0, 1017274880, 0, 0, 0)

DOWN_OFFSET = 1017274880
GATE_OFFSET = 1168541184
UP_OFFSET = 1319536128
WEIGHT_NBYTES = 150994944

N87_OFFSET = 22570553600
N87_COUNT = 256
N87_NBYTES = N87_COUNT * 4

WS_X_ELEM_OFFSET = 16384 + 2048 * 12288
WS_IDS_ELEM_OFFSET = 4096 + 2048 * 14848
WS_GATE_OUT_ELEM_OFFSET = 16384 + 2048 * 8192
WS_DOWN_OUT_ELEM_OFFSET = 8192 + 2048 * 6144

GATE_GRID = (262144, 1, 1)
DOWN_GRID = (1048576, 1, 1)
NUM_WARPS = 4

SCRATCH_INT32_LEN = 1 << 20

PROG_GLOBS = ("52ee9e5ad*.py", "3e65903c*.py")


def _json_float(value: float) -> float | None:
    if not math.isfinite(value):
        return None
    return float(value)


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _load_module_verified(path: Path) -> tuple[Any, str]:
    digest = _sha256_file(path)
    if digest != path.stem:
        raise RuntimeError(
            f"Program SHA256 mismatch for {path}: digest={digest}, stem={path.stem}"
        )
    mod_name = f"r39_prog_{path.stem[:16]}"
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module, digest


def load_r39_programs(artifact_dir: Path) -> tuple[Any, Any, dict[str, Any]]:
    programs_dir = artifact_dir / "programs"
    if not programs_dir.is_dir():
        raise FileNotFoundError(f"Missing programs directory: {programs_dir}")

    matched_paths: list[Path] = []
    for pattern in PROG_GLOBS:
        matches = sorted(programs_dir.glob(pattern))
        if len(matches) != 1:
            raise RuntimeError(
                f"Expected exactly 1 match for {pattern} in {programs_dir}, found {len(matches)}"
            )
        matched_paths.append(matches[0])

    prog_58 = None
    prog_59 = None
    prog_meta: dict[str, Any] = {}

    for path in matched_paths:
        module, digest = _load_module_verified(path)
        has_58 = hasattr(module, "flagmega_main_program_58")
        has_59 = hasattr(module, "flagmega_main_program_59")
        if has_58:
            prog_58 = module.flagmega_main_program_58
            prog_meta["program_58"] = {
                "path": str(path),
                "sha256": digest,
                "sha256_verified": True,
            }
        if has_59:
            prog_59 = module.flagmega_main_program_59
            prog_meta["program_59"] = {
                "path": str(path),
                "sha256": digest,
                "sha256_verified": True,
            }

    if prog_58 is None or prog_59 is None:
        raise RuntimeError(
            "Failed to locate both flagmega_main_program_58 and flagmega_main_program_59"
        )
    return prog_58, prog_59, prog_meta


def _extract_entry_offset_nbytes(record: dict[str, Any]) -> tuple[int | None, int | None]:
    offset = record.get("offset")
    if offset is None:
        offset = record.get("byte_offset")
    nbytes = record.get("nbytes")
    if nbytes is None:
        nbytes = record.get("byte_size")
    if nbytes is None:
        nbytes = record.get("size")
    if nbytes is None:
        nbytes = record.get("num_bytes")
    if nbytes is None:
        nbytes = record.get("size_bytes")
    if nbytes is None:
        nbytes = record.get("length")
    if offset is None or nbytes is None:
        return None, None
    return int(offset), int(nbytes)


def validate_rdata_index(artifact_dir: Path) -> dict[str, dict[str, Any]]:
    index_path = artifact_dir / "assets" / "rdata.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing rdata index: {index_path}")
    raw = json.loads(index_path.read_text(encoding="utf-8"))
    if "entries" not in raw:
        raise RuntimeError(f"Missing 'entries' key in {index_path}")
    entries = raw["entries"]

    indexed: dict[tuple[int, int], str] = {}
    if isinstance(entries, dict):
        for name, rec in entries.items():
            if not isinstance(rec, dict):
                continue
            off, sz = _extract_entry_offset_nbytes(rec)
            if off is not None and sz is not None:
                indexed[(off, sz)] = str(name)
    elif isinstance(entries, list):
        for idx, rec in enumerate(entries):
            if not isinstance(rec, dict):
                continue
            off, sz = _extract_entry_offset_nbytes(rec)
            if off is not None and sz is not None:
                label = (
                    rec.get("name")
                    or rec.get("symbol")
                    or rec.get("key")
                    or f"entry_{idx}"
                )
                indexed[(off, sz)] = str(label)
    else:
        raise RuntimeError(f"Unsupported entries type in {index_path}: {type(entries).__name__}")

    required = {
        "down": (DOWN_OFFSET, WEIGHT_NBYTES),
        "gate": (GATE_OFFSET, WEIGHT_NBYTES),
        "up": (UP_OFFSET, WEIGHT_NBYTES),
        "n87": (N87_OFFSET, N87_NBYTES),
    }

    verified: dict[str, dict[str, Any]] = {}
    for logical_name, key in required.items():
        if key not in indexed:
            raise RuntimeError(
                f"Required entry {logical_name} (offset={key[0]}, nbytes={key[1]}) "
                f"not found in {index_path}"
            )
        verified[logical_name] = {
            "index_entry": indexed[key],
            "offset": key[0],
            "nbytes": key[1],
        }
    return verified


def _read_rdata_slice(handle: Any, offset: int, nbytes: int, label: str) -> np.ndarray:
    handle.seek(offset)
    arr = np.fromfile(handle, dtype=np.uint8, count=nbytes)
    if arr.size != nbytes:
        raise RuntimeError(
            f"Short read for {label} at offset {offset}: expected {nbytes}, got {arr.size}"
        )
    return arr


def load_required_weights(
    artifact_dir: Path,
    rdata_gpu: torch.Tensor,
) -> dict[str, np.ndarray]:
    rdata_path = artifact_dir / "assets" / "rdata.bin"
    if not rdata_path.is_file():
        raise FileNotFoundError(f"Missing rdata.bin: {rdata_path}")
    file_size = rdata_path.stat().st_size
    min_needed = N87_OFFSET + N87_NBYTES
    if file_size < min_needed:
        raise RuntimeError(
            f"rdata.bin too small: {file_size} bytes, need at least {min_needed}"
        )

    expected_gate_bytes = (
        NUM_EXPERTS * INTER_DIM * (HIDDEN_DIM // Q4_0_BLOCK_ELEMS) * Q4_0_BLOCK_BYTES
    )
    expected_down_bytes = (
        NUM_EXPERTS * HIDDEN_DIM * (INTER_DIM // Q4_0_BLOCK_ELEMS) * Q4_0_BLOCK_BYTES
    )
    if expected_gate_bytes != WEIGHT_NBYTES or expected_down_bytes != WEIGHT_NBYTES:
        raise RuntimeError("Internal Q4_0 weight size mismatch")

    cpu_weights: dict[str, np.ndarray] = {}
    with rdata_path.open("rb") as handle:
        down_np = _read_rdata_slice(handle, DOWN_OFFSET, WEIGHT_NBYTES, "down")
        gate_np = _read_rdata_slice(handle, GATE_OFFSET, WEIGHT_NBYTES, "gate")
        up_np = _read_rdata_slice(handle, UP_OFFSET, WEIGHT_NBYTES, "up")
        n87_np = _read_rdata_slice(handle, N87_OFFSET, N87_NBYTES, "n87")

    n87_f32 = n87_np.view(np.float32)
    if n87_f32.shape != (N87_COUNT,) or not bool(np.all(n87_f32 == 1.0)):
        raise RuntimeError("n87 validation failed: expected 256 float32 ones")

    rdata_gpu[DOWN_OFFSET : DOWN_OFFSET + WEIGHT_NBYTES].copy_(torch.from_numpy(down_np))
    rdata_gpu[GATE_OFFSET : GATE_OFFSET + WEIGHT_NBYTES].copy_(torch.from_numpy(gate_np))
    rdata_gpu[UP_OFFSET : UP_OFFSET + WEIGHT_NBYTES].copy_(torch.from_numpy(up_np))
    rdata_gpu[N87_OFFSET : N87_OFFSET + N87_NBYTES].copy_(torch.from_numpy(n87_np))

    cpu_weights["down"] = down_np
    cpu_weights["gate"] = gate_np
    cpu_weights["up"] = up_np
    return cpu_weights


def build_inputs(seed: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    x_tok = torch.randn((NUM_TOKENS, HIDDEN_DIM), generator=gen, dtype=torch.float32)
    x_tok_bf16 = x_tok.to(torch.bfloat16)
    x_expanded = (
        x_tok_bf16.unsqueeze(1)
        .expand(NUM_TOKENS, TOP_K, HIDDEN_DIM)
        .reshape(NUM_ROWS, HIDDEN_DIM)
        .contiguous()
    )

    # Skewed random logits to induce a realistic mix of hot, warm, cold, and odd expert counts.
    perm = torch.randperm(NUM_EXPERTS, generator=gen)
    bias_profile = torch.linspace(2.2, -1.9, NUM_EXPERTS, dtype=torch.float32)
    expert_bias = torch.empty(NUM_EXPERTS, dtype=torch.float32)
    expert_bias[perm] = bias_profile
    expert_bias = expert_bias + 0.25 * torch.randn(
        NUM_EXPERTS, generator=gen, dtype=torch.float32
    )
    logits = torch.randn((NUM_TOKENS, NUM_EXPERTS), generator=gen, dtype=torch.float32)
    logits = logits + expert_bias.unsqueeze(0)
    ids_2d = torch.topk(logits, k=TOP_K, dim=-1).indices.to(torch.int64)
    ids_flat = ids_2d.reshape(NUM_ROWS).contiguous()

    counts = torch.bincount(ids_flat, minlength=NUM_EXPERTS)
    num_zero = int((counts == 0).sum().item())
    num_odd = int(((counts % 2) == 1).sum().item())
    stats = {
        "seed": seed,
        "num_tokens": NUM_TOKENS,
        "top_k": TOP_K,
        "num_rows": NUM_ROWS,
        "num_experts": NUM_EXPERTS,
        "min_expert_count": int(counts.min().item()),
        "max_expert_count": int(counts.max().item()),
        "median_expert_count": float(counts.to(torch.float32).median().item()),
        "num_zero_experts": num_zero,
        "num_odd_experts": num_odd,
    }
    return x_expanded, ids_flat, stats


def select_reference_rows(ids_cpu: torch.Tensor, max_rows: int) -> list[int]:
    counts = torch.bincount(ids_cpu, minlength=NUM_EXPERTS)
    selected: list[int] = []
    seen: set[int] = set()

    def _add_row(row_idx: int) -> None:
        if 0 <= row_idx < NUM_ROWS and row_idx not in seen and len(selected) < max_rows:
            seen.add(row_idx)
            selected.append(int(row_idx))

    _add_row(0)
    _add_row(NUM_ROWS - 1)

    # Pick rows from hottest expert.
    hot_expert = int(torch.argmax(counts).item())
    hot_rows = torch.nonzero(ids_cpu == hot_expert, as_tuple=False).view(-1).tolist()
    if hot_rows:
        _add_row(int(hot_rows[0]))
        _add_row(int(hot_rows[-1]))

    # Pick rows from experts with odd counts (smallest odd counts first).
    odd_experts = [
        (int(counts[e].item()), e)
        for e in range(NUM_EXPERTS)
        if int(counts[e].item()) % 2 == 1
    ]
    odd_experts.sort(key=lambda item: (item[0], item[1]))
    for _cnt, expert_id in odd_experts[: max(4, max_rows // 3)]:
        rows = torch.nonzero(ids_cpu == expert_id, as_tuple=False).view(-1).tolist()
        if rows:
            _add_row(int(rows[0]))

    # Fill remaining slots evenly across the full row range.
    if len(selected) < max_rows:
        stride = max(1, NUM_ROWS // max_rows)
        for row_idx in range(0, NUM_ROWS, stride):
            _add_row(row_idx)
            if len(selected) >= max_rows:
                break

    selected.sort()
    return selected


def dequantize_q4_0_expert(
    weight_bytes: np.ndarray,
    expert_id: int,
    out_dim: int,
    in_dim: int,
) -> torch.Tensor:
    blocks_per_row = in_dim // Q4_0_BLOCK_ELEMS
    expert_bytes = out_dim * blocks_per_row * Q4_0_BLOCK_BYTES
    start = expert_id * expert_bytes
    end = start + expert_bytes
    raw = weight_bytes[start:end].reshape(out_dim, blocks_per_row, Q4_0_BLOCK_BYTES)

    scale_bytes = np.ascontiguousarray(raw[:, :, :2])
    scales = scale_bytes.view(np.float16).reshape(out_dim, blocks_per_row).astype(np.float32)

    qs = raw[:, :, 2:]
    lo = (qs & 0x0F).astype(np.int32) - 8
    hi = ((qs >> 4) & 0x0F).astype(np.int32) - 8
    quants = np.concatenate([lo, hi], axis=-1).astype(np.float32)

    deq = (quants * scales[:, :, None]).reshape(out_dim, in_dim)
    return torch.from_numpy(np.ascontiguousarray(deq))


def compute_cpu_reference(
    selected_rows: list[int],
    x_expanded_cpu: torch.Tensor,
    ids_cpu: torch.Tensor,
    triton_gate_selected_cpu: torch.Tensor,
    cpu_weights: dict[str, np.ndarray],
) -> dict[str, torch.Tensor]:
    gate_cache: dict[int, torch.Tensor] = {}
    up_cache: dict[int, torch.Tensor] = {}
    down_cache: dict[int, torch.Tensor] = {}

    num_sel = len(selected_rows)
    gate_rounded = torch.empty((num_sel, INTER_DIM), dtype=torch.bfloat16)
    gate_unrounded = torch.empty((num_sel, INTER_DIM), dtype=torch.float32)
    down_indep_rounded = torch.empty((num_sel, HIDDEN_DIM), dtype=torch.float32)
    down_indep_unrounded = torch.empty((num_sel, HIDDEN_DIM), dtype=torch.float32)
    down_chained_rounded = torch.empty((num_sel, HIDDEN_DIM), dtype=torch.float32)
    down_chained_unrounded = torch.empty((num_sel, HIDDEN_DIM), dtype=torch.float32)

    for idx, row_id in enumerate(selected_rows):
        expert_id = int(ids_cpu[row_id].item())
        if expert_id not in gate_cache:
            gate_cache[expert_id] = dequantize_q4_0_expert(
                cpu_weights["gate"], expert_id, INTER_DIM, HIDDEN_DIM
            )
            up_cache[expert_id] = dequantize_q4_0_expert(
                cpu_weights["up"], expert_id, INTER_DIM, HIDDEN_DIM
            )
            down_cache[expert_id] = dequantize_q4_0_expert(
                cpu_weights["down"], expert_id, HIDDEN_DIM, INTER_DIM
            )

        w_gate = gate_cache[expert_id]
        w_up = up_cache[expert_id]
        w_down = down_cache[expert_id]

        x_row = x_expanded_cpu[row_id].to(torch.float32)
        gate_dot = torch.mv(w_gate, x_row)
        up_dot = torch.mv(w_up, x_row)

        # Unrounded FP32 gate+up+SiLU.
        gate_unrounded[idx] = F.silu(gate_dot) * up_dot

        # BF16-round each gate/up dot and SiLU output, then BF16 product.
        gate_bf16 = gate_dot.to(torch.bfloat16)
        up_bf16 = up_dot.to(torch.bfloat16)
        silu_bf16 = F.silu(gate_bf16.to(torch.float32)).to(torch.bfloat16)
        prod_bf16 = (silu_bf16.to(torch.float32) * up_bf16.to(torch.float32)).to(torch.bfloat16)
        gate_rounded[idx] = prod_bf16

        # Independent down: uses Triton gate output as input, no route prob.
        h_triton = triton_gate_selected_cpu[idx].to(torch.float32)
        down_indep_dot = torch.mv(w_down, h_triton)
        down_indep_unrounded[idx] = down_indep_dot
        down_indep_rounded[idx] = down_indep_dot.to(torch.bfloat16).to(torch.float32)

        # Chained down: uses CPU reference gate output, no route prob.
        down_ch_r_dot = torch.mv(w_down, prod_bf16.to(torch.float32))
        down_chained_rounded[idx] = down_ch_r_dot.to(torch.bfloat16).to(torch.float32)
        down_chained_unrounded[idx] = torch.mv(w_down, gate_unrounded[idx])

    return {
        "gate_rounded": gate_rounded,
        "gate_unrounded": gate_unrounded,
        "down_indep_rounded": down_indep_rounded,
        "down_indep_unrounded": down_indep_unrounded,
        "down_chained_rounded": down_chained_rounded,
        "down_chained_unrounded": down_chained_unrounded,
    }


def check_tensor_guard(tensor: torch.Tensor) -> dict[str, Any]:
    tensor_cpu = tensor.detach().cpu()
    numel = int(tensor_cpu.numel())
    nan_count = int(torch.isnan(tensor_cpu).sum().item())
    inf_count = int(torch.isinf(tensor_cpu).sum().item())
    finite = nan_count == 0 and inf_count == 0
    zero_count = int((tensor_cpu == 0).sum().item())
    all_zero = zero_count == numel
    t_f32 = tensor_cpu.to(torch.float32)
    rms_val = math.sqrt(float(t_f32.square().mean(dtype=torch.float64).item()))
    passed = finite and (not all_zero) and (rms_val > 0.0)
    return {
        "dtype": str(tensor_cpu.dtype),
        "shape": list(tensor_cpu.shape),
        "numel": numel,
        "finite": finite,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "all_zero": all_zero,
        "zero_count": zero_count,
        "zero_fraction": float(zero_count / numel) if numel > 0 else 0.0,
        "rms": _json_float(rms_val),
        "passed": passed,
    }


def compare_tensors(cand: torch.Tensor, ref: torch.Tensor) -> dict[str, Any]:
    if cand.shape != ref.shape:
        raise ValueError(f"Shape mismatch: cand={tuple(cand.shape)}, ref={tuple(ref.shape)}")
    cand_cpu = cand.detach().cpu()
    ref_cpu = ref.detach().cpu()
    numel = int(cand_cpu.numel())

    nan_cand = int(torch.isnan(cand_cpu).sum().item())
    inf_cand = int(torch.isinf(cand_cpu).sum().item())
    finite_cand = nan_cand == 0 and inf_cand == 0
    finite_ref = bool(torch.isfinite(ref_cpu).all().item())
    zero_cand = int((cand_cpu == 0).sum().item())
    all_zero_cand = zero_cand == numel

    same_bits_checked = False
    if cand_cpu.dtype == ref_cpu.dtype and cand_cpu.dtype == torch.bfloat16:
        cand_bits = cand_cpu.contiguous().view(torch.int16)
        ref_bits = ref_cpu.contiguous().view(torch.int16)
        exact_count = int((cand_bits == ref_bits).sum().item())
        same_bits_checked = True
    elif cand_cpu.dtype == ref_cpu.dtype and cand_cpu.dtype == torch.float32:
        cand_bits = cand_cpu.contiguous().view(torch.int32)
        ref_bits = ref_cpu.contiguous().view(torch.int32)
        exact_count = int((cand_bits == ref_bits).sum().item())
        same_bits_checked = True
    elif cand_cpu.dtype == ref_cpu.dtype:
        exact_count = int((cand_cpu == ref_cpu).sum().item())
    else:
        exact_count = int(
            (cand_cpu.to(torch.float32) == ref_cpu.to(torch.float32)).sum().item()
        )

    cand_f32 = cand_cpu.to(torch.float32)
    ref_f32 = ref_cpu.to(torch.float32)
    diff = cand_f32 - ref_f32

    max_abs = float(diff.abs().max().item())
    mean_abs = float(diff.abs().mean(dtype=torch.float64).item())

    diff_sq = float(diff.square().sum(dtype=torch.float64).item())
    ref_sq = float(ref_f32.square().sum(dtype=torch.float64).item())
    cand_sq = float(cand_f32.square().sum(dtype=torch.float64).item())
    dot_val = float((cand_f32 * ref_f32).sum(dtype=torch.float64).item())

    diff_norm = math.sqrt(diff_sq) if diff_sq >= 0.0 else float("nan")
    ref_norm = math.sqrt(ref_sq) if ref_sq >= 0.0 else float("nan")
    cand_norm = math.sqrt(cand_sq) if cand_sq >= 0.0 else float("nan")

    if ref_norm == 0.0:
        rel_l2 = 0.0 if diff_norm == 0.0 else float("nan")
    else:
        rel_l2 = diff_norm / ref_norm

    denom = cand_norm * ref_norm
    if denom == 0.0:
        cos_sim = float("nan")
    else:
        cos_sim = dot_val / denom

    is_bit_exact = (
        same_bits_checked
        and finite_cand
        and finite_ref
        and (exact_count == numel)
        and (max_abs == 0.0)
    )

    return {
        "cand_dtype": str(cand_cpu.dtype),
        "ref_dtype": str(ref_cpu.dtype),
        "numel": numel,
        "finite_cand": finite_cand,
        "finite_ref": finite_ref,
        "nan_count_cand": nan_cand,
        "inf_count_cand": inf_cand,
        "all_zero_cand": all_zero_cand,
        "zero_count_cand": zero_cand,
        "zero_fraction_cand": float(zero_cand / numel) if numel > 0 else 0.0,
        "exact_count": exact_count,
        "exact_fraction": float(exact_count / numel) if numel > 0 else 0.0,
        "is_bit_exact": is_bit_exact,
        "max_abs": _json_float(max_abs),
        "mean_abs": _json_float(mean_abs),
        "rel_l2": _json_float(rel_l2),
        "cos": _json_float(cos_sim),
        "cand_rms": _json_float(cand_norm / math.sqrt(numel)) if numel > 0 else None,
        "ref_rms": _json_float(ref_norm / math.sqrt(numel)) if numel > 0 else None,
    }


class CppMoELib:
    """Thin ctypes wrapper for the MR100 Q4_0 MoE C ABI."""

    def __init__(self, lib_path: Path) -> None:
        if not lib_path.is_file():
            raise FileNotFoundError(f"Shared library not found: {lib_path}")
        self.path = lib_path
        lib = ctypes.CDLL(str(lib_path))

        self._fm_group = lib.fm_group
        self._fm_group.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._fm_group.restype = ctypes.c_int

        self._fm_gate = lib.fm_gate
        self._fm_gate.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._fm_gate.restype = ctypes.c_int

        self._fm_down = lib.fm_down
        self._fm_down.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._fm_down.restype = ctypes.c_int

    def group(self, ids: torch.Tensor, scratch: torch.Tensor, stream_ptr: int) -> None:
        rc = int(
            self._fm_group(
                ctypes.c_void_p(ids.data_ptr()),
                ctypes.c_void_p(scratch.data_ptr()),
                ctypes.c_void_p(stream_ptr),
            )
        )
        if rc != 0:
            raise RuntimeError(f"fm_group failed with return code {rc}")

    def gate(
        self,
        x: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        scratch: torch.Tensor,
        y: torch.Tensor,
        stream_ptr: int,
    ) -> None:
        rc = int(
            self._fm_gate(
                ctypes.c_void_p(x.data_ptr()),
                ctypes.c_void_p(w_gate.data_ptr()),
                ctypes.c_void_p(w_up.data_ptr()),
                ctypes.c_void_p(scratch.data_ptr()),
                ctypes.c_void_p(y.data_ptr()),
                ctypes.c_void_p(stream_ptr),
            )
        )
        if rc != 0:
            raise RuntimeError(f"fm_gate failed with return code {rc}")

    def down(
        self,
        x: torch.Tensor,
        w_down: torch.Tensor,
        scratch: torch.Tensor,
        y: torch.Tensor,
        stream_ptr: int,
    ) -> None:
        rc = int(
            self._fm_down(
                ctypes.c_void_p(x.data_ptr()),
                ctypes.c_void_p(w_down.data_ptr()),
                ctypes.c_void_p(scratch.data_ptr()),
                ctypes.c_void_p(y.data_ptr()),
                ctypes.c_void_p(stream_ptr),
            )
        )
        if rc != 0:
            raise RuntimeError(f"fm_down failed with return code {rc}")


def summarize_times(times_ms: list[float]) -> dict[str, Any]:
    return {
        "samples": len(times_ms),
        "raw_ms": [float(t) for t in times_ms],
        "median_ms": float(statistics.median(times_ms)),
        "min_ms": float(min(times_ms)),
        "max_ms": float(max(times_ms)),
        "mean_ms": float(statistics.fmean(times_ms)),
    }


def summarize_ab(
    triton_ms: list[float],
    cpp_ms: list[float],
    pair_orders: list[str],
) -> dict[str, Any]:
    triton_med = float(statistics.median(triton_ms))
    cpp_med = float(statistics.median(cpp_ms))
    ratio_t_over_c = (triton_med / cpp_med) if cpp_med > 0.0 else float("nan")
    ratio_c_over_t = (cpp_med / triton_med) if triton_med > 0.0 else float("nan")
    return {
        "pairs": len(pair_orders),
        "pair_orders": pair_orders,
        "triton": summarize_times(triton_ms),
        "cpp": summarize_times(cpp_ms),
        "ratio": _json_float(ratio_t_over_c),
        "ratio_cpp_over_triton": _json_float(ratio_c_over_t),
        "ratio_definition": "triton_median_ms / cpp_median_ms (>1.0 means cpp faster)",
    }


def _run_triton_gate(
    prog_58: Any,
    dummy: torch.Tensor,
    offsets: torch.Tensor,
    rdata: torch.Tensor,
    workspace: torch.Tensor,
) -> None:
    prog_58[GATE_GRID](
        dummy,
        dummy,
        0,
        NUM_TOKENS,
        offsets,
        rdata,
        workspace,
        0,
        num_warps=NUM_WARPS,
    )


def _run_triton_down(
    prog_59: Any,
    dummy: torch.Tensor,
    offsets: torch.Tensor,
    rdata: torch.Tensor,
    workspace: torch.Tensor,
) -> None:
    prog_59[DOWN_GRID](
        dummy,
        dummy,
        0,
        NUM_TOKENS,
        offsets,
        rdata,
        workspace,
        0,
        num_warps=NUM_WARPS,
    )


def _time_single_cuda(fn: Any, device: torch.device) -> float:
    torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end))


def _time_cpp_route_and_gate(
    cpp_lib: CppMoELib,
    ws_ids: torch.Tensor,
    x_gpu: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    scratch: torch.Tensor,
    cpp_gate_out: torch.Tensor,
    device: torch.device,
) -> tuple[float, float, float]:
    stream_ptr = torch.cuda.current_stream(device).cuda_stream
    torch.cuda.synchronize(device)
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e2 = torch.cuda.Event(enable_timing=True)
    e0.record()
    cpp_lib.group(ws_ids, scratch, stream_ptr)
    e1.record()
    cpp_lib.gate(x_gpu, w_gate, w_up, scratch, cpp_gate_out, stream_ptr)
    e2.record()
    e2.synchronize()
    route_ms = float(e0.elapsed_time(e1))
    gate_only_ms = float(e1.elapsed_time(e2))
    total_ms = float(e0.elapsed_time(e2))
    return route_ms, gate_only_ms, total_ms


def benchmark_gate(
    prog_58: Any,
    dummy: torch.Tensor,
    offsets: torch.Tensor,
    rdata: torch.Tensor,
    workspace: torch.Tensor,
    ws_x: torch.Tensor,
    ws_ids: torch.Tensor,
    x_expanded_gpu: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    cpp_lib: CppMoELib | None,
    scratch: torch.Tensor | None,
    cpp_gate_out: torch.Tensor | None,
    warmup: int,
    pairs: int,
    device: torch.device,
) -> dict[str, Any]:
    for _ in range(warmup):
        ws_x.copy_(x_expanded_gpu)
        _run_triton_gate(prog_58, dummy, offsets, rdata, workspace)
        if cpp_lib is not None and scratch is not None and cpp_gate_out is not None:
            stream_ptr = torch.cuda.current_stream(device).cuda_stream
            cpp_lib.group(ws_ids, scratch, stream_ptr)
            cpp_lib.gate(x_expanded_gpu, w_gate, w_up, scratch, cpp_gate_out, stream_ptr)
    torch.cuda.synchronize(device)

    triton_times: list[float] = []
    if cpp_lib is None or scratch is None or cpp_gate_out is None:
        for _ in range(pairs):
            ws_x.copy_(x_expanded_gpu)
            ms = _time_single_cuda(
                lambda: _run_triton_gate(prog_58, dummy, offsets, rdata, workspace),
                device,
            )
            triton_times.append(ms)
        return {"triton": summarize_times(triton_times)}

    cpp_total_times: list[float] = []
    cpp_route_inline_times: list[float] = []
    cpp_gate_only_times: list[float] = []
    pair_orders: list[str] = []

    for pair_idx in range(pairs):
        if pair_idx % 2 == 0:
            pair_orders.append("AB")
            ws_x.copy_(x_expanded_gpu)
            t_ms = _time_single_cuda(
                lambda: _run_triton_gate(prog_58, dummy, offsets, rdata, workspace),
                device,
            )
            r_ms, g_ms, rg_ms = _time_cpp_route_and_gate(
                cpp_lib,
                ws_ids,
                x_expanded_gpu,
                w_gate,
                w_up,
                scratch,
                cpp_gate_out,
                device,
            )
        else:
            pair_orders.append("BA")
            r_ms, g_ms, rg_ms = _time_cpp_route_and_gate(
                cpp_lib,
                ws_ids,
                x_expanded_gpu,
                w_gate,
                w_up,
                scratch,
                cpp_gate_out,
                device,
            )
            ws_x.copy_(x_expanded_gpu)
            t_ms = _time_single_cuda(
                lambda: _run_triton_gate(prog_58, dummy, offsets, rdata, workspace),
                device,
            )
        triton_times.append(t_ms)
        cpp_route_inline_times.append(r_ms)
        cpp_gate_only_times.append(g_ms)
        cpp_total_times.append(rg_ms)

    result = summarize_ab(triton_times, cpp_total_times, pair_orders)
    result["cpp_breakdown"] = {
        "route_inline": summarize_times(cpp_route_inline_times),
        "gate_only": summarize_times(cpp_gate_only_times),
        "route_plus_gate_incl_silu": summarize_times(cpp_total_times),
    }
    return result


def benchmark_route_standalone(
    cpp_lib: CppMoELib,
    ws_ids: torch.Tensor,
    scratch: torch.Tensor,
    warmup: int,
    pairs: int,
    device: torch.device,
) -> dict[str, Any]:
    stream_ptr = torch.cuda.current_stream(device).cuda_stream
    for _ in range(warmup):
        cpp_lib.group(ws_ids, scratch, stream_ptr)
    torch.cuda.synchronize(device)

    times: list[float] = []
    for _ in range(pairs):
        ms = _time_single_cuda(
            lambda: cpp_lib.group(
                ws_ids, scratch, torch.cuda.current_stream(device).cuda_stream
            ),
            device,
        )
        times.append(ms)
    return summarize_times(times)


def benchmark_down(
    prog_59: Any,
    dummy: torch.Tensor,
    offsets: torch.Tensor,
    rdata: torch.Tensor,
    workspace: torch.Tensor,
    ws_x: torch.Tensor,
    ws_gate_out: torch.Tensor,
    ws_ids: torch.Tensor,
    x_expanded_gpu: torch.Tensor,
    triton_gate_out_gpu: torch.Tensor,
    w_down: torch.Tensor,
    cpp_lib: CppMoELib | None,
    scratch: torch.Tensor | None,
    cpp_down_out: torch.Tensor | None,
    warmup: int,
    pairs: int,
    device: torch.device,
) -> dict[str, Any]:
    ws_gate_out.copy_(triton_gate_out_gpu)
    if cpp_lib is not None and scratch is not None:
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        cpp_lib.group(ws_ids, scratch, stream_ptr)
    torch.cuda.synchronize(device)

    for _ in range(warmup):
        ws_x.copy_(x_expanded_gpu)
        _run_triton_down(prog_59, dummy, offsets, rdata, workspace)
        if cpp_lib is not None and scratch is not None and cpp_down_out is not None:
            stream_ptr = torch.cuda.current_stream(device).cuda_stream
            cpp_lib.down(triton_gate_out_gpu, w_down, scratch, cpp_down_out, stream_ptr)
    ws_x.copy_(x_expanded_gpu)
    torch.cuda.synchronize(device)

    triton_times: list[float] = []
    if cpp_lib is None or scratch is None or cpp_down_out is None:
        for _ in range(pairs):
            ws_x.copy_(x_expanded_gpu)
            ms = _time_single_cuda(
                lambda: _run_triton_down(prog_59, dummy, offsets, rdata, workspace),
                device,
            )
            triton_times.append(ms)
        ws_x.copy_(x_expanded_gpu)
        torch.cuda.synchronize(device)
        return {"triton": summarize_times(triton_times)}

    cpp_times: list[float] = []
    pair_orders: list[str] = []

    for pair_idx in range(pairs):
        if pair_idx % 2 == 0:
            pair_orders.append("AB")
            ws_x.copy_(x_expanded_gpu)
            t_ms = _time_single_cuda(
                lambda: _run_triton_down(prog_59, dummy, offsets, rdata, workspace),
                device,
            )
            c_ms = _time_single_cuda(
                lambda: cpp_lib.down(
                    triton_gate_out_gpu,
                    w_down,
                    scratch,
                    cpp_down_out,
                    torch.cuda.current_stream(device).cuda_stream,
                ),
                device,
            )
        else:
            pair_orders.append("BA")
            c_ms = _time_single_cuda(
                lambda: cpp_lib.down(
                    triton_gate_out_gpu,
                    w_down,
                    scratch,
                    cpp_down_out,
                    torch.cuda.current_stream(device).cuda_stream,
                ),
                device,
            )
            ws_x.copy_(x_expanded_gpu)
            t_ms = _time_single_cuda(
                lambda: _run_triton_down(prog_59, dummy, offsets, rdata, workspace),
                device,
            )
        triton_times.append(t_ms)
        cpp_times.append(c_ms)

    ws_x.copy_(x_expanded_gpu)
    torch.cuda.synchronize(device)
    return summarize_ab(triton_times, cpp_times, pair_orders)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone MR100 Q4_0 MoE operator A/B benchmark vs R39 Triton kernels."
    )
    parser.add_argument(
        "--artifact",
        type=Path,
        default=Path("real39"),
        help="Path to prior verified R39 FlagMega artifact directory (default: real39).",
    )
    parser.add_argument(
        "--lib",
        type=Path,
        default=None,
        help="Path to compiled MR100 C++ shared library (.so) exporting fm_group/fm_gate/fm_down.",
    )
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="Run only R39 Triton baseline verification and timing without C++ candidate.",
    )
    parser.add_argument(
        "--pairs",
        type=int,
        default=7,
        help="Number of alternating AB/BA CUDA-event pairs per operator (must be >= 7).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=3,
        help="Number of warmup iterations per operator (default: 3).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261223,
        help="CPU PRNG seed for synthetic x and skewed top-8 routing logits.",
    )
    parser.add_argument(
        "--ref-rows",
        type=int,
        default=24,
        help="Number of real rows evaluated in the independent CPU FP32 Q4_0 reference.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="CUDA device string (default: cuda:0).",
    )
    parser.add_argument(
        "--require-exact",
        action="store_true",
        help=(
            "Exit nonzero if any full C++ vs Triton comparison "
            "(gate, down_indep, down_chained) is not bit-exact."
        ),
    )
    args = parser.parse_args()
    if args.pairs < 7:
        parser.error("--pairs must be >= 7")
    if args.warmup < 1:
        parser.error("--warmup must be >= 1")
    if args.ref_rows < 1:
        parser.error("--ref-rows must be >= 1")
    if not args.baseline_only and args.lib is None:
        parser.error("Provide --lib <path.so> or pass --baseline-only")
    if args.baseline_only and args.require_exact:
        parser.error("--require-exact requires --lib and cannot be used with --baseline-only")
    return args


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for bench_q4_moe.py")

    device = torch.device(args.device)
    torch.cuda.set_device(device)

    artifact_dir = args.artifact.resolve()
    prog_58, prog_59, prog_meta = load_r39_programs(artifact_dir)
    index_meta = validate_rdata_index(artifact_dir)

    cpp_lib: CppMoELib | None = None
    if not args.baseline_only and args.lib is not None:
        cpp_lib = CppMoELib(args.lib.resolve())

    # Allocate R39 runtime buffers on GPU.
    rdata = torch.empty(RDATA_TOTAL_BYTES, dtype=torch.uint8, device=device)
    workspace = torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device=device)
    offsets = torch.tensor(OFFSETS_INIT, dtype=torch.int64, device=device)
    dummy = torch.zeros(16, dtype=torch.int64, device=device)

    cpu_weights = load_required_weights(artifact_dir, rdata)

    # Direct sliced Q4_0 weight views on rdata (no packing or duplication).
    w_down = rdata[DOWN_OFFSET : DOWN_OFFSET + WEIGHT_NBYTES]
    w_gate = rdata[GATE_OFFSET : GATE_OFFSET + WEIGHT_NBYTES]
    w_up = rdata[UP_OFFSET : UP_OFFSET + WEIGHT_NBYTES]
    if not (w_down.is_contiguous() and w_gate.is_contiguous() and w_up.is_contiguous()):
        raise RuntimeError("Weight slices on rdata must be contiguous")

    # Workspace views matching exact R39 layout.
    ws_bf16 = workspace.view(torch.bfloat16)
    ws_fp32 = workspace.view(torch.float32)
    ws_i64 = workspace.view(torch.int64)

    ws_x = ws_bf16[WS_X_ELEM_OFFSET : WS_X_ELEM_OFFSET + NUM_ROWS * HIDDEN_DIM].view(
        NUM_ROWS, HIDDEN_DIM
    )
    ws_ids = ws_i64[WS_IDS_ELEM_OFFSET : WS_IDS_ELEM_OFFSET + NUM_ROWS]
    ws_gate_out = ws_bf16[
        WS_GATE_OUT_ELEM_OFFSET : WS_GATE_OUT_ELEM_OFFSET + NUM_ROWS * INTER_DIM
    ].view(NUM_ROWS, INTER_DIM)
    ws_down_out = ws_fp32[
        WS_DOWN_OUT_ELEM_OFFSET : WS_DOWN_OUT_ELEM_OFFSET + NUM_ROWS * HIDDEN_DIM
    ].view(NUM_ROWS, HIDDEN_DIM)
    if not (
        ws_x.is_contiguous()
        and ws_ids.is_contiguous()
        and ws_gate_out.is_contiguous()
        and ws_down_out.is_contiguous()
    ):
        raise RuntimeError("Workspace tensor views must be contiguous")

    # Generate seeded CPU inputs and copy to GPU.
    x_expanded_cpu, ids_cpu, input_stats = build_inputs(args.seed)
    x_expanded_gpu = x_expanded_cpu.to(device=device, non_blocking=False)
    ws_ids.copy_(ids_cpu)

    scratch: torch.Tensor | None = None
    cpp_gate_out: torch.Tensor | None = None
    cpp_down_out: torch.Tensor | None = None
    if cpp_lib is not None:
        scratch = torch.full((SCRATCH_INT32_LEN,), -1, dtype=torch.int32, device=device)
        cpp_gate_out = torch.empty(
            (NUM_ROWS, INTER_DIM), dtype=torch.bfloat16, device=device
        )
        cpp_down_out = torch.empty(
            (NUM_ROWS, HIDDEN_DIM), dtype=torch.float32, device=device
        )

    # 1. Warmup and alternating AB/BA CUDA-event timing (before CPU validation).
    timing: dict[str, Any] = {}
    timing["gate_route_incl_silu"] = benchmark_gate(
        prog_58=prog_58,
        dummy=dummy,
        offsets=offsets,
        rdata=rdata,
        workspace=workspace,
        ws_x=ws_x,
        ws_ids=ws_ids,
        x_expanded_gpu=x_expanded_gpu,
        w_gate=w_gate,
        w_up=w_up,
        cpp_lib=cpp_lib,
        scratch=scratch,
        cpp_gate_out=cpp_gate_out,
        warmup=args.warmup,
        pairs=args.pairs,
        device=device,
    )
    torch.cuda.synchronize(device)
    triton_gate_out_gpu = ws_gate_out.clone()

    if cpp_lib is not None and scratch is not None:
        timing["route_standalone"] = benchmark_route_standalone(
            cpp_lib=cpp_lib,
            ws_ids=ws_ids,
            scratch=scratch,
            warmup=args.warmup,
            pairs=args.pairs,
            device=device,
        )

    timing["down"] = benchmark_down(
        prog_59=prog_59,
        dummy=dummy,
        offsets=offsets,
        rdata=rdata,
        workspace=workspace,
        ws_x=ws_x,
        ws_gate_out=ws_gate_out,
        ws_ids=ws_ids,
        x_expanded_gpu=x_expanded_gpu,
        triton_gate_out_gpu=triton_gate_out_gpu,
        w_down=w_down,
        cpp_lib=cpp_lib,
        scratch=scratch,
        cpp_down_out=cpp_down_out,
        warmup=args.warmup,
        pairs=args.pairs,
        device=device,
    )

    if cpp_lib is not None:
        triton_sum_med = (
            timing["gate_route_incl_silu"]["triton"]["median_ms"]
            + timing["down"]["triton"]["median_ms"]
        )
        cpp_sum_med = (
            timing["gate_route_incl_silu"]["cpp"]["median_ms"]
            + timing["down"]["cpp"]["median_ms"]
        )
        timing["combined_2op_median"] = {
            "triton_median_sum_ms": triton_sum_med,
            "cpp_median_sum_ms": cpp_sum_med,
            "ratio": _json_float(triton_sum_med / cpp_sum_med) if cpp_sum_med > 0.0 else None,
            "ratio_cpp_over_triton": (
                _json_float(cpp_sum_med / triton_sum_med) if triton_sum_med > 0.0 else None
            ),
            "ratio_definition": "triton_median_sum_ms / cpp_median_sum_ms (>1.0 means cpp faster)",
        }

    # 2. Post-timing validation and CPU-only numerical comparisons.
    guards: dict[str, dict[str, Any]] = {}

    # Verify Triton R39 gate (n89 / program_58) with NaN pre-fill guard.
    ws_gate_out.fill_(float("nan"))
    ws_x.copy_(x_expanded_gpu)
    _run_triton_gate(prog_58, dummy, offsets, rdata, workspace)
    torch.cuda.synchronize(device)
    triton_gate_out_gpu = ws_gate_out.clone()
    triton_gate_out_cpu = triton_gate_out_gpu.detach().cpu()
    guards["triton_gate"] = check_tensor_guard(triton_gate_out_cpu)

    # Verify Triton R39 down (n90 / program_59) reading triton_gate_out, with NaN pre-fill.
    ws_down_out.fill_(float("nan"))
    _run_triton_down(prog_59, dummy, offsets, rdata, workspace)
    torch.cuda.synchronize(device)
    triton_down_out_cpu = ws_down_out.detach().cpu()
    guards["triton_down"] = check_tensor_guard(triton_down_out_cpu)
    ws_x.copy_(x_expanded_gpu)

    # Independent CPU FP32 torch reference on selected real rows.
    selected_rows = select_reference_rows(ids_cpu, args.ref_rows)
    sel_idx_cpu = torch.tensor(selected_rows, dtype=torch.int64)

    triton_gate_sel_cpu = triton_gate_out_cpu.index_select(0, sel_idx_cpu)
    triton_down_sel_cpu = triton_down_out_cpu.index_select(0, sel_idx_cpu)

    cpu_ref = compute_cpu_reference(
        selected_rows=selected_rows,
        x_expanded_cpu=x_expanded_cpu,
        ids_cpu=ids_cpu,
        triton_gate_selected_cpu=triton_gate_sel_cpu,
        cpu_weights=cpu_weights,
    )

    numerical: dict[str, Any] = {
        "selected_rows": selected_rows,
        "selected_row_experts": [int(ids_cpu[r].item()) for r in selected_rows],
        "triton_vs_cpu_ref": {
            "gate_vs_bf16_rounded_ref": compare_tensors(
                triton_gate_sel_cpu, cpu_ref["gate_rounded"]
            ),
            "gate_vs_fp32_unrounded_ref": compare_tensors(
                triton_gate_sel_cpu, cpu_ref["gate_unrounded"]
            ),
            "down_indep_vs_bf16_rounded_ref": compare_tensors(
                triton_down_sel_cpu, cpu_ref["down_indep_rounded"]
            ),
            "down_indep_vs_fp32_unrounded_ref": compare_tensors(
                triton_down_sel_cpu, cpu_ref["down_indep_unrounded"]
            ),
            "down_chained_vs_bf16_rounded_ref": compare_tensors(
                triton_down_sel_cpu, cpu_ref["down_chained_rounded"]
            ),
            "down_chained_vs_fp32_unrounded_ref": compare_tensors(
                triton_down_sel_cpu, cpu_ref["down_chained_unrounded"]
            ),
        },
    }

    if (
        cpp_lib is not None
        and scratch is not None
        and cpp_gate_out is not None
        and cpp_down_out is not None
    ):
        scratch.fill_(-1)
        cpp_gate_out.fill_(float("nan"))
        cpp_down_out.fill_(float("nan"))

        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        cpp_lib.group(ws_ids, scratch, stream_ptr)
        cpp_lib.gate(x_expanded_gpu, w_gate, w_up, scratch, cpp_gate_out, stream_ptr)
        torch.cuda.synchronize(device)
        cpp_gate_out_cpu = cpp_gate_out.detach().cpu()
        guards["cpp_gate"] = check_tensor_guard(cpp_gate_out_cpu)

        # Independent down input: triton_gate_out_gpu.
        cpp_lib.down(triton_gate_out_gpu, w_down, scratch, cpp_down_out, stream_ptr)
        torch.cuda.synchronize(device)
        cpp_down_indep_cpu = cpp_down_out.detach().cpu()
        guards["cpp_down_indep"] = check_tensor_guard(cpp_down_indep_cpu)

        cpp_gate_sel_cpu = cpp_gate_out_cpu.index_select(0, sel_idx_cpu)
        cpp_down_indep_sel_cpu = cpp_down_indep_cpu.index_select(0, sel_idx_cpu)

        numerical["cpp_vs_triton_full"] = {
            "gate": compare_tensors(cpp_gate_out_cpu, triton_gate_out_cpu),
            "down_indep": compare_tensors(cpp_down_indep_cpu, triton_down_out_cpu),
        }

        # Chained once: fm_group -> fm_gate(x) -> fm_down(cpp_gate_out).
        scratch.fill_(-1)
        cpp_gate_out.fill_(float("nan"))
        cpp_down_out.fill_(float("nan"))
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        cpp_lib.group(ws_ids, scratch, stream_ptr)
        cpp_lib.gate(x_expanded_gpu, w_gate, w_up, scratch, cpp_gate_out, stream_ptr)
        cpp_lib.down(cpp_gate_out, w_down, scratch, cpp_down_out, stream_ptr)
        torch.cuda.synchronize(device)
        cpp_down_chained_cpu = cpp_down_out.detach().cpu()
        guards["cpp_down_chained"] = check_tensor_guard(cpp_down_chained_cpu)

        cpp_down_chained_sel_cpu = cpp_down_chained_cpu.index_select(0, sel_idx_cpu)
        numerical["cpp_vs_triton_full"]["down_chained"] = compare_tensors(
            cpp_down_chained_cpu, triton_down_out_cpu
        )
        numerical["cpp_vs_cpu_ref"] = {
            "gate_vs_bf16_rounded_ref": compare_tensors(
                cpp_gate_sel_cpu, cpu_ref["gate_rounded"]
            ),
            "gate_vs_fp32_unrounded_ref": compare_tensors(
                cpp_gate_sel_cpu, cpu_ref["gate_unrounded"]
            ),
            "down_indep_vs_bf16_rounded_ref": compare_tensors(
                cpp_down_indep_sel_cpu, cpu_ref["down_indep_rounded"]
            ),
            "down_indep_vs_fp32_unrounded_ref": compare_tensors(
                cpp_down_indep_sel_cpu, cpu_ref["down_indep_unrounded"]
            ),
            "down_chained_vs_bf16_rounded_ref": compare_tensors(
                cpp_down_chained_sel_cpu, cpu_ref["down_chained_rounded"]
            ),
            "down_chained_vs_fp32_unrounded_ref": compare_tensors(
                cpp_down_chained_sel_cpu, cpu_ref["down_chained_unrounded"]
            ),
        }

    all_guards_passed = all(entry["passed"] for entry in guards.values())
    full_exact_keys = ("gate", "down_indep", "down_chained")
    cpp_vs_triton_full = numerical.get("cpp_vs_triton_full")
    all_full_bit_exact: bool | None = None
    if isinstance(cpp_vs_triton_full, dict):
        all_full_bit_exact = all(
            key in cpp_vs_triton_full
            and bool(cpp_vs_triton_full[key].get("is_bit_exact", False))
            for key in full_exact_keys
        )

    report = {
        "mode": "baseline_only" if cpp_lib is None else "ab_comparison",
        "device": {
            "arg": args.device,
            "name": torch.cuda.get_device_name(device),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
        "artifact": {
            "path": str(artifact_dir),
            "programs": prog_meta,
            "rdata_entries": index_meta,
        },
        "lib": str(cpp_lib.path) if cpp_lib is not None else None,
        "config": {
            "pairs": args.pairs,
            "warmup": args.warmup,
            "ref_rows": len(selected_rows),
            "require_exact": bool(args.require_exact),
            "num_warps": NUM_WARPS,
            "gate_grid": list(GATE_GRID),
            "down_grid": list(DOWN_GRID),
            "scratch_int32_len": SCRATCH_INT32_LEN,
            "offsets": list(OFFSETS_INIT),
        },
        "inputs": input_stats,
        "guards": {
            "all_passed": all_guards_passed,
            "details": guards,
        },
        "numerical": numerical,
        "timing": timing,
    }

    print(json.dumps(report, indent=2, allow_nan=False))
    if not all_guards_passed:
        sys.exit(1)
    if args.require_exact and not all_full_bit_exact:
        sys.exit(1)


if __name__ == "__main__":
    main()
