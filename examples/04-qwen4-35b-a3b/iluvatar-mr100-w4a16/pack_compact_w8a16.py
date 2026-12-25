#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Losslessly pack the 80 native w8a16_g128 dense projections for MR100 D2 decode GEMVs.

Reads native int8 + bf16-scale weights from the Qwen4-35B-A3B-W4A16 safetensors
checkpoint, applies the exact FlagMega GDN V-head permutation (16x2 -> 2x16)
and [K/16, N, 16] tile packing, verifies 100% bit-for-bit equality against
the artifact readonly image (`rdata.bin`), and atomically writes:
  - <out_dir>/compact_w8a16.bin
  - <out_dir>/compact_w8a16.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import tempfile
import time
from pathlib import Path

import numpy as np

from flagmega.io.file_integrity import hash_file, write_json_atomic
from flagmega.runtime.backends.triton.mr100_adapters.bindings import ARTIFACT_SHA256


def _read_st(model_dir: Path, weight_map: dict[str, str], key: str) -> np.ndarray:
    path = model_dir / weight_map[key]
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        info = hdr[key]
        off0, off1 = info["data_offsets"]
        f.seek(8 + hlen + off0)
        raw = f.read(off1 - off0)
    dt, shape = info["dtype"], info["shape"]
    if dt == "I32":
        return np.frombuffer(raw, dtype=np.uint8).reshape(shape[0], shape[1] * 4)
    if dt == "BF16":
        return np.frombuffer(raw, dtype=np.uint16).reshape(shape)
    raise ValueError(f"Unexpected dtype {dt} for {key}")


def _perm_v_rows(arr: np.ndarray) -> np.ndarray:
    rest = arr.shape[1:]
    return arr.reshape(16, 2, 128, *rest).transpose(1, 0, 2, *range(3, 3 + len(rest))).reshape(4096, *rest)


def _perm_v_cols_q(q: np.ndarray) -> np.ndarray:
    return q.reshape(2048, 16, 2, 128).transpose(0, 2, 1, 3).reshape(2048, 4096)


def _perm_v_cols_s(s: np.ndarray) -> np.ndarray:
    return s.reshape(2048, 16, 2).transpose(0, 2, 1).reshape(2048, 32)


def _pack_and_verify(
    q_nk: np.ndarray,
    s_ng: np.ndarray,
    rf,
    rdata_off: int,
    label: str,
) -> tuple[bytes, bytes]:
    n_dim, k_dim = q_nk.shape
    if k_dim % 128 != 0 or s_ng.shape != (n_dim, k_dim // 128):
        raise ValueError(f"Unexpected shape for {label}: q={q_nk.shape}, s={s_ng.shape}")

    sc_f32 = (s_ng.astype(np.uint32) << 16).view(np.float32)
    q_f32 = (q_nk.astype(np.int32) - 128).astype(np.float32).reshape(n_dim, k_dim // 128, 128)
    v = (q_f32 * sc_f32[:, :, None]).reshape(n_dim, k_dim)
    u = v.view(np.uint32)
    bf = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    bf_packed = bf.reshape(n_dim, k_dim // 16, 16).transpose(1, 0, 2)

    rf.seek(rdata_off)
    ref = np.frombuffer(rf.read(bf_packed.nbytes), dtype=np.uint16).reshape(bf_packed.shape)
    if not np.array_equal(bf_packed, ref):
        diffs = int((bf_packed != ref).sum())
        raise RuntimeError(f"Bitwise mismatch for {label} at rdata_off={rdata_off}: diffs={diffs}")

    q_packed = np.ascontiguousarray(q_nk.reshape(n_dim, k_dim // 16, 16).transpose(1, 0, 2))
    s_packed = np.ascontiguousarray(s_ng.transpose(1, 0))
    return q_packed.tobytes(), s_packed.tobytes()


def _check_non_overlapping(out_dir: Path, inputs: tuple[Path, ...]) -> None:
    resolved_out = out_dir.resolve()
    for src in inputs:
        resolved_src = src.resolve()
        if resolved_out == resolved_src or resolved_src in resolved_out.parents or resolved_out in resolved_src.parents:
            raise ValueError(f"--out-dir ({resolved_out}) must not overlap input directory ({resolved_src})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Path to the Qwen4-35B-A3B W4A16 safetensors directory containing model.safetensors.index.json.",
    )
    ap.add_argument(
        "--artifact",
        "--artifact-dir",
        dest="artifact_dir",
        type=Path,
        required=True,
        help="Verified FlagMega dual-bucket artifact directory containing artifact.json and rdata.bin.",
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    _check_non_overlapping(args.out_dir, (args.model_dir, args.artifact_dir))
    manifest_path = args.artifact_dir / "artifact.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing artifact manifest: {manifest_path}")
    index_path = args.model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing safetensors index: {index_path}")

    t0 = time.perf_counter()
    manifest_bytes = manifest_path.read_bytes()
    artifact_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    if artifact_sha256 != ARTIFACT_SHA256:
        raise ValueError("Unsupported MR100 artifact.json SHA-256")
    art = json.loads(manifest_bytes.decode("utf-8"))
    rdata_path = args.artifact_dir / art["shared_readonly"]["image"]
    if not rdata_path.is_file():
        raise FileNotFoundError(f"Missing artifact readonly image: {rdata_path}")
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = args.out_dir / "compact_w8a16.bin"
    meta_path = args.out_dir / "compact_w8a16.json"
    with tempfile.TemporaryDirectory(dir=args.out_dir) as staging:
        _pack(args, art, artifact_sha256, weight_map, rdata_path, Path(staging), bin_path, meta_path)
    print(f"Completed compact packing in {time.perf_counter() - t0:.2f}s")


def _pack(args, art, artifact_sha256, weight_map, rdata_path, staging, bin_path, meta_path):
    vals = art["buckets"][0]["codegen"]["function_offset_tables"][0]["values"]
    bin_tmp = staging / bin_path.name
    meta_tmp = staging / meta_path.name

    entries: list[dict[str, int]] = []
    offset = 0
    linear_layers = [layer for layer in range(40) if layer % 4 != 3]
    qsa_layers = [layer for layer in range(40) if layer % 4 == 3]
    if len(linear_layers) != 30 or len(qsa_layers) != 10:
        raise RuntimeError("Unexpected layer partition")

    def align256(n: int) -> int:
        return (n + 255) & ~255

    bin_hash = hashlib.sha256()
    with open(rdata_path, "rb") as rf, open(bin_tmp, "wb") as bf:

        def write_bytes(blob: bytes) -> None:
            bf.write(blob)
            bin_hash.update(blob)

        def emit(
            entry_id: int,
            layer_id: int,
            k_dim: int,
            n_dim: int,
            rdata_off: int,
            q_bytes: bytes,
            s_bytes: bytes,
        ) -> None:
            nonlocal offset
            q_off = offset
            write_bytes(q_bytes)
            offset += len(q_bytes)
            pad1 = align256(offset) - offset
            if pad1:
                write_bytes(b"\x00" * pad1)
                offset += pad1
            s_off = offset
            write_bytes(s_bytes)
            offset += len(s_bytes)
            pad2 = align256(offset) - offset
            if pad2:
                write_bytes(b"\x00" * pad2)
                offset += pad2
            entries.append(
                {
                    "entry_id": entry_id,
                    "layer_id": layer_id,
                    "K": k_dim,
                    "N": n_dim,
                    "rdata_off": rdata_off,
                    "q_off": q_off,
                    "q_nbytes": len(q_bytes),
                    "s_off": s_off,
                    "s_nbytes": len(s_bytes),
                }
            )

        for lid, ml in enumerate(linear_layers):
            rd_base = int(vals[lid * 4 + 1])
            pfx = f"model.language_model.layers.{ml}.linear_attn"

            q_qkv = _read_st(args.model_dir, weight_map, f"{pfx}.in_proj_qkv.weight_packed")
            s_qkv = _read_st(args.model_dir, weight_map, f"{pfx}.in_proj_qkv.weight_scale")
            q_z = _read_st(args.model_dir, weight_map, f"{pfx}.in_proj_z.weight_packed")
            s_z = _read_st(args.model_dir, weight_map, f"{pfx}.in_proj_z.weight_scale")
            q13 = np.concatenate([q_qkv[:4096], _perm_v_rows(q_qkv[4096:]), _perm_v_rows(q_z)], axis=0)
            s13 = np.concatenate([s_qkv[:4096], _perm_v_rows(s_qkv[4096:]), _perm_v_rows(s_z)], axis=0)
            off13 = rd_base + 478422016
            qb, sb = _pack_and_verify(q13, s13, rf, off13, f"L{ml}(lin{lid}) #13")
            emit(13, lid, 2048, 12288, off13, qb, sb)

            q21 = _perm_v_cols_q(_read_st(args.model_dir, weight_map, f"{pfx}.out_proj.weight_packed"))
            s21 = _perm_v_cols_s(_read_st(args.model_dir, weight_map, f"{pfx}.out_proj.weight_scale"))
            off21 = rd_base + 453256192
            qb, sb = _pack_and_verify(q21, s21, rf, off21, f"L{ml}(lin{lid}) #21")
            emit(21, lid, 4096, 2048, off21, qb, sb)

        for lid, ml in enumerate(qsa_layers):
            rd_base = 2680345856 + lid * 2151126784
            pfx = f"model.language_model.layers.{ml}.self_attn"

            q103 = _read_st(args.model_dir, weight_map, f"{pfx}.q_proj.weight_packed")
            s103 = _read_st(args.model_dir, weight_map, f"{pfx}.q_proj.weight_scale")
            off103 = rd_base + 452993024
            qb, sb = _pack_and_verify(q103, s103, rf, off103, f"L{ml}(qsa{lid}) #103")
            emit(103, lid, 2048, 8192, off103, qb, sb)

            q116 = _read_st(args.model_dir, weight_map, f"{pfx}.o_proj.weight_packed")
            s116 = _read_st(args.model_dir, weight_map, f"{pfx}.o_proj.weight_scale")
            off116 = rd_base + 490741760
            qb, sb = _pack_and_verify(q116, s116, rf, off116, f"L{ml}(qsa{lid}) #116")
            emit(116, lid, 4096, 2048, off116, qb, sb)

    if bin_tmp.stat().st_size != offset or hash_file(bin_tmp) != bin_hash.hexdigest():
        raise ValueError("Compact output verification failed")
    meta = {
        "schema": "flagmega_mr100_compact_w8a16_v1",
        "artifact_sha256": artifact_sha256,
        "quantization": "w8a16_g128",
        "semantic_hash": art["buckets"][0]["semantic_hash"],
        "total_bytes": offset,
        "bin_sha256": bin_hash.hexdigest(),
        "num_entries": len(entries),
        "entries": entries,
    }
    write_json_atomic(meta_tmp, meta)
    bin_tmp.replace(bin_path)
    meta_tmp.replace(meta_path)
    print(
        f"Packed & bit-verified {len(entries)} w8a16_g128 matrices "
        f"({offset / (1024**2):.2f} MiB, sha256={meta['bin_sha256'][:12]}) -> {bin_path}"
    )


if __name__ == "__main__":
    main()
