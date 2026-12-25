#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic FlagMega MR100 (iluvatar-mr100 / ivcore11) MMA Jinja2 renderer & compiler.

Renders ALL 14 MR100 MMA operator libraries strictly from explicit FlagMega
Jinja2 templates under `src/flagmega/codegen/triton/kernels/.../platforms/iluvatar/mr100/*.cu.jinja`
using `jinja2.StrictUndefined` and validated schedule/shape contexts, and binds
cached `.so` reuse strictly to input digests in `build_inputs.json`:
  1. dense_mma.so        <- matmul/dense_matmul/.../dense_mma.cu.jinja (-lcublas)
  2. moe_mma.so          <- moe/sparse_experts_gate_up/.../fl_packed_mma.cu.jinja
  3. compact_gemv_mma.so <- matmul/dense_matmul/.../compact_gemv_mma.cu.jinja
  4. shared_mma.so       <- matmul/dense_matmul_glu/.../shared_mma.cu.jinja (-lcublas)
  5. decmoe_packed.so    <- moe/sparse_experts_gate_up/.../decmoe_packed.cu.jinja
  6. qsa_prefill_mma.so  <- attention/dsa_paged_attention/.../qsa_prefill_mma.cu.jinja
  7. score_flash.so      <- attention/dsa_paged_attention/.../qsa_score_flash.cu.jinja
  8. gdn_prefill_mma.so  <- recurrent/gdn_recurrent/.../gdn_prefill_mma.cu.jinja
  9. prefill_turbo.so    <- residual/hyper_inject/.../prefill_turbo.cu.jinja (-lcublas)
 10. decfuse_mma.so      <- residual/hc_pre_norm/.../hc_decfuse_mma.cu.jinja
 11. decfast_mma.so      <- attention/qsa_indexer/.../decfast_mma.cu.jinja
 12. hc_prefill_mma.so   <- residual/hc_pre_norm/.../hc_prefill_mma.cu.jinja
 13. decgdn.so           <- recurrent/gdn_recurrent/.../gdn_decode.cu.jinja
 14. rope.so             <- attention/rope/.../rope_prefill.cu.jinja
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import jinja2

from flagmega.io.file_integrity import hash_file as sha256_file, write_json_atomic, write_text_atomic
from flagmega.runtime.backends.triton.mr100_adapters.bindings import BUILD_INPUTS_SCHEMA

_KERNELS_PREFIX = Path("src/flagmega/codegen/triton/kernels")
BUILD_INPUTS_FILENAME = "build_inputs.json"


@dataclass(frozen=True)
class MmaTemplateSpec:
    name: str
    template_rel: Path
    cu_name: str
    so_name: str
    extra_flags: tuple[str, ...] = ()


MMA_TEMPLATE_SPECS: tuple[MmaTemplateSpec, ...] = (
    MmaTemplateSpec(
        name="dense_mma",
        template_rel=_KERNELS_PREFIX / "matmul/dense_matmul/platforms/iluvatar/mr100/dense_mma.cu.jinja",
        cu_name="dense_mma.cu",
        so_name="dense_mma.so",
        extra_flags=("-lcublas",),
    ),
    MmaTemplateSpec(
        name="moe_mma",
        template_rel=_KERNELS_PREFIX / "moe/sparse_experts_gate_up/platforms/iluvatar/mr100/fl_packed_mma.cu.jinja",
        cu_name="moe_mma.cu",
        so_name="moe_mma.so",
    ),
    MmaTemplateSpec(
        name="compact_gemv_mma",
        template_rel=_KERNELS_PREFIX / "matmul/dense_matmul/platforms/iluvatar/mr100/compact_gemv_mma.cu.jinja",
        cu_name="compact_gemv_mma.cu",
        so_name="compact_gemv_mma.so",
    ),
    MmaTemplateSpec(
        name="shared_mma",
        template_rel=_KERNELS_PREFIX / "matmul/dense_matmul_glu/platforms/iluvatar/mr100/shared_mma.cu.jinja",
        cu_name="shared_mma.cu",
        so_name="shared_mma.so",
        extra_flags=("-lcublas",),
    ),
    MmaTemplateSpec(
        name="decmoe_packed",
        template_rel=_KERNELS_PREFIX / "moe/sparse_experts_gate_up/platforms/iluvatar/mr100/decmoe_packed.cu.jinja",
        cu_name="decmoe_packed.cu",
        so_name="decmoe_packed.so",
    ),
    MmaTemplateSpec(
        name="qsa_prefill_mma",
        template_rel=_KERNELS_PREFIX / "attention/dsa_paged_attention/platforms/iluvatar/mr100/qsa_prefill_mma.cu.jinja",
        cu_name="qsa_prefill_mma.cu",
        so_name="qsa_prefill_mma.so",
    ),
    MmaTemplateSpec(
        name="score_flash",
        template_rel=_KERNELS_PREFIX / "attention/dsa_paged_attention/platforms/iluvatar/mr100/qsa_score_flash.cu.jinja",
        cu_name="score_flash.cu",
        so_name="score_flash.so",
    ),
    MmaTemplateSpec(
        name="gdn_prefill_mma",
        template_rel=_KERNELS_PREFIX / "recurrent/gdn_recurrent/platforms/iluvatar/mr100/gdn_prefill_mma.cu.jinja",
        cu_name="gdn_prefill_mma.cu",
        so_name="gdn_prefill_mma.so",
    ),
    MmaTemplateSpec(
        name="prefill_turbo",
        template_rel=_KERNELS_PREFIX / "residual/hyper_inject/platforms/iluvatar/mr100/prefill_turbo.cu.jinja",
        cu_name="prefill_turbo.cu",
        so_name="prefill_turbo.so",
        extra_flags=("-lcublas",),
    ),
    MmaTemplateSpec(
        name="decfuse_mma",
        template_rel=_KERNELS_PREFIX / "residual/hc_pre_norm/platforms/iluvatar/mr100/hc_decfuse_mma.cu.jinja",
        cu_name="decfuse_mma.cu",
        so_name="decfuse_mma.so",
    ),
    MmaTemplateSpec(
        name="decfast_mma",
        template_rel=_KERNELS_PREFIX / "attention/qsa_indexer/platforms/iluvatar/mr100/decfast_mma.cu.jinja",
        cu_name="decfast_mma.cu",
        so_name="decfast_mma.so",
    ),
    MmaTemplateSpec(
        name="hc_prefill_mma",
        template_rel=_KERNELS_PREFIX / "residual/hc_pre_norm/platforms/iluvatar/mr100/hc_prefill_mma.cu.jinja",
        cu_name="hc_prefill_mma.cu",
        so_name="hc_prefill_mma.so",
    ),
    MmaTemplateSpec(
        name="decgdn",
        template_rel=_KERNELS_PREFIX / "recurrent/gdn_recurrent/platforms/iluvatar/mr100/gdn_decode.cu.jinja",
        cu_name="gdn_decode.cu",
        so_name="decgdn.so",
        extra_flags=("-ffp-contract=off",),
    ),
    MmaTemplateSpec(
        name="rope",
        template_rel=_KERNELS_PREFIX / "attention/rope/platforms/iluvatar/mr100/rope_prefill.cu.jinja",
        cu_name="rope_prefill.cu",
        so_name="rope.so",
        extra_flags=("-ffp-contract=off",),
    ),
)

DENSE_SHAPES = [
    {"id": "18", "name": "gdn_in", "K": 2048, "N": 12288},
    {"id": "29", "name": "gdn_out", "K": 4096, "N": 2048},
    {"id": "126", "name": "qsa_in", "K": 2048, "N": 8192},
    {"id": "12", "name": "hc_up", "K": 256, "N": 8192},
    {"id": "7", "name": "hc_down", "K": 8192, "N": 256},
    {"id": "qsa_out", "name": "qsa_out", "K": 2048, "N": 2048},
    {"id": "extra_512", "name": "extra_512", "K": 2048, "N": 512},
    {"id": "extra_128", "name": "extra_128", "K": 2048, "N": 128},
]

DENSE_CONFIGS = [
    {"cfg": 0, "name": "lds_a_shfl_w_64x256_bk32", "arch": "lds_a_shfl_w", "BM": 64, "BN": 256, "WM": 1, "WN": 4, "BK": 32, "unroll": 2},
    {"cfg": 1, "name": "lds_a_shfl_w_32x256_bk64", "arch": "lds_a_shfl_w", "BM": 32, "BN": 256, "WM": 1, "WN": 4, "BK": 64, "unroll": 2},
    {"cfg": 2, "name": "lds_ab_2d_128x128_bk32", "arch": "lds_ab_2d", "BM": 128, "BN": 128, "WM": 2, "WN": 2, "BK": 32, "unroll": 2},
    {"cfg": 3, "name": "lds_ab_2d_64x128_bk32", "arch": "lds_ab_2d", "BM": 64, "BN": 128, "WM": 2, "WN": 2, "BK": 32, "unroll": 2},
    {"cfg": 4, "name": "lds_ab_pipe_128x128_bk16", "arch": "lds_ab_pipe", "BM": 128, "BN": 128, "WM": 2, "WN": 2, "BK": 16, "unroll": 2},
    {"cfg": 5, "name": "lds_ab_pipe_64x128_bk16", "arch": "lds_ab_pipe", "BM": 64, "BN": 128, "WM": 2, "WN": 2, "BK": 16, "unroll": 2},
]

MMA_CONTEXTS: dict[str, dict[str, Any]] = {
    "dense_mma": {
        "m_total": 2048,
        "wave_size": 64,
        "waves_per_cta": 4,
        "group_m": 8,
        "default_b_perm": 0,
        "shapes": DENSE_SHAPES,
        "configs": DENSE_CONFIGS,
        "active_archs": sorted({c["arch"] for c in DENSE_CONFIGS}),
    },
    "moe_mma": {
        "namespace": "fm_fl_packed",
        "num_experts": 256,
        "tokens": 2048,
        "top_k": 8,
        "valid": 16384,
        "block_m": 32,
        "max_blocks": 760,
        "scratch_ints": 1 << 20,
        "off_padded": 0,
        "off_block_experts": 32,
        "off_slots": 1024,
        "k_gate": 2048,
        "n_gate": 512,
        "k_down": 512,
        "n_down": 2048,
        "gate_r": 32,
        "gate_waves": 4,
        "gate_unroll": 8,
        "down_r": 64,
        "down_waves": 4,
        "down_unroll": 8,
        "pack_threads": 256,
    },
    "compact_gemv_mma": {
        "wave_size": 64,
        "group_size": 128,
        "shapes": [
            {"k": 2048, "n": 12288},
            {"k": 4096, "n": 2048},
            {"k": 2048, "n": 8192},
        ],
        "configs": [
            {"cfg": 0, "split_k": 4, "waves": 4},
            {"cfg": 1, "split_k": 2, "waves": 4},
            {"cfg": 2, "split_k": 8, "waves": 8},
            {"cfg": 3, "split_k": 4, "waves": 8},
            {"cfg": 4, "split_k": 1, "waves": 4},
        ],
    },
    "shared_mma": {
        "m_prefill": 2048,
        "group_size": 32,
        "gate_k": 2048,
        "gate_n": 512,
        "down_k": 512,
        "down_n": 2048,
    },
    "decmoe_packed": {
        "routed_experts": 256,
        "shared_experts": 1,
        "group_size": 32,
        "gate_k": 2048,
        "gate_n": 512,
        "down_k": 512,
        "down_n": 2048,
        "q4_bytes": 18,
    },
    "qsa_prefill_mma": {
        "num_q_heads": 16,
        "num_kv_heads": 2,
        "head_dim": 256,
        "num_slots": 2051,
        "slot_stride": 2052,
        "num_layers": 10,
        "max_mask_pos": 5120,
        "scale": 0.0625,
    },
    "score_flash": {
        "num_q_heads": 16,
        "num_kv_heads": 2,
        "head_dim": 256,
        "num_slots": 2051,
        "num_layers": 10,
        "splits": 32,
        "slots_per_split": 64,
        "scale": 0.0625,
    },
    "gdn_prefill_mma": {
        "hidden_dim": 2048,
        "key_heads": 16,
        "value_heads": 32,
        "key_dim": 128,
        "value_dim": 128,
        "chunk_size": 64,
    },
    "prefill_turbo": {
        "vocab_size": 248320,
        "hidden_dim": 2048,
        "qkv_dim": 8192,
        "qkvz_dim": 12288,
        "z_dim": 4096,
        "max_rank_groups": 1280,
    },
    "decfuse_mma": {
        "fast_mma": True,
        "wave_size": 64,
        "hidden_dim": 2048,
    },
    "decfast_mma": {
        "fast_mma": True,
        "wave_size": 64,
    },
    "hc_prefill_mma": {
        "hidden_dim": 2048,
        "num_streams": 4,
        "norm_threads": 128,
        "mix_threads": 256,
    },
    "decgdn": {
        "hidden_dim": 2048,
        "key_heads": 16,
        "value_heads": 32,
        "key_dim": 128,
        "value_dim": 128,
        "rsqrt_mode": 1,
    },
    "rope": {
        "max_tokens": 2048,
        "rotary_dim": 64,
        "fma_mode": 2,
    },
}


def default_repo_root() -> Path:
    resolved = Path(__file__).resolve()
    return resolved.parents[3] if len(resolved.parents) > 3 else resolved.parent


def _paths_overlap(a: Path, b: Path) -> bool:
    ra, rb = a.resolve(), b.resolve()
    return ra == rb or ra in rb.parents or rb in ra.parents


def _validate_exact_value(name: str, key: str, actual: Any, expected: Any) -> None:
    if type(actual) is not type(expected):
        raise ValueError(
            f"Unsupported {name} contract for {key!r}: expected {type(expected).__name__}, got {type(actual).__name__}"
        )
    if isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError(f"Unsupported {name} contract length for {key!r}: {actual!r}")
        for idx, (act_item, exp_item) in enumerate(zip(actual, expected, strict=True)):
            _validate_exact_value(name, f"{key}[{idx}]", act_item, exp_item)
        return
    if isinstance(expected, dict):
        if set(actual.keys()) != set(expected.keys()):
            raise ValueError(f"Unsupported {name} contract keys for {key!r}: {sorted(actual.keys())}")
        for sub_k, exp_v in expected.items():
            _validate_exact_value(name, f"{key}.{sub_k}", actual[sub_k], exp_v)
        return
    if actual != expected:
        raise ValueError(f"Unsupported {name} contract for {key!r}: {actual!r} != {expected!r}")


def validate_mma_context(name: str, ctx: Mapping[str, Any]) -> None:
    expected = MMA_CONTEXTS.get(name)
    if expected is None:
        raise ValueError(f"Unknown MR100 MMA template: {name!r}")
    if set(ctx.keys()) != set(expected.keys()):
        raise ValueError(
            f"Unsupported {name} context keys: got {sorted(ctx.keys())}, expected {sorted(expected.keys())}"
        )
    for key, exp_val in expected.items():
        actual = ctx[key]
        if key == "fast_mma" and name in ("decfuse_mma", "decfast_mma"):
            if not isinstance(actual, bool):
                raise ValueError(f"Unsupported {name} contract for 'fast_mma': {actual!r}")
            continue
        _validate_exact_value(name, key, actual, exp_val)
    if name == "compact_gemv_mma":
        for cfg in ctx["configs"]:
            if cfg["split_k"] <= 0 or cfg["waves"] <= 0 or cfg["waves"] % cfg["split_k"] != 0:
                raise ValueError(f"Invalid compact_gemv_mma config: {cfg!r}")


def render_template_file(template_path: Path, context: Mapping[str, Any]) -> str:
    if not template_path.is_file():
        raise FileNotFoundError(f"Missing FlagMega Jinja template: {template_path}")
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(template_path.parent)),
        undefined=jinja2.StrictUndefined,
        autoescape=False,
        keep_trailing_newline=True,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    return env.get_template(template_path.name).render(**context)


def render_mma_target(repo_root: Path, spec: MmaTemplateSpec, context: Mapping[str, Any] | None = None) -> str:
    ctx = MMA_CONTEXTS[spec.name] if context is None else context
    validate_mma_context(spec.name, ctx)
    return render_template_file(repo_root / spec.template_rel, ctx)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_build_input_record(
    repo_root: Path,
    spec: MmaTemplateSpec,
    rendered_source: str,
    *,
    compiler_flags: tuple[str, ...],
    compiler_version: str,
    context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    ctx = MMA_CONTEXTS[spec.name] if context is None else context
    template_path = repo_root / spec.template_rel
    canonical_ctx = json.dumps(ctx, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "name": spec.name,
        "template_rel": spec.template_rel.as_posix(),
        "template_sha256": sha256_file(template_path),
        "context_sha256": sha256_bytes(canonical_ctx),
        "rendered_cu_sha256": sha256_bytes(rendered_source.encode("utf-8")),
        "compiler_flags": list(compiler_flags),
        "compiler_version": compiler_version,
        "so_name": spec.so_name,
    }


def can_reuse_built_library(
    out_dir: Path,
    expected_record: Mapping[str, Any],
    manifest: Mapping[str, Any] | None,
) -> bool:
    if not manifest or manifest.get("schema") != BUILD_INPUTS_SCHEMA:
        return False
    targets = manifest.get("targets")
    if not isinstance(targets, Mapping):
        return False
    prev = targets.get(expected_record["name"])
    if not isinstance(prev, Mapping):
        return False
    so_path = out_dir / str(expected_record["so_name"])
    if so_path.is_symlink() or not so_path.is_file() or not so_path.stat().st_size:
        return False
    for key in (
        "name",
        "template_rel",
        "template_sha256",
        "context_sha256",
        "rendered_cu_sha256",
        "compiler_flags",
        "compiler_version",
        "so_name",
    ):
        if prev.get(key) != expected_record.get(key):
            return False
    return prev.get("so_sha256") == sha256_file(so_path)


def _detect_compiler_version(compiler: str = "clang++") -> str:
    try:
        out = subprocess.check_output([compiler, "--version"], text=True, stderr=subprocess.STDOUT)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Required compiler {compiler!r} is not available: {exc}") from exc
    first = out.splitlines()[0].strip() if out.splitlines() else ""
    if not first:
        raise RuntimeError(f"Compiler {compiler!r} returned empty --version output.")
    return first


def load_build_manifest(manifest_path: Path, *, force: bool = False) -> dict[str, Any]:
    manifest: dict[str, Any] = {"schema": BUILD_INPUTS_SCHEMA, "targets": {}}
    if not manifest_path.is_file():
        return manifest
    try:
        loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        if not force:
            raise RuntimeError(
                f"Corrupt {BUILD_INPUTS_FILENAME} at {manifest_path}; pass --force to rebuild: {exc}"
            ) from exc
        return manifest
    if isinstance(loaded, dict) and loaded.get("schema") == BUILD_INPUTS_SCHEMA and isinstance(loaded.get("targets"), dict):
        return {"schema": BUILD_INPUTS_SCHEMA, "targets": dict(loaded.get("targets") or {})}
    if not force:
        raise RuntimeError(f"Unsupported {BUILD_INPUTS_FILENAME} schema in {manifest_path}; pass --force.")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Render and compile all 14 FlagMega MR100 Jinja templates.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--repo-root", type=Path, default=default_repo_root())
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="Recompile even if build_inputs.json matches.")
    ap.add_argument("--only", nargs="+", default=None, help="Optional subset of template names to build.")
    args = ap.parse_args()

    repo_root = args.repo_root.resolve()
    out_dir = args.out_dir.resolve()
    if _paths_overlap(out_dir, repo_root):
        raise ValueError(f"--out-dir ({out_dir}) must not overlap --repo-root ({repo_root}).")
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = list(MMA_TEMPLATE_SPECS)
    if args.only is not None:
        wanted = set(args.only)
        known = {s.name for s in MMA_TEMPLATE_SPECS}
        unknown = sorted(wanted - known)
        if unknown:
            raise ValueError(f"Unknown --only targets: {unknown}; valid: {sorted(known)}")
        selected = [s for s in MMA_TEMPLATE_SPECS if s.name in wanted]

    rendered_entries: list[tuple[MmaTemplateSpec, Path, str]] = []
    for spec in selected:
        out_cu = out_dir / spec.cu_name
        src = render_mma_target(repo_root, spec)
        write_text_atomic(out_cu, src)
        rendered_entries.append((spec, out_cu, src))
    print(f"Rendered {len(rendered_entries)} FlagMega MR100 Jinja templates into {out_dir}")

    if args.render_only:
        return

    base_flags = (
        "clang++",
        "-x", "ivcore",
        "--cuda-path=/usr/local/corex",
        "--cuda-gpu-arch=ivcore11",
        "-O3",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-L/usr/local/corex/lib64",
        "-lcudart",
    )
    compiler_version = _detect_compiler_version("clang++")
    manifest_path = out_dir / BUILD_INPUTS_FILENAME
    manifest = load_build_manifest(manifest_path, force=args.force)

    reused = 0
    compiled = 0
    for spec, out_cu, src in rendered_entries:
        flags = (*base_flags, *spec.extra_flags)
        record = compute_build_input_record(
            repo_root, spec, src, compiler_flags=flags, compiler_version=compiler_version
        )
        out_so = out_dir / spec.so_name
        if not args.force and can_reuse_built_library(out_dir, record, manifest):
            reused += 1
            continue
        with tempfile.TemporaryDirectory(dir=out_dir) as staging:
            tmp_so = Path(staging) / spec.so_name
            subprocess.run([*flags, str(out_cu), "-o", str(tmp_so)], check=True)
            if not tmp_so.is_file() or not tmp_so.stat().st_size:
                raise RuntimeError(f"Compiler produced no library for {spec.name}")
            record["so_sha256"] = sha256_file(tmp_so)
            tmp_so.replace(out_so)
        manifest["targets"][spec.name] = record
        write_json_atomic(manifest_path, manifest)
        compiled += 1

    if compiled == 0 and not manifest_path.is_file():
        write_json_atomic(manifest_path, manifest)
    print(
        f"MR100 Jinja build complete in {out_dir}: "
        f"{compiled} compiled, {reused} reused (verified via {BUILD_INPUTS_FILENAME})"
    )


if __name__ == "__main__":
    main()
