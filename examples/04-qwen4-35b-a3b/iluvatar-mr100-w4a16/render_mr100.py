#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic MR100 (ivcore11) tuned CUDA/ivcore translation unit renderer.

Intended to live alongside build_mr100.sh (3 levels below repo root). Renders the
explicit FlagMega native operator Jinja2 templates using StrictUndefined and emits a
single combined .cu translation unit that:
  - Includes R43 q4_grouped_exact.cu and q4_dense_exact.cu with narrowly scoped
    preprocessor renames of fm_gate, fm_down and fm_dense (hidden visibility, no
    macro leaks), keeping existing fm_group intact.
  - Exports tuned fm_gate (W-LDS 32x2 Gate and 32x4 Down, no LDS reduction).
  - Exports tuned fm_dense dispatching external R43 cfg=2 for:
      * 16B-aligned exact HC-up shape (M=2048, K=256, N=8192) to hcup.cu.jinja (cfg=4),
      * 4B-aligned exact big dense M=2048 shapes to big.cu.jinja:
        - K=2048, N=12288 (#18 GDN projection input) -> cfg3 (BM=8, BN=4)
        - K=2048, N=8192  (#126 QSA input) -> cfg3 (BM=8, BN=4)
        - K=2048, N=2048  -> cfg3 (BM=8, BN=4)
        - K=4096, N=2048  (#29 GDN output K4096, #140 QSA output K4096) -> cfg0 (BM=8, BN=8)
    while keeping R43 fm_dense for all remaining dense shapes, configs, and 4B-aligned
    HC-up fallback operands.
  - Exports decode QSA top-k indexer (`q4_idx` from qsa_topk.cu.jinja),
    QSA PV attention (`q4_pv`, `q4_pv_variant`, `q4_pv_exp_mode` from qsa_pv.cu.jinja),
    and validated decode HC ops (`q4_dhc_sigmoid_mix4`, `q4_dhc_mlp_prep` from
    hc_decode.cu.jinja).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Any, Mapping

import jinja2

GDN_PREFILL_TEMPLATE_REL = Path(
    "src/flagmega/codegen/triton/kernels/recurrent/gdn_recurrent/"
    "platforms/iluvatar/mr100/gdn_prefill.cu.jinja"
)
QSA_PREFILL_TEMPLATE_REL = Path(
    "src/flagmega/codegen/triton/kernels/attention/dsa_paged_attention/"
    "platforms/iluvatar/mr100/qsa_prefill.cu.jinja"
)
GATE_UP_TEMPLATE_REL = Path(
    "src/flagmega/codegen/triton/kernels/moe/sparse_experts_gate_up/"
    "platforms/iluvatar/mr100/gate_up.cu.jinja"
)
HCUP_TEMPLATE_REL = Path(
    "src/flagmega/codegen/triton/kernels/matmul/dense_matmul/"
    "platforms/iluvatar/mr100/hcup.cu.jinja"
)
BIG_TEMPLATE_REL = Path(
    "src/flagmega/codegen/triton/kernels/matmul/dense_matmul/"
    "platforms/iluvatar/mr100/big.cu.jinja"
)
QSA_TOPK_TEMPLATE_REL = Path(
    "src/flagmega/codegen/triton/kernels/attention/qsa_indexer/"
    "platforms/iluvatar/mr100/qsa_topk.cu.jinja"
)
QSA_PV_TEMPLATE_REL = Path(
    "src/flagmega/codegen/triton/kernels/attention/dsa_paged_attention/"
    "platforms/iluvatar/mr100/qsa_pv.cu.jinja"
)
HC_DECODE_TEMPLATE_REL = Path(
    "src/flagmega/codegen/triton/kernels/residual/hc_pre_norm/"
    "platforms/iluvatar/mr100/hc_decode.cu.jinja"
)

GATE_UP_CONTEXT: dict[str, Any] = {
    "num_experts": 256,
    "valid_tokens": 16384,
    "block_m": 32,
    "max_blocks": 760,
    "q4_0_bytes": 18,
    "waves_per_cta": 4,
    "wave_size": 64,
    "k": 2048,
    "n": 512,
    "gate_cols": 2,
    "gate_kstage": 2,
    "unroll_stages": 2,
    "emit_c_api": False,
}

HCUP_CONTEXT: dict[str, Any] = {
    "m_total": 2048,
    "k": 256,
    "n": 8192,
    "cfg": 4,
    "cta_m": 32,
    "cta_n": 64,
    "wave_size": 64,
    "threads": 256,
    "group_m": 8,
    "emit_c_api": False,
}

BIG_CONTEXT: dict[str, Any] = {
    "m_total": 2048,
    "external_cfg": 2,
    "waves_m": 2,
    "waves_n": 2,
    "wave_size": 64,
    "threads": 256,
    "group_m": 32,
    "shapes": (
        {
            "name": "k2048_n12288_cfg3",
            "comment": "#18 GDN projection input",
            "k": 2048,
            "n": 12288,
            "cfg": 3,
            "bm": 8,
            "bn": 4,
        },
        {
            "name": "k2048_n8192_cfg3",
            "comment": "#126 QSA input",
            "k": 2048,
            "n": 8192,
            "cfg": 3,
            "bm": 8,
            "bn": 4,
        },
        {
            "name": "k2048_n2048_cfg3",
            "comment": "K=2048, N=2048 dense projection",
            "k": 2048,
            "n": 2048,
            "cfg": 3,
            "bm": 8,
            "bn": 4,
        },
        {
            "name": "k4096_n2048_cfg0",
            "comment": "#29 GDN output K4096, #140 QSA output K4096",
            "k": 4096,
            "n": 2048,
            "cfg": 0,
            "bm": 8,
            "bn": 8,
        },
    ),
    "emit_c_api": False,
}

QSA_TOPK_CONTEXT: dict[str, Any] = {
    "num_rank_keys": 2048,
    "top_groups": 512,
    "num_out": 2051,
    "threads": 256,
    "topk_offset_bytes": 722432,
}

QSA_PV_CONTEXT: dict[str, Any] = {
    "num_q_heads": 16,
    "num_kv_heads": 2,
    "head_dim": 256,
    "num_slots": 2051,
    "tile_k": 64,
    "threads": 512,
    "slot_base_offset_bytes": 0,
    "partial_pv_offset_bytes": 16640,
    "scores_offset_bytes": 590080,
    "stats_offset_bytes": 722176,
    "kv_value_offset": 131072,
    "kv_head_stride": 256,
}

HC_DECODE_CONTEXT: dict[str, Any] = {
    "num_streams": 4,
    "hidden_dim": 2048,
    "hidden_down": 256,
    "threads": 256,
    "max_generic_groups": 32,
}


def default_repo_root() -> Path:
    resolved = Path(__file__).resolve()
    return resolved.parents[3] if len(resolved.parents) > 3 else resolved.parent


def validate_gate_up_context(ctx: Mapping[str, Any]) -> None:
    expected = (
        ("num_experts", 256),
        ("valid_tokens", 16384),
        ("block_m", 32),
        ("max_blocks", 760),
        ("q4_0_bytes", 18),
        ("waves_per_cta", 4),
        ("wave_size", 64),
        ("k", 2048),
        ("n", 512),
        ("gate_cols", 2),
        ("gate_kstage", 2),
        ("unroll_stages", 2),
    )
    for key, val in expected:
        if ctx.get(key) != val:
            raise ValueError(f"Unsupported gate_up config {key}={ctx.get(key)!r}; expected {val!r}")


def validate_hcup_context(ctx: Mapping[str, Any]) -> None:
    expected = (
        ("m_total", 2048),
        ("k", 256),
        ("n", 8192),
        ("cfg", 4),
        ("cta_m", 32),
        ("cta_n", 64),
        ("wave_size", 64),
        ("threads", 256),
        ("group_m", 8),
    )
    for key, val in expected:
        if ctx.get(key) != val:
            raise ValueError(f"Unsupported hcup config {key}={ctx.get(key)!r}; expected {val!r}")


def validate_big_context(ctx: Mapping[str, Any]) -> None:
    expected = (
        ("m_total", 2048),
        ("external_cfg", 2),
        ("waves_m", 2),
        ("waves_n", 2),
        ("wave_size", 64),
        ("threads", 256),
        ("group_m", 32),
    )
    for key, val in expected:
        if ctx.get(key) != val:
            raise ValueError(f"Unsupported big config {key}={ctx.get(key)!r}; expected {val!r}")
    if not isinstance(ctx.get("emit_c_api"), bool):
        raise ValueError(f"Unsupported big config emit_c_api={ctx.get('emit_c_api')!r}; expected bool")
    shapes = ctx.get("shapes")
    expected_shapes = (
        ("k2048_n12288_cfg3", 2048, 12288, 3, 8, 4),
        ("k2048_n8192_cfg3", 2048, 8192, 3, 8, 4),
        ("k2048_n2048_cfg3", 2048, 2048, 3, 8, 4),
        ("k4096_n2048_cfg0", 4096, 2048, 0, 8, 8),
    )
    if not isinstance(shapes, (tuple, list)) or len(shapes) != len(expected_shapes):
        shape_desc = len(shapes) if isinstance(shapes, (tuple, list)) else type(shapes).__name__
        raise ValueError(f"Unsupported big shapes config: {shape_desc}")
    for shape, exp in zip(shapes, expected_shapes):
        if not isinstance(shape, Mapping):
            raise ValueError(f"Unsupported big shape entry: {shape!r}")
        actual = (
            shape.get("name"),
            shape.get("k"),
            shape.get("n"),
            shape.get("cfg"),
            shape.get("bm"),
            shape.get("bn"),
        )
        if actual != exp:
            raise ValueError(f"Unsupported big shape spec {actual!r}; expected {exp!r}")
        comment = shape.get("comment")
        if not isinstance(comment, str) or not comment.strip():
            raise ValueError(f"Missing comment for big shape {exp[0]!r}")


def _validate_exact_context(
    name: str,
    ctx: Mapping[str, Any],
    expected: tuple[tuple[str, Any], ...],
) -> None:
    expected_keys = {key for key, _ in expected}
    extra = sorted(set(ctx) - expected_keys)
    if extra:
        raise ValueError(f"Unsupported {name} config keys: {extra!r}")
    for key, val in expected:
        actual = ctx.get(key)
        if type(actual) is not type(val) or actual != val:
            raise ValueError(
                f"Unsupported {name} config {key}={actual!r}; expected {val!r}"
            )


def validate_qsa_topk_context(ctx: Mapping[str, Any]) -> None:
    _validate_exact_context(
        "qsa_topk",
        ctx,
        (
            ("num_rank_keys", 2048),
            ("top_groups", 512),
            ("num_out", 2051),
            ("threads", 256),
            ("topk_offset_bytes", 722432),
        ),
    )


def validate_qsa_pv_context(ctx: Mapping[str, Any]) -> None:
    _validate_exact_context(
        "qsa_pv",
        ctx,
        (
            ("num_q_heads", 16),
            ("num_kv_heads", 2),
            ("head_dim", 256),
            ("num_slots", 2051),
            ("tile_k", 64),
            ("threads", 512),
            ("slot_base_offset_bytes", 0),
            ("partial_pv_offset_bytes", 16640),
            ("scores_offset_bytes", 590080),
            ("stats_offset_bytes", 722176),
            ("kv_value_offset", 131072),
            ("kv_head_stride", 256),
        ),
    )


def validate_hc_decode_context(ctx: Mapping[str, Any]) -> None:
    _validate_exact_context(
        "hc_decode",
        ctx,
        (
            ("num_streams", 4),
            ("hidden_dim", 2048),
            ("hidden_down", 256),
            ("threads", 256),
            ("max_generic_groups", 32),
        ),
    )


def render_template_file(template_path: Path, context: Mapping[str, Any]) -> str:
    if not template_path.is_file():
        raise FileNotFoundError(f"Missing explicit template: {template_path}")
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(template_path.parent)),
        undefined=jinja2.StrictUndefined,
        autoescape=False,
        keep_trailing_newline=True,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = env.get_template(template_path.name)
    return template.render(**context)


def render_combined_cu(repo_root: Path) -> str:
    validate_gate_up_context(GATE_UP_CONTEXT)
    validate_hcup_context(HCUP_CONTEXT)
    validate_big_context(BIG_CONTEXT)
    validate_qsa_topk_context(QSA_TOPK_CONTEXT)
    validate_qsa_pv_context(QSA_PV_CONTEXT)
    validate_hc_decode_context(HC_DECODE_CONTEXT)

    gate_up_src = render_template_file(repo_root / GATE_UP_TEMPLATE_REL, GATE_UP_CONTEXT)
    hcup_src = render_template_file(repo_root / HCUP_TEMPLATE_REL, HCUP_CONTEXT)
    big_src = render_template_file(repo_root / BIG_TEMPLATE_REL, BIG_CONTEXT)
    qsa_topk_src = render_template_file(repo_root / QSA_TOPK_TEMPLATE_REL, QSA_TOPK_CONTEXT)
    qsa_pv_src = render_template_file(repo_root / QSA_PV_TEMPLATE_REL, QSA_PV_CONTEXT)
    hc_decode_src = render_template_file(repo_root / HC_DECODE_TEMPLATE_REL, HC_DECODE_CONTEXT)

    parts = [
        "// Copyright 2026 FlagOS Contributors",
        "// SPDX-License-Identifier: Apache-2.0",
        "//",
        "// Auto-generated combined MR100 (ivcore11) tuned translation unit.",
        "// Rendered deterministically by render_mr100.py from explicit FlagMega templates.",
        "// Exported C ABI symbols: fm_group, fm_gate, fm_down, fm_dense, q4_idx, q4_pv,",
        "// q4_pv_variant, q4_pv_exp_mode, q4_dhc_sigmoid_mix4, q4_dhc_mlp_prep.",
        "",
        "#include <cuda_bf16.h>",
        "#include <cuda_fp16.h>",
        "#include <cuda_runtime.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "",
        "// Narrowly scoped R43 includes: hide & rename fm_gate, fm_down and fm_dense;",
        "// keep exported R43 fm_group unchanged; prevent macro leaks.",
        "#ifdef fm_gate",
        '#error "Unexpected pre-existing macro fm_gate"',
        "#endif",
        '#define fm_gate __attribute__((visibility("hidden"))) fm_r43_gate_unused',
        '#define fm_down __attribute__((visibility("hidden"))) fm_r43_down_unused',
        '#include "q4_grouped_exact.cu"',
        "#undef fm_gate",
        "#undef fm_down",
        "#undef FM_ROWS",
        "#undef FM_GATE_COLS",
        "#undef FM_DOWN_COLS",
        "",
        "#ifdef fm_dense",
        '#error "Unexpected pre-existing macro fm_dense"',
        "#endif",
        '#define fm_dense __attribute__((visibility("hidden"))) fm_r43_dense_impl',
        '#include "q4_dense_exact.cu"',
        "#undef fm_dense",
        "",
        "// --- Rendered template: gate_up.cu.jinja (W-LDS 32x2 Gate and 32x4 Down) ---",
        gate_up_src.rstrip("\n"),
        "",
        "// --- Rendered template: hcup.cu.jinja (cfg=4, M=2048, K=256, N=8192) ---",
        hcup_src.rstrip("\n"),
        "",
        "// --- Rendered template: big.cu.jinja (B2 exact cfg3/cfg0, M=2048, external cfg=2) ---",
        big_src.rstrip("\n"),
        "",
        "// --- Exported R43-compatible tuned C ABI wrappers ---",
        'extern "C" __attribute__((visibility("default"))) int fm_gate(',
        "    const void *x,",
        "    const void *gate,",
        "    const void *up,",
        "    const int32_t *scratch,",
        "    void *y,",
        "    cudaStream_t st",
        ") {",
        "    return fm_mr100_gate_up::launch_gate_up(x, gate, up, scratch, y, st);",
        "}",
        "",
        'extern "C" __attribute__((visibility("default"))) int fm_gate_direct(',
        "    const void *x,",
        "    const void *gate,",
        "    const void *up,",
        "    const int32_t *scratch,",
        "    void *y,",
        "    cudaStream_t st",
        ") {",
        "    return fm_mr100_gate_up::launch_gate_up<true>(x, gate, up, scratch, y, st);",
        "}",
        "",
        'extern "C" __attribute__((visibility("default"))) int fm_down(',
        "    const void *x, const void *down, const int32_t *scratch, void *y, cudaStream_t st",
        ") {",
        "    return fm_mr100_gate_up::launch_down(x, down, scratch, y, st);",
        "}",
        "",
        'extern "C" __attribute__((visibility("default"))) int fm_dense(',
        "    int cfg,",
        "    int k,",
        "    int n,",
        "    const void *x,",
        "    const void *w,",
        "    void *y,",
        "    cudaStream_t st",
        ") {",
        "    if (x == nullptr || w == nullptr || y == nullptr || y == x || y == w) {",
        "        return -1;",
        "    }",
        "    if (cfg == 2 && k == fm_hcup_mr100::kK && n == fm_hcup_mr100::kN &&",
        "        fm_hcup_mr100::is_aligned_operands(x, w, y)) {",
        "        return fm_hcup_mr100::launch_hcup(fm_hcup_mr100::kCfg, k, n, x, w, y, st);",
        "    }",
        "    if (cfg == fm_big_mr100::kExternalCfg && fm_big_mr100::is_supported_shape(k, n)) {",
        "        return fm_big_mr100::launch_big(cfg, k, n, x, w, y, st);",
        "    }",
        "    return fm_r43_dense_impl(cfg, k, n, x, w, y, st);",
        "}",
        "",
        "// --- Rendered template: qsa_topk.cu.jinja (q4_idx) ---",
        "#ifdef q4_idx",
        '#error "Unexpected pre-existing macro q4_idx"',
        "#endif",
        qsa_topk_src.rstrip("\n"),
        "",
        "// --- Rendered template: qsa_pv.cu.jinja (q4_pv, w8_u16, exp_mode=0) ---",
        "#ifdef q4_pv",
        '#error "Unexpected pre-existing macro q4_pv"',
        "#endif",
        "#ifdef q4_pv_variant",
        '#error "Unexpected pre-existing macro q4_pv_variant"',
        "#endif",
        "#ifdef q4_pv_exp_mode",
        '#error "Unexpected pre-existing macro q4_pv_exp_mode"',
        "#endif",
        qsa_pv_src.rstrip("\n"),
        "",
        "// --- Rendered template: hc_decode.cu.jinja (q4_dhc_sigmoid_mix4, q4_dhc_mlp_prep) ---",
        hc_decode_src.rstrip("\n"),
        "",
        render_template_file(repo_root / GDN_PREFILL_TEMPLATE_REL, {"chunk_t": 8}),
        render_template_file(repo_root / QSA_PREFILL_TEMPLATE_REL, {"tile_k": 64}),
    ]
    return "\n".join(parts)


def write_output_exclusive(output_path: Path, content: str) -> None:
    if output_path.is_symlink():
        raise FileExistsError(f"Output path is an existing symlink: {output_path}")
    if output_path.is_dir():
        raise IsADirectoryError(f"Output path is a directory: {output_path}")
    if not output_path.parent.is_dir():
        raise FileNotFoundError(
            f"Output parent directory does not exist: {output_path.parent}"
        )
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(output_path, flags, 0o666)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = -1
            handle.write(content)
    finally:
        if fd >= 0:
            os.close(fd)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render combined MR100 ivcore11 tuned CUDA/ivcore translation unit."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=default_repo_root(),
        help="Repository root containing src/flagmega/codegen/triton/kernels/... templates.",
    )
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--reference-dir", type=Path, help="Render both R43 sources here.")
    outputs.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output .cu path (writes to stdout if omitted).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.reference_dir is not None:
        kernels = args.repo_root / "src/flagmega/codegen/triton/kernels"
        for op, name in (
            ("matmul/dense_matmul", "q4_dense_exact.cu"),
            ("moe/sparse_experts_gate_up", "q4_grouped_exact.cu"),
        ):
            template = kernels / op / "platforms/iluvatar/mr100" / f"{name}.jinja"
            write_output_exclusive(args.reference_dir / name, render_template_file(template, {}))
        return 0
    rendered = render_combined_cu(args.repo_root.resolve())
    if args.output is None:
        sys.stdout.write(rendered)
    else:
        write_output_exclusive(args.output, rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
