# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent Hopper FP32 projection and single-warp routing tiles."""

from itertools import product

from flagmega.codegen.triton.implementation import TritonImplementation


def split_n_fp32_gemv_implementations():
    return _split_n_gemv_implementations("float32", (1, 2, 4))


def split_n_lowp_gemv_implementations():
    return tuple(impl for dtype in ("bfloat16", "float16")
                 for transpose_b in (True, False)
                 for impl in _split_n_gemv_implementations(dtype, (1, 2, 4, 8), transpose_b=transpose_b))


def _split_n_gemv_implementations(dtype, tiles, *, transpose_b=True):
    suffix = "" if dtype == "float32" else f"_{dtype}"
    if not transpose_b:
        suffix += "_kn"
    output_dtype = {"required_output_dtype": dtype} if dtype == "float32" else {}
    contract = {
        "supports_local_row_loop": True,
        "input_kind": "logical",
        "epilogue": "none",
        "vectorization_kind": "scalar",
        "distribution_kind": "canonical",
        "required_input_dtype": dtype,
        **output_dtype,
        "transpose_b": transpose_b,
        "supports_task_launch_recipe": True,
        "requires_dynamic_mesh": True,
    }
    return tuple(
        TritonImplementation(
            f"tir.dense_matmul.split_n_gemv{suffix}_tn{tile_n}_bk{block_k}_w{warps}{'_ev' if evict else ''}",
            "dense_matmul", "split_n_gemv",
            {"tile_n": tile_n, "block_k": block_k, "compute_num_warps": warps,
             **({"exact_num_warps": warps} if warps < 4 else {}),
             **({"eviction_policy": "evict_first"} if evict else {})},
            {**contract, "requires_full_reduction_tiles": True} if block_k > 512 else contract,
            facts={"portable_triton": True, "required_codegen_backend": "triton"},
        )
        for tile_n, block_k, warps, evict in product(tiles, (256, 512, 1024, 2048), (1, 2, 4, 8), (False, True))
    )


def staged_routing_warp_implementations():
    return tuple(
        TritonImplementation(
            f"tir.staged_routing.warp{tile}", "staged_routing", "warp",
            {"elements_per_program": tile, "compute_num_warps": 1, "exact_num_warps": 1},
            {"indexing": "local"},
            requires=("ptx",),
            facts={"portable_triton": False},
        )
        for tile in (128, 256, 512, 1024)
    )
