# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""AMD gfx1151 (RDNA 3.5 / Strix Halo) TIR implementation catalog."""

from dataclasses import replace

from flagmega.codegen.triton.catalogs.core import portable_triton_implementation_model
from flagmega.codegen.triton.implementation import TritonImplementation


def gfx1151_catalog():
    """Return the portable catalog extended with gfx1151 Q4_0X8 decode and prefill kernels."""
    model = portable_triton_implementation_model()
    extra = (
        TritonImplementation(
            "tir.dense_matmul.scalar_gemv_tn16",
            "dense_matmul",
            "gemv",
            {"block_k": 64, "tile_n": 16},
            contract={
                "supports_local_row_loop": True,
                "input_kind": "logical",
                "epilogue": "none",
                "vectorization_kind": "scalar",
                "distribution_kind": "canonical",
            },
            facts={"portable_triton": True},
        ),
        TritonImplementation(
            "tir.dense_matmul.scalar_split_k_gemv",
            "dense_matmul",
            "split_k_gemv",
            {"block_k": 64, "split_k_block_k": 64, "tile_n": 16},
            contract={
                "supports_local_row_loop": True,
                "input_kind": "logical",
                "epilogue": "none",
                "vectorization_kind": "scalar",
                "distribution_kind": "reduction_split",
            },
            facts={"chip_visible_partial_owners": True, "portable_triton": True},
        ),
        TritonImplementation(
            "tir.dense_matmul.scalar_split_k_n_gemv",
            "dense_matmul",
            "split_k_gemv",
            {"block_k": 64, "split_k_block_k": 64, "tile_n": 16},
            contract={
                "supports_local_row_loop": True,
                "input_kind": "logical",
                "epilogue": "none",
                "vectorization_kind": "scalar",
                "distribution_kind": "output_reduction_split",
            },
            facts={"chip_visible_partial_owners": True, "portable_triton": True},
        ),
        TritonImplementation(
            "tir.routed_bank_gate_up.amd_dp4a_q4_0x8",
            "routed_bank_gate_up",
            "amd_dp4a_q4_0x8",
            {"tile_n": 16, "compute_num_warps": 4},
            {"weight_encoding": "Q4_0X8"},
            facts={
                "portable_triton": False,
                "source_memory_scope": "chip",
                "result_memory_scope": "chip",
                "internal_grid_barriers": 0,
            },
        ),
        TritonImplementation(
            "tir.routed_bank_down.amd_dp4a_q4_0x8",
            "routed_bank_down",
            "amd_dp4a_q4_0x8",
            {"tile_n": 8, "compute_num_warps": 4},
            {"weight_encoding": "Q4_0X8", "k_alignment": 256},
            facts={
                "portable_triton": False,
                "source_memory_scope": "chip",
                "result_memory_scope": "chip",
                "internal_grid_barriers": 0,
            },
        ),
        TritonImplementation(
            "tir.greedy_sample.local_argmax",
            "greedy_sample",
            "distributed_argmax",
            {"vocab_tile": 1024, "single_owner": True},
            {"tie_break": "lowest_index", "single_owner": True},
            facts={"portable_triton": True, "internal_grid_barriers": 0},
        ),
        # Ordinary row-task Q4_0X8 x ggml_q8_1 DP4A projections.
        TritonImplementation(
            "tir.block_fp8.amd_q4_0x8_dp4a_t64",
            "block_fp8",
            "simt",
            {"tile_n": 16, "amd_q4_k_dp4a": True, "dp4a_tile_n": 64, "compute_num_warps": 4},
            {"weight_encoding": "Q4_0X8", "min_n": 8192},
            facts={"internal_grid_barriers": 0},
        ),
        TritonImplementation(
            "tir.block_fp8.amd_q4_0x8_dp4a_t8",
            "block_fp8",
            "simt",
            {"tile_n": 16, "amd_q4_k_dp4a": True, "dp4a_tile_n": 8, "compute_num_warps": 4},
            {"weight_encoding": "Q4_0X8", "max_n": 4096},
            facts={"internal_grid_barriers": 0},
        ),
        TritonImplementation(
            "tir.block_fp8.amd_q4_0x8_dp4a_t4",
            "block_fp8",
            "simt",
            {"tile_n": 16, "amd_q4_k_dp4a": True, "dp4a_tile_n": 4, "compute_num_warps": 4},
            {"weight_encoding": "Q4_0X8", "max_n": 4096},
            facts={"internal_grid_barriers": 0},
        ),
        # Prefill MoE: group the routes by expert, then one ordinary CTA per (tile of routes, columns) in FP16.
        TritonImplementation(
            "tir.staged_routing.amd_group_routes",
            "staged_routing",
            "group_routes",
            {"elements_per_program": 256, "compute_num_warps": 8},
            {"indexing": "grouped"},
            facts={"internal_grid_barriers": 0, "portable_triton": False},
        ),
        TritonImplementation(
            "tir.routed_bank_gate_up.amd_q4_0x8_wmma",
            "routed_bank_gate_up",
            "q4_wmma",
            {"tile_n": 64, "compute_num_warps": 8, "q4_wmma": True},
            {"weight_encoding": "Q4_0X8"},
            facts={
                "portable_triton": False,
                "source_memory_scope": "chip",
                "result_memory_scope": "chip",
                "internal_grid_barriers": 0,
            },
        ),
        TritonImplementation(
            "tir.routed_bank_down.amd_q4_0x8_wmma",
            "routed_bank_down",
            "q4_wmma",
            {"tile_n": 128, "compute_num_warps": 8, "q4_wmma": True, "column_splits": 16},
            {"weight_encoding": "Q4_0X8", "k_alignment": 256},
            facts={
                "portable_triton": False,
                "source_memory_scope": "chip",
                "result_memory_scope": "chip",
                "internal_grid_barriers": 0,
            },
        ),
        # Prefill attention: one warp per (query row, KV head) covers that head's query group.
        TritonImplementation(
            "tir.dsa_paged_attention.amd_prefill_rows",
            "dsa_paged_attention",
            "prefill_rows",
            {"rows_per_cta": 4, "compute_num_warps": 8},
            {"mode": "decode", "tokens_min": 16},
            facts={"internal_grid_barriers": 0, "portable_triton": False},
        ),
        # Prefill FP32 projections: 64 x 32 tiles on the matrix cores.
        TritonImplementation(
            "tir.dense_matmul.amd_split_wmma",
            "dense_matmul",
            "split_wmma",
            {"tile_m": 64, "tile_n": 32, "compute_num_warps": 8},
            {"prefill_rows": True},
            facts={"internal_grid_barriers": 0, "portable_triton": False},
        ),
        # Prefill convolution: tiles of 32 tokens, one warp per 32 channels, sliding window in registers.
        TritonImplementation(
            "tir.gdn_convolution.amd_prefill_tiles",
            "gdn_convolution",
            "prefill_tiles",
            {"tile_channels": 32, "tile_tokens": 32, "warps_per_cta": 8},
            {"tokens_min": 16},
            facts={"internal_grid_barriers": 0, "portable_triton": False},
        ),
        # Prefill GDN: one ordinary CTA per value head walks the chunk's tokens in order.
        TritonImplementation(
            "tir.gdn_recurrent.amd_sequence",
            "gdn_recurrent",
            "sequence",
            {"tile_state": (128, 128), "num_warps": 4, "projection_tile": 32},
            {"tokens_min": 16},
            facts={"internal_grid_barriers": 0, "sequence_head_cta": True},
        ),
        # Prefill rows: FP16 WMMA over 128x128 output tiles, one ordinary CTA per tile.
        TritonImplementation(
            "tir.block_fp8.amd_q4_0x8_wmma_128x128",
            "block_fp8",
            "q4_wmma",
            {"tile_n": 128, "tile_m": 128, "amd_q4_0x8_wmma": True, "compute_num_warps": 8},
            {"weight_encoding": "Q4_0X8"},
            facts={"internal_grid_barriers": 0},
        ),
        # HC down projection: one pass over the input for all of its 257..272 columns.
        TritonImplementation(
            "tir.block_fp8.amd_q4_0x8_wmma_32x272",
            "block_fp8",
            "q4_wmma",
            {"tile_n": 272, "tile_m": 32, "amd_q4_0x8_wmma": True, "compute_num_warps": 8},
            {"weight_encoding": "Q4_0X8"},
            facts={"internal_grid_barriers": 0},
        ),
        # HC injection and norm: one CTA per (token, stream), projection input in FP16.
        TritonImplementation(
            "tir.hc_pre_norm.amd_inject_norm_rows",
            "hc_pre_norm",
            "inject_norm_rows",
            {"elements_per_program": 2048, "compute_num_warps": 8},
            {},
            facts={"internal_grid_barriers": 0, "portable_triton": False},
        ),
        # MoE tail: route sum, gated shared expert and injection, one CTA per token.
        TritonImplementation(
            "tir.hyper_inject.amd_routed_rows",
            "hyper_inject",
            "routed_rows",
            {"elements_per_program": 2048, "compute_num_warps": 8},
            {},
            facts={"internal_grid_barriers": 0, "portable_triton": False},
        ),
        # Per-token steps between projections: query norm and rotation, attention gate, shared-expert gate.
        *(
            TritonImplementation(
                f"tir.{family}.amd_{variant}",
                family,
                variant,
                {"tokens_per_cta": tokens, "compute_num_warps": 8},
                {},
                facts={"internal_grid_barriers": 0, "portable_triton": False},
            )
            for family, variant, tokens in (
                ("rms_norm_rope", "query_norm_rope", 1),
                ("paged_attention_gated_combine", "gated_attention", 1),
                ("hyper_inject", "gate_dot", 8),
            )
        ),
        # HC up projection, its gate and the collapse over 64 x 64 result tiles.
        TritonImplementation(
            "tir.hc_pre_collapse.amd_q4_0x8_wmma_64x64",
            "hc_pre_collapse",
            "q4_wmma",
            {"elements_per_program": 64, "tile_m": 64, "tile_n": 64, "compute_num_warps": 8},
            {"weight_encoding": "Q4_0X8"},
            facts={"internal_grid_barriers": 0, "portable_triton": False},
        ),
        *(
            TritonImplementation(
                f"tir.{family}.amd_chip_local",
                family,
                "local",
                {"elements_per_program": 256 if family == "hc_pre_collapse" else 512},
                facts={
                    "portable_triton": True,
                    "source_memory_scope": "chip",
                    "result_memory_scope": "chip",
                    "internal_grid_barriers": 0,
                },
            )
            for family in ("hc_pre_norm", "hc_pre_down_gate", "hc_pre_collapse")
        ),
    )
    preferences = {
        **model.preferences,
        "hc_pre_norm": ("tir.hc_pre_norm.amd_chip_local", *model.preferences.get("hc_pre_norm", ())),
        "hc_pre_down_gate": ("tir.hc_pre_down_gate.amd_chip_local", *model.preferences.get("hc_pre_down_gate", ())),
        "hc_pre_collapse": ("tir.hc_pre_collapse.amd_chip_local", *model.preferences.get("hc_pre_collapse", ())),
        "greedy_sample": ("tir.greedy_sample.local_argmax", *model.preferences.get("greedy_sample", ())),
        "gdn_convolution": ("tir.gdn_convolution.amd_prefill_tiles", *model.preferences.get("gdn_convolution", ())),
        "gdn_recurrent": ("tir.gdn_recurrent.amd_sequence", *model.preferences.get("gdn_recurrent", ())),
        "dense_matmul": (
            *model.preferences.get("dense_matmul", ()),
            "tir.dense_matmul.scalar_split_k_gemv",
        ),
        "block_fp8": (
            "tir.block_fp8.amd_q4_0x8_wmma_128x128",
            "tir.block_fp8.amd_q4_0x8_wmma_32x272",
            "tir.block_fp8.amd_q4_0x8_dp4a_t64",
            "tir.block_fp8.amd_q4_0x8_dp4a_t8",
            "tir.block_fp8.amd_q4_0x8_dp4a_t4",
            *model.preferences.get("block_fp8", ()),
        ),
    }
    return replace(model, implementations=(*model.implementations, *extra), preferences=preferences)
