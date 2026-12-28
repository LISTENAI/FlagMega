# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable TIR implementations admitted for the ListenAI Nebula target."""

from dataclasses import replace

from flagmega.codegen.triton.catalogs.core import portable_triton_implementation_model
from flagmega.codegen.triton.implementation import TritonImplementation


def listenai_triton_implementation_model(capability):
    model = portable_triton_implementation_model()
    implementations = tuple(
        _listenai_implementation(item)
        for item in model.implementations
        if capability.supports(item.requires)
    )
    implementations += (
        TritonImplementation(
            "tir.paged_attention_partial.decode_t1",
            "paged_attention_partial",
            "decode_t1",
            {"token_tile": 1},
            {"mode": "decode"},
            facts={"portable_triton": True, "single_core": True, "internal_grid_barriers": 0},
        ),
        TritonImplementation(
            "tir.greedy_sample.listenai_argmax",
            "greedy_sample",
            "distributed_argmax",
            {"vocab_tile": 1024, "single_owner": True},
            {"tie_break": "lowest_index", "single_owner": True},
        ),
        TritonImplementation(
            "tir.gather_reduce_add_norm_stats.listenai_single_core_sum_rms",
            "gather_reduce_add_norm_stats",
            "sum_rms",
            {"tile": 64, "partial_reduction_width": 16},
            {
                "reduction": "sum",
                "axis_kind": "last",
                "use_mean": False,
                "output_layout": "distributed",
            },
            facts={"portable_triton": True, "single_core": True, "internal_grid_barriers": 0},
        ),
        TritonImplementation(
            "tir.paged_attention_combine.listenai_single_core",
            "paged_attention_combine",
            "decode",
            {"elements_per_program": 128},
            {"mode": "decode"},
            facts={"portable_triton": True, "single_core": True, "internal_grid_barriers": 0},
        ),
        TritonImplementation(
            "tir.qkv_rope_with_cache.listenai_single_core",
            "qkv_rope_with_cache",
            "decode",
            {"elements_per_program": 128},
            {"mode": "decode"},
            facts={"portable_triton": True, "single_core": True, "internal_grid_barriers": 0},
        ),
    )
    supported_ids = {item.id for item in implementations}
    preferences = {
        family: tuple(identifier for identifier in candidates if identifier in supported_ids)
        for family, candidates in model.preferences.items()
    }
    preferences["greedy_sample"] = ("tir.greedy_sample.listenai_argmax",)
    preferences["gather_reduce_add_norm_stats"] = (
        "tir.gather_reduce_add_norm_stats.listenai_single_core_sum_rms",
    )
    preferences["paged_attention_partial"] = ("tir.paged_attention_partial.decode_t1",)
    preferences["paged_attention_combine"] = ("tir.paged_attention_combine.listenai_single_core", )
    preferences["qkv_rope_with_cache"] = ("tir.qkv_rope_with_cache.listenai_single_core", )
    return replace(
        model,
        name="listenai-nebula/v1",
        implementations=implementations,
        preferences={family: candidates for family, candidates in preferences.items() if candidates},
    )


def _listenai_implementation(implementation):
    """Attach Nebula implementation-specific rendering and candidate contracts."""
    parameters = dict(implementation.parameters)
    contract = dict(implementation.contract)
    if implementation.family == "norm_apply":
        parameters["simplify_scalar_offsets"] = True
    if implementation.family == "dense_matmul" and implementation.variant == "gemv":
        parameters["scalar_access_mode"] = "scalar"
    if implementation.family == "embedding":
        parameters["output_dtype_source"] = "result_abi"
    if implementation.id == "tir.add_norm_stats.persistent_rms":
        contract["supports_scalar_fused_fallback"] = True
    if parameters == implementation.parameters and contract == implementation.contract:
        return implementation
    return replace(implementation, parameters=parameters, contract=contract)
