# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 Triton implementations and native decode preferences."""

from dataclasses import replace

from flagmega.abi.programs.shared_pipeline import bound_transfer_pipeline_to_shared_memory


def sm120_catalog(base, capability):
    from flagmega.codegen.triton.candidates.attention.gqa_decode_attn import (
        SM120_GQA_DECODE_IMPLEMENTATION,
        SM120_GQA_DECODE_MULTIROW_IMPLEMENTATION,
    )
    from flagmega.codegen.triton.candidates.moe.fp32_router_logits import SM120_IMPLEMENTATION
    from flagmega.codegen.triton.candidates.norm.platforms.nvidia.sm120.norm_q8 import IMPLEMENTATIONS as NORM_Q8
    from flagmega.codegen.triton.candidates.quantized.platforms.nvidia.sm120.iq4_xs_q8_1 import (
        implementations as iq4_q8,
    )
    from flagmega.codegen.triton.candidates.quantized.platforms.nvidia.sm120.iq4_xs_q8_1 import variant
    from flagmega.codegen.triton.candidates.recurrent.gdn_fused_q8 import IMPLEMENTATIONS as GDN_FUSED_Q8
    from flagmega.codegen.triton.candidates.recurrent.gdn_head_cta import SM120_IMPLEMENTATION as GDN_HEAD_CTA
    from flagmega.codegen.triton.catalogs.recurrent.gdn import gdn_sm120_implementations
    from flagmega.codegen.triton.families.platforms.nvidia.sm120.projection import implementations as projections
    from flagmega.codegen.triton.families.static_tensor import sm120_implementations
    from flagmega.codegen.triton.implementation import TritonImplementation
    from flagmega.codegen.triton.renderers.moe.routed import implementations
    from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.warp_row import supports_projection_shape
    from flagmega.codegen.triton.renderers.sampling.platforms.nvidia.sm120.greedy_sample import (
        IMPLEMENTATION as GREEDY_SAMPLE,
    )

    image = sm120_implementations()
    bounded = tuple(bound_transfer_pipeline_to_shared_memory(value, capability)
        for value in (*base.implementations, *implementations(), SM120_IMPLEMENTATION, GDN_HEAD_CTA))
    bounded = tuple(
        replace(value, parameters={**value.parameters, "elements_per_program": 1024})
        if value.id == "tir.embedding.decode" else
        replace(value, parameters={**value.parameters, "shared_memory_bytes": capability.max_shared_memory_bytes})
        if value.family == "dsa_paged_attention" and value.variant == "gqa_split_kv" else value
        for value in bounded
    )
    int8_projection = TritonImplementation(
        "tir.block_fp8.sm120_int8", "block_fp8", "simt",
        {"tile_n": 16, "int8_chunk_k": 512, "int8_shape_tuning": True, "hc_epilogue_fusion": True},
        {"weight_storage": "int8"}, facts={"required_codegen_backend": "triton"},
    )
    int8_reuse = replace(
        int8_projection, id="tir.block_fp8.sm120_int8_reuse",
        parameters={**int8_projection.parameters, "int8_reuse_rows": True},
    )
    nvfp4_projection = TritonImplementation(
        "tir.block_fp8.sm120_nvfp4", "block_fp8", "simt", {"tile_n": 4, "nvfp4_gemv": True},
        {"weight_storage": "nvfp4"}, facts={"required_codegen_backend": "triton"},
    )
    bounded += (int8_projection, int8_reuse, nvfp4_projection)
    flash_attention = TritonImplementation(
        "tir.sequence_attention.sm120_flash", "sequence_attention", "sm120_flash",
        {"num_warps": 4, "block_m": 64, "num_stages": 1,
         "mma_warps_m": 4, "mma_warps_n": 1, "flash_sm120": True},
        {"indexing": "local", "flash_sm120": True},
        facts={"compact_tensor_tasks": True, "flash_sm120": True, "use_default_ptxas_occupancy": True},
    )
    gdn = tuple(gdn_sm120_implementations())
    return replace(
        base, name="nvidia-sm120", _cost_model_preferences=None,
        iq4_q8_variant=variant, iq4_q8_projection_shapes=supports_projection_shape,
        preferences={
            **base.preferences,
            **{impl.family: (impl.id, f"tir.{impl.family}.local") for impl in image},
            "gdn_convolution": (gdn[0].id, *base.preferences["gdn_convolution"]),
            "gdn_recurrent": (*(impl.id for impl in gdn[1:]), *base.preferences["gdn_recurrent"]),
            "gdn_fused_q8": tuple(impl.id for impl in GDN_FUSED_Q8),
            "greedy_sample": (GREEDY_SAMPLE.id, *base.preferences["greedy_sample"]),
            "sequence_attention": (flash_attention.id, "tir.sequence_attention.sm120_chunked",
                                   "tir.sequence_attention.local"),
        },
        implementations=(*bounded, *projections(), *image,
                         *iq4_q8(), *gdn, SM120_GQA_DECODE_IMPLEMENTATION, SM120_GQA_DECODE_MULTIROW_IMPLEMENTATION,
                         *GDN_FUSED_Q8,
                         GREEDY_SAMPLE, *NORM_Q8, flash_attention),
    )
