# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM90 PDL front-end candidates and implementation specifications."""

from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.ir import logical_type
from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type


def _implementation(family, **parameters):
    return TritonImplementation(
        f"tir.{family}.sm90_pdl", family, "sm90_pdl", parameters,
        {"architecture": "sm90"}, requires=("ptx", "pdl"),
        facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0,
               "program_kind": "ordinary"},
    )


SM90_PDL_RMS_QKV_IMPLEMENTATION = _implementation(
    'rms_qkv_proj',
    tile_n=4,
    num_warps=2,
    block_k=512,
    prefetch_k=2,
    unroll=1,
    ctas_per_sm=None,
    maxnreg=None,
    qkv_release_mode='mid_k',
    load_policy='no_alloc_ef_128b',
    chunk_norm=False,
    norm_in_registers=True,
    fuse_startup=True,
    startup_shared_norm=False,
    fold_norm_shards=True,
    single_round_qkv=False,
)
SM90_PDL_ROPE_KV_GQA_IMPLEMENTATION = _implementation(
    'rope_kv_cache_gqa_decode',
    block_n=32,
    prefetch_n=256,
    chunk_n=16,
    softmax_mode='2d_1d_tail',
    num_warps=8,
    num_stages=1,
    issue_v_with_k=True,
    maxnreg=None,
    q_heads_per_cta=1,
    slice_n=128,
    split_kv=1,
    fuse_output_projection=False,
    oproj_release_mode='after_gqa',
    oproj_handoff_chunks=4,
    oproj_cache_mode='no_alloc_ef_256b',
    sequential_prefix=True,
    defer_prefix_values=False,
    release_before_wait=True,
    adaptive_prefix='three_tiles',
    adaptive_prefix_noinline=False,
    specialize_advance=True,
)


def _proposal(context, spec, **parameters):
    from flagmega.codegen.triton.candidates.core import TritonCandidateProposal

    implementation = context.implementation_model.implementation(spec.id)
    if implementation is None or context.codegen_backend not in (None, "triton"):
        return None
    candidate = context.configure_implementation(implementation, semantic_parameters=parameters)
    return TritonCandidateProposal((candidate,), candidate.id)


class RmsQkvProjCandidateProvider:
    op_names = frozenset({"nn.rms_qkv_proj"})

    def propose(self, node, context):
        strict_fp = context.module.metadata.get("floating_point_contract") == "strict"
        return _proposal(context, SM90_PDL_RMS_QKV_IMPLEMENTATION, sm_count=context.target.machine.topology.sm_count,
                         **({"strict_fp": True} if strict_fp else {}))


class RopeKvCacheGqaDecodeCandidateProvider:
    op_names = frozenset({"nn.rope_kv_cache_gqa_decode"})

    def propose(self, node, context):
        state = logical_type(context.module.node_map[node.inputs[5]].type)
        cache = paged_attention_state_config_from_type(state)
        spec = SM90_PDL_ROPE_KV_GQA_IMPLEMENTATION
        parameters = spec.parameters
        page_tile = cache.block_size & -cache.block_size
        warp_rows = (32 // min(32, max(1, cache.head_dim // 8))) * parameters["num_warps"]
        small_cache = cache.block_size < parameters["prefetch_n"] or min(parameters["block_n"], page_tile) < warp_rows
        return _proposal(context, spec, sm_count=context.target.machine.topology.sm_count,
                         **({"small_cache_fallback": True} if small_cache else {}))
