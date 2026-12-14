# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Catalog entries and launch geometry for SM120 GQA decode."""

from dataclasses import asdict, dataclass, replace

from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.ir.distributed_inference import tensor_of

SM120_GQA_DECODE_IMPLEMENTATION = TritonImplementation(
    "tir.gqa_decode_attn.sm120_fused",
    "gqa_decode_attn",
    "sm120_fused",
    {
        "block_n": 16,
        "num_warps": 4,
        "num_stages": 1,
        "issue_v_with_k": False,
        "maxnreg": None,
        "clamped_tiles": False,
    },
    {"architecture": "sm120"},
    requires=("ptx",),
    facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0, "program_kind": "ordinary"},
)

SM120_GQA_DECODE_MULTIROW_IMPLEMENTATION = replace(
    SM120_GQA_DECODE_IMPLEMENTATION, id="tir.gqa_decode_attn.sm120_fused_m", parameters={},
)


@dataclass(frozen=True)
class MultiRowDecodeConfig:
    heads_per_cta: int
    rows_per_cta: int
    num_warps: int
    kv_unroll: int
    num_stages: int = 1
    issue_v_with_k: bool = False
    q_in_bf16: bool = True
    maxnreg: int | None = None
    clamped_tiles: bool = False

    @property
    def block_n(self):
        return self.num_warps * self.kv_unroll


# Fastest qualified configurations on an RTX 5060 Ti, with a 96-token prefix.
MULTIROW_CONFIGS = {
    2: MultiRowDecodeConfig(2, 1, 4, 4),
    3: MultiRowDecodeConfig(2, 1, 4, 4),
    4: MultiRowDecodeConfig(3, 1, 4, 4),
    5: MultiRowDecodeConfig(2, 1, 4, 4, issue_v_with_k=True),
    6: MultiRowDecodeConfig(2, 1, 4, 4, q_in_bf16=False, clamped_tiles=True),
}


def multirow_config(rows, query_heads, kv_heads, head_dim, block_size):
    if (query_heads, kv_heads, head_dim, block_size) == (24, 4, 256, 256) and rows in MULTIROW_CONFIGS:
        return MULTIROW_CONFIGS[rows]
    group_size = query_heads // kv_heads
    heads = next(divisor for divisor in (3, 2, 1) if group_size % divisor == 0)
    return MultiRowDecodeConfig(heads, 1, 4, 4)


class GqaDecodeCandidateProvider:
    op_names = frozenset({"nn.gqa_decode_attn"})

    def propose(self, node, context):
        from flagmega.codegen.triton.candidates.core import TritonCandidateProposal

        from flagmega.ir.ops.nn.attention._paged_attention_state import paged_attention_state_config_from_type
        from flagmega.ir.ops.nn.attention.gqa_decode_attn import valid_geometry

        args = [context.module.node_map[key].type for key in node.inputs]
        rows, query_heads, head_dim = (dim.fixed_value for dim in tensor_of(args[0]).shape)
        rotary_dim = tensor_of(args[6]).shape[-1].fixed_value
        cache = paged_attention_state_config_from_type(args[8])
        if cache.lanes != 8 or not valid_geometry(
            rows, query_heads, cache.num_kv_heads, head_dim, rotary_dim, cache.block_size
        ):
            return None
        spec = SM120_GQA_DECODE_IMPLEMENTATION if rows == 1 else SM120_GQA_DECODE_MULTIROW_IMPLEMENTATION
        implementation = context.implementation_model.implementation(spec.id)
        if implementation is None or context.codegen_backend not in (None, "triton"):
            return None
        config = None if rows == 1 else multirow_config(rows, query_heads, cache.num_kv_heads, head_dim, cache.block_size)
        parameters = None if config is None else {**asdict(config), "block_n": config.block_n}
        if cache.block_size % (implementation.parameters["block_n"] if config is None else config.block_n):
            return None
        candidate = context.configure_implementation(implementation, semantic_parameters=parameters)
        return TritonCandidateProposal((candidate,), candidate.id)


def distributed_provider():
    from dataclasses import replace
    from flagmega.passes.auto_distributed.providers import BroadcastCandidateProvider

    class GqaDecodeDistribution(BroadcastCandidateProvider):
        def _enumerate_candidates(self, context):
            candidate, = super()._enumerate_candidates(context)
            layer, advance = (context.module.node_map[value].type for value in context.source_call.inputs[-2:])
            return (replace(candidate, input_types=(*candidate.input_types[:-2], layer, advance)),)

    return GqaDecodeDistribution(GqaDecodeCandidateProvider.op_names)
