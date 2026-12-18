# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Catalog entries and launch geometry for SM120 GQA decode."""

from dataclasses import asdict, replace

from flagmega.abi.platforms.nvidia.gqa_decode_config import (
    DEFAULT_DECODE_PARAMETERS,
)
from flagmega.abi.platforms.nvidia.gqa_decode_config import (
    MULTIROW_CONFIGS as MULTIROW_CONFIGS,
)
from flagmega.abi.platforms.nvidia.gqa_decode_config import (
    MultiRowDecodeConfig as MultiRowDecodeConfig,
)
from flagmega.abi.platforms.nvidia.gqa_decode_config import (
    multirow_config as multirow_config,
)
from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.ir.types.distributed_inference import tensor_of

SM120_GQA_DECODE_IMPLEMENTATION = TritonImplementation(
    "tir.gqa_decode_attn.sm120_fused",
    "gqa_decode_attn",
    "sm120_fused",
    DEFAULT_DECODE_PARAMETERS,
    {"architecture": "sm120"},
    requires=("ptx",),
    facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0, "program_kind": "ordinary"},
)

SM120_GQA_DECODE_MULTIROW_IMPLEMENTATION = replace(
    SM120_GQA_DECODE_IMPLEMENTATION, id="tir.gqa_decode_attn.sm120_fused_m", parameters={},
)


class GqaDecodeCandidateProvider:
    op_names = frozenset({"nn.gqa_decode_attn"})

    def propose(self, node, context):
        from flagmega.codegen.triton.candidates.core import TritonCandidateProposal
        from flagmega.ir.ops.nn.attention.gqa_decode_attn import valid_geometry
        from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type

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
        config = (
            None if rows == 1 else multirow_config(rows, query_heads, cache.num_kv_heads, head_dim, cache.block_size)
        )
        parameters = None if config is None else {**asdict(config), "block_n": config.block_n}
        if cache.block_size % (implementation.parameters["block_n"] if config is None else config.block_n):
            return None
        candidate = context.configure_implementation(implementation, semantic_parameters=parameters)
        return TritonCandidateProposal((candidate,), candidate.id)
