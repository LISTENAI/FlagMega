# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Distribution policies for native NVIDIA decode candidates."""

from dataclasses import replace

from flagmega.dialects.quantized.iq4_xs_q8_1.ops.common import OPS
from flagmega.errors import CodegenError
from flagmega.passes.distributed.providers.registry import BroadcastCandidateProvider


class RopeKvCacheGqaDecodeDistribution(BroadcastCandidateProvider):
    def _enumerate_candidates(self, context):
        candidate, = super()._enumerate_candidates(context)
        layer, advance = (context.module.node_map[key].type for key in context.source_call.inputs[-2:])
        return (replace(candidate, input_types=(*candidate.input_types[:-2], layer, advance)),)


class RmsQkvProjDistribution(BroadcastCandidateProvider):
    def _enumerate_candidates(self, context):
        candidate, = super()._enumerate_candidates(context)
        if len(context.source_call.inputs) == 9:
            layer = context.module.node_map[context.source_call.inputs[-1]].type
            candidate = replace(candidate, input_types=(*candidate.input_types[:-1], layer))
        return (candidate,)


class GqaDecodeDistribution(BroadcastCandidateProvider):
    def _enumerate_candidates(self, context):
        candidate, = super()._enumerate_candidates(context)
        layer, advance = (context.module.node_map[value].type for value in context.source_call.inputs[-2:])
        return (replace(candidate, input_types=(*candidate.input_types[:-2], layer, advance)),)


def register_warp_row_distribution(registry):
    """Use the existing complete, single-chip ownership for the opt-in nodes."""
    from flagmega.ir.types.distributed_inference import broadcast_ir_type
    from flagmega.passes.distributed.search.candidates import DistributedCandidate, DistributedCandidateProviderBase

    class WarpRowProvider(DistributedCandidateProviderBase):
        allows_partial_inputs = False
        is_exhaustive = True

        def _enumerate_candidates(self, context):
            node = context.source_call
            if (node.metadata.get("iq4_q8_sharing") != "same-source"
                    or context.placement.physical_level_size("b") != 1):
                raise CodegenError("warp_row_v1 requires opt-in shared preparation and one complete owner.")
            return (DistributedCandidate(
                "warp-row-full-owner",
                broadcast_ir_type(node.type, context.placement),
                tuple(broadcast_ir_type(context.module.node_map[i].type, context.placement)
                      for i in node.inputs),
                0, "complete input and result ownership", node.op,
            ),)

    provider = WarpRowProvider()
    provider.op_names = frozenset(
        op
        for op, family in OPS.items()
        if family in {"q8_1_prepare", "iq4_q8_projection", "iq4_q8_interleaved"} and registry.try_get(op) is None
    )
    registry.add(provider)



def gqa_decode_distributed_provider():
    return GqaDecodeDistribution(frozenset({"nn.gqa_decode_attn"}))


def gdn_fused_q8_distributed_provider():
    return BroadcastCandidateProvider(frozenset({"nn.gdn_fused_q8"}))
