# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Push final-axis demands into projections with an output_lanes contract."""

from flagmega.dialects.ftt.rules.vectorize.propagation.producer_demand import final_axis_pack_demand
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.rules import RewriteResult, RewriteRule
from flagmega.rules.neutral.helpers.utility import make_node


def block_scaled_matmul_producer_rule():

    def rewrite(node, module):
        lanes = final_axis_pack_demand(module, {node.id})
        if lanes is None:
            return None
        metadata = {"rewritten_by": "VectorizeBlockScaledMatMulPropagation"}
        packed = make_node(
            node.op,
            f"{node.id}.packed",
            tuple(module.node_map[name] for name in node.inputs),
            {**dict(node.attrs), "output_lanes": (*lanes, *node.attrs.get("output_lanes", ()))},
            {**dict(node.metadata), **metadata},
        )
        restored = make_node(
            "tensors.unpack",
            node.id,
            (packed, ),
            {"axes": (tensor_of(node.type).rank - 1, ) * len(lanes)},
            {**dict(node.metadata), **metadata},
        )
        assert restored.type == node.type
        return RewriteResult(restored, (packed, ))

    return RewriteRule(
        "VectorizeBlockScaledMatMulPropagation",
        lambda node, _: node.op in {
            "math.block_scaled_matmul", "math.packed_block_scaled_matmul",
            "math.iq4_xs_q8_1_matmul", "nn.iq4_xs_q8_1_glu", "nn.partitioned_sparse_experts_down",
            "nn.mla_projection", "nn.partitioned_linear", "nn.partitioned_block_scaled_linear"
        },
        rewrite,
        root_ops=("math.block_scaled_matmul", "math.packed_block_scaled_matmul",
            "math.iq4_xs_q8_1_matmul", "nn.iq4_xs_q8_1_glu", "nn.partitioned_sparse_experts_down",
                  "nn.mla_projection", "nn.partitioned_linear", "nn.partitioned_block_scaled_linear"),
    )


__all__ = ["block_scaled_matmul_producer_rule"]
