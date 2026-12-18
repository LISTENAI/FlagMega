# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fused LayerNorm semantic op, decomposed before optimization like nncase."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from flagmega.ir.core.model import IRType, Node
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
)
from flagmega.ir.ops.nn.norm.norm_apply import NormApply
from flagmega.ir.ops.nn.norm.norm_stats import NormStats
from flagmega.ir.types.type_pattern import is_tensor


@op_definition(
    "nn.layer_norm",
    namespace="nn",
    functional_name="layer_norm",
    display_name="NN.LayerNorm",
)
class LayerNorm(OpDefinition):
    value = input_parameter(is_tensor(), name="input")
    scale = input_parameter(is_tensor())
    bias = input_parameter(is_tensor())
    axis = attribute_parameter()
    epsilon = attribute_parameter()
    use_mean = attribute_parameter(default=True)
    round_before_scale = attribute_parameter(default=False)

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        return NormApply.normalize_attrs(attributes)

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        stats_type = NormStats.infer_type((cls.value.read(inputs),), {
            "axis": attrs["axis"],
            "use_mean": attrs["use_mean"],
        })
        stats = Node("<layer_norm_stats>", "nn.norm_stats", (), stats_type)
        return NormApply.infer_type(
            (cls.value.read(inputs), stats, cls.scale.read(inputs), cls.bias.read(inputs)),
            attrs,
        )

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        del node
        return OpCost(notes=("decompose-to-norm-stats-apply",))


__all__ = ["LayerNorm"]
