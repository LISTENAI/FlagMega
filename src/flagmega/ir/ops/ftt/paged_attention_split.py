# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-owner paged attention with an implementation-owned split workspace."""

from flagmega.errors import IRSchemaError
from flagmega.ir.memory_effect import MemoryEffect
from flagmega.ir.ops.core import ParameterKind, attribute_parameter, input_parameter, op_definition
from flagmega.ir.ops.nn.attention.paged_attention import PagedAttention, normalize_paged_attention_attrs
from flagmega.ir.type_pattern import has_dtype, has_rank, is_ref, is_tensor
from flagmega.ir.types import DType


@op_definition("ftt.paged_attention_split", namespace="ftt", functional_name="paged_attention_split",
               display_name="FTT.PagedAttentionSplit")
class PagedAttentionSplit(PagedAttention):
    """A complete decode attention result with no distributed partials."""

    q = input_parameter(is_tensor() & has_rank(3))
    state = input_parameter(is_ref(), parameter_kind=ParameterKind.ATTRIBUTE,
                            memory_effect=MemoryEffect.CHIP_READ.partitioned_by_argument(2))
    layer_id = input_parameter(is_tensor() & has_rank(0) & has_dtype(DType.INT32),
                               parameter_kind=ParameterKind.ATTRIBUTE)
    scale = attribute_parameter()
    layout = attribute_parameter()
    hidden_size = attribute_parameter()
    probability_rounding = attribute_parameter(default="none")

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super(PagedAttention, cls).normalize_attrs(attributes)
        if attrs.pop("probability_rounding") != "none":
            raise IRSchemaError("PagedAttentionSplit requires FP32 probabilities (probability_rounding='none').")
        return {**normalize_paged_attention_attrs(attrs), "probability_rounding": "none"}

    @classmethod
    def ir_attrs(cls, attrs):
        return dict(attrs)

    @classmethod
    def evaluate(cls, node, arguments, context):
        return cls._evaluate(node, arguments, context, probability_rounding="none")
