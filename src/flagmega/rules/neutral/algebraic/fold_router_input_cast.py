# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Use the singleton FP32 projection's native BF16 input."""

from dataclasses import replace

from flagmega.ir import DType, logical_type
from flagmega.pattern_match import F, wildcard
from flagmega.rules import RewriteRule


def fold_router_input_cast_rule():
    cast = F.tensors.is_cast(wildcard("source"), dtype="float32", call_name="cast")
    pattern = F.nn.is_fp32_router_logits(cast, wildcard("weight"), call_name="root")

    def rewrite(match, _module):
        root, cast, source = match["root"], match["cast"], match["source"]
        if (cast.effect.is_pure and logical_type(source.type).dtype == DType.BFLOAT16
                and logical_type(root.type).shape[0].value == 1):
            return replace(root, inputs=(source.id, *root.inputs[1:]))
        return root

    return RewriteRule("FoldRouterInputCast", pattern, rewrite)
