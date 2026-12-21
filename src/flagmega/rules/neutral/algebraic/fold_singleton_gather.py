# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Remove gathers known to select the only row."""

from flagmega.ir.types.axis import normalize_axis
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.pattern_match import F, wildcard
from flagmega.rules import RewriteRedirect, RewriteRule


def fold_singleton_gather_rule():
    pattern = F.tensors.is_gather(wildcard("value"), wildcard("indices"), call_name="root")

    def rewrite(match, module):
        root, source, indices = match["root"], match["value"], match["indices"]
        zero = indices.op == "builtin.splat_const" and indices.attrs["value"] == 0
        scheduler_indices = root.metadata.get("valid_logits_indices") is True
        if root.type == source.type and (zero or scheduler_indices):
            value = tensor_of(source.type)
            axis = normalize_axis(root.attrs["axis"], value.rank)
            if value.shape[axis].is_fixed and value.shape[axis].fixed_value == 1:
                return RewriteRedirect(source.id)
        return root

    return RewriteRule("FoldSingletonGather", pattern, rewrite)
