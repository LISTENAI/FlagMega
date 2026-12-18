# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fuse a private partial-statistics boxing into normalization apply."""

from __future__ import annotations

from dataclasses import replace

from flagmega.dialects.ftt.ops.gather_reduce_norm_apply import GatherReduceNormApply
from flagmega.errors import IRSchemaError
from flagmega.ir import IRModule
from flagmega.pattern_match import F, wildcard
from flagmega.rules.core import RewriteResult, RewriteRule
from flagmega.rules.neutral.helpers.utility import _SPLAT_PRESERVING_VIEWS as _SPLAT_PRESERVING_VIEWS
from flagmega.rules.neutral.helpers.utility import _is_zero_splat as _is_zero_splat
from flagmega.rules.neutral.helpers.utility import _users as _users


def fuse_gather_reduce_norm_apply_rule() -> RewriteRule:
    """Fuse one private materialization and its consumer; shared uses stay intact."""
    return RewriteRule(
        "fuse_gather_reduce_norm_apply",
        F.nn.is_norm_apply(wildcard("value"),
                           F.distributed.is_boxing(wildcard("partial"), call_name="boxing").with_user_count(1),
                           wildcard("scale"), wildcard("bias"), call_name="norm"),
        _rewrite,
    )


def _rewrite(result, module: IRModule):
    norm, boxing, partial = (result[name] for name in ("norm", "boxing", "partial"))
    if norm.attrs.get("compute_profile", "default") != "default":
        return norm
    attrs = {
        "materialized_stats_type":
        boxing.type,
        "axis":
        int(norm.attrs["axis"]),
        "epsilon":
        float(norm.attrs["epsilon"]),
        "use_mean":
        bool(norm.attrs["use_mean"]),
        "round_before_scale":
        bool(norm.attrs.get("round_before_scale", False)),
        **({"output_dtype": norm.attrs["output_dtype"]} if "output_dtype" in norm.attrs else {}),
        **({"input_dtype": norm.attrs["input_dtype"]} if "input_dtype" in norm.attrs else {}),
        "has_bias":
        not _is_zero_splat(module.node_map[norm.inputs[3]], module),
    }
    inputs = (
        partial,
        module.node_map[norm.inputs[0]],
        module.node_map[norm.inputs[2]],
        module.node_map[norm.inputs[3]],
    )
    try:
        result_type = GatherReduceNormApply.infer_call_type(inputs, attrs)
        effect = GatherReduceNormApply.infer_effect(inputs, attrs)
    except (IRSchemaError, TypeError, ValueError, KeyError):
        return norm
    if result_type != norm.type:
        return norm
    replacement = replace(
        norm,
        op=GatherReduceNormApply.op_name,
        inputs=tuple(value.id for value in inputs),
        type=result_type,
        effect=effect,
        attrs=attrs,
        metadata={
            **dict(norm.metadata),
            "fused_partial_stats_materialization": boxing.id,
            "partial_stats_source": partial.id,
        },
    )
    return RewriteResult(replacement, removed_ids=(boxing.id, ))


__all__ = ["fuse_gather_reduce_norm_apply_rule"]
