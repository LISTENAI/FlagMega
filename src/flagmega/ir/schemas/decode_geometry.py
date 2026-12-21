# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Interval geometry of decoder entry points."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.ir.core.model import IRModule, RefType, TensorType, logical_type
from flagmega.ir.types.dim_expr import DimConst, Dimension, DimVar, iter_dim_vars


def entry_token_dimension(module: IRModule) -> Dimension | None:
    """Read the token axis, including point buckets whose symbol folded away."""
    binding = module.metadata.get("shape_bucket_binding", {})
    bounds = binding.get("ranges", {}).get("tokens")
    if bounds is not None:
        low, high = bounds
        return DimConst(low) if low == high else DimVar("tokens", low, high)
    for key in ("bindings", "fix_var_map"):
        value = binding.get(key, {}).get("tokens")
        if type(value) is int:
            return DimConst(value)

    entry = module.function_map.get(module.entry)
    first = None
    if entry is not None:
        for parameter in entry.parameters:
            node = module.node_map[parameter]
            value_type = logical_type(node.type)
            if isinstance(value_type, RefType):
                value_type = dict(value_type.fields).get("slot_mapping")
                if value_type is None or dict(logical_type(node.type).parameters).get("ragged") != (1,):
                    continue
            if isinstance(value_type, TensorType) and value_type.rank:
                axis = value_type.shape[0]
                if node.id in {"input_ids", "positions"} or any(v.name == "tokens" for v in iter_dim_vars(axis)):
                    return axis
                if first is None:
                    first = axis

    legacy = module.metadata.get("tokens_per_call")
    return DimConst(legacy) if type(legacy) is int and legacy > 0 else first


def is_exact_single_token(module: IRModule) -> bool:
    axis = entry_token_dimension(module)
    return axis is not None and axis.is_fixed and axis.fixed_value == 1


def has_ordinary_decode_geometry(
    module: IRModule | Mapping[str, object], *, token_counts: range, hidden_multiple: int,
) -> bool:
    """Require the entire interval to fit the kernel's supported geometry."""
    if isinstance(module, IRModule):
        metadata = module.metadata
        axis = entry_token_dimension(module)
    else:
        # Metadata-only geometry fixtures predate the entry-point ABI.
        metadata = module
        legacy = metadata.get("tokens_per_call")
        axis = DimConst(legacy) if type(legacy) is int and legacy > 0 else None
    if axis is None or axis.minimum is None or axis.maximum is None:
        return False
    if (axis.minimum not in token_counts or axis.maximum not in token_counts
            or axis.minimum != axis.maximum and abs(token_counts.step) != 1):
        return False
    if metadata.get("scope") not in {"text-decoder", "mtp-draft"}:
        return False
    hidden = metadata.get("hidden_size")
    return type(hidden) is int and hidden > 0 and hidden % hidden_multiple == 0
