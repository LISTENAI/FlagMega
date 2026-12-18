# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for shapes operators."""

from __future__ import annotations

from flagmega.ir.types.dim_expr import evaluate_dim
from flagmega.ir.types.logical_expr import LogicalExpr


def evaluate_dim_as_tensor(cls, node, arguments, context):
    # Evaluation binds symbols from the enclosing scope, so a reference
    # interpreter resolves the same expression the kernel computes.
    bindings = getattr(context, "dimension_bindings", None) or {}
    expression = node.attrs["expression"]
    value = (expression.evaluate(bindings) if isinstance(expression, LogicalExpr)
             else evaluate_dim(expression, bindings))
    return context.torch.tensor(value, dtype=context.torch_dtype(node.type.dtype))


HANDLERS = {
    "shapes.dim_as_tensor": evaluate_dim_as_tensor,
}
