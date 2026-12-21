# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Symbolic scheduler tensor contracts shared by persistent state schemas."""

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import TensorType, tensor_type
from flagmega.ir.types import DType
from flagmega.ir.types.dim_expr import Dimension, DimVar


def batch_axis(symbol: str, maximum: int, axis: Dimension | None = None) -> Dimension:
    if type(maximum) is not int or maximum < 1:
        raise IRSchemaError(f"Ragged {symbol} capacity must be a positive integer.")
    axis = DimVar(symbol, 1, maximum) if axis is None else axis
    if (not isinstance(axis, Dimension) or axis.minimum is None or axis.minimum < 1 or axis.maximum != maximum
            or (not axis.is_fixed and (not isinstance(axis, DimVar) or axis.name != symbol))):
        raise IRSchemaError(f"Ragged {symbol} axis must have the configured upper bound {maximum}.")
    return axis


def paged_metadata(tokens, seqs, pages):
    return (
        ("query_start_loc", tensor_type(DType.INT32, (seqs + 1,))),
        ("seq_lens", tensor_type(DType.INT32, (seqs,))),
        ("slot_mapping", tensor_type(DType.INT64, (tokens,))),
        ("block_table", tensor_type(DType.INT32, (seqs, pages))),
    )


def slot_metadata(seqs):
    return (
        ("state_slots", tensor_type(DType.INT32, (seqs,))),
        ("query_start_loc", tensor_type(DType.INT32, (seqs + 1,))),
    )


def field_shape(fields, name, dtype, rank):
    field = fields.get(name)
    if not isinstance(field, TensorType) or field.dtype != dtype or field.rank != rank:
        raise IRSchemaError(f"Invalid ragged state field {name!r}.")
    return field.shape


def paged_axes(fields):
    tokens, = field_shape(fields, "slot_mapping", DType.INT64, 1)
    seqs, = field_shape(fields, "seq_lens", DType.INT32, 1)
    _, pages = field_shape(fields, "block_table", DType.INT32, 2)
    if not pages.is_fixed:
        raise IRSchemaError("Ragged page-table rows must have fixed width.")
    return dict(max_batched_tokens=tokens.maximum, max_num_seqs=seqs.maximum,
                max_blocks_per_seq=pages.fixed_value, tokens=tokens, num_seqs=seqs)
