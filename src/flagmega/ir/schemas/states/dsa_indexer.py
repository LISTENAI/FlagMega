# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Persistent cache for GLM DSA indexer keys and gate scores."""

from __future__ import annotations

from dataclasses import dataclass

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import RefType, tensor_type
from flagmega.ir.schemas.states.ragged import batch_axis, field_shape, paged_axes, paged_metadata
from flagmega.ir.types import DType
from flagmega.ir.types.dim_expr import Dimension


@dataclass(frozen=True)
class DsaIndexerStateConfig:
    """Physical ABI for one packed indexer cache per full DSA layer."""

    layer_ids: tuple[int, ...]
    max_sequence_length: int
    index_head_dim: int
    output_width: int

    paged: bool = False
    num_blocks: int | None = None
    block_size: int | None = None
    max_batched_tokens: int | None = None
    max_num_seqs: int | None = None
    max_blocks_per_seq: int | None = None
    tokens: Dimension | None = None
    num_seqs: Dimension | None = None

    def __post_init__(self):
        if (not self.layer_ids or len(set(self.layer_ids)) != len(self.layer_ids)
                or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in self.layer_ids)):
            raise IRSchemaError("DSA indexer state requires unique non-negative layer ids.")
        values = (self.max_sequence_length, self.index_head_dim, self.output_width)
        if any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in values):
            raise IRSchemaError("DSA indexer state dimensions must be positive integers.")

        if self.paged:
            pages = self.num_blocks if self.max_blocks_per_seq is None else self.max_blocks_per_seq
            if (any(type(value) is not int or value < 1 for value in (self.num_blocks, self.block_size, pages))
                    or pages > self.num_blocks or self.max_sequence_length > pages * self.block_size):
                raise IRSchemaError("DSA paged state has incompatible pool and context capacities.")
            object.__setattr__(self, "max_blocks_per_seq", pages)
            object.__setattr__(self, "tokens", batch_axis("tokens", self.max_batched_tokens, self.tokens))
            object.__setattr__(self, "num_seqs", batch_axis("num_seqs", self.max_num_seqs, self.num_seqs))
        elif any(value is not None for value in (
            self.num_blocks, self.block_size, self.max_batched_tokens, self.max_num_seqs,
            self.max_blocks_per_seq, self.tokens, self.num_seqs,
        )):
            raise IRSchemaError("DSA paged state options require paged=True.")

    @property
    def packed_shape(self):
        return (self.max_sequence_length, 2 * self.index_head_dim + 1)

    @property
    def storage_shape(self):
        if self.paged:
            return (self.num_blocks, len(self.layer_ids), self.block_size, self.packed_shape[-1])
        return (len(self.layer_ids), *self.packed_shape)

    @property
    def ref_type(self):
        if self.paged:
            return RefType("dsa_indexer_state", (
                ("indexer_cache_pool", tensor_type(DType.BFLOAT16, self.storage_shape)),
                *paged_metadata(self.tokens, self.num_seqs, self.max_blocks_per_seq),
            ), (("layer_ids", self.layer_ids), ("context", (self.max_sequence_length, self.output_width))))
        return RefType("dsa_indexer_state", (
            ("packed_states", tensor_type(DType.BFLOAT16,
                                            (len(self.layer_ids), *self.packed_shape))),
            ("seq_lens", tensor_type(DType.INT32, (1,))),
        ))


def dsa_indexer_state_config_from_type(value_type, *, layer_ids=None, output_width=None) -> DsaIndexerStateConfig:
    if not isinstance(value_type, RefType) or value_type.name != "dsa_indexer_state":
        raise IRSchemaError("Expected a configured DSA indexer reference.")
    fields = dict(value_type.fields)
    if "indexer_cache_pool" in fields:
        shape = field_shape(fields, "indexer_cache_pool", DType.BFLOAT16, 4)
        if any(not axis.is_fixed for axis in shape):
            raise IRSchemaError("DSA indexer cache pool must be static.")
        blocks, _, block_size, width = (axis.fixed_value for axis in shape)
        parameters = dict(value_type.parameters)
        context, output_width = parameters.get("context", (None, None))
        config = DsaIndexerStateConfig(parameters.get("layer_ids", ()), context, (width - 1) // 2, output_width,
                                       paged=True, num_blocks=blocks, block_size=block_size, **paged_axes(fields))
    else:
        layers, context, width = field_shape(fields, "packed_states", DType.BFLOAT16, 3)
        if any(not axis.is_fixed for axis in (layers, context, width)):
            raise IRSchemaError("Legacy DSA indexer cache must be static.")
        config = DsaIndexerStateConfig(tuple(layer_ids or ()), context.fixed_value,
                                       (width.fixed_value - 1) // 2, output_width)
    if config.ref_type != value_type:
        raise IRSchemaError("DSA indexer reference fields do not match its encoded configuration.")
    return config
