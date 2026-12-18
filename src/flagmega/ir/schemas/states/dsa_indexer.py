# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Persistent cache for GLM DSA indexer keys and gate scores."""

from __future__ import annotations

from dataclasses import dataclass

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import RefType, tensor_type
from flagmega.ir.types import DType


@dataclass(frozen=True)
class DsaIndexerStateConfig:
    """Physical ABI for one packed indexer cache per full DSA layer."""

    layer_ids: tuple[int, ...]
    max_sequence_length: int
    index_head_dim: int
    output_width: int

    def __post_init__(self):
        if (not self.layer_ids or len(set(self.layer_ids)) != len(self.layer_ids)
                or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in self.layer_ids)):
            raise IRSchemaError("DSA indexer state requires unique non-negative layer ids.")
        values = (self.max_sequence_length, self.index_head_dim, self.output_width)
        if any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in values):
            raise IRSchemaError("DSA indexer state dimensions must be positive integers.")

    @property
    def packed_shape(self):
        return (self.max_sequence_length, 2 * self.index_head_dim + 1)

    @property
    def ref_type(self):
        return RefType("dsa_indexer_state", (
            ("packed_states", tensor_type(DType.BFLOAT16,
                                            (len(self.layer_ids), *self.packed_shape))),
            ("seq_lens", tensor_type(DType.INT32, (1,))),
        ))
