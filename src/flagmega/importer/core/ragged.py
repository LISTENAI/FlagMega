# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared dimensions and default interval declarations for Ragged imports."""

from __future__ import annotations

from dataclasses import dataclass

from flagmega.errors import ImporterError
from flagmega.ir import DimVar
from flagmega.ir.schemas.shape_bucket import DECLARATION_SCHEMA_V2, parse_shape_bucket


@dataclass(frozen=True)
class RaggedBatch:
    max_batched_tokens: int = 2048
    max_num_seqs: int = 64

    def __post_init__(self):
        if any(type(value) is not int or value < 1 for value in (self.max_batched_tokens, self.max_num_seqs)):
            raise ImporterError("Ragged batch bounds must be positive integers.")

    @property
    def tokens(self):
        return DimVar("tokens", 1, self.max_batched_tokens)

    @property
    def logits_rows(self):
        return DimVar("logits_rows", 1, self.max_num_seqs)

    @property
    def paged_options(self):
        return {"max_batched_tokens": self.max_batched_tokens, "max_num_seqs": self.max_num_seqs}

    @property
    def recurrent_options(self):
        return {"max_state_slots": self.max_num_seqs, "max_num_seqs": self.max_num_seqs}

    def declaration(self, *, logits=True, sequences=True, token_axis="tokens", ranges=None):
        maximum = self.max_batched_tokens
        variables = {token_axis: {"min": 1, "max": maximum}}
        other_axes = (
            *(("logits_rows",) if logits else ()),
            *(("num_seqs",) if sequences else ()),
        )
        variables.update({axis: {"min": 1, "max": self.max_num_seqs} for axis in other_axes})
        if ranges is None:
            ranges = [(name, low, min(high, maximum)) for name, low, high in
                      (("decode", 1, 1), ("small", 2, 16), ("medium", 17, 64), ("large", 65, maximum))
                      if low <= maximum]
        buckets = []
        for name, low, high in ranges:
            if high > maximum:
                raise ImporterError(f"Bucket {name!r} exceeds the token bound {maximum}.")
            buckets.append({
                "id": name,
                "ranges": {token_axis: (low, high), **{
                    axis: (1, min(high, self.max_num_seqs)) for axis in other_axes
                }},
                **({"execution_mode": "cuda_graph"} if low == high == 1 else {}),
            })
        return parse_shape_bucket({
            "schema": DECLARATION_SCHEMA_V2, "enable": True, "variables": variables, "buckets": buckets,
        })


DEFAULT_RAGGED_BATCH = RaggedBatch()


def default_llm_shape_bucket(max_batched_tokens: int, max_num_seqs: int):
    return RaggedBatch(max_batched_tokens, max_num_seqs).declaration()
