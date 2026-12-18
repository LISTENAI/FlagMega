# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Persistent cache for GLM DSA indexer keys and gate scores."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from flagmega.errors import EvaluationError
from flagmega.ir.schemas.states.dsa_indexer import DsaIndexerStateConfig as DsaIndexerStateConfig


@dataclass
class DsaIndexerState:
    packed_states: Any
    seq_lens: Any
    config: DsaIndexerStateConfig

    def clone(self):
        return DsaIndexerState(self.packed_states.clone(), self.seq_lens.clone(), self.config)

    @property
    def sequence_length(self):
        return int(self.seq_lens[0].item())

    def _index(self, layer_id):
        try:
            return self.config.layer_ids.index(int(layer_id))
        except (ValueError, TypeError) as error:
            raise EvaluationError(f"DSA layer id {layer_id!r} is not in the state contract.") from error

    def validate(self, *, dynamic_values: bool = True):
        import torch
        expected = (len(self.config.layer_ids), *self.config.packed_shape)
        if tuple(self.packed_states.shape) != expected or self.packed_states.dtype != torch.bfloat16:
            raise EvaluationError(f"DSA packed state must be BF16{expected}.")
        if tuple(self.seq_lens.shape) != (1,) or self.seq_lens.dtype != torch.int32:
            raise EvaluationError("DSA seq_lens must be int32[1].")
        if dynamic_values and not 0 <= self.sequence_length <= self.config.max_sequence_length:
            raise EvaluationError("DSA sequence length is outside cache capacity.")

    def append(self, value, *, layer_id, advance_sequence=False):
        self.validate()
        index = self._index(layer_id)
        if value.ndim != 2 or tuple(value.shape[1:]) != (2 * self.config.index_head_dim + 1,):
            raise EvaluationError("DSA packed updates must be [tokens, 2*index_head_dim+1].")
        tokens = int(value.shape[0])
        begin = self.sequence_length
        if begin + tokens > self.config.max_sequence_length:
            raise EvaluationError("DSA indexer cache capacity is exhausted.")
        self.packed_states[index, begin:begin + tokens].copy_(value.to(dtype=self.packed_states.dtype))
        if advance_sequence:
            self.seq_lens[0] = begin + tokens
        return begin

    def history(self, *, layer_id, length=None):
        self.validate()
        if length is None:
            length = self.sequence_length
        if length < 0 or length > self.config.max_sequence_length:
            raise EvaluationError("DSA history length is outside cache capacity.")
        return self.packed_states[self._index(layer_id), :length]


def create_dsa_indexer_state(config: DsaIndexerStateConfig, *, device="cpu"):
    import torch
    state = DsaIndexerState(
        torch.zeros((len(config.layer_ids), *config.packed_shape), dtype=torch.bfloat16, device=device),
        torch.zeros((1,), dtype=torch.int32, device=device), config)
    state.validate()
    return state
