# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Persistent cache for GLM DSA indexer keys and gate scores."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from flagmega.abi.states.ragged import validate_paged_batch
from flagmega.errors import EvaluationError
from flagmega.ir.schemas.states.dsa_indexer import DsaIndexerStateConfig as DsaIndexerStateConfig


@dataclass
class DsaIndexerState:
    packed_states: Any
    seq_lens: Any
    config: DsaIndexerStateConfig

    query_start_loc: Any = None
    slot_mapping: Any = None
    block_table: Any = None

    @property
    def indexer_cache_pool(self):
        return self.packed_states

    def bind_batch(self, *, query_start_loc, seq_lens, slot_mapping, block_table):
        if not self.config.paged:
            raise EvaluationError("Binding DSA batches requires a paged state configuration.")
        state = replace(self, query_start_loc=query_start_loc, seq_lens=seq_lens,
                        slot_mapping=slot_mapping, block_table=block_table)
        state.validate()
        return state

    def tensor_fields(self):
        return {name: getattr(self, name) for name, _ in self.config.ref_type.fields}

    def clone(self):
        return replace(self, packed_states=self.packed_states.clone(), **{
            name: tensor.clone() if tensor is not None else None
            for name, tensor in self.tensor_fields().items() if name not in {"packed_states", "indexer_cache_pool"}
        })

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
        expected = self.config.storage_shape
        if tuple(self.packed_states.shape) != expected or self.packed_states.dtype != torch.bfloat16:
            raise EvaluationError(f"DSA packed state must be BF16{expected}.")
        if self.config.paged:
            if not self.packed_states.is_contiguous():
                raise EvaluationError("Ragged DSA pool must be contiguous.")
            validate_paged_batch(self, self.packed_states, dynamic_values=dynamic_values)
            return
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
        if self.config.paged:
            if tokens != self.slot_mapping.numel():
                raise EvaluationError("Ragged DSA update must have one row per slot_mapping entry.")
            live = self.slot_mapping >= 0
            slots = self.slot_mapping[live]
            self.packed_states[slots // self.config.block_size, index, slots % self.config.block_size] = (
                value[live].to(dtype=self.packed_states.dtype))
            return 0
        begin = self.sequence_length
        if begin + tokens > self.config.max_sequence_length:
            raise EvaluationError("DSA indexer cache capacity is exhausted.")
        self.packed_states[index, begin:begin + tokens].copy_(value.to(dtype=self.packed_states.dtype))
        if advance_sequence:
            self.seq_lens[0] = begin + tokens
        return begin

    def history(self, *, layer_id, length=None, sequence=0):
        self.validate()
        if self.config.paged:
            import torch

            if not 0 <= sequence < self.seq_lens.numel():
                raise EvaluationError("Ragged DSA history sequence is outside the active batch.")
            total = int(self.seq_lens[sequence].item())
            length = total if length is None else length
            if type(length) is not int or not 0 <= length <= total:
                raise EvaluationError("Ragged DSA history length is outside the sequence context.")
            positions = torch.arange(length, device=self.packed_states.device)
            blocks = self.block_table[sequence, positions // self.config.block_size].long()
            return self.packed_states[blocks, self._index(layer_id), positions % self.config.block_size]
        if length is None:
            length = self.sequence_length
        if length < 0 or length > self.config.max_sequence_length:
            raise EvaluationError("DSA history length is outside cache capacity.")
        return self.packed_states[self._index(layer_id), :length]


def create_dsa_indexer_state(config: DsaIndexerStateConfig, *, device="cpu"):
    import torch
    state = DsaIndexerState(
        torch.zeros(config.storage_shape, dtype=torch.bfloat16, device=device),
        None if config.paged else torch.zeros((1,), dtype=torch.int32, device=device), config)
    if not config.paged:
        state.validate()
    return state
