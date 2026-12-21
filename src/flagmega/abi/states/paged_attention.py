# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical paged attention pools with legacy and ragged scheduler metadata.

Both contracts use the packed nncase KV page layout. In legacy mode the first
slot is a logical chunk position and a final update can advance its cursor.
Ragged mode binds a physical slot per token and host-owned sequence lengths.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from flagmega.abi.states.ragged import validate_paged_batch
from flagmega.errors import EvaluationError
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig as PagedAttentionStateConfig
from flagmega.ir.schemas.states.paged_attention import (
    paged_attention_state_config_from_type as paged_attention_state_config_from_type,
)


def _scalar_int(value) -> int:
    result = value.item() if hasattr(value, "item") else value
    if isinstance(result, bool) or not isinstance(result, int):
        raise EvaluationError(f"Paged attention layer_id must evaluate to int32, got {result!r}.")
    return int(result)


def _scalar_bool(value) -> bool:
    result = value.item() if hasattr(value, "item") else value
    if not isinstance(result, bool):
        raise EvaluationError(
            f"Paged attention advance_sequence must evaluate to bool, got {result!r}."
        )
    return result


@dataclass
class PagedAttentionState:
    kv_caches: Any
    query_start_loc: Any
    seq_lens: Any
    slot_mapping: Any
    block_table: Any
    config: PagedAttentionStateConfig

    def bind_batch(self, *, query_start_loc, seq_lens, slot_mapping, block_table) -> PagedAttentionState:
        """Bind compact scheduler tensors to the existing physical pool."""
        if not self.config.is_ragged:
            raise EvaluationError("Binding paged batches requires a ragged state configuration.")
        state = replace(self, query_start_loc=query_start_loc, seq_lens=seq_lens,
                        slot_mapping=slot_mapping, block_table=block_table)
        state.validate()
        return state

    def tensor_fields(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name, _ in self.config.ref_type.fields}

    def clone(self) -> PagedAttentionState:
        return replace(self, **{name: tensor.clone() if tensor is not None else None
                                for name, tensor in self.tensor_fields().items()})

    @property
    def sequence_length(self) -> int:
        return int(self.seq_lens[0].item())

    def validate(self, *, dynamic_values: bool = True) -> None:
        torch = _torch()
        dtype = getattr(torch, self.config.cache_dtype.value)
        expected = self.config.storage_shape
        shape = tuple(self.kv_caches.shape)
        elastic_ok = (
            not self.config.is_ragged
            and len(shape) == len(expected)
            and 1 <= shape[0] <= expected[0]
            and shape[1:] == expected[1:]
        )
        if not elastic_ok and shape != expected or self.kv_caches.dtype != dtype:
            raise EvaluationError(
                f"Packed KV cache must be {self.config.cache_dtype.value}{expected}, got "
                f"{self.kv_caches.dtype}{shape}.")
        if self.config.is_ragged:
            if not self.kv_caches.is_contiguous():
                raise EvaluationError("Ragged KV pool must be contiguous.")
            validate_paged_batch(self, self.kv_caches, dynamic_values=dynamic_values)
            return
        contracts = (
            ("query_start_loc", self.query_start_loc, (2,), torch.int32),
            ("seq_lens", self.seq_lens, (1,), torch.int32),
            ("slot_mapping", self.slot_mapping, (1,), torch.int64),
            ("block_table", self.block_table, (1, self.config.num_blocks), torch.int32),
        )
        for name, value, shape, dtype in contracts:
            if tuple(value.shape) != shape or value.dtype != dtype:
                raise EvaluationError(f"Paged-attention {name} must be {dtype}{shape}.")
        if not dynamic_values:
            return
        if self.sequence_length < 0 or self.sequence_length > self.config.max_sequence_length:
            raise EvaluationError("Paged-attention sequence length is outside cache capacity.")
        self._validate_page_table(self.sequence_length)

    def _validate_page_table(self, length: int) -> None:
        torch = _torch()
        table = self.block_table.flatten()
        active = (length + self.config.block_size - 1) // self.config.block_size
        physical_pages = int(self.kv_caches.shape[0])
        if active > physical_pages:
            raise EvaluationError("Paged-attention active logical pages exceed allocated physical storage.")
        if bool(((table[:active] < 0) | (table[:active] >= physical_pages)).any()):
            raise EvaluationError("Paged-attention physical page is outside allocated cache capacity.")
        if bool(((table < 0) | (table >= self.config.num_blocks)).any()):
            raise EvaluationError("Paged-attention physical page is outside cache capacity.")
        if torch.unique(table[:active]).numel() != active:
            raise EvaluationError("Paged-attention active logical pages must not alias physical storage.")

    def append(
        self,
        key,
        value,
        *,
        layer_id: int,
        advance_sequence: bool = True,
    ) -> int:
        key = self._slot_chunk(key)
        value = self._slot_chunk(value)
        if key.shape != value.shape:
            raise EvaluationError("Paged-attention K/V chunks must have matching shapes.")
        self.update(key, cache_kind="key", layer_id=layer_id)
        return self.update(value, cache_kind="value", layer_id=layer_id, advance_sequence=advance_sequence)

    def update(
        self,
        slots,
        *,
        cache_kind: str,
        layer_id: int,
        advance_sequence: bool = False,
    ) -> int:
        """Update a K or V chunk while preserving reference identity.

        Accept legacy [head, dim] slots or nonempty [seq, head, dim] chunks.
        Validate the entire destination before writing any token.
        """

        self.validate()
        self._validate_layer(layer_id)
        if cache_kind not in {"key", "value"}:
            raise EvaluationError("Paged-attention cache kind must be key or value.")
        slots = self._slot_chunk(slots)
        tokens = slots.shape[0]
        if self.config.is_ragged:
            if tokens != self.slot_mapping.numel():
                raise EvaluationError("Ragged KV update must have one row per slot_mapping entry.")
            live = self.slot_mapping >= 0
            physical = self.slot_mapping[live]
            block, offset = physical // self.config.block_size, physical % self.config.block_size
            kind = 0 if cache_kind == "key" else 1
            target = self.kv_caches[block, layer_id, kind, offset]
            self.kv_caches[block, layer_id, kind, offset] = slots[live].reshape(target.shape).to(target.dtype)
            return 0
        position = self.sequence_length
        if position + tokens > self.config.max_sequence_length:
            raise EvaluationError("Paged-attention cache capacity is exhausted.")
        self._validate_page_table(position + tokens)
        packed_shape = (
            self.config.num_kv_heads,
            self.config.head_dim // self.config.lanes,
            self.config.lanes,
        )
        cache_index = 0 if cache_kind == "key" else 1
        for row in range(tokens):
            block, offset = divmod(position + row, self.config.block_size)
            physical_block = int(self.block_table[0, block].item())
            self.kv_caches[physical_block, layer_id, cache_index, offset].copy_(slots[row].reshape(packed_shape))
        self.slot_mapping[0] = position
        self.query_start_loc[0] = 0
        self.query_start_loc[1] = tokens
        if advance_sequence:
            self.seq_lens[0] = position + tokens
        return position

    def _slot_chunk(self, slots):
        expected = (self.config.num_kv_heads, self.config.head_dim)
        if tuple(slots.shape) == expected:
            return slots.unsqueeze(0)
        if slots.ndim != 3 or slots.shape[0] <= 0 or tuple(slots.shape[1:]) != expected:
            raise EvaluationError(
                f"Paged-attention slots must have shape {expected} or nonempty [seq, {expected[0]}, {expected[1]}].")
        return slots

    def gather(self, *, layer_id: int, length: int | None = None, sequence: int = 0):
        self.validate()
        self._validate_layer(layer_id)
        if self.config.is_ragged:
            if not 0 <= sequence < self.seq_lens.numel():
                raise EvaluationError("Ragged KV gather sequence is outside the active batch.")
            total = int(self.seq_lens[sequence].item())
            length = total if length is None else length
            if type(length) is not int or not 0 <= length <= total:
                raise EvaluationError("Ragged KV gather length is outside the sequence context.")
            torch = _torch()
            positions = torch.arange(length, device=self.kv_caches.device)
            pages = self.block_table[sequence, positions // self.config.block_size].long()
            offsets = positions % self.config.block_size
            gathered = self.kv_caches[pages, layer_id, :, offsets]
            gathered = gathered.reshape(length, 2, self.config.num_kv_heads, self.config.head_dim)
            return gathered[:, 0], gathered[:, 1]
        if length is None:
            length = self.sequence_length
        if isinstance(length, bool) or not isinstance(length, int):
            raise EvaluationError("Paged-attention gather length must be an integer.")
        if length < 0 or length > self.config.max_sequence_length:
            raise EvaluationError("Paged-attention gather length is outside cache capacity.")
        self._validate_page_table(length)
        keys = []
        values = []
        for position in range(length):
            block, offset = divmod(position, self.config.block_size)
            physical_block = int(self.block_table[0, block].item())
            keys.append(self.kv_caches[physical_block, layer_id, 0, offset].reshape(
                self.config.num_kv_heads, self.config.head_dim))
            values.append(self.kv_caches[physical_block, layer_id, 1, offset].reshape(
                self.config.num_kv_heads, self.config.head_dim))
        torch = _torch()
        if not keys:
            empty = torch.empty(
                (0, self.config.num_kv_heads, self.config.head_dim),
                dtype=self.kv_caches.dtype,
                device=self.kv_caches.device,
            )
            return empty, empty.clone()
        return torch.stack(keys), torch.stack(values)

    def _validate_layer(self, layer_id: int) -> None:
        if isinstance(layer_id, bool) or layer_id < 0 or layer_id >= self.config.num_layers:
            raise EvaluationError(f"Paged-attention layer id {layer_id!r} is out of range.")


def create_paged_attention_state(
    config: PagedAttentionStateConfig,
    *,
    device: str = "cpu",
    initial_blocks: int | None = None,
) -> PagedAttentionState:
    torch = _torch()
    blocks = config.num_blocks if initial_blocks is None else min(int(initial_blocks), config.num_blocks)
    if blocks <= 0:
        raise EvaluationError("Paged-attention initial_blocks must be positive.")
    shape = (blocks, *config.storage_shape[1:])
    pool = torch.zeros(shape, dtype=getattr(torch, config.cache_dtype.value), device=device)
    if config.is_ragged:
        return PagedAttentionState(pool, None, None, None, None, config)
    state = PagedAttentionState(
        pool,
        torch.tensor([0, 1], dtype=torch.int32, device=device),
        torch.zeros((1,), dtype=torch.int32, device=device),
        torch.zeros((1,), dtype=torch.int64, device=device),
        torch.arange(config.num_blocks, dtype=torch.int32, device=device).reshape(1, -1),
        config,
    )
    state.validate()
    return state


def _torch():
    try:
        import torch
    except ImportError as error:
        raise EvaluationError("Paged-attention state requires PyTorch.") from error
    return torch
