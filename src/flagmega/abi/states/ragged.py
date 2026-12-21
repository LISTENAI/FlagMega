# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validation for compact, host-owned scheduler metadata."""

from flagmega.errors import EvaluationError


def require_tensor(tensor, *, shape, dtype, device, name):
    import torch

    if (not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape
            or tensor.dtype != dtype or tensor.device != device or not tensor.is_contiguous()):
        raise EvaluationError(f"Ragged {name} requires contiguous {dtype}{shape} on {device}.")


def active_extent(value, axis, name):
    if not hasattr(value, "shape") or value.ndim != 1:
        raise EvaluationError(f"Ragged {name} requires a rank-one scheduler tensor.")
    count = value.shape[0]
    if not axis.minimum <= count <= axis.maximum:
        raise EvaluationError(f"Ragged {name} extent {count} is outside [{axis.minimum}, {axis.maximum}].")
    return count


def query_ranges(query_start_loc, sequences, tokens=None):
    starts = query_start_loc.tolist()
    if (starts[0] != 0 or len(starts) != sequences + 1
            or any(a >= b for a, b in zip(starts[:-1], starts[1:], strict=True))
            or (tokens is not None and starts[-1] != tokens)):
        raise EvaluationError("Ragged query offsets must start at zero, increase, and cover the token batch.")
    return tuple(zip(starts[:-1], starts[1:], strict=True))


def validate_paged_batch(state, pool, *, dynamic_values=True):
    import torch

    config = state.config
    seqs = active_extent(state.seq_lens, config.num_seqs, "seq_lens")
    tokens = active_extent(state.slot_mapping, config.tokens, "slot_mapping")
    for name, shape, dtype in (
        ("query_start_loc", (seqs + 1,), torch.int32),
        ("seq_lens", (seqs,), torch.int32),
        ("slot_mapping", (tokens,), torch.int64),
        ("block_table", (seqs, config.max_blocks_per_seq), torch.int32),
    ):
        require_tensor(getattr(state, name), shape=shape, dtype=dtype, device=pool.device, name=name)
    if dynamic_values:
        ranges = query_ranges(state.query_start_loc, seqs, tokens)
        rows = zip(ranges, state.seq_lens.tolist(), state.block_table.tolist(), strict=True)
        for (begin, end), length, pages in rows:
            if not end - begin <= length <= config.max_sequence_length:
                raise EvaluationError("Ragged sequence length must cover the query and fit the page-table capacity.")
            count = (length + config.block_size - 1) // config.block_size
            active = pages[:count]
            if len(set(active)) != count or any(not 0 <= page < config.num_blocks for page in active):
                raise EvaluationError("Ragged active pages must be distinct and within the physical pool.")
        writes = [slot for slot in state.slot_mapping.tolist() if slot >= 0]
        if len(set(writes)) != len(writes) or any(slot >= config.num_blocks * config.block_size for slot in writes):
            raise EvaluationError("Ragged write slots must be distinct and within the physical pool.")


def validate_slot_batch(state, pool, *, dynamic_values=True):
    import torch

    config = state.config
    seqs = active_extent(state.state_slots, config.num_seqs, "state_slots")
    require_tensor(state.state_slots, shape=(seqs,), dtype=torch.int32, device=pool.device, name="state_slots")
    require_tensor(state.query_start_loc, shape=(seqs + 1,), dtype=torch.int32,
                   device=pool.device, name="query_start_loc")
    if dynamic_values:
        slots = state.state_slots.tolist()
        if len(set(slots)) != seqs or any(not 0 <= slot < config.max_state_slots for slot in slots):
            raise EvaluationError("Ragged state slots must be distinct and within the state pool.")
        query_ranges(state.query_start_loc, seqs)
