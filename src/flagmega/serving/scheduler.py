# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compact decode-first scheduling over physical KV pages."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter

from .block_manager import PagedKVBlockManager, RecurrentStateSlotManager
from .sampling import SamplingConfig


@dataclass
class SequenceRequest:
    request_id: str
    prompt_tokens: tuple[int, ...]
    max_new_tokens: int
    eos_token_ids: frozenset[int] = frozenset()
    ignore_eos: bool = False
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    on_token: Callable[[int], None] | None = None
    submitted_at: float = field(default_factory=perf_counter)
    generated_tokens: list[int] = field(default_factory=list, init=False)
    num_computed_tokens: int = field(default=0, init=False)
    cached_tokens: int = field(default=0, init=False)
    block_table: list[int] = field(default_factory=list, init=False)
    state_slot: int | None = field(default=None, init=False)
    first_token_at: float | None = field(default=None, init=False)
    last_token_at: float | None = field(default=None, init=False)
    intervals: list[float] = field(default_factory=list, init=False)
    prefill_ms: float = field(default=0.0, init=False)
    finish_reason: str | None = field(default=None, init=False)


@dataclass(frozen=True)
class BatchStepPlan:
    request_ids: tuple[str, ...]
    input_ids: tuple[int, ...]
    positions: tuple[int, ...]
    logits_indices: tuple[int, ...]
    logit_requests: tuple[str | None, ...]
    query_start_loc: tuple[int, ...]
    seq_lens: tuple[int, ...]
    slot_mapping: tuple[int, ...]
    block_table: tuple[tuple[int, ...], ...]
    state_slots: tuple[int, ...] | None
    new_state_slots: tuple[int, ...]


class ContinuousBatchScheduler:
    """Schedule exact token, sequence and logits extents independently."""

    def __init__(self, pages: PagedKVBlockManager, *, max_batched_tokens: int, max_num_seqs: int,
                 max_blocks_per_seq: int, max_logits_rows: int | None = None,
                 state_slots: RecurrentStateSlotManager | None = None):
        max_logits_rows = max_num_seqs if max_logits_rows is None else max_logits_rows
        limits = (max_batched_tokens, max_num_seqs, max_blocks_per_seq, max_logits_rows)
        if any(type(value) is not int or value < 1 for value in limits):
            raise ValueError("Batch and sequence limits must be positive integers")
        self.pages = pages
        self.max_batched_tokens = max_batched_tokens
        self.max_num_seqs = max_num_seqs
        self.max_blocks_per_seq = max_blocks_per_seq
        self.max_logits_rows = max_logits_rows
        self.state_slots = state_slots
        self.waiting = deque()
        self.running = {}
        self._requests = {}
        self._reserved_blocks = 0
        self._pending = None

    def _needed_blocks(self, tokens):
        return (tokens + self.pages.block_size - 1) // self.pages.block_size

    def _reservation(self, request):
        # The final sampled token never needs to be written to the page pool.
        return self._needed_blocks(len(request.prompt_tokens) + request.max_new_tokens - 1)

    def submit(self, request: SequenceRequest) -> None:
        if request.request_id in self._requests:
            raise ValueError("Request ID is already active")
        if not request.prompt_tokens or type(request.max_new_tokens) is not int or request.max_new_tokens < 1:
            raise ValueError("A request needs a nonempty prompt and a positive output limit")
        if self._reservation(request) > min(self.max_blocks_per_seq, self.pages.total_blocks):
            raise ValueError("Prompt plus requested output exceeds the KV capacity")
        self.waiting.append(request)
        self._requests[request.request_id] = request

    def _admit(self, request):
        reservation = self._reservation(request)
        # Reserve privately in the worst case, then allocate actual pages as
        # needed. Every admitted request can finish even if the pool fills.
        if self._reserved_blocks + reservation > self.pages.total_blocks:
            return False
        if self.state_slots is not None:
            slot = self.state_slots.allocate_slot(request.request_id)
            if slot is None:
                return False
            request.state_slot = slot
        else:
            request.cached_tokens = self.pages.reuse_prefix(request.request_id, request.prompt_tokens)
            request.num_computed_tokens = request.cached_tokens
            request.block_table = self.pages.block_table(request.request_id)
        self._reserved_blocks += reservation
        self.running[request.request_id] = self.waiting.popleft()
        return True

    def schedule_step(self) -> BatchStepPlan | None:
        if self._pending is not None:
            raise RuntimeError("Complete the scheduled step before scheduling again")
        entries = []
        token_budget = self.max_batched_tokens
        logit_budget = self.max_logits_rows
        for request in self.running.values():
            if len(entries) == self.max_num_seqs or not token_budget or not logit_budget:
                break
            if request.generated_tokens:
                entries.append((request, (request.generated_tokens[-1],), True, False))
                token_budget -= 1
                logit_budget -= 1

        prefilling = iter(tuple(request for request in self.running.values() if not request.generated_tokens))
        while token_budget and len(entries) < self.max_num_seqs:
            request = next(prefilling, None)
            new = request is None
            if new:
                if not self.waiting or len(self.running) >= self.max_num_seqs:
                    break
                request = self.waiting[0]
                if not logit_budget and len(request.prompt_tokens) == 1:
                    break
                if not self._admit(request):
                    break
            start = request.num_computed_tokens
            end = min(start + token_budget, len(request.prompt_tokens))
            if not logit_budget:
                end = min(end, len(request.prompt_tokens) - 1)
            if end == start:
                continue
            emit = end == len(request.prompt_tokens)
            entries.append((request, request.prompt_tokens[start:end], emit, new))
            token_budget -= end - start
            logit_budget -= emit

        if entries:
            self._pending = self._pack(entries)
        return self._pending

    def _pack(self, entries):
        request_ids, ids, positions, indices, emitters = [], [], [], [], []
        starts, lengths, mapping, tables, slots, new_slots = [0], [], [], [], [], []
        for request, tokens, emit, new in entries:
            request_id = request.request_id
            start = request.num_computed_tokens
            end = start + len(tokens)
            pages = self.pages.allocate_pages(request_id, self._needed_blocks(end) - len(request.block_table))
            if pages is None:
                raise RuntimeError("Reserved KV pages are unavailable")
            request.block_table.extend(pages)
            request_ids.append(request_id)
            ids.extend(tokens)
            starts.append(len(ids))
            lengths.append(end)
            if emit:
                indices.append(len(ids) - 1)
                emitters.append(request_id)
            for position in range(start, end):
                block, offset = divmod(position, self.pages.block_size)
                positions.append(position)
                mapping.append(request.block_table[block] * self.pages.block_size + offset)
            tables.append(tuple(request.block_table) + (-1,) * (self.max_blocks_per_seq - len(request.block_table)))
            if request.state_slot is not None:
                slots.append(request.state_slot)
                if new:
                    new_slots.append(request.state_slot)

        if not indices:
            indices.append(len(ids) - 1)
            emitters.append(None)
        return BatchStepPlan(tuple(request_ids), tuple(ids), tuple(positions), tuple(indices), tuple(emitters),
                             tuple(starts), tuple(lengths), tuple(mapping), tuple(tables),
                             tuple(slots) if self.state_slots is not None else None, tuple(new_slots))

    def complete_step(self, plan: BatchStepPlan, tokens: dict[str, int]) -> list[SequenceRequest]:
        if plan is not self._pending:
            raise ValueError("Step does not match the pending batch")
        if tokens.keys() != {request for request in plan.logit_requests if request is not None}:
            raise ValueError("Supply one sampled token per emitting request")
        finished = []
        for request_id, length in zip(plan.request_ids, plan.seq_lens, strict=True):
            request = self.running[request_id]
            size = self.pages.block_size
            new_full_page = length // size > request.num_computed_tokens // size
            request.num_computed_tokens = length
            if self.state_slots is None and new_full_page:
                # Include prior generated tokens that have now been consumed.
                computed = request.prompt_tokens + tuple(request.generated_tokens)
                self.pages.cache_prefix(request_id, computed[:length])
            if request_id not in tokens:
                continue
            token = tokens[request_id]
            request.generated_tokens.append(token)
            if not request.ignore_eos and token in request.eos_token_ids:
                request.finish_reason = "eos"
            elif len(request.generated_tokens) == request.max_new_tokens:
                request.finish_reason = "length"
            if request.finish_reason is not None:
                self._release(request)
                finished.append(request)
        self._pending = None
        return finished

    def _release(self, request):
        request_id = request.request_id
        del self.running[request_id]
        del self._requests[request_id]
        self._reserved_blocks -= self._reservation(request)
        self.pages.free_pages(request_id)
        request.block_table.clear()
        if self.state_slots is not None:
            self.state_slots.free_slot(request_id)
            request.state_slot = None

    def reset(self) -> None:
        for request in tuple(self.running.values()):
            self._release(request)
        self.waiting.clear()
        self._requests.clear()
        self._pending = None
        self.pages.clear_prefix_cache()
