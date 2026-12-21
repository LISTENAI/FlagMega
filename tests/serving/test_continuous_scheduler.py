# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega.serving import ContinuousBatchScheduler, PagedKVBlockManager, RecurrentStateSlotManager
from flagmega.serving.scheduler import SequenceRequest


def test_page_pool_and_prefix_cache():
    pages = PagedKVBlockManager(num_blocks=3, block_size=2)
    first = pages.allocate_pages("first", 2)
    assert first == [0, 1]
    pages.cache_prefix("first", (1, 2, 3, 4))
    assert pages.reuse_prefix("second", (1, 2, 3, 4)) == 2
    assert pages.reuse_prefix("third", (1, 2, 5)) == 2
    assert pages.prefix_cache_hits == 2
    assert pages.block_table("second") == pages.block_table("third") == [0]
    assert pages.allocate_pages("exhausted", 2) is None
    assert pages.block_table("exhausted") == []
    assert pages.num_free_blocks == 1
    pages.free_pages("first")
    assert pages.allocate_pages("other", 2) == [2, 1]
    assert pages.num_cached_blocks == 1
    pages.free_pages("second")
    assert pages.allocate_pages("blocked", 1) is None
    pages.free_pages("third")
    assert pages.num_free_blocks + pages.num_cached_blocks == 1
    assert pages.allocate_pages("other", 1) == [0]
    pages.free_pages("other")
    assert pages.num_free_blocks == pages.total_blocks == 3


def test_prefix_eviction_uses_recency_and_block_history():
    pages = PagedKVBlockManager(num_blocks=3, block_size=2)
    for request, tokens in (("a", (1, 2)), ("b", (9, 2, 3, 4))):
        assert pages.allocate_pages(request, len(tokens) // 2) is not None
        pages.cache_prefix(request, tokens)
        pages.free_pages(request)
    assert pages.reuse_prefix("touch", (1, 2, 3, 4, 5)) == 2
    pages.free_pages("touch")
    assert pages.allocate_pages("allocate", 1) == [1]
    assert pages.reuse_prefix("miss", (9, 2, 3, 4, 5)) == 0
    pages.free_pages("allocate")
    pages.clear_prefix_cache()
    assert pages.num_free_blocks == pages.total_blocks
    assert pages.num_cached_blocks == 0


def test_recurrent_state_slots():
    slots = RecurrentStateSlotManager(max_state_slots=2)
    assert slots.allocate_slot("a") == slots.slot_of("a") == 0
    assert slots.allocate_slot("a") == 0
    assert slots.allocate_slot("b") == 1
    assert slots.allocate_slot("c") is None
    slots.free_slot("a")
    assert slots.slot_of("a") is None
    assert slots.allocate_slot("c") == 0
    slots.free_slot("b")
    slots.free_slot("c")
    assert slots.num_free_slots == 2


def test_mixed_prefill_and_decode_compact_metadata():
    pages = PagedKVBlockManager(num_blocks=8, block_size=2)
    scheduler = ContinuousBatchScheduler(pages, max_batched_tokens=4, max_num_seqs=2, max_blocks_per_seq=4)
    short = SequenceRequest("short", (1, 2), 3, eos_token_ids=frozenset({9}))
    long = SequenceRequest("long", (3, 4, 5, 6, 7, 8), 1)
    scheduler.submit(short)
    scheduler.submit(long)

    step = scheduler.schedule_step()
    assert step.input_ids == (1, 2, 3, 4)
    assert step.positions == (0, 1, 0, 1)
    assert step.query_start_loc == (0, 2, 4)
    assert step.seq_lens == (2, 2)
    assert step.slot_mapping == (0, 1, 2, 3)
    assert step.block_table == ((0, -1, -1, -1), (1, -1, -1, -1))
    assert step.logits_indices == (1,)
    assert step.logit_requests == ("short",)
    assert step.state_slots is None
    assert not scheduler.complete_step(step, {"short": 10})

    step = scheduler.schedule_step()
    assert step.input_ids == (10, 5, 6, 7)
    assert step.positions == (2, 2, 3, 4)
    assert step.query_start_loc == (0, 1, 4)
    assert step.seq_lens == (3, 5)
    assert step.slot_mapping == (4, 6, 7, 8)
    assert step.block_table == ((0, 2, -1, -1), (1, 3, 4, -1))
    assert step.logits_indices == (0,)
    assert scheduler.complete_step(step, {"short": 9}) == [short]
    assert short.finish_reason == "eos"

    step = scheduler.schedule_step()
    assert step.input_ids == (8,)
    assert step.slot_mapping == (9,)
    assert step.logits_indices == (0,)
    assert scheduler.complete_step(step, {"long": 11}) == [long]
    assert long.finish_reason == "length"
    assert scheduler.schedule_step() is None
    assert pages.num_free_blocks + pages.num_cached_blocks == pages.total_blocks


def test_intermediate_prefill_logits_floor_and_recurrent_cleanup():
    pages = PagedKVBlockManager(num_blocks=6, block_size=2)
    slots = RecurrentStateSlotManager(max_state_slots=1)
    scheduler = ContinuousBatchScheduler(
        pages, max_batched_tokens=3, max_num_seqs=2, max_blocks_per_seq=6, state_slots=slots,
    )
    first = SequenceRequest("first", (1, 2, 3, 4, 5), 1)
    second = SequenceRequest("second", (1, 2, 3, 4, 6), 1)
    scheduler.submit(first)
    scheduler.submit(second)
    step = scheduler.schedule_step()
    assert step.input_ids == (1, 2, 3)
    assert step.logits_indices == (2,)
    assert step.logit_requests == (None,)
    assert step.state_slots == (0,)
    assert step.new_state_slots == (0,)
    with pytest.raises(ValueError, match="emitting"):
        scheduler.complete_step(step, {"first": 7})
    assert not scheduler.complete_step(step, {})
    step = scheduler.schedule_step()
    assert step.logits_indices == (1,)
    assert step.state_slots == (0,)
    assert step.new_state_slots == ()
    assert scheduler.complete_step(step, {"first": 7}) == [first]
    step = scheduler.schedule_step()
    assert step.positions == (0, 1, 2)
    assert step.new_state_slots == (0,)
    assert pages.prefix_cache_hits == 0
    scheduler.reset()
    assert slots.num_free_slots == 1
    assert pages.num_free_blocks == pages.total_blocks


def test_full_context_reservation_allows_progress_under_page_pressure():
    pages = PagedKVBlockManager(num_blocks=2, block_size=2)
    scheduler = ContinuousBatchScheduler(pages, max_batched_tokens=4, max_num_seqs=2, max_blocks_per_seq=2)
    first = SequenceRequest("a", (1, 2), 3)
    second = SequenceRequest("b", (3, 4), 3)
    scheduler.submit(first)
    scheduler.submit(second)
    for _ in range(3):
        plan = scheduler.schedule_step()
        assert plan.logit_requests == ("a",)
        scheduler.complete_step(plan, {"a": 0})
    assert scheduler.schedule_step().logit_requests == ("b",)
