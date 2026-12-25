# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Admit the final prefill chunk's hot experts from the SM120 staging arena."""

import triton as tr
import triton.language as tl

from flagmega.runtime.memory.expert_cache import CACHE_HEADER, HAND, MAX_SLOTS, REFERENCES, SLOT_COUNT

_EXPERTS = tl.constexpr(256)
_CACHE_HEADER = tl.constexpr(CACHE_HEADER)
_HAND = tl.constexpr(HAND)
_MAX_SLOTS = tl.constexpr(MAX_SLOTS)
_REFERENCES = tl.constexpr(REFERENCES)
_SLOT_COUNT = tl.constexpr(SLOT_COUNT)



@tr.jit
def plan_clock_warmup(Prefix, Offsets, Clock, Destinations, Replacements, Copied, RouteCounts=None):
    index = tl.arange(0, _EXPERTS)
    start = tl.load(Prefix + index)
    end = tl.load(Prefix + index + 1)
    hits = tl.where(end < 0, ~end, end) - tl.where(start < 0, ~start, start)
    if RouteCounts is not None:
        tl.store(RouteCounts + index, hits)
    cold_source = tl.load(Offsets + index * 2 + 1)
    cold_hits = tl.where((start < 0) & (cold_source >= 0), hits, 0)
    # Sort by descending frequency, breaking ties by ascending expert ID.
    cold_order = tl.sort(cold_hits.to(tl.int64) * _EXPERTS + (_EXPERTS - 1 - index), descending=True)
    entrant = _EXPERTS - 1 - (cold_order % _EXPERTS).to(tl.int32)

    slots = tl.load(Clock + _SLOT_COUNT).to(tl.int32)
    hand = tl.load(Clock + _HAND).to(tl.int32)
    owner = tl.load(Clock + _CACHE_HEADER + index, index < slots, 0).to(tl.int32)
    owner_hits = tl.gather(hits, tl.maximum(owner, 0), 0)
    refs = tl.load(Clock + _REFERENCES + index // 64).to(tl.uint64)
    referenced = ((refs >> (index % 64)) & 1).to(tl.int32)
    distance = tl.where(index >= hand, index - hand, index + slots - hand)
    priority = (owner_hits.to(tl.int64) * 2 + referenced) * _MAX_SLOTS + distance
    # Invalid slots sort last. Low frequency takes precedence over the CLOCK hint.
    victim_order = tl.sort(tl.where((index < slots) & (owner >= 0), priority, 1 << 40) * _MAX_SLOTS + index)
    victim_slot = (victim_order % _MAX_SLOTS).to(tl.int32)
    victim = tl.gather(owner, victim_slot, 0)
    valid = (victim_slot < slots) & (victim >= 0)
    admit = valid & (cold_order // _EXPERTS > tl.gather(owner_hits, victim_slot, 0))
    offset = tl.load(Offsets + 2 * victim, admit, -1)
    tl.store(Destinations + entrant, offset)
    tl.store(Replacements + victim_slot, tl.where(offset >= 0, entrant, -1))
    tl.store(Copied + index, 0)


@tr.jit
def copy_staged_clock_rows(Resident, Staging, StageMap, Destinations, Copied, LayerBase,
                           SLOT_WORDS: tl.constexpr, BLOCK: tl.constexpr, STRIPES: tl.constexpr):
    slot = tl.program_id(0)
    stripe = tl.program_id(1)
    expert = tl.load(StageMap + _EXPERTS + slot)
    offset = tl.load(Destinations + expert)
    if offset >= 0:
        source = Staging.to(tl.pointer_type(tl.uint32)) + slot * SLOT_WORDS
        target = Resident.to(tl.pointer_type(tl.uint32)) + (LayerBase + offset) // 4
        lane = tl.arange(0, BLOCK)
        for base in range(stripe * BLOCK, SLOT_WORDS, STRIPES * BLOCK):
            word = base + lane
            data = tl.load(source + word, word < SLOT_WORDS, 0)
            tl.store(target + word, data, word < SLOT_WORDS)
        if stripe == 0:
            tl.store(Copied + expert, 1)


@tr.jit
def publish_clock_warmup(Offsets, Clock, Replacements, Copied):
    slots = tl.load(Clock + _SLOT_COUNT).to(tl.int32)
    index = tl.arange(0, _MAX_SLOTS)
    entrant = tl.load(Replacements + index)
    committed = tl.load(Copied + entrant, entrant >= 0, 0) != 0
    owner = tl.load(Clock + _CACHE_HEADER + index, index < slots, 0)
    offset = tl.load(Offsets + owner * 2, committed, 0)
    tl.store(Offsets + owner * 2, -1, committed)
    tl.store(Offsets + entrant * 2, offset, committed)
    tl.store(Clock + _CACHE_HEADER + index, entrant, committed)
    bits = tl.where(committed, tl.full((), 1, tl.uint64) << (index % 64), 0)
    admitted = tl.sum(bits.reshape(_MAX_SLOTS // 64, 64), 1)
    word = tl.arange(0, _MAX_SLOTS // 64)
    refs = tl.load(Clock + _REFERENCES + word).to(tl.uint64)
    tl.store(Clock + _REFERENCES + word, (refs | admitted).to(tl.int64))
