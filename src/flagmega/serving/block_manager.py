# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical page and recurrent slot ownership for serving requests."""

from collections import OrderedDict
from hashlib import sha256


class PagedKVBlockManager:
    """Share immutable, computed full pages and evict idle pages in LRU order."""

    def __init__(self, num_blocks: int, block_size: int):
        if any(type(value) is not int or value < 1 for value in (num_blocks, block_size)):
            raise ValueError("Page count and block size must be positive integers")
        self.block_size = block_size
        self.total_blocks = num_blocks
        self.prefix_cache_hits = 0
        self._free = list(reversed(range(num_blocks)))
        self._tables = {}
        self._references = [0] * num_blocks
        self._cache = {}
        self._keys = {}
        self._idle = OrderedDict()
        self._prefix_progress = {}

    @property
    def num_free_blocks(self) -> int:
        return len(self._free)

    @property
    def num_cached_blocks(self) -> int:
        return len(self._cache)

    def block_table(self, request_id) -> list[int]:
        return list(self._tables.get(request_id, ()))

    def allocate_pages(self, request_id, count: int) -> list[int] | None:
        if type(count) is not int or count < 0:
            raise ValueError("Page count must be a nonnegative integer")
        if count > len(self._free) + len(self._idle):
            return None
        pages = []
        for _ in range(count):
            if self._free:
                page = self._free.pop()
            else:
                page, _ = self._idle.popitem(last=False)
                del self._cache[self._keys.pop(page)]
            self._references[page] = 1
            pages.append(page)
        if pages:
            self._tables.setdefault(request_id, []).extend(pages)
        return pages

    def free_pages(self, request_id) -> None:
        self._prefix_progress.pop(request_id, None)
        for page in self._tables.pop(request_id, ()):
            self._references[page] -= 1
            if self._references[page] == 0:
                if page in self._keys:
                    self._idle[page] = None
                else:
                    self._free.append(page)

    def reuse_prefix(self, request_id, prompt_tokens) -> int:
        """Pin matching full pages while leaving a token to produce prompt logits."""
        if request_id in self._tables:
            raise ValueError("Prefix lookup requires an empty request page table")
        pages = []
        parent = b""
        for index in range(max(0, len(prompt_tokens) - 1) // self.block_size):
            start = index * self.block_size
            key = (parent, tuple(prompt_tokens[start:start + self.block_size]))
            entry = self._cache.get(key)
            if entry is None:
                break
            page, parent = entry
            self._idle.pop(page, None)
            self._references[page] += 1
            pages.append(page)
        if pages:
            self._tables[request_id] = pages
            self._prefix_progress[request_id] = (len(pages), parent)
            self.prefix_cache_hits += len(pages)
        return len(pages) * self.block_size

    def cache_prefix(self, request_id, computed_tokens) -> None:
        """Publish newly computed full pages after the forward step succeeds."""
        table = self._tables.get(request_id, ())
        end = len(computed_tokens) // self.block_size
        if end > len(table):
            raise ValueError("Computed prefix exceeds the request page table")
        first, parent = self._prefix_progress.get(request_id, (0, b""))
        for index in range(first, end):
            start = index * self.block_size
            key = (parent, tuple(computed_tokens[start:start + self.block_size]))
            parent = sha256(repr(key).encode()).digest()
            page = table[index]
            if key not in self._cache:
                self._cache[key] = (page, parent)
                self._keys[page] = key
        self._prefix_progress[request_id] = (end, parent)

    def clear_prefix_cache(self) -> None:
        self._free.extend(self._idle)
        self._idle.clear()
        self._keys.clear()
        self._cache.clear()


class RecurrentStateSlotManager:
    """Allocate one independent physical slot for each active request."""

    def __init__(self, max_state_slots: int):
        if type(max_state_slots) is not int or max_state_slots < 1:
            raise ValueError("State slot count must be a positive integer")
        self._free = list(reversed(range(max_state_slots)))
        self._slots = {}

    @property
    def num_free_slots(self) -> int:
        return len(self._free)

    def allocate_slot(self, request_id) -> int | None:
        if request_id not in self._slots and self._free:
            self._slots[request_id] = self._free.pop()
        return self.slot_of(request_id)

    def free_slot(self, request_id) -> None:
        slot = self._slots.pop(request_id, None)
        if slot is not None:
            self._free.append(slot)

    def slot_of(self, request_id) -> int | None:
        return self._slots.get(request_id)
