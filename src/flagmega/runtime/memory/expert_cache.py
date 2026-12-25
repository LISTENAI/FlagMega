# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Layout of the runtime-only suffix of an NVFP4 expert offset table."""

import struct
from collections import deque
from pathlib import Path
from threading import Event, Lock, Thread

from flagmega.errors import ArtifactError, RuntimeContractError

MAX_SLOTS = 256
REFERENCE_WORDS = MAX_SLOTS // 64
SLOT_COUNT, FIRST_SLOT, HAND, HITS, MISSES, COPY_MASK, REFERENCES = range(7)
CACHE_HEADER = REFERENCES + REFERENCE_WORDS


def extend_resident_experts(layout, tables, layers):
    """Append selected cold slots to the device tier, keeping cold file addresses."""
    if not isinstance(layers, (tuple, list)) or len(layers) != layout.num_layers:
        raise ArtifactError("Invalid extra expert residency layer count.")
    layer_record = struct.Struct("<18q")
    expert_record = struct.Struct("<2q")
    descriptors = bytearray(tables["layer_desc"])
    offsets = bytearray(tables["expert_offsets"])
    resident_ranges, promotions = [], []
    resident_end = 0
    for layer, experts in enumerate(layers):
        if (not isinstance(experts, (tuple, list))
                or any(type(expert) is not int or not 0 <= expert < layout.num_experts for expert in experts)
                or len(set(experts)) != len(experts)):
            raise ArtifactError("Invalid extra resident expert IDs.")
        descriptor_offset = layer * layer_record.size
        fields = list(layer_record.unpack_from(descriptors, descriptor_offset))
        old_base, old_size, cold_base, cold_size = fields[2:6]
        new_size = old_size
        for expert in experts:
            index = (layer * layout.num_experts + expert) * expert_record.size
            resident, cold = expert_record.unpack_from(offsets, index)
            if resident >= 0 or not 0 <= cold <= cold_size - layout.slot_bytes or cold % layout.slot_bytes:
                raise ArtifactError("Extra resident expert must name a complete cold slot.")
            expert_record.pack_into(offsets, index, new_size, cold)
            promotions.append((cold_base + cold, resident_end + new_size))
            new_size += layout.slot_bytes
        fields[2:4] = resident_end, new_size
        layer_record.pack_into(descriptors, descriptor_offset, *fields)
        if old_size:
            resident_ranges.append((old_base, resident_end, old_size))
        resident_end += new_size
    return dict(layer_desc=bytes(descriptors), expert_offsets=bytes(offsets)), resident_end, resident_ranges, promotions


def _profile_ranks(path, num_layers, num_experts):
    """Return {(layer, expert): rank} (0 = hottest) from a v1 expert profile, or None."""
    if not path:
        return None
    target = Path(path)
    if not target.is_file():
        return None
    raw = target.read_bytes()
    header = struct.Struct("<5I")
    record = struct.Struct("<HH")
    if len(raw) < header.size:
        return None
    version, layers, experts, slots, entries = header.unpack_from(raw)
    if (version, layers, experts, slots) != (1, num_layers, num_experts, num_layers * num_experts):
        return None
    end = header.size + entries * record.size
    if len(raw) < end:
        return None
    return {pair: rank for rank, pair in enumerate(record.iter_unpack(memoryview(raw)[header.size:end]))}


def _ordered_coldest_eligible(layout, descriptors, layer_resident, protected, profile_path):
    """Return eligible (layer, expert, old_abs_off) sorted globally coldest-first."""
    ranks = _profile_ranks(profile_path, layout.num_layers, layout.num_experts)
    per_layer = []
    for layer in range(layout.num_layers):
        old_res_base = descriptors[layer][2]
        eligible = [
            (layer, exp, old_res_base + off)
            for off, exp in layer_resident[layer]
            if exp not in protected[layer]
        ]
        max_take = max(0, len(layer_resident[layer]) - max(layout.top_k, len(protected[layer])))
        if ranks is not None:
            eligible.sort(key=lambda item: ranks.get((item[0], item[1]), 1 << 30), reverse=True)
        else:
            eligible.reverse()
        per_layer.append(eligible[:max_take])
    if ranks is not None:
        ordered = [item for bucket in per_layer for item in bucket]
        ordered.sort(key=lambda item: ranks.get((item[0], item[1]), 1 << 30), reverse=True)
        return ordered
    ordered = []
    max_depth = max((len(bucket) for bucket in per_layer), default=0)
    for depth in range(max_depth):
        for layer in range(layout.num_layers - 1, -1, -1):
            if depth < len(per_layer[layer]):
                ordered.append(per_layer[layer][depth])
    return ordered


def _select_promoted_cold_experts(layout, descriptors, pairs, promote_slots, profile_path, requested):
    """Select up to promote_slots hottest cold experts grouped by layer."""
    promoted_by_layer = [[] for _ in range(layout.num_layers)]
    if promote_slots <= 0:
        return promoted_by_layer
    slot_bytes = layout.slot_bytes
    ranks = _profile_ranks(profile_path, layout.num_layers, layout.num_experts)
    cold_candidates = []
    for layer in range(layout.num_layers):
        start = layer * layout.num_experts
        cold_base, cold_size = descriptors[layer][4:6]
        selected = range(layout.num_experts) if requested is None else requested[layer]
        for exp, (res_off, cold_off) in enumerate(pairs[start:start + layout.num_experts]):
            if (exp in selected and res_off < 0
                    and 0 <= cold_off <= cold_size - slot_bytes and cold_off % slot_bytes == 0):
                cold_candidates.append((layer, exp, cold_base + cold_off, cold_off))
    if requested is not None and len(cold_candidates) != promote_slots:
        raise ArtifactError("Extra resident expert must name a unique complete cold slot.")
    if ranks is not None:
        cold_candidates.sort(key=lambda item: ranks.get((item[0], item[1]), 1 << 30))
    for layer, exp, cold_abs, cold_off in cold_candidates[:int(promote_slots)]:
        promoted_by_layer[layer].append((exp, cold_abs, cold_off))
    return promoted_by_layer


def repack_resident_for_kv_borrowing(
    layout,
    tables,
    *,
    trim_slots,
    reclaim_slots,
    cold_bytes,
    promote_slots=0,
    dynamic_slots=None,
    victim_layers=None,
    profile_path=None,
    extra_resident_experts=None,
):
    """Repack resident experts into [hot core | reclaimable tail] + pinned shadows."""
    slot_bytes = layout.slot_bytes
    layer_record = struct.Struct("<18q")
    expert_record = struct.Struct("<2q")
    descriptors = [list(rec) for rec in layer_record.iter_unpack(tables["layer_desc"])]
    pairs = list(expert_record.iter_unpack(tables["expert_offsets"]))

    protected = [set() for _ in range(layout.num_layers)]
    layer_resident = []
    for layer in range(layout.num_layers):
        start = layer * layout.num_experts
        res = sorted((off, exp) for exp, (off, _) in enumerate(pairs[start:start + layout.num_experts]) if off >= 0)
        layer_resident.append(res)
        if victim_layers is not None:
            protected[layer] = set(victim_layers[layer])
        elif dynamic_slots:
            count = min(dynamic_slots, len(res))
            if count >= layout.top_k and len(res) < layout.num_experts:
                protected[layer] = {exp for _, exp in res[len(res) - count:]}

    promoted_by_layer = _select_promoted_cold_experts(
        layout, descriptors, pairs, promote_slots if trim_slots <= 0 else 0, profile_path, extra_resident_experts,
    )

    ordered_coldest = _ordered_coldest_eligible(layout, descriptors, layer_resident, protected, profile_path)
    take_trim = min(max(0, int(trim_slots)), len(ordered_coldest))
    trimmed_list = ordered_coldest[:take_trim]
    remaining_eligible = ordered_coldest[take_trim:]
    take_reclaim = min(max(0, int(reclaim_slots)), len(remaining_eligible))
    coldest_reclaim = remaining_eligible[:take_reclaim]
    # Place the coldest experts at both ends of the reclaimable tail so
    # workspace borrows (growing from index 0) and KV borrows (growing from
    # index N-1) both evict the coldest experts first, keeping warmer tail
    # experts resident in the middle unless both regions approach capacity.
    reclaim_list = [*coldest_reclaim[0::2], *reversed(coldest_reclaim[1::2])]

    trimmed_set = {(layer, exp) for layer, exp, _ in trimmed_list}
    reclaim_set = {(layer, exp) for layer, exp, _ in reclaim_list}

    new_pairs = list(pairs)
    resident_ranges = []
    promotions = []
    trimmed_copies = []
    reclaim_shadows = []
    reclaim_plan = []
    shadow_cursor = cold_bytes

    # 1. Pack hot core per layer at [0 .. core_bytes), including promoted hot cold experts.
    core_cursor = 0
    for layer in range(layout.num_layers):
        old_res_base = descriptors[layer][2]
        start = layer * layout.num_experts
        layer_new_base = core_cursor
        layer_new_size = 0
        for off, exp in layer_resident[layer]:
            if (layer, exp) in trimmed_set or (layer, exp) in reclaim_set:
                continue
            src_abs = old_res_base + off
            dst_abs = layer_new_base + layer_new_size
            resident_ranges.append((src_abs, dst_abs, slot_bytes))
            _, cold_off = pairs[start + exp]
            new_pairs[start + exp] = (layer_new_size, cold_off)
            layer_new_size += slot_bytes
        for exp, cold_abs, cold_off in promoted_by_layer[layer]:
            dst_abs = layer_new_base + layer_new_size
            promotions.append((cold_abs, dst_abs))
            new_pairs[start + exp] = (layer_new_size, cold_off)
            layer_new_size += slot_bytes
        descriptors[layer][2] = layer_new_base
        descriptors[layer][3] = layer_new_size
        core_cursor += layer_new_size

    # 2. Demote trimmed slots directly into pinned host shadow arena (not on GPU).
    for layer, exp, src_abs in trimmed_list:
        start = layer * layout.num_experts
        cold_base = descriptors[layer][4]
        _, existing_cold = pairs[start + exp]
        if existing_cold >= 0:
            new_pairs[start + exp] = (-1, existing_cold)
        else:
            trimmed_copies.append((src_abs, shadow_cursor))
            new_pairs[start + exp] = (-1, shadow_cursor - cold_base)
            shadow_cursor += slot_bytes

    # 3. Pack reclaimable tail contiguously at [core_cursor .. new_resident_bytes) + shadow in pinned RAM.
    tail_cursor = core_cursor
    for layer, exp, src_abs in reclaim_list:
        start = layer * layout.num_experts
        layer_new_base = descriptors[layer][2]
        cold_base = descriptors[layer][4]
        dst_abs = tail_cursor
        res_off = dst_abs - layer_new_base
        resident_ranges.append((src_abs, dst_abs, slot_bytes))
        _, existing_cold = pairs[start + exp]
        if existing_cold >= 0:
            shadow_off = cold_base + existing_cold
            new_pairs[start + exp] = (res_off, existing_cold)
        else:
            shadow_off = shadow_cursor
            reclaim_shadows.append((dst_abs, shadow_off))
            new_pairs[start + exp] = (res_off, shadow_off - cold_base)
            shadow_cursor += slot_bytes
        reclaim_plan.append((dst_abs, layer, exp, res_off, shadow_off))
        tail_cursor += slot_bytes

    # Coalesce contiguous source->dest ranges sorted by src_abs for streaming load.
    resident_ranges.sort()
    coalesced = []
    for src, dst, length in resident_ranges:
        if coalesced and coalesced[-1][0] + coalesced[-1][2] == src and coalesced[-1][1] + coalesced[-1][2] == dst:
            coalesced[-1] = (coalesced[-1][0], coalesced[-1][1], coalesced[-1][2] + length)
        else:
            coalesced.append((src, dst, length))

    new_tables = {
        "layer_desc": b"".join(layer_record.pack(*rec) for rec in descriptors),
        "expert_offsets": b"".join(expert_record.pack(*pair) for pair in new_pairs),
    }
    return {
        "tables": new_tables,
        "resident_bytes": tail_cursor,
        "core_bytes": core_cursor,
        "resident_ranges": coalesced,
        "promotions": promotions,
        "trimmed_copies": sorted(trimmed_copies),
        "reclaim_shadows": sorted(reclaim_shadows),
        "reclaim_plan": reclaim_plan,
        "next_shadow_offset": shadow_cursor,
    }


def _coalesced_shadow_runs(entries, slot_bytes: int):
    """Merge contiguous (dst_abs, shadow_off) tail slots into bulk H2D spans."""
    runs = []
    for dst_abs, _layer, _expert, _res_off, shadow_off in entries:
        if runs and runs[-1][0] + runs[-1][2] == dst_abs and runs[-1][1] + runs[-1][2] == shadow_off:
            runs[-1] = (runs[-1][0], runs[-1][1], runs[-1][2] + slot_bytes)
        else:
            runs.append((dst_abs, shadow_off, slot_bytes))
    return runs


def _contiguous_slot_ranges(indices):
    start = end = None
    for slot in sorted(indices):
        if slot != end:
            if start is not None:
                yield start, end
            start = slot
        end = slot + 1
    if start is not None:
        yield start, end


class TailBorrowController:
    """Borrow tail VRAM from resident_base for prefill scratch and VMM zero-copy KV pages."""

    def __init__(self, resident_tensor, expert_offsets_tensor, mapping, slot_bytes, reclaim_plan, *, vmm_arena=None):
        self._resident = resident_tensor
        self._offsets = expert_offsets_tensor
        self._mapping = mapping
        self._slot_bytes = int(slot_bytes)
        self._plan = tuple(reclaim_plan)
        self._total_bytes = int(resident_tensor.numel())
        self._vmm_arena = vmm_arena
        self._kv_slots = 0
        self._ws_slots = 0
        self._restore_end = 0
        self._restore_cursor = 0
        self._workspace_clock_end = 0
        self._restore_completed = deque()
        self._restore_pending_slots = set()
        self._restore_priority = tuple(reversed(range(len(self._plan))))
        self._restore_thread = None
        self._restore_stop = Event()
        self._restore_batch_lock = Lock()
        self._restore_error = None
        self._restore_stream = None
        self._restore_event = None
        self._restore_chunk_slots = 32
        self._plan_indices = None
        self._clock_table = None
        self._clock_sources = ()
        self._layer_bases = ()

    @property
    def max_borrow_bytes(self) -> int:
        return len(self._plan) * self._slot_bytes

    @property
    def available_workspace_bytes(self) -> int:
        capacity = (len(self._plan) - self._kv_slots) * self._slot_bytes
        if self._vmm_arena is not None and self._plan:
            capacity = min(capacity, self._vmm_arena.lowest_lent_byte_offset() - self._plan[0][0])
        return max(0, capacity)

    @property
    def active_borrowed_slots(self) -> int:
        return self._kv_slots + max(self._ws_slots, self._restore_cursor)

    @property
    def has_vmm(self) -> bool:
        return self._vmm_arena is not None

    @property
    def kv_pages_lent(self) -> int:
        return 0 if self._vmm_arena is None else self._vmm_arena.lent_page_count

    def _slot_floor_for_byte(self, byte_offset: int) -> int:
        for index, entry in enumerate(self._plan):
            if entry[0] + self._slot_bytes > byte_offset:
                return index
        return len(self._plan)

    def placeholder_workspace(self, workspace_nbytes: int):
        """Return the fixed, aligned tail view at the start of the reclaimable zone."""
        ws_slots = (workspace_nbytes + self._slot_bytes - 1) // self._slot_bytes
        if ws_slots > len(self._plan):
            raise RuntimeContractError(
                f"Prefill workspace ({workspace_nbytes} B) exceeds reclaimable tail capacity "
                f"({self.max_borrow_bytes} B)."
            )
        start = self._plan[0][0]
        return self._resident.narrow(0, start, workspace_nbytes)

    def _range_indices(self, start, end):
        if self._plan_indices is None:
            import torch

            self._plan_indices = tuple(
                torch.tensor([entry[column] for entry in self._plan], dtype=torch.int64, device=self._offsets.device)
                for column in (1, 2, 3)
            )
        return tuple(index[start:end] for index in self._plan_indices)

    def _evict_range(self, start: int, end: int) -> None:
        if start >= end:
            return
        import torch

        layers, experts, expected = self._range_indices(start, end)
        current = self._offsets[layers, experts, 0]
        # Only evict experts still residing at their tail slot (not promoted into a dynamic core slot).
        self._offsets[layers, experts, 0] = torch.where(current == expected, -1, current)

    def _reattach_range(self, start: int, end: int) -> None:
        if start >= end:
            return
        import torch

        layers, experts, res_offs = self._range_indices(start, end)
        current = self._offsets[layers, experts, 0]
        # Only re-attach experts that are still cold (preserve any promoted into dynamic core slots).
        self._offsets[layers, experts, 0] = torch.where(current < 0, res_offs, current)

    def bind_clock_cache(self, layout, descriptors, sources, profile_path):
        """Remember which host weights can refill a dynamic core slot at reset."""
        width = CACHE_HEADER + MAX_SLOTS + layout.top_k
        self._clock_table = self._offsets.as_strided(
            (self._offsets.numel() + 1 + layout.num_layers * width,), (1,),
        )
        self._layer_bases = tuple(record[2] for record in struct.iter_unpack("<18q", descriptors))
        tail = {(layer, expert) for _, layer, expert, _, _ in self._plan}
        ranks = _profile_ranks(profile_path, layout.num_layers, layout.num_experts) or {}
        self._restore_priority = tuple(sorted(
            range(len(self._plan)),
            key=lambda slot: (ranks.get(self._plan[slot][1:3], layout.num_layers * layout.num_experts), -slot),
        ))
        self._clock_sources = tuple(
            tuple(sorted(
                ((expert, source) for expert, source in row.items() if (layer, expert) not in tail),
                key=lambda item: (ranks.get((layer, item[0]), layout.num_layers * layout.num_experts), item[0]),
            ))
            for layer, row in enumerate(sources)
        )

    def _restore_clock_slots(self, start, end):
        """Move reclaimed experts home and repopulate any duplicate core slots."""
        import torch

        if self._clock_table is None:
            self._reattach_range(start, end)
            return
        snapshot = self._clock_table.to(device="cpu", copy=True)
        offsets_end = self._offsets.numel()
        offsets = snapshot[:offsets_end].view(self._offsets.shape).numpy()
        cache = snapshot[offsets_end + 1:].view(offsets.shape[0], -1).numpy()
        for _, layer, expert, tail_offset, _ in self._plan[start:end]:
            row = cache[layer]
            current = offsets[layer, expert, 0]
            if current >= 0 and current != tail_offset:
                owners = row[CACHE_HEADER:CACHE_HEADER + int(row[SLOT_COUNT])]
                slot = next((i for i, owner in enumerate(owners) if owner == expert), None)
                if slot is None:
                    raise RuntimeContractError("A promoted tail expert has no CLOCK slot.")
                replacement = next(((candidate, source) for candidate, source in self._clock_sources[layer]
                                    if offsets[layer, candidate, 0] < 0), None)
                if replacement is None:
                    raise RuntimeContractError("No cold expert can refill a reclaimed CLOCK slot.")
                candidate, source = replacement
                data = torch.frombuffer(self._mapping.view(source, self._slot_bytes), dtype=torch.uint8)
                destination = self._layer_bases[layer] + int(current)
                self._resident.narrow(0, destination, self._slot_bytes).copy_(data, non_blocking=True)
                offsets[layer, candidate, 0] = current
                owners[slot] = candidate
                row[REFERENCES + slot // 64] &= ~(1 << (slot % 64)) if slot % 64 != 63 else (1 << 63) - 1
            offsets[layer, expert, 0] = tail_offset
        self._clock_table.copy_(snapshot)

    def _copy_range_async(self, start: int, end: int) -> None:
        if start >= end:
            return
        import torch

        for dst_abs, shadow_off, nbytes in _coalesced_shadow_runs(self._plan[start:end], self._slot_bytes):
            host_view = torch.frombuffer(self._mapping.view(shadow_off, nbytes), dtype=torch.uint8)
            self._resident.narrow(0, dst_abs, nbytes).copy_(host_view, non_blocking=True)

    def borrow_kv_pages(self, count: int) -> list[tuple[int, int]]:
        """Evict coldest high-end tail experts and zero-copy lend their 2 MiB VMM physical handles."""
        if self._vmm_arena is None:
            raise RuntimeContractError("Zero-copy KV page borrowing requires a VMM-backed resident arena.")
        if count <= 0:
            return []
        import torch

        page_indices = self._vmm_arena.peek_high_pages(count)
        min_byte = min(self._vmm_arena.page_byte_range(idx)[0] for idx in page_indices)
        slot_floor = self._slot_floor_for_byte(min_byte)
        ws_occupied = max(self._ws_slots, self._restore_cursor)
        if ws_occupied > slot_floor or (
            ws_occupied > 0 and self._plan[0][0] + ws_occupied * self._slot_bytes > min_byte
        ):
            if self.workspace_restore_pending:
                self.finish_workspace_restore()
                ws_occupied = self._ws_slots
            if ws_occupied > slot_floor or (
                ws_occupied > 0 and self._plan[0][0] + ws_occupied * self._slot_bytes > min_byte
            ):
                raise RuntimeContractError(
                    f"Requested {count} VMM KV pages reaching slot {slot_floor} while "
                    f"{ws_occupied} low-end workspace slots are active."
                )
        total = len(self._plan)
        new_kv_slots = max(self._kv_slots, total - slot_floor)
        if new_kv_slots > self._kv_slots:
            self._evict_range(total - new_kv_slots, total - self._kv_slots)
            self._kv_slots = new_kv_slots
        if self._offsets.device.type == "cuda":
            torch.cuda.synchronize(self._offsets.device)
        return self._vmm_arena.lend_pages(page_indices)

    def return_kv_page(self, page_index: int, handle: int) -> None:
        """Remap a returned 2 MiB physical handle back into resident_base tail VA."""
        if self._vmm_arena is not None:
            self._vmm_arena.reclaim_page(page_index, handle)

    def finish_kv_return(self) -> None:
        """Restore expert weights from pinned shadow RAM into reclaimed high-end tail pages."""
        if self._vmm_arena is None or self._kv_slots <= 0:
            return
        import torch

        total = len(self._plan)
        lowest_lent = self._vmm_arena.lowest_lent_byte_offset()
        new_kv_slots = total - self._slot_floor_for_byte(lowest_lent)
        if new_kv_slots >= self._kv_slots:
            return
        restore_start = total - self._kv_slots
        restore_end = total - new_kv_slots
        self._copy_range_async(restore_start, restore_end)
        workspace_end = max(self._ws_slots, self._restore_cursor)
        self._restore_clock_slots(workspace_end, restore_end)
        self._kv_slots = new_kv_slots
        if self._offsets.device.type == "cuda":
            torch.cuda.synchronize(self._offsets.device)

    def borrow_workspace(self, workspace_nbytes: int):
        """Borrow the fixed low-end tail slots for one prefill invocation."""
        ws_slots = (workspace_nbytes + self._slot_bytes - 1) // self._slot_bytes
        if self._kv_slots + ws_slots > len(self._plan):
            raise RuntimeContractError(
                f"Requested {workspace_nbytes} prefill workspace bytes ({ws_slots} slots) beside "
                f"{self._kv_slots} KV slots, exceeding {len(self._plan)} reclaimable slots."
            )
        if (
            self._vmm_arena is not None
            and self._plan[0][0] + workspace_nbytes > self._vmm_arena.lowest_lent_byte_offset()
        ):
            raise RuntimeContractError(
                f"Requested {workspace_nbytes} prefill workspace bytes overlaps VMM-lent KV tail pages."
            )
        self.finish_workspace_restore(keep_evicted_below=ws_slots)
        if ws_slots > 0:
            self._evict_range(0, ws_slots)
            self._ws_slots = max(self._ws_slots, ws_slots)
        return self._resident.narrow(0, self._plan[0][0], workspace_nbytes)

    def _copy_workspace_batches(self, end, route_counts=None):
        import torch

        try:
            # Inference mode is thread-local, including when the arena
            # was created inside an inference-mode request on another thread.
            with (
                torch.inference_mode(),
                torch.cuda.device(self._offsets.device),
                torch.cuda.stream(self._restore_stream),
            ):
                priority = [slot for slot in self._restore_priority if slot < end]
                if route_counts is not None:
                    counts = route_counts.to(device="cpu").numpy()
                    priority.sort(key=lambda slot: -int(counts[self._plan[slot][1:3]]))
                for start in range(0, end, self._restore_chunk_slots):
                    if self._restore_stop.is_set():
                        break
                    batch = priority[start:start + self._restore_chunk_slots]
                    with self._restore_batch_lock:
                        for low, high in _contiguous_slot_ranges(batch):
                            self._copy_range_async(low, high)
                        self._restore_event.record(self._restore_stream)
                    self._restore_event.synchronize()
                    self._restore_completed.append(batch)
        except Exception as error:
            self._restore_error = error

    def workspace_capture_guard(self):
        """Keep restore submissions outside CUDA graph capture."""
        return self._restore_batch_lock

    def release_workspace_async(self, *, wait_stream=None, route_counts=None) -> None:
        """Start returning workspace experts on a copy stream, warmest first."""
        end = self._ws_slots
        if not end:
            return

        import torch

        self._ws_slots = 0
        self._restore_end = self._restore_cursor = end
        self._restore_pending_slots = set(range(end))
        if self._offsets.device.type != "cuda":
            self.finish_workspace_restore()
            return
        if self._restore_stream is None:
            self._restore_stream = torch.cuda.Stream(device=self._offsets.device)
            self._restore_event = torch.cuda.Event()
        if wait_stream is not None:
            self._restore_stream.wait_stream(wait_stream)
        self._restore_stop.clear()
        self._restore_thread = Thread(target=self._copy_workspace_batches, args=(end, route_counts), daemon=True)
        self._restore_thread.start()

    def _stop_workspace_worker(self):
        thread = self._restore_thread
        if thread is not None:
            self._restore_stop.set()
            thread.join()
            self._restore_thread = None
        if self._restore_error is not None:
            error, self._restore_error = self._restore_error, None
            self._restore_stream.synchronize()
            raise RuntimeContractError("The workspace restore copy failed.") from error

    def _take_completed_workspace_slots(self):
        completed = []
        while self._restore_completed:
            completed.extend(self._restore_completed.popleft())
        self._restore_pending_slots.difference_update(completed)
        return completed

    def poll_workspace_restore(self, *, stream=None) -> bool:
        """Publish contiguous ranges whose copies have finished on the restore stream."""
        if self._restore_error is not None:
            self._stop_workspace_worker()
        completed = self._take_completed_workspace_slots()
        if not completed:
            return False

        from contextlib import nullcontext

        import torch

        with nullcontext() if stream is None else torch.cuda.stream(stream):
            for start, end in _contiguous_slot_ranges(completed):
                self._reattach_range(start, end)
        self._restore_cursor = max(self._restore_pending_slots, default=-1) + 1
        return True

    @property
    def workspace_restore_pending(self) -> bool:
        return self._restore_cursor != 0

    def finish_workspace_restore(self, *, stream=None, keep_evicted_below: int = 0,
                                 restore_clock: bool = False) -> None:
        """Stop the worker and restore only slots outside a potential new loan."""
        end = self._restore_end
        if end:
            self._stop_workspace_worker()
        self._take_completed_workspace_slots()
        if self._clock_table is not None:
            # A promoted expert may still own a core slot after all copies finish.
            self._workspace_clock_end = max(self._workspace_clock_end, end)
        clock_end = min(self._workspace_clock_end, len(self._plan) - self._kv_slots) if restore_clock else 0
        if max(self._restore_cursor, clock_end) > keep_evicted_below:
            from contextlib import nullcontext

            import torch

            with nullcontext() if stream is None else torch.cuda.stream(stream):
                for start, end in _contiguous_slot_ranges(
                    slot for slot in self._restore_pending_slots if slot >= keep_evicted_below
                ):
                    self._copy_range_async(start, end)
                if clock_end > keep_evicted_below:
                    self._restore_clock_slots(keep_evicted_below, clock_end)
                    self._workspace_clock_end = keep_evicted_below
                else:
                    self._reattach_range(keep_evicted_below, self._restore_cursor)
                if stream is None and self._offsets.device.type == "cuda":
                    torch.cuda.synchronize(self._offsets.device)
        self._restore_end = self._restore_cursor = 0
        self._restore_pending_slots.clear()

    def restore_all(self) -> None:
        """Restore all evicted workspace and reclaimed KV tail slots back into resident_base."""
        self.finish_workspace_restore(restore_clock=True)
        if self._ws_slots > 0:
            import torch

            self._copy_range_async(0, self._ws_slots)
            self._reattach_range(0, self._ws_slots)
            self._ws_slots = 0
            torch.cuda.synchronize(self._offsets.device)
        self.finish_kv_return()

    def close(self) -> None:
        """Release any owned VMM resident arena."""
        self._stop_workspace_worker()
        if self._vmm_arena is not None:
            self._vmm_arena.close()
            self._vmm_arena = None
        self._resident = None


def cache_tables(layout, offsets, resident_address, cold_bytes, *, extended_descriptors=None, dynamic_slots=None,
                 victim_layers=None, shadow_base=None):
    """Return the amended table, metadata, and resident-to-host shadow copies.

    Offsets in the prefix use the corresponding per-layer descriptors.
    Each shadow copy gives an absolute resident and pinned-arena byte offset.
    """
    if dynamic_slots is not None and (type(dynamic_slots) is not int or not 0 <= dynamic_slots <= MAX_SLOTS):
        raise ArtifactError(f"Dynamic expert slots must be between 0 and {MAX_SLOTS}.")
    if victim_layers is not None and (dynamic_slots is None or len(victim_layers) != layout.num_layers):
        raise ArtifactError("Invalid ranked expert victim table.")
    pairs = list(struct.iter_unpack("<2q", offsets))
    metadata = [resident_address]
    copies = []
    resident_base = cold_base = 0
    shadow_base = cold_bytes if shadow_base is None else shadow_base
    descriptors = tuple(struct.iter_unpack("<18q", extended_descriptors)) if extended_descriptors else ()
    for layer in range(layout.num_layers):
        start = layer * layout.num_experts
        resident = [(offset, expert) for expert, (offset, _) in
                    enumerate(pairs[start:start + layout.num_experts]) if offset >= 0]
        resident.sort()
        layer_res_size = None
        if descriptors:
            resident_base, layer_res_size, cold_base, _ = descriptors[layer][2:6]
        core_resident = (
            [(offset, expert) for offset, expert in resident if offset < layer_res_size]
            if layer_res_size is not None else resident
        )
        if dynamic_slots is not None:
            count = min(dynamic_slots, len(core_resident))
        elif descriptors:
            count = min(16, len(core_resident))
        else:
            count = min(128, len(core_resident) * 2 // 3)
        if count < layout.top_k or len(resident) == layout.num_experts:
            count = 0
        dynamic = core_resident[len(core_resident) - count:]
        if victim_layers is not None:
            victims = victim_layers[layer]
            by_expert = {expert: offset for offset, expert in core_resident}
            if (len(victims) != min(dynamic_slots, len(core_resident))
                    or len(set(victims)) != len(victims)
                    or any(type(expert) is not int or expert not in by_expert for expert in victims)):
                raise ArtifactError("Ranked expert victims must name the resident tail.")
            if count:
                dynamic = [(by_expert[expert], expert) for expert in victims]
        metadata.extend((count, dynamic[0][0] if count else 0, 0, 0, 0, 0))
        metadata.extend([0] * REFERENCE_WORDS)
        metadata.extend(expert for _, expert in dynamic)
        metadata.extend([-1] * (MAX_SLOTS - count))
        metadata.extend([-1] * layout.top_k)
        for offset, expert in dynamic:
            if pairs[start + expert][1] >= 0:
                continue
            copies.append((resident_base + offset, shadow_base))
            pairs[start + expert] = offset, shadow_base - cold_base
            shadow_base += layout.slot_bytes
        resident_base += len(resident) * layout.slot_bytes
        cold_base += (layout.num_experts - len(resident)) * layout.slot_bytes
    prefix = b"".join(struct.pack("<2q", *pair) for pair in pairs)
    return prefix + struct.pack(f"<{len(metadata)}q", *metadata), sorted(copies)


def cold_slot_sources(layout, offsets, descriptors):
    """Cache the backing slot of every expert that can be cold, including cache victims."""
    pairs = iter(struct.iter_unpack("<2q", offsets[:layout.num_layers * layout.num_experts * 16]))
    return tuple(
        {expert: record[4] + cold for expert, (_, cold) in
         enumerate(next(pairs) for _ in range(layout.num_experts)) if cold >= 0}
        for record in struct.iter_unpack("<18q", descriptors)
    )
