# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Copy active NVFP4 expert slots from the pinned bank while resident MMA runs."""

import ctypes
import os

from flagmega.errors import RuntimeContractError
from flagmega.runtime.memory.expert_cache import (
    CACHE_HEADER,
    HAND,
    MAX_SLOTS,
    REFERENCES,
    SLOT_COUNT,
)

STAGE_SLOTS = 8
MAX_STAGE_SLOTS = 32
QUANTIZE_STRIPES = 8
LOOKAHEAD_TOKEN_THRESHOLD = 2048
MAX_SPARSE_ADMIT_PER_LAYER = 28


def cold_stage_enabled():
    return os.environ.get("FLAGMEGA_DISABLE_ASYNC_COLD_STAGE") != "1"


def _pack_chunks(active, experts, stage_slots=STAGE_SLOTS):
    for begin in range(0, len(active), stage_slots):
        chunk = active[begin:begin + stage_slots]
        slots = [-1] * experts
        for slot, (expert, _) in enumerate(chunk):
            slots[expert] = slot
        yield [source for _, source in chunk], slots + [expert for expert, _ in chunk]


def cold_chunks(snapshot, sources, experts, *, stage_slots=STAGE_SLOTS):
    # The prefix complements the start of each cold expert. Decode it when
    # using that element as the previous expert's exclusive end.
    active = []
    for expert, source in sources.items():
        start = snapshot[expert]
        end = snapshot[expert + 1]
        if start < 0 and (~end if end < 0 else end) > ~start:
            active.append((expert, source))
    yield from _pack_chunks(active, experts, stage_slots)


def dense_cold_chunks(sources, experts, resident_offsets=None, *, stage_slots=STAGE_SLOTS):
    """Partition all currently cold experts into fixed stage_slots batches."""
    active = [
        (expert, source) for expert, source in sources.items()
        if resident_offsets is None or resident_offsets[2 * expert] < 0
    ]
    yield from _pack_chunks(active, experts, stage_slots)


def cold_stage_groups(kernels, specs, sources, experts):
    """Identify isolated grouped launches and their source-bound alternatives."""
    groups = {}
    for index, kernel in enumerate(kernels):
        marker = getattr(kernel, "flagmega_cold_stage", None)
        if marker is None or marker[0] != 1:
            continue
        _, layer, count, prefix, _ = marker
        if count != experts or not 0 <= layer < len(sources) or not sources[layer]:
            continue
        phases = tuple(getattr(kernels[index + offset], "flagmega_cold_stage", None)
                       for offset in (3, 4, 5)) if index + 6 < len(kernels) else ()
        if tuple(phase[:3] if phase else None for phase in phases) != tuple(
            (phase, layer, count) for phase in (4, 5, 6)
        ):
            continue
        invocation = specs[index:index + 7]
        if any(spec.get("calls") != invocation[0].get("calls")
               or spec.get("call_path") != invocation[0].get("call_path")
               or spec.get("requires_grid_wide_sync")
               or spec.get("stream_index", 0) or spec.get("fork_gather") or spec.get("join_gather")
               for spec in invocation):
            continue
        groups[index] = (layer, prefix, phases)
    return groups


class ColdExpertPrefillStager:
    def __init__(self, torch, device, mapped_bank, layout, groups, *,
                 expert_offsets=None, fixed_tokens=None,
                 resident_base=None, layer_desc=None, original_cold_bytes=0,
                 staging_buffer=None, num_banks=None, stage_slots=None):
        self.groups = groups
        self.ordered_groups = tuple(sorted(groups))
        self.experts = layout.num_experts
        self.layers = layout.num_layers
        self.slot_bytes = layout.slot_bytes
        if staging_buffer is not None:
            if num_banks is None or stage_slots is None:
                raise RuntimeContractError("Borrowed cold staging requires explicit num_banks and stage_slots.")
            need_bytes = num_banks * stage_slots * self.slot_bytes
            if staging_buffer.numel() * staging_buffer.element_size() < need_bytes:
                raise RuntimeContractError("Borrowed cold staging buffer is smaller than requested bank capacity.")
            self.num_banks = int(num_banks)
            self.stage_slots = int(stage_slots)
            self.max_banks = self.num_banks
            self.max_stage_slots = self.stage_slots
            self.staging = tuple(
                staging_buffer.narrow(0, bank * self.stage_slots * self.slot_bytes,
                                      self.stage_slots * self.slot_bytes)
                for bank in range(self.num_banks)
            )
        else:
            free_bytes = 0
            if torch.cuda.is_available():
                try:
                    free_bytes, _ = torch.cuda.mem_get_info(device)
                except RuntimeError:
                    free_bytes = 0
            # Prefer 4 staging banks x 32 slots (128 slots ~= 227 MiB) so copy_stream
            # continuously prefetches cold experts across layer boundaries without stalling
            # compute on PCIe bubbles. Fall back gracefully when VRAM is tighter.
            picked_banks, picked_slots = 2, STAGE_SLOTS
            for cand_banks, cand_slots in (
                (4, MAX_STAGE_SLOTS), (4, 24), (4, 16),
                (2, MAX_STAGE_SLOTS), (2, 16), (2, STAGE_SLOTS),
            ):
                if free_bytes >= cand_banks * cand_slots * self.slot_bytes + 64 * 1024 * 1024:
                    picked_banks, picked_slots = cand_banks, cand_slots
                    break
            self.num_banks = picked_banks
            self.stage_slots = picked_slots
            self.max_banks = self.num_banks
            self.max_stage_slots = self.stage_slots
            self.staging = torch.empty((self.num_banks, self.stage_slots * self.slot_bytes),
                                       dtype=torch.uint8, device=device).unbind()
        self.sources = mapped_bank.cold_slot_sources
        self.host_base = mapped_bank.host_address
        self.expert_offsets = expert_offsets
        self.fixed_tokens = fixed_tokens
        self.copy_stream = torch.cuda.Stream(device=device)
        self.routes_ready = torch.cuda.Event()
        self.offsets_ready = torch.cuda.Event()
        self.cold_copied = tuple(torch.cuda.Event() for _ in range(self.num_banks))
        self.cold_consumed = tuple(torch.cuda.Event() for _ in range(self.num_banks))
        self.allocation_ready = torch.cuda.Event()
        # Offset snapshots and slot maps have disjoint device storage. The copy
        # stream may read the snapshot while resident kernels use the bank.
        self.snapshot = torch.empty(self.experts + 1, dtype=torch.int32, device=device)
        self.stage_map = torch.empty((self.num_banks, self.experts + self.stage_slots),
                                     dtype=torch.int32, device=device).unbind()
        self.allocation_ready.record(torch.cuda.current_stream(device))
        self.host_offsets = torch.empty(self.experts + 1, dtype=torch.int32, pin_memory=True)
        min_slots = min(self.stage_slots, STAGE_SLOTS)
        self._chunks_per_layer = (self.experts + min_slots - 1) // min_slots
        self.host_maps = torch.empty((len(self.sources), self._chunks_per_layer, self.experts + self.stage_slots),
                                     dtype=torch.int32, pin_memory=True)
        self._offsets = (ctypes.c_int32 * (self.experts + 1)).from_address(self.host_offsets.data_ptr())
        self._map_stride = self.host_maps.shape[-1] * self.host_maps.element_size()
        if expert_offsets is not None:
            self.host_expert_offsets = torch.empty((self.layers, self.experts, 2),
                                                   dtype=torch.int64, pin_memory=True)
            self._expert_offsets = (ctypes.c_int64 * (self.layers * self.experts * 2)).from_address(
                self.host_expert_offsets.data_ptr(),
            )
        else:
            self.host_expert_offsets = None
            self._expert_offsets = None
        self._lookahead = None
        driver = ctypes.CDLL("libcuda.so.1")
        self._copy_to_host = driver.cuMemcpyDtoHAsync_v2
        self._copy_to_host.argtypes = (ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p)
        self._copy_to_device = driver.cuMemcpyHtoDAsync_v2
        self._copy_to_device.argtypes = (ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
        self._copy_d2d = driver.cuMemcpyDtoDAsync_v2
        self._copy_d2d.argtypes = (ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p)
        self._init_sparse_admit(torch, layout, resident_base, layer_desc, expert_offsets, original_cold_bytes)

    def _init_sparse_admit(self, torch, layout, resident_base, layer_desc, expert_offsets, original_cold_bytes):
        self._admit_enabled = False
        if (resident_base is None or layer_desc is None or expert_offsets is None
                or not original_cold_bytes or os.environ.get("FLAGMEGA_DISABLE_PREFILL_EXPERT_ADMIT") == "1"):
            return
        cache_stride = CACHE_HEADER + MAX_SLOTS + layout.top_k
        prefix_i64 = 2 * self.layers * self.experts
        need_bytes = (prefix_i64 + 1 + self.layers * cache_stride) * 8
        if expert_offsets.untyped_storage().nbytes() < need_bytes:
            return
        self._admit_enabled = True
        self._resident_base_ptr = int(resident_base.data_ptr())
        self._layer_res_bases = tuple(int(layer_desc[layer, 2].item()) for layer in range(self.layers))
        self._offsets_base_ptr = int(expert_offsets.data_ptr())
        self._cache_base_ptr = self._offsets_base_ptr + (prefix_i64 + 1) * 8
        self._cache_stride = cache_stride
        self._original_cold_bytes = int(original_cold_bytes)
        self._admit_layer_offsets = torch.empty(self.experts * 2, dtype=torch.int64, pin_memory=True)
        self._admit_cache_entry = torch.empty(cache_stride, dtype=torch.int64, pin_memory=True)
        self._admit_offsets_c = (ctypes.c_int64 * (self.experts * 2)).from_address(
            self._admit_layer_offsets.data_ptr()
        )
        self._admit_cache_c = (ctypes.c_int64 * cache_stride).from_address(self._admit_cache_entry.data_ptr())

    def entry_variants(self):
        entries = {}
        for index, (_, prefix, phases) in self.groups.items():
            entries[index] = (1, (prefix,))
            for offset, (phase, _, _, resident, cold) in zip((3, 4, 5), phases, strict=True):
                entries[index + offset] = (phase, (resident, cold))
        return entries

    def bind_prepared(self, entries):
        num_banks = getattr(self, "num_banks", 2)
        for index, (layer, _, _) in self.groups.items():
            prefix, = entries[index]
            per_phase = [entries[index + offset] for offset in (3, 4, 5)]
            resident = tuple(phase[0] for phase in per_phase)
            cold_banks = tuple(
                tuple(phase[1 + bank] for phase in per_phase)
                for bank in range(num_banks)
            )
            self.groups[index] = (layer, prefix, resident, cold_banks)

    @staticmethod
    def phase_grid(phase, grid, experts):
        return (QUANTIZE_STRIPES, experts, 1) if phase == 5 else grid

    def _copied_event(self, bank):
        return self.cold_copied[bank] if isinstance(self.cold_copied, tuple) else self.cold_copied

    def _submit_chunk_copy(self, bank, sources, host_map, slot_len, copy):
        staging = self.staging[bank].data_ptr()
        first = 0
        for end in range(1, len(sources) + 1):
            if end < len(sources) and sources[end] == sources[end - 1] + self.slot_bytes:
                continue
            self._check(self._copy_to_device(
                staging + first * self.slot_bytes,
                self.host_base + sources[first],
                (end - first) * self.slot_bytes,
                copy.cuda_stream,
            ))
            first = end
        self._check(self._copy_to_device(
            self.stage_map[bank].data_ptr(), host_map, 4 * slot_len, copy.cuda_stream,
        ))

    def _enqueue_next_lookahead(self, state):
        if state["enqueued"] >= len(state["queue"]):
            return
        group_index, sources, host_map, slot_len = state["queue"][state["enqueued"]]
        state["enqueued"] += 1
        num_banks = getattr(self, "num_banks", 2)
        bank = state["next_bank"]
        state["next_bank"] = (bank + 1) % num_banks
        copy = self.copy_stream
        if state["bank_consumed"][bank]:
            copy.wait_event(self.cold_consumed[bank])
        self._submit_chunk_copy(bank, sources, host_map, slot_len, copy)
        self._copied_event(bank).record(copy)
        state["in_flight"].append((group_index, bank, len(sources)))

    def begin_prefill(self, compute, active_tokens):
        """Enable zero-sync layer-ahead prefetching for large-T prefills."""
        self._lookahead = None
        if active_tokens is None or active_tokens < LOOKAHEAD_TOKEN_THRESHOLD:
            return False
        copy = self.copy_stream
        compute.wait_event(self.allocation_ready)
        copy.wait_event(self.allocation_ready)
        # One upfront handshake before layer 0 ensures prior compute/copy work
        # finished with staging/host_maps and captures current residency once.
        self.routes_ready.record(compute)
        copy.wait_event(self.routes_ready)
        expert_offsets = getattr(self, "expert_offsets", None)
        if expert_offsets is not None:
            self._check(self._copy_to_host(
                self.host_expert_offsets.data_ptr(),
                expert_offsets.data_ptr(),
                self.host_expert_offsets.numel() * self.host_expert_offsets.element_size(),
                copy.cuda_stream,
            ))
        self.offsets_ready.record(copy)
        self.offsets_ready.synchronize()

        queue = []
        counts = {}
        ordered = getattr(self, "ordered_groups", tuple(sorted(self.groups)))
        stage_slots = getattr(self, "stage_slots", STAGE_SLOTS)
        chunks_per_layer = getattr(self, "_chunks_per_layer",
                                   (self.experts + stage_slots - 1) // stage_slots)
        host_maps_base = self.host_maps.data_ptr()
        host_residency = getattr(self, "_expert_offsets", None) if expert_offsets is not None else None
        for group_index in ordered:
            layer = self.groups[group_index][0]
            resident_view = (host_residency[2 * layer * self.experts:2 * (layer + 1) * self.experts]
                             if host_residency is not None else None)
            layer_chunks = list(dense_cold_chunks(
                self.sources[layer], self.experts, resident_view, stage_slots=stage_slots,
            ))
            counts[group_index] = len(layer_chunks)
            for chunk_id, (sources, slots) in enumerate(layer_chunks):
                host_map = host_maps_base + (layer * chunks_per_layer + chunk_id) * self._map_stride
                (ctypes.c_int32 * len(slots)).from_address(host_map)[:] = slots
                queue.append((group_index, sources, host_map, len(slots)))

        num_banks = getattr(self, "num_banks", 2)
        state = {
            "queue": queue,
            "counts": counts,
            "enqueued": 0,
            "in_flight": [],
            "bank_consumed": [False] * num_banks,
            "next_bank": 0,
        }
        self._lookahead = state
        while state["enqueued"] < len(queue) and len(state["in_flight"]) < num_banks:
            self._enqueue_next_lookahead(state)
        return True

    def rebind_staging(self, staging_buffer, active_banks, active_slots):
        """Rebind active bank/slot views into a dynamically sized borrowed tail slice."""
        active_banks = int(active_banks)
        active_slots = int(active_slots)
        if not 1 <= active_banks <= self.max_banks or not STAGE_SLOTS <= active_slots <= self.max_stage_slots:
            raise RuntimeContractError(
                f"Active cold staging ({active_banks}x{active_slots}) exceeds prepared "
                f"capacity ({self.max_banks}x{self.max_stage_slots})."
            )
        need_bytes = active_banks * active_slots * self.slot_bytes
        if staging_buffer.numel() * staging_buffer.element_size() < need_bytes:
            raise RuntimeContractError("Rebound cold staging buffer is smaller than requested capacity.")
        self.num_banks = active_banks
        self.stage_slots = active_slots
        self.staging = tuple(
            staging_buffer.narrow(0, bank * active_slots * self.slot_bytes, active_slots * self.slot_bytes)
            for bank in range(active_banks)
        )

    def end_prefill(self):
        self._lookahead = None

    def _launch_lookahead(self, index, compute, launch, state):
        _, prefix, resident, cold = self.groups[index]
        launch(prefix)
        launch(index + 1)
        launch(index + 2)
        for kernel in resident:
            launch(kernel)
        for _ in range(state["counts"].get(index, 0)):
            group_index, bank, cold_count = state["in_flight"].pop(0)
            if group_index != index:
                raise RuntimeContractError(
                    f"Lookahead cold stage group mismatch: expected {index}, got {group_index}."
                )
            compute.wait_event(self._copied_event(bank))
            for kernel in cold[bank]:
                if getattr(kernel, "_accepts_stage_weights", False):
                    launch(kernel, cold_count=cold_count, stage_weights=self.staging[bank])
                else:
                    launch(kernel, cold_count=cold_count)
            self.cold_consumed[bank].record(compute)
            state["bank_consumed"][bank] = True
            self._enqueue_next_lookahead(state)

    def _prepare_sparse_admit(self, layer):
        """Rank genuinely cold prompt experts in this layer for zero-PCIe D2D cache admission."""
        count = int(self._admit_cache_c[SLOT_COUNT])
        if count <= 0:
            return None
        scored = []
        for expert, source in self.sources[layer].items():
            if source >= self._original_cold_bytes:
                continue
            start = self._offsets[expert]
            end = self._offsets[expert + 1]
            if start < 0:
                hits = (~end if end < 0 else end) - (~start)
                if hits > 0 and self._admit_offsets_c[2 * expert] < 0:
                    scored.append((hits, expert))
        if not scored:
            return None
        scored.sort(key=lambda item: (-item[0], item[1]))
        budget = min(count // 2, MAX_SPARSE_ADMIT_PER_LAYER, len(scored))
        targets = {expert: hits for hits, expert in scored[:budget]}
        # When a layer still has a cold burst (new topic / cold prompt), allow full
        # second-chance CLOCK eviction so prompt experts enter cache before decode.
        # When the prompt is already mostly warm in cache (few cold tail experts),
        # only claim unreferenced (ref=0) slots so warm decode experts stay resident.
        allow_ref_evict = len(scored) > 2
        prompt_active = set()
        for expert in range(self.experts):
            start = self._offsets[expert]
            if start >= 0:
                end = self._offsets[expert + 1]
                if (~end if end < 0 else end) > start:
                    prompt_active.add(expert)
        return {
            "targets": targets,
            "count": count,
            "hand": int(self._admit_cache_c[HAND]) % count,
            "prompt_active": prompt_active,
            "allow_ref_evict": allow_ref_evict,
            "admitted": 0,
        }

    def _admit_chunk_experts(self, layer, bank, chunk_experts, state, compute):
        """D2D-copy promoted prompt experts from staging[bank] into core dynamic slots."""
        if state is None or not state["targets"]:
            return
        count = state["count"]
        hand = state["hand"]
        prompt_active = state["prompt_active"]
        allow_ref_evict = state.get("allow_ref_evict", False)
        layer_res_base = self._layer_res_bases[layer]
        staging_ptr = int(self.staging[bank].data_ptr())
        for slot_idx, expert in enumerate(chunk_experts):
            hits = state["targets"].get(expert)
            if hits is None:
                continue
            can_sweep = allow_ref_evict or hits >= 2
            victim_slot = -1
            # Pass 1: always prefer an already-unreferenced (ref=0) slot without
            # disturbing ref=1 bits of warm experts from prior turns.
            for step in range(count):
                cand_slot = (hand + step) % count
                cand_exp = int(self._admit_cache_c[CACHE_HEADER + cand_slot])
                if cand_exp < 0 or cand_exp in prompt_active or self._admit_offsets_c[2 * cand_exp] < 0:
                    continue
                word_idx = REFERENCES + (cand_slot // 64)
                bit = 1 << (cand_slot & 63)
                ref_u64 = int(self._admit_cache_c[word_idx]) & 0xFFFFFFFFFFFFFFFF
                if not (ref_u64 & bit):
                    victim_slot = cand_slot
                    break
            # Pass 2: if every eligible slot is referenced and sweeping is allowed,
            # clear reference bits on the first sweep and evict on the second.
            if victim_slot < 0 and can_sweep:
                for step in range(2 * count):
                    cand_slot = (hand + step) % count
                    cand_exp = int(self._admit_cache_c[CACHE_HEADER + cand_slot])
                    if cand_exp < 0 or cand_exp in prompt_active or self._admit_offsets_c[2 * cand_exp] < 0:
                        continue
                    word_idx = REFERENCES + (cand_slot // 64)
                    bit = 1 << (cand_slot & 63)
                    ref_u64 = int(self._admit_cache_c[word_idx]) & 0xFFFFFFFFFFFFFFFF
                    if step < count and (ref_u64 & bit):
                        cleared = ref_u64 & ~bit
                        self._admit_cache_c[word_idx] = cleared - (1 << 64) if cleared >= (1 << 63) else cleared
                        continue
                    victim_slot = cand_slot
                    break
            if victim_slot < 0:
                continue
            old_exp = int(self._admit_cache_c[CACHE_HEADER + victim_slot])
            dest_off = int(self._admit_offsets_c[2 * old_exp])
            self._check(self._copy_d2d(
                self._resident_base_ptr + layer_res_base + dest_off,
                staging_ptr + slot_idx * self.slot_bytes,
                self.slot_bytes,
                compute.cuda_stream,
            ))
            self._admit_offsets_c[2 * old_exp] = -1
            self._admit_offsets_c[2 * expert] = dest_off
            self._admit_cache_c[CACHE_HEADER + victim_slot] = expert
            word_idx = REFERENCES + (victim_slot // 64)
            updated = (int(self._admit_cache_c[word_idx]) & 0xFFFFFFFFFFFFFFFF) | (1 << (victim_slot & 63))
            self._admit_cache_c[word_idx] = updated - (1 << 64) if updated >= (1 << 63) else updated
            prompt_active.add(expert)
            state["targets"].pop(expert, None)
            hand = (victim_slot + 1) % count
            state["admitted"] += 1
        state["hand"] = hand

    def _launch_sparse(self, index, compute, launch):
        layer, prefix, resident, cold = self.groups[index]
        copy = self.copy_stream
        compute.wait_event(self.allocation_ready)
        launch(prefix)
        self.routes_ready.record(compute)
        copy.wait_event(self.routes_ready)
        self._check(self._copy_to_host(self.host_offsets.data_ptr(), self.snapshot.data_ptr(),
                                       self.host_offsets.numel() * self.host_offsets.element_size(), copy.cuda_stream))
        admit_enabled = (
            getattr(self, "_admit_enabled", False)
            and os.environ.get("FLAGMEGA_DISABLE_PREFILL_EXPERT_ADMIT") != "1"
        )
        if admit_enabled:
            layer_off_ptr = self._offsets_base_ptr + layer * self.experts * 16
            cache_ent_ptr = self._cache_base_ptr + layer * self._cache_stride * 8
            self._check(self._copy_to_host(
                self._admit_layer_offsets.data_ptr(), layer_off_ptr, self.experts * 16, copy.cuda_stream,
            ))
            self._check(self._copy_to_host(
                self._admit_cache_entry.data_ptr(), cache_ent_ptr, self._cache_stride * 8, copy.cuda_stream,
            ))
        self.offsets_ready.record(copy)
        launch(index + 1)
        launch(index + 2)
        for kernel in resident:
            launch(kernel)

        self.offsets_ready.synchronize()
        admit_state = self._prepare_sparse_admit(layer) if admit_enabled else None
        stage_slots = getattr(self, "stage_slots", STAGE_SLOTS)
        num_banks = getattr(self, "num_banks", 2)
        for chunk_id, (sources, slots) in enumerate(
            cold_chunks(self._offsets, self.sources[layer], self.experts, stage_slots=stage_slots)
        ):
            bank = chunk_id % num_banks
            if chunk_id >= num_banks:
                copy.wait_event(self.cold_consumed[bank])
            host_map = self.host_maps.data_ptr() + chunk_id * self._map_stride
            (ctypes.c_int32 * len(slots)).from_address(host_map)[:] = slots
            self._submit_chunk_copy(bank, sources, host_map, len(slots), copy)
            copied = self._copied_event(bank)
            copied.record(copy)
            compute.wait_event(copied)
            for kernel in cold[bank]:
                if getattr(kernel, "_accepts_stage_weights", False):
                    launch(kernel, cold_count=len(sources), stage_weights=self.staging[bank])
                else:
                    launch(kernel, cold_count=len(sources))
            if admit_state is not None:
                self._admit_chunk_experts(layer, bank, slots[self.experts:], admit_state, compute)
            self.cold_consumed[bank].record(compute)
        if admit_state is not None and admit_state["admitted"] > 0:
            self._admit_cache_c[HAND] = admit_state["hand"]
            layer_off_ptr = self._offsets_base_ptr + layer * self.experts * 16
            cache_ent_ptr = self._cache_base_ptr + layer * self._cache_stride * 8
            self._check(self._copy_to_device(
                layer_off_ptr, self._admit_layer_offsets.data_ptr(), self.experts * 16, compute.cuda_stream,
            ))
            self._check(self._copy_to_device(
                cache_ent_ptr, self._admit_cache_entry.data_ptr(), self._cache_stride * 8, compute.cuda_stream,
            ))

    def launch(self, index, compute, launch):
        state = getattr(self, "_lookahead", None)
        if state is not None:
            self._launch_lookahead(index, compute, launch, state)
            return
        self._launch_sparse(index, compute, launch)

    @staticmethod
    def _check(status):
        if status:
            raise RuntimeContractError(f"CUDA expert staging copy failed with driver status {status}.")
