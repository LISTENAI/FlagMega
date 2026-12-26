# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Copy active NVFP4 expert slots from the pinned bank while resident MMA runs."""

import ctypes
import os
from contextlib import suppress
from math import isfinite

from flagmega.abi.programs.routed_experts import GROUPED_ACTIVATION_ROWS
from flagmega.errors import RuntimeContractError
from flagmega.runtime.memory.expert_cache import (
    CACHE_HEADER,
    HAND,
    MAX_SLOTS,
    REFERENCES,
    SLOT_COUNT,
    _profile_ranks,
)

STAGE_SLOTS = 8
MAX_STAGE_SLOTS = 32
QUANTIZE_STRIPES = 8
LOOKAHEAD_TOKEN_THRESHOLD = 8192
PREFILL_ADMIT_MAX_TOKENS = 512
MAX_CPU_EXPERT_ROWS = 32
COPY_AHEAD_MIN_TOKENS = 256
COPY_AHEAD_EXPERTS = 16
MAX_SPARSE_ADMIT_PER_LAYER = 24


def cold_stage_enabled():
    return os.environ.get("FLAGMEGA_DISABLE_ASYNC_COLD_STAGE") != "1"


def _pack_chunks(active, experts, stage_slots=STAGE_SLOTS):
    for begin in range(0, len(active), stage_slots):
        chunk = active[begin:begin + stage_slots]
        slots = [-1] * experts
        for slot, (expert, _) in enumerate(chunk):
            slots[expert] = slot
        yield [source for _, source in chunk], slots + [expert for expert, _ in chunk]


def lookahead_threshold():
    with suppress(ValueError):
        value = int(os.environ.get("FLAGMEGA_PREFILL_LOOKAHEAD_THRESHOLD", str(LOOKAHEAD_TOKEN_THRESHOLD)))
        if value > 0:
            return value
    return LOOKAHEAD_TOKEN_THRESHOLD


def _admit_token_limit():
    limit = PREFILL_ADMIT_MAX_TOKENS
    with suppress(ValueError):
        limit = int(os.environ.get("FLAGMEGA_PREFILL_ADMIT_MAX_TOKENS", str(limit)))
    return limit


def prefill_expert_admit(tokens):
    return (os.environ.get("FLAGMEGA_DISABLE_PREFILL_EXPERT_ADMIT") != "1"
            and (tokens is None or tokens < _admit_token_limit()))


def prefill_cpu_share(tokens):
    if tokens is None or tokens < 2:
        return 0.0
    default = 0.55 if tokens >= 256 else 0.0
    with suppress(ValueError):
        share = float(os.environ.get("FLAGMEGA_PREFILL_CPU_COLD_SHARE", default))
        if isfinite(share):
            return min(1.0, max(0.0, share))
    return default


def _active_cold(snapshot, sources):
    # A negative prefix entry complements the start of a cold expert.
    for expert, source in sources.items():
        start = snapshot[expert]
        end = snapshot[expert + 1]
        end = ~end if end < 0 else end
        if start < 0 and end > ~start:
            yield expert, source, ~start, end


def partition_cold_experts(snapshot, sources, share):
    active = list(_active_cold(snapshot, sources))
    light = sorted((row for row in active if row[3] - row[2] <= MAX_CPU_EXPERT_ROWS),
                   key=lambda row: (row[3] - row[2], row[0]))
    cpu = light[:int(share * len(active))]
    selected = {row[0] for row in cpu}
    return cpu, [(expert, source) for expert, source, _, _ in active if expert not in selected]


def cold_chunks(snapshot, sources, experts, *, stage_slots=STAGE_SLOTS):
    active = [(expert, source) for expert, source, _, _ in _active_cold(snapshot, sources)]
    yield from _pack_chunks(active, experts, stage_slots)


def dense_cold_chunks(sources, experts, resident_offsets=None, *, stage_slots=STAGE_SLOTS):
    """Partition all currently cold experts into fixed stage_slots batches."""
    active = [
        (expert, source) for expert, source in sources.items()
        if resident_offsets is None or resident_offsets[2 * expert] < 0
    ]
    yield from _pack_chunks(active, experts, stage_slots)


def _cold_stage_marker(kernel, spec):
    marker = getattr(kernel, "flagmega_cold_stage", None)
    if marker is None or not isinstance(marker[1], str):
        return marker
    phase, argument, experts, resident, cold = marker
    bindings = spec.get("argument_bindings", ())
    if argument not in kernel.arg_names or len(bindings) != len(kernel.arg_names):
        return None
    binding = bindings[kernel.arg_names.index(argument)]
    if binding.get("kind") != "immediate" or type(binding.get("value")) is not int:
        return None
    return phase, binding["value"], experts, resident, cold


def cold_stage_groups(kernels, specs, sources, experts):
    """Identify isolated grouped launches and their source-bound alternatives."""
    def phase_at(index):
        return _cold_stage_marker(kernels[index], specs[index]) if index < len(kernels) else None

    groups = {}
    for index, kernel in enumerate(kernels):
        marker = _cold_stage_marker(kernel, specs[index])
        if marker is None or marker[0] != 1:
            continue
        _, layer, count, prefix, _ = marker
        if count != experts or not 0 <= layer < len(sources) or not sources[layer]:
            continue
        end = index + 3
        phases = []
        while (gate := phase_at(end)) and gate[:3] == (4, layer, count):
            phases.append(gate)
            end += 1
            quantize = phase_at(end)
            if not quantize or quantize[:3] != (5, layer, count):
                break
            phases.append(quantize)
            end += 1
        down = phase_at(end)
        if not phases or not down or down[:3] != (6, layer, count):
            continue
        phases.append(down)
        end += 1
        invocation = specs[index:end]
        if (end < len(kernels)
                and specs[end].get("calls") == invocation[0].get("calls")
                and specs[end].get("call_path") == invocation[0].get("call_path")):
            invocation = specs[index:end + 1]
        if any(spec.get("calls") != invocation[0].get("calls")
               or spec.get("call_path") != invocation[0].get("call_path")
               or spec.get("requires_grid_wide_sync")
               or spec.get("stream_index", 0) or spec.get("fork_gather") or spec.get("join_gather")
               for spec in invocation):
            continue
        groups[index] = (layer, prefix, tuple(phases))
    return groups


class ColdExpertPrefillStager:
    def __init__(self, torch, device, mapped_bank, layout, groups, *,
                 expert_offsets=None, fixed_tokens=None,
                 resident_base=None, layer_desc=None, original_cold_bytes=0,
                 staging_buffer=None, num_banks=None, stage_slots=None):
        self.groups = groups
        self._packed_activation = any(
            getattr(cold, "flagmega_packed_activation", False)
            for _, _, phases in groups.values() for _, _, _, _, cold in phases
        )
        self.ordered_groups = tuple(sorted(groups))
        self.experts = layout.num_experts
        self.layers = layout.num_layers
        self.top_k = layout.top_k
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
        self._cpu = None
        self._cpu_batch = None
        self._active_tokens = None
        self._readback_stream = torch.cuda.Stream(device=device)
        self._prefetched = None
        self._bank_in_use = set()
        self._hot_cold = {}
        self._profile_ranks = _profile_ranks(os.environ.get("FLAGMEGA_EXPERT_PROFILE"), self.layers, self.experts)
        self._next_group = dict(zip(self.ordered_groups[:-1], self.ordered_groups[1:], strict=True))
        driver = ctypes.CDLL("libcuda.so.1")
        self._copy_to_host = driver.cuMemcpyDtoHAsync_v2
        self._copy_to_host.argtypes = (ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p)
        self._copy_to_device = driver.cuMemcpyHtoDAsync_v2
        self._copy_to_device.argtypes = (ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
        self._copy_d2d = driver.cuMemcpyDtoDAsync_v2
        self._copy_d2d.argtypes = (ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p)
        self._original_cold_bytes = int(original_cold_bytes)
        self._reclaim_shadow_start = getattr(mapped_bank, "reclaim_shadow_start", self._original_cold_bytes)
        self._reclaim_shadow_end = getattr(mapped_bank, "reclaim_shadow_end", self._reclaim_shadow_start)
        self._init_sparse_admit(torch, layout, resident_base, layer_desc, expert_offsets, original_cold_bytes)

    def _init_sparse_admit(self, torch, layout, resident_base, layer_desc, expert_offsets, original_cold_bytes):
        self._admit_enabled = False
        self._clock_scratch = None
        self.final_route_counts = None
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
        if self.experts == MAX_SLOTS and self.slot_bytes % 4 == 0 and torch.cuda.get_device_capability(
            expert_offsets.device,
        ) == (12, 0):
            self._clock_resident = resident_base
            self._clock_entries = expert_offsets.as_strided(
                (self.layers, cache_stride), (cache_stride, 1), expert_offsets.storage_offset() + prefix_i64 + 1,
            )
            self._clock_scratch = (
                torch.empty(self.experts, device=expert_offsets.device, dtype=torch.int64),
                torch.empty(MAX_SLOTS, device=expert_offsets.device, dtype=torch.int32),
                torch.empty(self.experts, device=expert_offsets.device, dtype=torch.int32),
            )
            self._route_counts = torch.empty(
                (self.layers, self.experts), device=expert_offsets.device, dtype=torch.int32,
            )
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
            for offset, (phase, _, _, resident, cold) in enumerate(phases, start=3):
                entries[index + offset] = (phase, (resident, cold))
        return entries

    def bind_prepared(self, entries):
        num_banks = getattr(self, "num_banks", 2)
        for index, (layer, _, phases) in self.groups.items():
            prefix, = entries[index]
            per_phase = [entries[index + offset] for offset in range(3, 3 + len(phases))]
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

    def _submit_slot_copies(self, bank, sources, copy, cached=()):
        staging = self.staging[bank].data_ptr()
        start = 0
        while start < len(sources):
            if start < len(cached) and sources[start] == cached[start]:
                start += 1
                continue
            end = start + 1
            while (end < len(sources) and sources[end] == sources[end - 1] + self.slot_bytes
                   and (end >= len(cached) or sources[end] != cached[end])):
                end += 1
            self._check(self._copy_to_device(
                staging + start * self.slot_bytes,
                self.host_base + sources[start],
                (end - start) * self.slot_bytes,
                copy.cuda_stream,
            ))
            start = end

    def _submit_chunk_copy(self, bank, sources, host_map, slot_len, copy, cached=()):
        self._submit_slot_copies(bank, sources, copy, cached)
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
        self._wait_to_write_bank(bank)
        self._submit_chunk_copy(bank, sources, host_map, slot_len, copy)
        self._copied_event(bank).record(copy)
        state["in_flight"].append((group_index, bank, len(sources), host_map))

    def _copy_ahead_enabled(self):
        tokens = getattr(self, "_active_tokens", None)
        setting = os.environ.get("FLAGMEGA_PREFILL_COPY_AHEAD")
        return setting == "1" or (setting is None and tokens is not None and tokens >= COPY_AHEAD_MIN_TOKENS)

    def begin_prefill(self, compute, active_tokens, *, warmup_prompt_tokens=0):
        """Enable zero-sync layer-ahead prefetching for large-T prefills."""
        self._lookahead = None
        self._active_tokens = active_tokens
        self._prefetched = None
        self.final_route_counts = None
        self._warm_clock = (
            bool(getattr(self, "_clock_scratch", None))
            and warmup_prompt_tokens > _admit_token_limit()
            and os.environ.get("FLAGMEGA_PREFILL_FINAL_CLOCK_ADMIT", "1") != "0"
            and prefill_cpu_share(active_tokens) == 0
        )
        if self._warm_clock:
            self.final_route_counts = self._route_counts
        if active_tokens is None or active_tokens < lookahead_threshold():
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

    def bind_cpu(self, offload):
        self._cpu = offload

    def begin_cpu(self, pool_roots, names, indices, arguments):
        cpu = self._cpu
        if self._lookahead is None and cpu is not None and prefill_cpu_share(self._active_tokens):
            roots = {**pool_roots, **{names[i]: value for i, value in zip(indices, arguments, strict=True)}}
            self._cpu_batch = cpu.begin(self._active_tokens, roots)

    def captures_cpu_hidden(self, index):
        return self._cpu_batch is not None and index in self._cpu_batch.capture_indices

    def capture_cpu_hidden(self, index, compute):
        if self._cpu_batch is not None:
            self._cpu_batch.capture(index, compute)

    def drain_prefill(self):
        try:
            if self._cpu_batch is not None:
                self._cpu_batch.drain()
        finally:
            self._readback_stream.synchronize()
            self.copy_stream.synchronize()

    def end_prefill(self):
        self._lookahead = None
        self._cpu_batch = None
        self._active_tokens = None
        self._prefetched = None
        self._warm_clock = False

    def close(self):
        if self._cpu is not None:
            self._cpu.close()

    def _plan_clock_warmup(self, layer):
        from flagmega.runtime.backends.triton.precompiled_cubins import launch_helper_kernel

        def _load():
            from flagmega.runtime.backends.triton.kernels.nvidia.sm120.prefill_clock import plan_clock_warmup

            return plan_clock_warmup

        return launch_helper_kernel(
            "prefill_clock.plan_clock_warmup",
            _load,
            (1,),
            (
                self.snapshot,
                self.expert_offsets[layer],
                self._clock_entries[layer],
                *self._clock_scratch,
                self._route_counts[layer],
            ),
            {},
            device=self.snapshot.device,
        )

    def _copy_clock_warmup(self, layer, bank, cold_count):
        from flagmega.runtime.backends.triton.precompiled_cubins import launch_helper_kernel

        def _load():
            from flagmega.runtime.backends.triton.kernels.nvidia.sm120.prefill_clock import copy_staged_clock_rows

            return copy_staged_clock_rows

        destinations, _, copied = self._clock_scratch
        stripes = 32
        return launch_helper_kernel(
            "prefill_clock.copy_staged_clock_rows",
            _load,
            (cold_count, stripes),
            (
                self._clock_resident,
                self.staging[bank],
                self.stage_map[bank],
                destinations,
                copied,
                self._layer_res_bases[layer],
                self.slot_bytes // 4,
                2048,
                stripes,
            ),
            {},
            device=self._clock_resident.device,
        )

    def _publish_clock_warmup(self, layer):
        from flagmega.runtime.backends.triton.precompiled_cubins import launch_helper_kernel

        def _load():
            from flagmega.runtime.backends.triton.kernels.nvidia.sm120.prefill_clock import publish_clock_warmup

            return publish_clock_warmup

        _, replacements, copied = self._clock_scratch
        return launch_helper_kernel(
            "prefill_clock.publish_clock_warmup",
            _load,
            (1,),
            (self.expert_offsets[layer], self._clock_entries[layer], replacements, copied),
            {},
            device=replacements.device,
        )

    def _active_projections(self, kernels):
        # Every wave before down projects and quantizes one contiguous route range.
        # The down launch still consumes the complete active route prefix.
        tokens = getattr(self, "_active_tokens", None)
        if len(kernels) <= 3 or tokens is None:
            return kernels
        waves = -(-(tokens * self.top_k) // GROUPED_ACTIVATION_ROWS)
        if getattr(self, "_packed_activation", False) and waves > 1:
            return kernels
        return (*kernels[:-1][:2 * waves], kernels[-1])

    def _cold_projections(self, kernels, expert_ids):
        if getattr(self, "_packed_activation", False) and len(expert_ids) <= 64:
            def prefix(expert):
                value = self._offsets[expert]
                return ~value if value < 0 else value

            routes = sum(prefix(expert + 1) - prefix(expert) for expert in expert_ids)
            if routes <= GROUPED_ACTIVATION_ROWS:
                return (*kernels[:2], kernels[-1])
        return self._active_projections(kernels)

    def _launch_lookahead(self, index, compute, launch, state):
        layer, prefix, resident, cold = self.groups[index]
        launch(prefix)
        chunks = state["counts"].get(index, 0)
        packed = getattr(self, "_packed_activation", False) and chunks > 0
        if packed:
            self._snapshot_sparse(layer, compute, self._readback_stream, admit_enabled=False)
        warm_clock = getattr(self, "_warm_clock", False)
        if warm_clock:
            self._plan_clock_warmup(layer)
        launch(index + 1)
        launch(index + 2)
        for kernel in self._active_projections(resident):
            launch(kernel)
        if packed:
            self.offsets_ready.synchronize()
        for _ in range(chunks):
            group_index, bank, cold_count, host_map = state["in_flight"].pop(0)
            if group_index != index:
                raise RuntimeContractError(
                    f"Lookahead cold stage group mismatch: expected {index}, got {group_index}."
                )
            compute.wait_event(self._copied_event(bank))
            expert_ids = ((ctypes.c_int32 * cold_count).from_address(host_map + 4 * self.experts)
                          if packed else ())
            projections = (self._cold_projections(cold[bank], expert_ids) if packed
                           else self._active_projections(cold[bank]))
            for kernel in projections:
                if getattr(kernel, "_accepts_stage_weights", False):
                    launch(kernel, cold_count=cold_count, stage_weights=self.staging[bank])
                else:
                    launch(kernel, cold_count=cold_count)
            if warm_clock:
                self._copy_clock_warmup(layer, bank, cold_count)
            self.cold_consumed[bank].record(compute)
            self._bank_in_use.add(bank)
            self._enqueue_next_lookahead(state)
        if warm_clock and chunks:
            self._publish_clock_warmup(layer)

    def _prepare_sparse_admit(self, layer):
        """Rank genuinely cold prompt experts in this layer for zero-PCIe D2D cache admission."""
        count = int(self._admit_cache_c[SLOT_COUNT])
        if count <= 0:
            return None
        scored = []
        for expert, source in self.sources[layer].items():
            if self._reclaim_shadow_start <= source < self._reclaim_shadow_end:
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

    def _snapshot_sparse(self, layer, compute, copy, *, admit_enabled):
        self.routes_ready.record(compute)
        copy.wait_event(self.routes_ready)
        self._check(self._copy_to_host(self.host_offsets.data_ptr(), self.snapshot.data_ptr(),
                                       self.host_offsets.numel() * self.host_offsets.element_size(), copy.cuda_stream))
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

    def _launch_sparse(self, index, compute, launch):
        layer, prefix, resident, cold = self.groups[index]
        copy = self.copy_stream
        batch = getattr(self, "_cpu_batch", None)
        cpu = batch.for_group(index, compute) if batch is not None and len(resident) == 3 else None
        compute.wait_event(self.allocation_ready)
        launch(prefix)
        admit_enabled = (
            getattr(self, "_admit_enabled", False)
            and not getattr(self, "_warm_clock", False)
            and prefill_expert_admit(getattr(self, "_active_tokens", None))
        )
        copy_ahead = self._copy_ahead_enabled()
        readback = cpu.stream if cpu is not None else self._readback_stream if copy_ahead else copy
        self._snapshot_sparse(layer, compute, readback, admit_enabled=admit_enabled)
        launch(index + 1)
        if cpu is not None:
            cpu.copy_routes(compute)
        launch(index + 2)
        for kernel in self._active_projections(resident):
            launch(kernel)

        self.offsets_ready.synchronize()
        offload = None
        if cpu is not None:
            selected, gpu_experts = partition_cold_experts(
                self._offsets, self.sources[layer], prefill_cpu_share(self._active_tokens),
            )
            if selected:
                offload = cpu.submit(selected)
        else:
            gpu_experts = [
                (expert, source) for expert, source, _, _ in _active_cold(self._offsets, self.sources[layer])
            ]
        cached = self._reuse_copy_ahead(index, gpu_experts, compute) if copy_ahead else ()
        self._launch_sparse_chunks(layer, compute, launch, gpu_experts, cold, cached, admit_enabled=admit_enabled)
        if copy_ahead:
            self._enqueue_copy_ahead(index, layer)
        if offload is not None:
            cpu.combine(offload, compute, launch, index + 6)
            return True
        return False

    def _reuse_copy_ahead(self, index, experts, compute):
        if self._prefetched is None or self._prefetched[0] != index:
            return ()
        _, ahead = self._prefetched
        self._prefetched = None
        if not experts:
            # A borrowed bank may be returned as soon as the compute stream finishes.
            compute.wait_event(self._copied_event(0))
        positions = {entry: slot for slot, entry in enumerate(experts)}
        for slot, entry in enumerate(ahead[:len(experts)]):
            prior = positions.get(entry)
            if prior is not None:
                displaced = experts[slot]
                experts[slot], experts[prior] = experts[prior], experts[slot]
                positions[entry] = slot
                positions[displaced] = prior
        return tuple(source for _, source in ahead)

    def _wait_to_write_bank(self, bank):
        if bank in self._bank_in_use:
            self.copy_stream.wait_event(self.cold_consumed[bank])
            self._bank_in_use.remove(bank)

    def _enqueue_copy_ahead(self, index, layer):
        active = sorted(_active_cold(self._offsets, self.sources[layer]), key=lambda row: (row[2] - row[3], row[0]))
        self._hot_cold[layer] = [(expert, source) for expert, source, _, _ in active[:COPY_AHEAD_EXPERTS]]
        next_group = self._next_group.get(index)
        if next_group is None:
            return
        next_layer = self.groups[next_group][0]
        ahead = self._hot_cold.get(next_layer)
        if ahead is None:
            # Seed the first prompt with original cold slots. Later prompts
            # use the observed route counts for this layer.
            ahead = [(expert, source) for expert, source in self.sources[next_layer].items()
                     if source < self._original_cold_bytes]
            if self._profile_ranks:
                missing = self.layers * self.experts
                ahead.sort(key=lambda entry: self._profile_ranks.get((next_layer, entry[0]), missing))
        ahead = ahead[:min(self.stage_slots, COPY_AHEAD_EXPERTS)]
        if ahead:
            copy = self.copy_stream
            copy.wait_event(self.allocation_ready)
            self._wait_to_write_bank(0)
            self._submit_slot_copies(0, [source for _, source in ahead], copy)
            self._copied_event(0).record(copy)
            self._prefetched = (next_group, ahead)

    def _launch_sparse_chunks(self, layer, compute, launch, gpu_experts, cold, cached, *, admit_enabled):
        copy = self.copy_stream
        admit_state = self._prepare_sparse_admit(layer) if admit_enabled else None
        warm_clock = getattr(self, "_warm_clock", False)
        if warm_clock:
            self._plan_clock_warmup(layer)
        stage_slots = getattr(self, "stage_slots", STAGE_SLOTS)
        num_banks = getattr(self, "num_banks", 2)
        for chunk_id, (sources, slots) in enumerate(
            _pack_chunks(gpu_experts, self.experts, stage_slots)
        ):
            bank = chunk_id % num_banks
            self._wait_to_write_bank(bank)
            map_id = layer * self._chunks_per_layer + chunk_id
            host_map = self.host_maps.data_ptr() + map_id * self._map_stride
            (ctypes.c_int32 * len(slots)).from_address(host_map)[:] = slots
            self._submit_chunk_copy(bank, sources, host_map, len(slots), copy, cached if chunk_id == 0 else ())
            copied = self._copied_event(bank)
            copied.record(copy)
            compute.wait_event(copied)
            for kernel in self._cold_projections(cold[bank], slots[self.experts:]):
                if getattr(kernel, "_accepts_stage_weights", False):
                    launch(kernel, cold_count=len(sources), stage_weights=self.staging[bank])
                else:
                    launch(kernel, cold_count=len(sources))
            if admit_state is not None:
                self._admit_chunk_experts(layer, bank, slots[self.experts:], admit_state, compute)
            if warm_clock:
                self._copy_clock_warmup(layer, bank, len(sources))
            self.cold_consumed[bank].record(compute)
            self._bank_in_use.add(bank)
        if warm_clock and gpu_experts:
            self._publish_clock_warmup(layer)
        self._publish_sparse_admit(layer, admit_state, compute)

    def _publish_sparse_admit(self, layer, admit_state, compute):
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
            return False
        return self._launch_sparse(index, compute, launch)

    @staticmethod
    def _check(status):
        if status:
            raise RuntimeContractError(f"CUDA expert staging copy failed with driver status {status}.")
