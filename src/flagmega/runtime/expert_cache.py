# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Layout of the runtime-only suffix of an NVFP4 expert offset table."""

import struct

from flagmega.errors import ArtifactError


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


def cache_tables(layout, offsets, resident_address, cold_bytes, *, extended_descriptors=None, dynamic_slots=None,
                 victim_layers=None):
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
    shadow_base = cold_bytes
    descriptors = tuple(struct.iter_unpack("<18q", extended_descriptors)) if extended_descriptors else ()
    for layer in range(layout.num_layers):
        start = layer * layout.num_experts
        resident = [(offset, expert) for expert, (offset, _) in
                    enumerate(pairs[start:start + layout.num_experts]) if offset >= 0]
        resident.sort()
        if descriptors:
            resident_base, _, cold_base, _ = descriptors[layer][2:6]
        if dynamic_slots is not None:
            count = min(dynamic_slots, len(resident))
        elif descriptors:
            count = min(16, len(resident))
        else:
            count = min(128, len(resident) * 2 // 3)
        if count < layout.top_k or len(resident) == layout.num_experts:
            count = 0
        dynamic = resident[len(resident) - count:]
        if victim_layers is not None:
            victims = victim_layers[layer]
            by_expert = {expert: offset for offset, expert in resident}
            if (len(victims) != min(dynamic_slots, len(resident))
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
