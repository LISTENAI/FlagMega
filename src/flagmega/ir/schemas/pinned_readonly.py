# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Byte layout and constant recipe identity of a readonly arena."""

from dataclasses import dataclass, fields, replace
from hashlib import sha256
from itertools import pairwise

from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization.alias import AliasKind
from flagmega.ir.bufferization.descriptor import BufferDescriptor
from flagmega.ir.bufferization.physical_buffer import PhysicalBuffer
from flagmega.ir.bufferization.verify import verify_buffer_plan
from flagmega.ir.core.model import _canonical_json
from flagmega.ir.types.chip_sharding import ChipShardingSignature, chip_sharding_signature
from flagmega.ir.types.distributed_storage import DistributedBufferStorageKind


def is_readonly_view(buffer):
    alias = getattr(buffer, "alias", None)
    return alias is not None and alias.kind == AliasKind.VIEW and bool(alias.source)


@dataclass(frozen=True)
class ReadonlyOwner:
    buffer: BufferDescriptor
    chip_sharding: ChipShardingSignature
    storage_kind: DistributedBufferStorageKind
    recipe_fingerprints: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class PinnedReadonlyPlan:
    segment_nbytes: int
    alignment: int
    owners: tuple[ReadonlyOwner, ...]

    def __post_init__(self):
        allocations = sorted(
            {owner.buffer.mem_span.buffer for owner in self.owners},
            key=lambda allocation: allocation.offset,
        )
        if (self.segment_nbytes < 0 or self.alignment <= 0
                or any(allocation.offset % allocation.alignment
                       or allocation.offset + allocation.nbytes > self.segment_nbytes
                       for allocation in allocations)
                or any(left.offset + left.nbytes > right.offset for left, right in pairwise(allocations))):
            raise IRVerificationError("Pinned readonly plan has overlapping, misaligned, or out-of-bounds allocations.")

    @property
    def physical_by_owner(self) -> dict[str, PhysicalBuffer]:
        return {owner.buffer.id: owner.buffer.mem_span.buffer for owner in self.owners}

    def verify_matches(self, other: "PinnedReadonlyPlan", *, stage: str) -> None:
        if (self.segment_nbytes, self.alignment) != (other.segment_nbytes, other.alignment):
            raise IRVerificationError("Pinned readonly segment extent or alignment differs.", stage=stage)
        expected = {owner.buffer.id: owner for owner in self.owners}
        actual = {owner.buffer.id: owner for owner in other.owners}
        if expected.keys() != actual.keys():
            raise IRVerificationError(
                f"Pinned readonly owners differ (missing={sorted(expected.keys() - actual.keys())}, "
                f"unexpected={sorted(actual.keys() - expected.keys())}).", stage=stage,
            )
        for identity, owner in actual.items():
            if owner != expected[identity]:
                baseline = expected[identity]
                differences = [field.name for field in fields(owner)
                               if getattr(owner, field.name) != getattr(baseline, field.name)]
                if "buffer" in differences:
                    differences.extend(field.name for field in fields(owner.buffer)
                                       if getattr(owner.buffer, field.name) != getattr(baseline.buffer, field.name))
                raise IRVerificationError(
                    f"Pinned readonly layout, offset or constant fingerprint differs for {identity!r} "
                    f"({', '.join(differences)}).", stage=stage, node_id=identity,
                )


def readonly_plan(module, buffers, *, segment_nbytes, alignment) -> PinnedReadonlyPlan:
    recipes = {recipe.id: recipe for recipe in module.constant_recipes}
    assets = {}
    bank_fields = {}
    for node in module.nodes:
        if node.op == "builtin.const_asset":
            recipe, output = node.attrs["recipe"], node.attrs["output"]
        elif node.metadata.get("bufferized_from") == "builtin.const_asset":
            recipe, output = node.metadata["constant_recipe"], node.metadata["constant_output"]
        else:
            if node.op in {"builtin.parameter_bank", "tir.parameter_bank"}:
                for field in node.attrs["schema"].fields:
                    bank_fields[f"{node.id}.{field.name}"] = sha256(
                        _canonical_json(field.to_data()).encode()
                    ).hexdigest()
            continue
        constant = recipes[recipe]
        assets[node.id] = f"{constant.fingerprint}:{constant.outputs.index(output)}"

    owners = []
    for buffer in buffers:
        if buffer.storage != "rdata" or is_readonly_view(buffer):
            continue
        sources = tuple((key, assets[key]) for key in (buffer.weight_key, *buffer.fused_weight_keys) if key in assets)
        if len(buffer.fused_weight_keys) > 1:
            group = buffer.rdata_group
            if group not in bank_fields:
                raise IRVerificationError(
                    f"Fused readonly owner {buffer.id!r} has no parameter-bank field program.", stage=module.stage,
                )
            sources += ((group, bank_fields[group]),)
        chip = chip_sharding_signature(buffer.distributed_type)
        storage_kind = buffer.distributed_storage_kind
        # Canonical-global storage exposes identical bytes to all block
        # geometries. Compact storage retains its full component ABI.
        if buffer.distributed_storage_kind is DistributedBufferStorageKind.CANONICAL_GLOBAL:
            buffer = replace(buffer, distributed_type=None,
                             distributed_storage_kind=DistributedBufferStorageKind.COMPACT_LOCAL)
        physical = replace(buffer.mem_span.buffer, id="readonly")
        buffer = replace(buffer, mem_span=replace(buffer.mem_span, buffer=physical))
        owners.append(ReadonlyOwner(buffer, chip, storage_kind, sources))
    return PinnedReadonlyPlan(segment_nbytes, alignment, tuple(sorted(owners, key=lambda owner: owner.buffer.id)))


def extract_pinned_readonly_plan(module) -> PinnedReadonlyPlan:
    plan = verify_buffer_plan(module)
    return readonly_plan(
        module, plan.buffers, segment_nbytes=plan.rdata_bytes, alignment=plan.memory_space_map["rdata"].granularity,
    )
