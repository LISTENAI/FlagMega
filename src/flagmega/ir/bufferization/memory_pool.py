# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Per-function memory pools and concrete nested-call frames."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Any, Mapping

from flagmega.errors import IRSchemaError, IRVerificationError


EXPERT_BANK_SCHEMA = "flagmega.expert-bank/v1"
I64_MAX = (1 << 63) - 1
IQ3S_GRID_SHA256 = "bd1af4945a1717c65610b0284e4628b9a1ba3b306fae3a06f6e5f597356e349f"
STAGE_SLOT_BYTES = 1_974_272


@dataclass(frozen=True)
class ExpertBankRoot:
    name: str
    dtype: str
    shape: tuple[int, ...]
    alignment: int
    provenance: str

    @property
    def nbytes(self) -> int:
        return prod(self.shape) * {"uint8": 1, "int32": 4, "int64": 8}[self.dtype]

    def to_data(self) -> dict[str, object]:
        return dict(dtype=self.dtype, shape=list(self.shape), alignment=self.alignment,
                    provenance=self.provenance, byte_offset=0)


@dataclass(frozen=True)
class ExpertBank:
    """One placement and its stable, zero-displacement runtime roots."""

    manifest_sha256: str
    resident_bytes: int
    cold_bytes: int

    @property
    def roots(self) -> dict[str, ExpertBankRoot]:
        return {root.name: root for root in (
            ExpertBankRoot("resident_base", "uint8", (max(128, self.resident_bytes),), 128, "resident_expert_image"),
            ExpertBankRoot("cold_mapped_base", "uint8", (max(128, self.cold_bytes),), 128, "cold_mapped_host"),
            ExpertBankRoot("layer_desc", "int64", (40, 18), 8, "device_readonly"),
            ExpertBankRoot("expert_offsets", "int64", (40, 256, 2), 8, "device_readonly"),
            ExpertBankRoot("iq3s_grid", "int32", (512,), 4, "device_readonly"),
            ExpertBankRoot("stage_base", "uint8", (8 * STAGE_SLOT_BYTES,), 128, "context_stage"),
        )}

    def to_data(self) -> dict[str, object]:
        return dict(schema=EXPERT_BANK_SCHEMA, manifest_sha256=self.manifest_sha256,
                    resident_bytes=self.resident_bytes, cold_bytes=self.cold_bytes)

    @classmethod
    def from_data(cls, data: Any) -> ExpertBank:
        if (not isinstance(data, Mapping) or data.get("schema") != EXPERT_BANK_SCHEMA
                or set(data) != {"schema", "manifest_sha256", "resident_bytes", "cold_bytes"}):
            raise IRVerificationError("Invalid expert_bank schema.")
        digest = data["manifest_sha256"]
        sizes = data["resident_bytes"], data["cold_bytes"]
        if (not isinstance(digest, str) or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
                or any(type(size) is not int or not 0 <= size <= I64_MAX or size % 4096 for size in sizes)):
            raise IRVerificationError("Expert bank requires a manifest SHA-256 and page-aligned signed i64 extents.")
        return cls(digest, *sizes)


@dataclass(frozen=True)
class FunctionMemoryPool:
    memory_space: str
    scope_bytes: int
    alignment: int
    allocations: tuple[str, ...] = ()

    @property
    def requires_binding(self) -> bool:
        """Empty allocations still need a base pointer in a function call."""
        return bool(self.scope_bytes or self.allocations)

    def __post_init__(self) -> None:
        if not self.memory_space:
            raise IRSchemaError("A function memory pool requires a memory-space identity.")
        if isinstance(self.scope_bytes, bool) or self.scope_bytes < 0:
            raise IRSchemaError("Function memory-pool size cannot be negative.")
        if (
            isinstance(self.alignment, bool)
            or self.alignment <= 0
            or self.alignment & (self.alignment - 1)
        ):
            raise IRSchemaError("Function memory-pool alignment must be a power of two.")
        if len(set(self.allocations)) != len(self.allocations):
            raise IRSchemaError("Function memory-pool allocations must be unique.")

    def to_data(self) -> dict[str, object]:
        return {
            "memory_space": self.memory_space,
            "scope_bytes": self.scope_bytes,
            "alignment": self.alignment,
            "allocations": list(self.allocations),
        }

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> FunctionMemoryPool:
        return cls(
            str(data["memory_space"]),
            int(data["scope_bytes"]),
            int(data["alignment"]),
            tuple(str(value) for value in data.get("allocations", ())),
        )


@dataclass(frozen=True)
class CallMemoryPoolBinding:
    memory_space: str
    allocation: str | None
    offset: int
    scope_bytes: int

    def __post_init__(self) -> None:
        if not self.memory_space:
            raise IRSchemaError("A call memory-pool binding requires a memory space.")
        if (
            isinstance(self.offset, bool)
            or isinstance(self.scope_bytes, bool)
            or self.offset < 0
            or self.scope_bytes < 0
        ):
            raise IRSchemaError("Call memory-pool offsets and sizes cannot be negative.")
        if self.allocation is None and (self.offset or self.scope_bytes):
            raise IRSchemaError("A non-empty call memory-pool frame requires an allocation.")

    def to_data(self) -> dict[str, object]:
        return {
            "memory_space": self.memory_space,
            "allocation": self.allocation,
            "offset": self.offset,
            "scope_bytes": self.scope_bytes,
        }

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> CallMemoryPoolBinding:
        return cls(
            str(data["memory_space"]),
            None if data.get("allocation") is None else str(data["allocation"]),
            int(data.get("offset", 0)),
            int(data.get("scope_bytes", 0)),
        )


__all__ = ["CallMemoryPoolBinding", "FunctionMemoryPool"]
