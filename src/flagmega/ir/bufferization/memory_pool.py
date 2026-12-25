# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Per-function memory pools and concrete nested-call frames."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from math import prod
from typing import Any

from flagmega.errors import IRSchemaError, IRVerificationError
from flagmega.ir.bufferization.physical_buffer import AffinePlacement

EXPERT_BANK_SCHEMA = "flagmega.expert-bank/v1"
I64_MAX = (1 << 63) - 1
IQ3S_GRID_SHA256 = "bd1af4945a1717c65610b0284e4628b9a1ba3b306fae3a06f6e5f597356e349f"
STAGE_SLOT_BYTES = 1_974_272


NVFP4_GROUP_SIZE = 16
NVFP4_ENCODING_ID = 1001
NVFP4_PACK_SCHEMA = "flagmega.modelopt-expert-bank/v1"


@dataclass(frozen=True)
class NVFP4ExpertLayout:
    num_layers: int
    num_experts: int
    top_k: int
    hidden_dim: int
    intermediate_dim: int
    resident_count: int | None
    resident_ids: tuple[tuple[int, ...], ...] | None = None

    def __post_init__(self):
        dimensions = (self.num_layers, self.num_experts, self.top_k, self.hidden_dim, self.intermediate_dim)
        if (any(type(dim) is not int or dim <= 0 for dim in dimensions)
                or self.top_k > self.num_experts or self.hidden_dim % NVFP4_GROUP_SIZE
                or self.intermediate_dim % NVFP4_GROUP_SIZE
                or self.slot_bytes * self.num_layers * self.num_experts > I64_MAX):
            raise IRVerificationError("Invalid NVFP4 expert bank geometry or placement.")
        if self.resident_ids is None:
            if type(self.resident_count) is not int or not 0 <= self.resident_count <= self.num_experts:
                raise IRVerificationError("Invalid NVFP4 prefix residency.")
        else:
            rows = self.resident_ids
            if (self.resident_count is not None or not isinstance(rows, (tuple, list))
                    or len(rows) != self.num_layers):
                raise IRVerificationError("Invalid NVFP4 ranked residency.")
            for row in rows:
                if (not isinstance(row, (tuple, list))
                        or any(type(expert) is not int or not 0 <= expert < self.num_experts for expert in row)
                        or any(left >= right for left, right in zip(row, row[1:], strict=False))):
                    raise IRVerificationError("NVFP4 resident IDs must be unique and sorted per layer.")
            object.__setattr__(self, "resident_ids", tuple(tuple(row) for row in rows))

    def resident_experts(self, layer):
        return range(self.resident_count) if self.resident_ids is None else self.resident_ids[layer]

    @property
    def total_resident_count(self):
        return sum(len(self.resident_experts(layer)) for layer in range(self.num_layers))

    @property
    def projection_shapes(self):
        return ((self.intermediate_dim, self.hidden_dim), (self.intermediate_dim, self.hidden_dim),
                (self.hidden_dim, self.intermediate_dim))

    @staticmethod
    def component_bytes(rows, width):
        raw = rows * (width // 2 + width // NVFP4_GROUP_SIZE) + 4
        return (raw + 127) // 128 * 128

    @property
    def components(self):
        offset = 0
        result = []
        for rows, width in self.projection_shapes:
            nbytes = self.component_bytes(rows, width)
            result.append((offset, nbytes, width // 2, NVFP4_ENCODING_ID))
            offset += nbytes
        return tuple(result)

    @property
    def expert_bytes(self):
        return sum(component[1] for component in self.components)

    @property
    def slot_bytes(self):
        return (self.expert_bytes + 4095) // 4096 * 4096

    def to_data(self):
        data = asdict(self)
        if self.resident_ids is None:
            del data["resident_ids"]
        else:
            data["resident_ids"] = [list(row) for row in self.resident_ids]
        return data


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
    nvfp4: NVFP4ExpertLayout | None = None

    @property
    def roots(self) -> dict[str, ExpertBankRoot]:
        layout = self.nvfp4
        layers, experts, top_k, slot = ((40, 256, 8, STAGE_SLOT_BYTES) if layout is None else
                                        (layout.num_layers, layout.num_experts, layout.top_k, layout.slot_bytes))
        roots = (
            ExpertBankRoot("resident_base", "uint8", (max(128, self.resident_bytes),), 128, "resident_expert_image"),
            ExpertBankRoot("cold_mapped_base", "uint8", (max(128, self.cold_bytes),), 128, "cold_mapped_host"),
            ExpertBankRoot("layer_desc", "int64", (layers, 18), 8, "device_readonly"),
            ExpertBankRoot("expert_offsets", "int64", (layers, experts, 2), 8, "device_readonly"),
        )
        if layout is None:
            roots += (ExpertBankRoot("iq3s_grid", "int32", (512,), 4, "device_readonly"),)
        roots += (ExpertBankRoot("stage_base", "uint8", (top_k * slot,), 128, "context_stage"),)
        return {root.name: root for root in roots}

    def to_data(self) -> dict[str, object]:
        data = dict(schema=EXPERT_BANK_SCHEMA, manifest_sha256=self.manifest_sha256,
                    resident_bytes=self.resident_bytes, cold_bytes=self.cold_bytes)
        if self.nvfp4 is not None:
            data["nvfp4"] = self.nvfp4.to_data()
        return data

    @classmethod
    def from_data(cls, data: Any) -> ExpertBank:
        if (not isinstance(data, Mapping) or data.get("schema") != EXPERT_BANK_SCHEMA
                or set(data) - {"nvfp4"} != {"schema", "manifest_sha256", "resident_bytes", "cold_bytes"}):
            raise IRVerificationError("Invalid expert_bank schema.")
        digest = data["manifest_sha256"]
        sizes = data["resident_bytes"], data["cold_bytes"]
        if (not isinstance(digest, str) or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
                or any(type(size) is not int or not 0 <= size <= I64_MAX or size % 4096 for size in sizes)):
            raise IRVerificationError("Expert bank requires a manifest SHA-256 and page-aligned signed i64 extents.")
        layout = None
        if "nvfp4" in data:
            try:
                layout = NVFP4ExpertLayout(**data["nvfp4"])
            except TypeError as error:
                raise IRVerificationError("Invalid NVFP4 expert bank layout fields.") from error
            resident = layout.total_resident_count
            cold = layout.num_layers * layout.num_experts - resident
            if sizes != (resident * layout.slot_bytes, cold * layout.slot_bytes):
                raise IRVerificationError("NVFP4 image sizes disagree with the expert bank layout.")
        return cls(digest, *sizes, layout)


@dataclass(frozen=True)
class AffinePoolSize:
    """Symbolic pool size with an affine bound for nested call frames."""

    symbol: str
    lower_bound: int
    upper_bound: int
    fixed_bytes: int
    linear_bytes: int
    size_terms: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.symbol, str) or not self.symbol.isidentifier():
            raise IRSchemaError("AffinePoolSize requires a valid symbol identifier.")
        for field_name in ("lower_bound", "upper_bound", "fixed_bytes", "linear_bytes"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise IRSchemaError(f"AffinePoolSize {field_name} must be a non-negative integer.")
        if self.lower_bound >= self.upper_bound:
            raise IRSchemaError("AffinePoolSize requires lower_bound < upper_bound.")
        if self.linear_bytes == 0 and not self.size_terms:
            raise IRSchemaError("AffinePoolSize requires positive linear_bytes without size terms.")
        for base, stride in self.size_terms:
            if any(type(value) is not int or value < 0 for value in (base, stride)):
                raise IRSchemaError("AffinePoolSize terms require non-negative integer coefficients.")
            for tokens in (self.lower_bound, self.upper_bound):
                if base + stride * tokens > self.fixed_bytes + self.linear_bytes * tokens:
                    raise IRSchemaError("AffinePoolSize term exceeds the call frame bound.")
        if self.nbytes_for(self.upper_bound) != self.fixed_bytes + self.linear_bytes * self.upper_bound:
            raise IRSchemaError("AffinePoolSize upper bound differs from the call frame bound.")

    def nbytes_for(self, value: int) -> int:
        value = int(value)
        return max(base + stride * value for base, stride in self.terms)

    @property
    def terms(self) -> tuple[tuple[int, int], ...]:
        return self.size_terms or ((self.fixed_bytes, self.linear_bytes),)

    def contains(self, placement: AffinePlacement) -> bool:
        end_base = placement.start_base + placement.size_base
        end_stride = placement.start_stride + placement.size_stride
        return any(end_base <= base and end_stride <= stride for base, stride in self.terms)

    def to_data(self) -> dict[str, object]:
        data = {
            "symbol": self.symbol,
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
            "fixed_bytes": self.fixed_bytes,
            "linear_bytes": self.linear_bytes,
        }
        if self.size_terms:
            data["size_terms"] = [list(term) for term in self.size_terms]
        return data

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> AffinePoolSize:
        return cls(
            symbol=str(data["symbol"]),
            lower_bound=int(data["lower_bound"]),
            upper_bound=int(data["upper_bound"]),
            fixed_bytes=int(data["fixed_bytes"]),
            linear_bytes=int(data["linear_bytes"]),
            size_terms=tuple(tuple(term) for term in data.get("size_terms", ())),
        )


@dataclass(frozen=True)
class FunctionMemoryPool:
    memory_space: str
    scope_bytes: int
    alignment: int
    allocations: tuple[str, ...] = ()
    affine: AffinePoolSize | None = None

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
        data = {
            "memory_space": self.memory_space,
            "scope_bytes": self.scope_bytes,
            "alignment": self.alignment,
            "allocations": list(self.allocations),
        }
        if self.affine is not None:
            data["affine"] = self.affine.to_data()
        return data

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> FunctionMemoryPool:
        raw_affine = data.get("affine")
        return cls(
            str(data["memory_space"]),
            int(data["scope_bytes"]),
            int(data["alignment"]),
            tuple(str(value) for value in data.get("allocations", ())),
            affine=None if raw_affine is None else AffinePoolSize.from_data(raw_affine),
        )


@dataclass(frozen=True)
class CallMemoryPoolBinding:
    memory_space: str
    allocation: str | None
    offset: int
    scope_bytes: int
    affine: AffinePlacement | None = None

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
        data = {
            "memory_space": self.memory_space,
            "allocation": self.allocation,
            "offset": self.offset,
            "scope_bytes": self.scope_bytes,
        }
        if self.affine is not None:
            data["affine"] = self.affine.to_data()
        return data

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> CallMemoryPoolBinding:
        raw_affine = data.get("affine")
        return cls(
            str(data["memory_space"]),
            None if data.get("allocation") is None else str(data["allocation"]),
            int(data.get("offset", 0)),
            int(data.get("scope_bytes", 0)),
            affine=None if raw_affine is None else AffinePlacement.from_data(raw_affine),
        )


__all__ = ["AffinePoolSize", "CallMemoryPoolBinding", "FunctionMemoryPool"]


def nvfp4_bank(layout):
    """Bind the IR to the deterministic placement and packed representation."""
    import json
    from hashlib import sha256

    payload = json.dumps({"schema": NVFP4_PACK_SCHEMA, "layout": layout.to_data()},
                         sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = sha256(payload.encode()).hexdigest()
    # Identity covers the layout, independent of where it is materialized.
    resident = layout.total_resident_count
    cold = layout.num_layers * layout.num_experts - resident
    return ExpertBank(digest, resident * layout.slot_bytes, cold * layout.slot_bytes, layout)
