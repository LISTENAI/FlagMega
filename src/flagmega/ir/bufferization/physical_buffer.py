# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Identity-bearing physical storage objects for bufferized TIR."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from flagmega.errors import IRSchemaError
from flagmega.ir.types.dim_expr import Dimension, DimensionLike, dim


@dataclass(frozen=True)
class AffinePlacement:
    """Symbolic affine byte interval ``[o + k*S, (o+c) + (k+a)*S)`` in one arena."""

    symbol: str
    start_base: int
    start_stride: int
    size_base: int
    size_stride: int

    def __post_init__(self) -> None:
        if not isinstance(self.symbol, str) or not self.symbol.isidentifier():
            raise IRSchemaError("AffinePlacement requires a valid symbol identifier.")
        for field_name in ("start_base", "start_stride", "size_base", "size_stride"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise IRSchemaError(f"AffinePlacement {field_name} must be a non-negative integer.")

    def start_at(self, value: int) -> int:
        return self.start_base + self.start_stride * int(value)

    def size_at(self, value: int) -> int:
        return self.size_base + self.size_stride * int(value)

    def to_data(self) -> dict[str, object]:
        return {
            "symbol": self.symbol,
            "start_base": self.start_base,
            "start_stride": self.start_stride,
            "size_base": self.size_base,
            "size_stride": self.size_stride,
        }

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> AffinePlacement:
        return cls(
            symbol=str(data["symbol"]),
            start_base=int(data["start_base"]),
            start_stride=int(data["start_stride"]),
            size_base=int(data["size_base"]),
            size_stride=int(data["size_stride"]),
        )


@dataclass(frozen=True)
class PhysicalBuffer:
    """One allocation identity, independent from logical Buffer views.

    ``start`` is the allocation's byte start in its memory-space arena and
    ``size`` is its allocation extent.  Distinct PhysicalBuffers may reuse the
    same arena range when their lifetimes do not overlap; that is allocator
    reuse, not semantic aliasing.
    """

    id: str
    memory_space: str
    size: Dimension
    alignment: int
    start: Dimension = dim(0)
    function: str | None = None
    live_start: int | None = None
    live_end: int | None = None
    role: str = "workspace"
    affine: AffinePlacement | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "size", dim(self.size).simplify())
        object.__setattr__(self, "start", dim(self.start).simplify())
        if not self.id or not self.memory_space:
            raise IRSchemaError("PhysicalBuffer requires non-empty id and memory_space.")
        if isinstance(self.alignment, bool) or self.alignment <= 0 or self.alignment & (self.alignment - 1):
            raise IRSchemaError("PhysicalBuffer alignment must be a positive power of two.")
        if self.size.minimum is not None and self.size.minimum < 0:
            raise IRSchemaError("PhysicalBuffer size cannot be negative.")
        if self.start.minimum is not None and self.start.minimum < 0:
            raise IRSchemaError("PhysicalBuffer start cannot be negative.")
        if (self.live_start is None) != (self.live_end is None):
            raise IRSchemaError("PhysicalBuffer lifetime requires both live_start and live_end.")
        if self.live_start is not None and self.live_end < self.live_start:
            raise IRSchemaError("PhysicalBuffer live_end cannot precede live_start.")
        if self.affine is not None and (
            self.affine.start_base % self.alignment or self.affine.start_stride % self.alignment
        ):
            raise IRSchemaError("PhysicalBuffer affine start base and stride must satisfy alignment.")

    @property
    def nbytes(self) -> int:
        return self.size.fixed_value

    @property
    def offset(self) -> int:
        return self.start.fixed_value

    def with_start(self, start: DimensionLike) -> PhysicalBuffer:
        return replace(self, start=dim(start))

    def to_data(self) -> dict[str, object]:
        data = {
            "id": self.id,
            "memory_space": self.memory_space,
            "size": self.size.to_data(),
            "alignment": self.alignment,
            "start": self.start.to_data(),
            "function": self.function,
            "live_start": self.live_start,
            "live_end": self.live_end,
            "role": self.role,
        }
        if self.affine is not None:
            data["affine"] = self.affine.to_data()
        return data

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> PhysicalBuffer:
        raw_affine = data.get("affine")
        return cls(
            id=str(data["id"]),
            memory_space=str(data["memory_space"]),
            size=_dimension_from_data(data.get("size", data.get("nbytes", 0))),
            alignment=int(data["alignment"]),
            start=_dimension_from_data(data.get("start", data.get("offset", 0))),
            function=None if data.get("function") is None else str(data["function"]),
            live_start=None if data.get("live_start") is None else int(data["live_start"]),
            live_end=None if data.get("live_end") is None else int(data["live_end"]),
            role=str(data.get("role", "workspace")),
            affine=None if raw_affine is None else AffinePlacement.from_data(raw_affine),
        )


def _dimension_from_data(value: Any) -> Dimension:
    return Dimension.from_data(value) if isinstance(value, Mapping) else dim(int(value))


# Compatibility spelling for code written against buffer-plan/v2.  Allocation
# is a state of a PhysicalBuffer, not a second kind of storage object.
PhysicalAllocation = PhysicalBuffer


__all__ = ["AffinePlacement", "PhysicalAllocation", "PhysicalBuffer"]
