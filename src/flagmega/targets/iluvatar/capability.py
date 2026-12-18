# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Iluvatar BI-V150 capability profile."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from flagmega.errors import IRSchemaError


@dataclass(frozen=True)
class IluvatarBiV150Capability:
    """The capabilities exposed by the BI-V150 COREX compiler/runtime."""

    compute_capability: tuple[int, int] = (7, 1)
    warp_size: int = 64
    max_threads_per_block: int = 4096
    max_threads_per_sm: int = 8192
    max_registers_per_sm: int = 262144
    max_shared_memory_bytes: int = 131072
    supports_fp8_mma: bool = False
    supports_fp8: bool = True
    supports_async_copy: bool = True
    supports_flat_sme_count_wait: bool = True
    supports_cooperative_grid: bool = True
    supports_tma: bool = True
    supports_warp_specialize: bool = True
    supports_grid_sync: bool = True
    supports_mma_v3: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "compute_capability", tuple(self.compute_capability))
        if self.compute_capability != (7, 1):
            raise IRSchemaError("IluvatarBiV150Capability requires compute capability (7, 1).")
        for name in ("warp_size", "max_threads_per_block", "max_threads_per_sm",
                     "max_registers_per_sm", "max_shared_memory_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise IRSchemaError(f"IluvatarBiV150Capability {name} must be positive.")
        if self.max_threads_per_block > self.max_threads_per_sm:
            raise IRSchemaError("BI-V150 max_threads_per_block cannot exceed max_threads_per_sm.")
        for name in ("supports_fp8_mma", "supports_fp8", "supports_async_copy",
                     "supports_cooperative_grid", "supports_tma", "supports_warp_specialize",
                     "supports_grid_sync", "supports_mma_v3"):
            if type(getattr(self, name)) is not bool:
                raise IRSchemaError(f"IluvatarBiV150Capability {name} must be bool.")

    @property
    def features(self) -> frozenset[str]:
        values = {"fp8"} if self.supports_fp8 else set()
        for enabled, name in (
            (self.supports_fp8_mma, "fp8_mma"),
            (self.supports_async_copy, "async_copy"),
            (self.supports_cooperative_grid, "cooperative_grid"),
            (self.supports_tma, "tma"),
            (self.supports_warp_specialize, "warp_specialize"),
            (self.supports_grid_sync, "grid_sync"),
            (self.supports_mma_v3, "mma_v3"),
        ):
            if enabled:
                values.add(name)
        return frozenset(values)

    def missing(self, requirements: Iterable[object]) -> tuple[str, ...]:
        return tuple(sorted({str(value) for value in requirements} - self.features))

    def supports(self, requirements: Iterable[object]) -> bool:
        return not self.missing(requirements)

    def to_data(self) -> dict[str, object]:
        return {
            "schema": "flagmega.iluvatar-bi-v150-capability/v1",
            "compute_capability": list(self.compute_capability),
            "warp_size": self.warp_size,
            "max_threads_per_block": self.max_threads_per_block,
            "max_threads_per_sm": self.max_threads_per_sm,
            "max_registers_per_sm": self.max_registers_per_sm,
            "max_shared_memory_bytes": self.max_shared_memory_bytes,
            "supports_fp8_mma": self.supports_fp8_mma,
            "supports_fp8": self.supports_fp8,
            "supports_async_copy": self.supports_async_copy,
            "supports_cooperative_grid": self.supports_cooperative_grid,
            "supports_tma": self.supports_tma,
            "supports_warp_specialize": self.supports_warp_specialize,
            "supports_grid_sync": self.supports_grid_sync,
            "supports_mma_v3": self.supports_mma_v3,
        }

    def to_snapshot(self) -> dict[str, object]:
        return self.to_data()

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> IluvatarBiV150Capability:
        if data.get("schema") != "flagmega.iluvatar-bi-v150-capability/v1":
            raise IRSchemaError(f"Unsupported BI-V150 capability schema {data.get('schema')!r}.")
        return cls(
            compute_capability=tuple(data["compute_capability"]),
            warp_size=data["warp_size"],
            max_threads_per_block=data["max_threads_per_block"],
            max_threads_per_sm=data["max_threads_per_sm"],
            max_registers_per_sm=data["max_registers_per_sm"],
            max_shared_memory_bytes=data["max_shared_memory_bytes"],
            supports_fp8_mma=data["supports_fp8_mma"],
            supports_fp8=data["supports_fp8"],
            supports_async_copy=data["supports_async_copy"],
            supports_cooperative_grid=data["supports_cooperative_grid"],
            supports_tma=data["supports_tma"],
            supports_warp_specialize=data["supports_warp_specialize"],
            supports_grid_sync=data["supports_grid_sync"],
            supports_mma_v3=data["supports_mma_v3"],
        )
