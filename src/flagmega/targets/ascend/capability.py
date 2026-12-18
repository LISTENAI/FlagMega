# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Instruction capabilities and resource limits of an Ascend 910 die."""

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, fields
from typing import ClassVar

from flagmega.errors import IRSchemaError


@dataclass(frozen=True)
class Ascend910Capability:
    schema: ClassVar[str] = "flagmega.ascend-910-capability/v1"
    # Weight layout support is a compiler contract outside the instruction feature set.
    supports_planar_q4: ClassVar[bool] = True
    arch: str = "c220"
    cube_core_num: int = 24
    vector_core_num: int = 48
    warp_size: int = 32
    max_threads_per_block: int = 1024
    max_threads_per_sm: int = 2048
    max_registers_per_sm: int = 65536
    max_shared_memory_bytes: int = 192 * 1024
    supports_fp8: bool = False
    supports_fp8_mma: bool = False
    supports_async_copy: bool = False
    supports_tma: bool = False
    supports_warp_specialize: bool = False
    supports_mma_v3: bool = False
    supports_cooperative_grid: bool = False
    supports_grid_sync: bool = False

    def __post_init__(self) -> None:
        if self.arch != "c220":
            raise IRSchemaError("Ascend910Capability requires the c220 architecture.")
        for field in fields(self):
            if field.name == "arch":
                continue
            value = getattr(self, field.name)
            if field.name.startswith("supports_"):
                if type(value) is not bool:
                    raise IRSchemaError(f"Ascend capability {field.name} must be bool.")
            elif type(value) is not int or value <= 0:
                raise IRSchemaError(f"Ascend capability {field.name} must be a positive integer.")
        if self.max_threads_per_block > self.max_threads_per_sm:
            raise IRSchemaError("Ascend max_threads_per_block cannot exceed max_threads_per_sm.")

    @property
    def package_profile(self) -> str:
        return f"ascend-{self.arch}"

    @property
    def features(self) -> frozenset[str]:
        return frozenset(field.name.removeprefix("supports_") for field in fields(self)
                         if field.name.startswith("supports_") and getattr(self, field.name))

    def missing(self, requirements: Iterable[object]) -> tuple[str, ...]:
        return tuple(sorted(set(map(str, requirements)) - self.features))

    def supports(self, requirements: Iterable[object]) -> bool:
        return not self.missing(requirements)

    def to_data(self) -> dict[str, object]:
        return {"schema": self.schema, **asdict(self)}

    def to_snapshot(self) -> dict[str, object]:
        return self.to_data()

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> "Ascend910Capability":
        if data.get("schema") != cls.schema:
            raise IRSchemaError(f"Unsupported Ascend capability schema {data.get('schema')!r}.")
        return cls(**{name: value for name, value in data.items() if name != "schema"})
