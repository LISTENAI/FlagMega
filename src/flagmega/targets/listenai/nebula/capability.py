# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile-time geometry reported by the FlagTree ListenAI backend."""

from dataclasses import asdict, dataclass
from typing import ClassVar


@dataclass(frozen=True)
class ListenAINebulaCapability:
    schema: ClassVar[str] = "flagmega.listenai-nebula-capability/v1"
    arch: str = "listenai-nebula"
    core_count: int = 1
    warp_size: int = 1
    max_threads_per_block: int = 1024
    max_shared_memory_bytes: int = 2 * 1024 * 1024
    singleton_mesh_axis_is_static: bool = True
    supports_device_barrier: bool = False

    def __post_init__(self) -> None:
        if self.arch != "listenai-nebula":
            raise ValueError("ListenAINebulaCapability requires the listenai-nebula architecture.")
        for name in ("core_count", "warp_size", "max_threads_per_block", "max_shared_memory_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"ListenAI capability {name} must be a positive integer.")
        for name in ("singleton_mesh_axis_is_static", "supports_device_barrier"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"ListenAI capability {name} must be a boolean.")

    @property
    def package_profile(self) -> str:
        return "listenai-nebula"

    @property
    def features(self) -> frozenset[str]:
        return frozenset()

    def supports(self, requirements) -> bool:
        return not (set(requirements) - self.features)

    def to_snapshot(self) -> dict[str, object]:
        return {"schema": self.schema, **asdict(self)}
