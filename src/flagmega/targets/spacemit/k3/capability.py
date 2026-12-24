# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-hart SpacemiT K3 CPU execution geometry."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class SpacemitK3Capability:
    package_profile: str = "spacemit_k3"
    warp_size: int = 1
    max_threads_per_block: int = 1
    max_shared_memory_bytes: int = 0
    max_registers_per_sm: int = 0

    def to_snapshot(self):
        return asdict(self)

    @property
    def features(self):
        return frozenset({"rvv", "ime2"})

    def supports(self, requirements):
        return not (set(requirements) - self.features)
