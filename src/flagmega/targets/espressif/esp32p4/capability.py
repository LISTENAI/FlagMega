# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-hart ESP32-P4 Linux execution geometry."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class EspressifEsp32p4Capability:
    package_profile: str = "espressif_esp32p4"
    warp_size: int = 1
    max_threads_per_block: int = 1
    max_shared_memory_bytes: int = 0
    max_registers_per_sm: int = 0

    def to_snapshot(self):
        return asdict(self)

    @property
    def features(self):
        return frozenset()

    def supports(self, requirements):
        return not (set(requirements) - self.features)
