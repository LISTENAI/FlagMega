# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU host device validation for the cpu-aarch64 native package.

The CPU package is a host shared library, so its launch needs no CUDA context
and no device HAL resource contract. This HAL only gates the host device and
architecture; the artifact's execution-policy and ISA contract is validated by
the C++ runtime adapter, which owns the codegen descriptor.
"""

import platform

from flagmega.errors import RuntimeContractError
from flagmega.runtime.hal.base import BaseDeviceHal


class CpuDeviceHal(BaseDeviceHal):
    platform = "cpu"

    def supports_target(self, target: str) -> bool:
        return target == "cpu-aarch64"

    def prepare_process_environment(self, target: str) -> None:
        pass

    def validate_device(self, torch, device, target) -> None:
        if torch.device(device).type != "cpu":
            raise RuntimeContractError(
                f"CPU artifact target {target!r} requires a CPU device, got {device!r}."
            )
        if platform.machine().lower() not in {"arm64", "aarch64"}:
            raise RuntimeContractError(
                f"CPU Artifact requires an aarch64 host, got {platform.machine()!r}."
            )

    def minimum_workspace_bytes(self, codegen) -> int:
        return 0