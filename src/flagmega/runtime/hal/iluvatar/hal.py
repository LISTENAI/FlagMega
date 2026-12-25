# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""COREX device validation and resident launch contract."""

import logging
import os
import re
from dataclasses import replace

from flagmega.errors import RuntimeContractError
from flagmega.runtime.hal.base import BaseDeviceHal


class IluvatarDeviceHal(BaseDeviceHal):
    platform = "iluvatar"
    shared_memory_limits = {"iluvatar-bi-v150": 131072, "iluvatar-mr100": 131072}
    warp_size = 64

    def prepare_process_environment(self, target):
        # The driver reads this once at initialization. Lazy loading has caused
        # faults inside the device grid barrier on BI-V150.
        setting = os.environ.setdefault("CUDA_MODULE_LOADING", "0")
        logging.getLogger(__name__).info("%s CUDA_MODULE_LOADING=%s", target, setting)

    def validate_device(self, torch, device, target):
        super().validate_device(torch, device, target)
        capability = tuple(torch.cuda.get_device_capability(torch.device(device)))
        if capability != (7, 1):
            raise RuntimeContractError(f"Artifact target {target} requires capability (7, 1), got {capability}.")
        if not getattr(torch, "corex", False):
            raise RuntimeContractError(f"Artifact target {target} requires COREX PyTorch.")
        if target == "iluvatar-mr100":
            name = torch.cuda.get_device_properties(torch.device(device)).name
            if re.fullmatch(r"(?:iluvatar[ _-]*)?mr[ _-]*v?100", name.strip(), re.IGNORECASE) is None:
                raise RuntimeContractError(f"Artifact target {target} requires an MR100, got {name!r}.")

    def build_resource_contract(self, codegen, target, *, requires_grid_wide_sync=False, device=None, **kwargs):
        available_sm_count = None
        if requires_grid_wide_sync:
            import torch

            target_device = device if device is not None else torch.cuda.current_device()
            available_sm_count = int(torch.cuda.get_device_properties(target_device).multi_processor_count)
        return replace(super().build_resource_contract(
            codegen, target, requires_grid_wide_sync=requires_grid_wide_sync, **kwargs),
            registers_per_thread_limit=256, register_file_capacity_per_sm=262144,
            warp_size=self.warp_size, cooperative_launch_admission=False,
            available_sm_count=available_sm_count, reports_ptxas_resource_fields=False,
            spill_tolerance_bytes=128,
        )
