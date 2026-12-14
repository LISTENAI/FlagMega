# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagMega target registry."""

from flagmega.targets.base import Target, get_target, register_target, target_names
from flagmega.targets.nvidia_sm90 import NvidiaSm90Target, Sm90Capability
from flagmega.targets.nvidia_sm120 import NvidiaSm120Target, NvidiaSm120Machine, Sm120Capability
from flagmega.targets.ftt import FttTarget
from flagmega.targets.ftt_options import FttTargetOptions, PyFttTargetOptions
from flagmega.targets.pyftt import PyFttTarget
from flagmega.targets.machine import FttTargetMachine
from flagmega.targets.nvidia.machine import NvidiaSm89Machine, NvidiaSm90Machine
from flagmega.targets.topology import (
    DEVICE_TOPOLOGY_SCHEMA,
    DeviceTopologyProfile,
    H800_SXM_132SM,
    H20_SXM_78SM,
    RTX_4090_128SM,
    RTX_5060TI_36SM,
    RTX_5090_170SM,
    bound_transfer_pipeline_to_shared_memory,
    cost_model_from_topology,
    default_cooperative_placement,
    detect_device_topology,
    detect_device_topology_for_target,
    resolve_device_topology,
    topology_preset_names,
)
from flagmega.targets.iluvatar_bi_v150 import (
    IluvatarBiV150Capability,
    IluvatarBiV150Machine,
    IluvatarBiV150Target,
    IluvatarTargetConfig,
)
from flagmega.targets.nvidia_sm89 import NvidiaSm89Target
from flagmega.targets.amd_gfx1100 import AmdGfx1100Target
from flagmega.targets.amd_gfx1201 import AmdGfx1201Target

register_target(NvidiaSm90Target())
register_target(NvidiaSm120Target())
register_target(IluvatarBiV150Target())
register_target(NvidiaSm89Target())
register_target(AmdGfx1100Target())
register_target(AmdGfx1201Target())

__all__ = [
    "DEVICE_TOPOLOGY_SCHEMA",
    "DeviceTopologyProfile",
    "H800_SXM_132SM",
    "H20_SXM_78SM",
    "RTX_4090_128SM",
    "RTX_5060TI_36SM",
    "RTX_5090_170SM",
    "bound_transfer_pipeline_to_shared_memory",
    "cost_model_from_topology",
    "default_cooperative_placement",
    "detect_device_topology",
    "detect_device_topology_for_target",
    "resolve_device_topology",
    "topology_preset_names",
    "IluvatarBiV150Capability",
    "IluvatarBiV150Machine",
    "IluvatarBiV150Target",
    "IluvatarTargetConfig",
    "FttTargetOptions",
    "PyFttTargetOptions",
    "FttTargetMachine",
    "FttTarget",
    "PyFttTarget",
    "NvidiaSm89Machine",
    "NvidiaSm90Target",
    "NvidiaSm90Machine",
    "NvidiaSm120Target",
    "NvidiaSm120Machine",
    "Sm120Capability",
    "Sm90Capability",
    "Target",
    "get_target",
    "register_target",
    "target_names",
]
