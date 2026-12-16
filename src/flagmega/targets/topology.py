# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Device resources and scheduling costs independent of instruction legality."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace
from math import inf

from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.errors import IRSchemaError, StageError
from flagmega.ir import DimConst, Placement
from flagmega.passes.auto_distributed.operation_cost import DistributedOperationCostModel

DEVICE_TOPOLOGY_SCHEMA = "flagmega.device-topology/v1"


@dataclass(frozen=True)
class DeviceTopologyProfile:
    profile_id: str
    sm_count: int
    l2_cache_bytes: int
    dram_bandwidth_gbps: float
    clock_mhz: int
    warpgroup_warps: int = 4
    simt_fma_per_sm_cycle: int = 64
    grid_sync_cycles: int = 2200
    ordinary_launch_cycles: int = 2800
    tensor_core_mac_per_sm_cycle: int = 2048
    dp4a_mac_per_sm_cycle: int = 256
    inter_chip_bandwidth_gbps: float = 200.0
    inter_chip_collective_latency_cycles: int = 8000

    def __post_init__(self) -> None:
        if not isinstance(self.profile_id, str) or not self.profile_id.strip():
            raise IRSchemaError("Device topology profile_id must be a non-empty string.")
        bandwidth_fields = ("dram_bandwidth_gbps", "inter_chip_bandwidth_gbps")
        for name in bandwidth_fields:
            bandwidth = getattr(self, name)
            if type(bandwidth) not in (int, float) or not 0 < bandwidth < inf:
                raise IRSchemaError(f"Device topology {name} must be finite and positive.")
        for item in fields(self):
            if item.name in ("profile_id", *bandwidth_fields):
                continue
            value = getattr(self, item.name)
            allows_zero = item.name == "inter_chip_collective_latency_cycles"
            if type(value) is not int or value < (0 if allows_zero else 1):
                constraint = "non-negative" if allows_zero else "positive"
                raise IRSchemaError(f"Device topology {item.name} must be a {constraint} integer.")

    def to_data(self) -> dict[str, object]:
        return {"schema": DEVICE_TOPOLOGY_SCHEMA, **asdict(self)}

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> DeviceTopologyProfile:
        required = {"schema", "profile_id", "sm_count", "l2_cache_bytes",
                    "dram_bandwidth_gbps", "clock_mhz"}
        allowed = {"schema", *(item.name for item in fields(cls))}
        if (not isinstance(data, Mapping) or data.get("schema") != DEVICE_TOPOLOGY_SCHEMA
                or not required <= data.keys() <= allowed):
            raise IRSchemaError("Invalid or unsupported device topology profile.")
        return cls(**{item.name: data[item.name] for item in fields(cls) if item.name in data})


# Link rates are unidirectional. Startup cycles are cost-model inputs.
H800_SXM_132SM = DeviceTopologyProfile("nvidia-h800-sxm", 132, 52_428_800, 3352.32, 1755)
H20_SXM_78SM = DeviceTopologyProfile(
    "nvidia-h20-sxm", 78, 62_914_560, 4000.0, 1980,
    tensor_core_mac_per_sm_cycle=512, inter_chip_bandwidth_gbps=450.0,
    inter_chip_collective_latency_cycles=7920,
)
RTX_4090_128SM = DeviceTopologyProfile(
    "nvidia-rtx4090", 128, 75_497_472, 1008.0, 2520,
    tensor_core_mac_per_sm_cycle=256, inter_chip_bandwidth_gbps=31.5,
    inter_chip_collective_latency_cycles=37800,
)
RTX_5060TI_36SM = DeviceTopologyProfile(
    "nvidia-rtx5060ti", 36, 33_554_432, 448.0, 2572,
    tensor_core_mac_per_sm_cycle=256, inter_chip_bandwidth_gbps=31.5,
    inter_chip_collective_latency_cycles=38580,
)
RTX_5090_170SM = DeviceTopologyProfile(
    "nvidia-rtx5090", 170, 100_663_296, 1792.0, 2407,
    tensor_core_mac_per_sm_cycle=256, inter_chip_bandwidth_gbps=63.0,
    inter_chip_collective_latency_cycles=36105,
)
ASCEND_910C_24AIC = DeviceTopologyProfile("ascend-910c-24aic", 24, 201_326_592, 1555.0, 1600)
# Defaults from FlagTree's Ascend 910B cost model. Live detection can replace L2.
ASCEND_910B_24AIC = DeviceTopologyProfile("ascend-910b-24aic", 24, 201_326_592, 1638.4, 1850)
ASCEND_910B_20AIC = replace(ASCEND_910B_24AIC, profile_id="ascend-910b-20aic", sm_count=20)

_PRESETS = {profile.profile_id: profile for profile in (
    H800_SXM_132SM, H20_SXM_78SM, RTX_4090_128SM, RTX_5060TI_36SM, RTX_5090_170SM,
    ASCEND_910C_24AIC, ASCEND_910B_24AIC, ASCEND_910B_20AIC,
)}

_NVIDIA_PRESET_BY_CC_AND_SM: dict[tuple[int, int, int], tuple[str, DeviceTopologyProfile]] = {
    (9, 0, 132): ("h800", H800_SXM_132SM),
    (9, 0, 78): ("h20", H20_SXM_78SM),
    (8, 9, 128): ("4090", RTX_4090_128SM),
    (12, 0, 36): (r"5060\s*ti", RTX_5060TI_36SM),
    (12, 0, 170): ("5090", RTX_5090_170SM),
}


def topology_preset_names() -> tuple[str, ...]:
    """Return sorted registered DeviceTopologyProfile preset IDs."""
    return tuple(sorted(_PRESETS))


def detect_device_topology(
    *,
    device: int | str | None = None,
    target_name: str | None = None,
    expected_platform: str | None = None,
    expected_compute_capability: tuple[int, int] | None = None,
    default_profile: DeviceTopologyProfile | None = None,
) -> DeviceTopologyProfile:
    """Resolve a preset or fill in a profile from live device properties."""
    if expected_platform == "ascend":
        return _detect_ascend_topology(device, target_name, default_profile)
    unavailable = "Automatic topology detection (--topology auto) requires an available CUDA device."
    try:
        import torch
    except ImportError as error:
        raise StageError(unavailable) from error

    selected_device = 0 if device is None else device
    try:
        available = torch.cuda.is_available()
        props = torch.cuda.get_device_properties(selected_device) if available else None
    except (RuntimeError, AssertionError, ValueError, TypeError, OSError) as error:
        raise StageError(f"Could not query CUDA device {selected_device!r} for --topology auto: {error}") from error
    if props is None:
        raise StageError(unavailable)

    major, minor = int(props.major), int(props.minor)
    if expected_platform == "nvidia" and expected_compute_capability is not None:
        if getattr(torch.version, "hip", None) is not None:
            raise StageError(f"Live device uses ROCm, which does not match NVIDIA target {target_name!r}.")
        expected_major, expected_minor = expected_compute_capability
        if (major, minor) != (expected_major, expected_minor):
            raise StageError(
                f"Live CUDA device compute capability ({props.major}.{props.minor}) does not match "
                f"target {target_name!r} ({expected_major}.{expected_minor})."
            )

    sm_count = int(props.multi_processor_count)
    preset = _NVIDIA_PRESET_BY_CC_AND_SM.get((major, minor, sm_count))
    if preset is not None:
        model, profile = preset
        name = re.sub(r"[\W_]+", " ", str(getattr(props, "name", "")).casefold())
        if re.search(rf"\b{model}\b", name):
            return profile
    fallback = default_profile or H800_SXM_132SM
    return replace(
        fallback,
        profile_id=f"auto-{target_name or 'device'}-{sm_count}sm",
        sm_count=sm_count,
        l2_cache_bytes=int(getattr(props, "L2_cache_size", 0) or fallback.l2_cache_bytes),
    )


def _detect_ascend_topology(device, target_name, default_profile) -> DeviceTopologyProfile:
    unavailable = "Automatic topology detection (--topology auto) requires an available Ascend NPU."
    selected_device = 0 if device is None else device
    try:
        import torch
        if not hasattr(torch, "npu"):
            import torch_npu  # noqa: F401
        props = torch.npu.get_device_properties(selected_device) if torch.npu.is_available() else None
    except ImportError as error:
        raise StageError(unavailable) from error
    except (RuntimeError, AssertionError, ValueError, TypeError, OSError) as error:
        raise StageError(f"Could not query Ascend NPU {selected_device!r} for --topology auto: {error}") from error
    if props is None:
        raise StageError(unavailable)

    name = str(getattr(props, "name", "")).casefold()
    aic = int(getattr(props, "cube_core_num", 0) or 0)
    l2 = int(getattr(props, "L2_cache_size", 0) or 0)
    if aic == 24 and ("93" in name or "910c" in name):
        return ASCEND_910C_24AIC
    if "910b" in name:
        preset = {24: ASCEND_910B_24AIC, 20: ASCEND_910B_20AIC}.get(aic)
        if preset is not None:
            return replace(preset, l2_cache_bytes=l2 or preset.l2_cache_bytes)
    fallback = default_profile or ASCEND_910C_24AIC
    count = aic or fallback.sm_count
    return replace(fallback, profile_id=f"auto-{target_name or 'ascend'}-{count}aic",
                   sm_count=count, l2_cache_bytes=l2 or fallback.l2_cache_bytes)


def detect_device_topology_for_target(target, *, device: int | str | None = None) -> DeviceTopologyProfile:
    machine = getattr(target, "machine", None)
    capability = getattr(machine, "capability", None) or getattr(target, "capability", None)
    return detect_device_topology(
        device=device,
        target_name=getattr(target, "name", None),
        expected_platform=getattr(target, "codegen_platform", None),
        expected_compute_capability=getattr(capability, "compute_capability", None),
        default_profile=getattr(machine, "topology", None),
    )


def resolve_device_topology(
    spec_or_profile: DeviceTopologyProfile | str | None,
    *,
    default: DeviceTopologyProfile | str = H800_SXM_132SM,
    expected_platform: str | None = None,
) -> DeviceTopologyProfile:
    profile = default if spec_or_profile is None else spec_or_profile
    if isinstance(profile, str) and profile in _PRESETS:
        profile = _PRESETS[profile]
    if not isinstance(profile, DeviceTopologyProfile):
        raise IRSchemaError(f"Unknown device topology profile {profile!r}.")
    platform = profile.profile_id.removeprefix("auto-").partition("-")[0]
    if expected_platform and platform in {"nvidia", "ascend", "amd", "iluvatar"} and platform != expected_platform:
        raise IRSchemaError(f"Topology profile {profile.profile_id!r} does not match target platform {expected_platform!r}.")
    return profile


def default_cooperative_placement(topology: DeviceTopologyProfile) -> Placement:
    count = topology.sm_count
    if count < 8:
        return Placement((1, count), "yx", "bb")
    # Prefer power-of-two columns with at least four rows, then retain the
    # largest even number of rows that fits on the device.
    x = min(16, 1 << ((count // 4).bit_length() - 1))
    y = (count // x) & ~1
    return Placement((y, x), "yx", "bb")


def _reconfigure_topology_target(
    target, topology: DeviceTopologyProfile | str, *, placement: Placement | None = None,
):
    topology = resolve_device_topology(topology, expected_platform=target.codegen_platform)
    options = target.options
    if placement is not None:
        options = replace(options, placements=(placement,))
    elif not target._explicit_placement:
        options = replace(options, placements=(default_cooperative_placement(topology),))
    # Distribution and its cost models are rebuilt from topology and options.
    configured = type(target)(
        target.machine.capability,
        topology=topology,
        options=options,
        vectorization_policy=target.vectorization_policy,
        selection_policy=target.selection_policy,
        bufferization_policy=target.bufferization_policy,
        packing_policy=target.packing_policy,
        tir_lowering_policy=target.tir_lowering_policy,
        microkernel_selection_policy=target.microkernel_selection_policy,
        triton_implementation_model=target.triton_implementation_model,
    )
    # Passing options to rebuild the target also carries implicit placements.
    configured._explicit_placement = target._explicit_placement or placement is not None
    return _rebind_tir_selection_policy(target, configured)


def _rebind_tir_selection_policy(target, configured):
    from flagmega.codegen.triton.selection import TritonTirSelectionPolicy

    policy = target.tir_selection_policy
    if type(policy) is TritonTirSelectionPolicy and policy.workspace_annotator == target.machine.annotate_workspaces:
        policy = TritonTirSelectionPolicy(configured.machine.annotate_workspaces, policy.registry)
    configured.tir_selection_policy = policy
    return configured


def cost_model_from_topology(
    topology: DeviceTopologyProfile, *, resident_ctas_per_sm: int = 1,
) -> DistributedOperationCostModel:
    bandwidth = max(1, round(topology.dram_bandwidth_gbps / (topology.clock_mhz * 1e-3)))
    inter_chip_bandwidth = max(1, round(topology.inter_chip_bandwidth_gbps / (topology.clock_mhz * 1e-3)))
    identity = f"topology.{topology.profile_id}/v1"
    if topology == H800_SXM_132SM:
        # Preserve the calibrated cost catalog used by existing checkpoints.
        bandwidth = 1908
        identity = "nvidia.h800-target-op-cost/v3"
    return DistributedOperationCostModel(
        block_local_read_bytes_per_cycle=1024,
        block_local_write_bytes_per_cycle=1024,
        block_local_latency_cycles=20,
        elementwise_elements_per_cycle=128,
        simt_fma_per_cycle=topology.simt_fma_per_sm_cycle,
        tensor_core_mac_per_cycle=topology.tensor_core_mac_per_sm_cycle,
        dp4a_mac_per_cycle=topology.dp4a_mac_per_sm_cycle,
        inter_chip_read_bytes_per_cycle=inter_chip_bandwidth,
        inter_chip_write_bytes_per_cycle=inter_chip_bandwidth,
        inter_chip_collective_latency_cycles=topology.inter_chip_collective_latency_cycles,
        chip_global_read_bytes_per_cycle=bandwidth,
        chip_global_write_bytes_per_cycle=bandwidth,
        chip_global_latency_cycles=300,
        block_synchronization_cycles=25,
        grid_synchronization_cycles=topology.grid_sync_cycles,
        physical_sm_count=topology.sm_count,
        resident_ctas_per_sm=resident_ctas_per_sm,
        identity=identity,
    )


def bound_transfer_pipeline_to_shared_memory(
    implementation: TritonImplementation, capability,
) -> TritonImplementation:
    """Reduce resizable rings to the deepest pipeline that can fit in shared memory."""
    pipeline = implementation.transfer_pipeline
    workspaces = implementation.shared_workspaces
    if pipeline is None or pipeline.capacity is None or pipeline.capacity < 3 or not workspaces:
        return implementation
    budget = capability.max_shared_memory_bytes
    total_bytes = sum(workspace.maximum_nbytes for workspace in workspaces)
    if total_bytes <= budget:
        return implementation

    capacity = pipeline.capacity
    is_ring = tuple(bool(workspace.type.shape and workspace.type.shape[0] == DimConst(capacity))
                    for workspace in workspaces)
    ring_bytes = sum(workspace.maximum_nbytes for workspace, ring in zip(workspaces, is_ring) if ring)
    if not ring_bytes:
        return implementation
    fixed_bytes = total_bytes - ring_bytes
    stage_bytes = ring_bytes // capacity
    depth = min(capacity - 1, (budget - fixed_bytes) // stage_bytes)
    logical_stages = implementation.parameters.get("num_stages")
    if (type(logical_stages) is int and 0 < logical_stages < capacity
            and capacity == 1 << (logical_stages - 1).bit_length() and depth >= 2):
        # Keep the storage alignment of catalogs that pad their logical ring
        # depth to a power of two.
        depth = 1 << (depth.bit_length() - 1)
    if depth < 2:
        # Keep the original resource contract for the target's legality checks.
        return implementation

    resized = tuple(
        replace(workspace, type=replace(workspace.type, shape=(DimConst(depth), *workspace.type.shape[1:])))
        if ring else workspace
        for workspace, ring in zip(workspaces, is_ring)
    )
    parameters = dict(implementation.parameters)
    if "num_stages" in parameters or implementation.family == "dense_matmul":
        parameters["num_stages"] = depth
    return replace(implementation, parameters=parameters, shared_workspaces=resized,
                   transfer_pipeline=replace(pipeline, capacity=depth))


__all__ = [
    "ASCEND_910B_20AIC",
    "ASCEND_910B_24AIC",
    "ASCEND_910C_24AIC",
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
]
