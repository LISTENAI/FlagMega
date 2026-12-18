# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend device validation and NPU compilation options."""

from dataclasses import replace

from flagmega.errors import ArtifactError, RuntimeContractError
from flagmega.runtime.core.device_backend import device_namespace
from flagmega.runtime.hal.base import BaseDeviceHal, DeviceProperties


class AscendDeviceHal(BaseDeviceHal):
    platform = "ascend"
    shared_memory_limits = {"ascend-910": 192 * 1024}

    def supports_target(self, target):
        return target.startswith("ascend-")

    def validate_device(self, torch, device, target):
        if str(device).partition(":")[0] != "npu":
            raise RuntimeContractError(f"Executable target {target!r} requires an NPU, got {device!r}.")
        try:
            namespace = device_namespace(torch, device)
        except ImportError as error:
            raise RuntimeContractError("An Ascend artifact requires torch_npu.") from error
        if not namespace.is_available():
            raise RuntimeContractError(f"Executable target {target!r} requires a visible NPU.")
        properties = namespace.get_device_properties(torch.device(device))
        cube_cores = getattr(properties, "cube_core_num", None)
        if not str(properties.name).startswith("Ascend910") or not cube_cores or cube_cores < 1:
            raise RuntimeContractError(f"Artifact target {target!r} requires an Ascend 910, got {properties.name!r}.")
        return

    def query_device_properties(self, device, target):
        import torch

        namespace = device_namespace(torch, device)
        props = namespace.get_device_properties(torch.device(device))
        index = torch.device(device).index
        return DeviceProperties(self.platform, namespace.current_device() if index is None else index,
                                props.cube_core_num, 0, None, self.shared_memory_capacity(target), 0, 0)

    def build_resource_contract(self, codegen, target, *, requires_grid_wide_sync=False, **kwargs):
        if requires_grid_wide_sync:
            raise RuntimeContractError("Ascend runtime does not support the GPU grid-wide barrier ABI.")
        return replace(super().build_resource_contract(codegen, target, **kwargs),
                       reports_ptxas_resource_fields=False, forbid_spills=False, uses_gpu_occupancy=False)

    def compilation_options(self, contract, target, *, num_stages=None, **kwargs):
        return super().compilation_options(
            contract, target, num_stages=1 if num_stages is None else num_stages, **kwargs,
        )

    def triton_program_grid(self, grid, partition, device):
        if partition.get("persistent_ascend"):
            import torch

            properties = device_namespace(torch, device).get_device_properties(device)
            return min(int(properties.vector_core_num), partition["tasks_per_owner"]), 1, 1
        return grid

    def triton_program_options(self, module, target, device, spec, grid, contract, context):
        from flagmega.abi.platforms.ascend.geometry import ascend_npu_options
        from flagmega.abi.programs.contracts import ascend_launch_options

        contract, options = super().triton_program_options(module, target, device, spec, grid, contract, context)
        partition = spec.get("task_owner_partition", {})
        selected = ascend_launch_options(spec, error_type=ArtifactError)
        stages = selected.pop("num_stages", None)
        declared = spec.get("compile_options")
        if stages is None:
            stages = partition.get("ascend_num_stages")
            if stages is None and declared is not None:
                stages = ascend_launch_options(declared, error_type=ArtifactError).get("num_stages")
        if stages is not None:
            checked = ascend_launch_options({"num_stages": stages}, error_type=ArtifactError)
            options["num_stages"] = checked["num_stages"]
        if declared is not None:
            verify_ascend_compile_options(declared, options)
        if "ascend_npu_options" in partition:
            options.update(ascend_npu_options(partition["ascend_npu_options"]))
        options.update(selected)
        return contract, options



def verify_ascend_compile_options(declared, options):
    from collections.abc import Mapping

    from flagmega.abi.programs.contracts import ascend_launch_options

    if not isinstance(declared, Mapping) or set(declared) != {"num_stages"}:
        raise ArtifactError("Invalid checked Ascend program compile options.")
    if ascend_launch_options(declared, error_type=ArtifactError)["num_stages"] != options.get("num_stages"):
        raise ArtifactError("Ascend pipeline stages conflict with normal prepare.")
