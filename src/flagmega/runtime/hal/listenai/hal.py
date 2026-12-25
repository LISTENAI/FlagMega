# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Device and SRAM contracts for ListenAI's simulator-backed Triton runtime."""

import atexit
import os
import sys
from contextlib import contextmanager, suppress
from dataclasses import replace

from flagmega.errors import RuntimeContractError
from flagmega.runtime.hal.base import BaseDeviceHal, DeviceProperties

# FlagTree labels the same NPU target either way depending on the compiler
# wrapper that produced the kernel metadata.
_FLAGTREE_NPU_BACKENDS = frozenset({"listenai", "npu"})


class ListenAIDeviceHal(BaseDeviceHal):
    platform = "listenai"
    shared_memory_limits = {"listenai-nebula": 2 * 1024 * 1024}
    warp_size = 1
    source_root_dtypes = {"float16": 2, "bfloat16": 2, "float32": 4, "int32": 4}

    def __init__(self):
        # Read-only packed weights are copied once per active ListenAI runtime
        # process. Values are owning DeviceBuffers keyed by the host pool
        # identity. Typed source roots reuse these bases because the FlagTree
        # simulator DeviceBuffer ABI has no alias constructor. Call-graph
        # runtimes are short-lived per program, so cleanup belongs to process
        # shutdown rather than each call-graph release.
        self._source_root_allocations = {}
        self._source_root_stats = {"h2d_calls": 0, "h2d_bytes": 0, "cache_hits": 0}
        atexit.register(self.close_source_root_session)

    def supports_target(self, target):
        return target == "listenai-nebula"

    def validate_device(self, torch, device, target):
        if not self.supports_target(target):
            raise RuntimeContractError(f"Unsupported executable FlagMega target {target!r}.")
        if str(device).partition(":")[0] != "cpu":
            raise RuntimeContractError(
                "ListenAI simulator execution uses CPU tensors for explicit host-to-NPU staging."
            )
        if not os.environ.get("LISTENAI_RUNTIME_LIBRARY"):
            raise RuntimeContractError(
                "ListenAI execution requires LISTENAI_RUNTIME_LIBRARY for the FlagTree simulator driver."
            )

    def query_device_properties(self, device, target):
        if not self.supports_target(target):
            raise RuntimeContractError(f"Unsupported executable FlagMega target {target!r}.")
        try:
            device_index = int(os.environ.get("LISTENAI_NPU_DEVICE", "0"))
            core_count = int(os.environ.get("LISTENAI_NPU_CORE_COUNT", "1"))
            sram_bytes = int(os.environ.get("LISTENAI_NPU_SRAM_BYTES", str(2 * 1024 * 1024)))
        except ValueError as error:
            raise RuntimeContractError("ListenAI runtime geometry environment variables must be integers.") from error
        if device_index < 0 or core_count < 1 or sram_bytes < 1:
            raise RuntimeContractError("ListenAI runtime geometry values must be positive.")
        return DeviceProperties(self.platform, device_index, core_count, self.warp_size, None, sram_bytes, 1024, 1)

    def build_resource_contract(self, codegen, target, *, capability_snapshot=None,
                                requires_grid_wide_sync=False, device=None, diagnostic_resources=None):
        if requires_grid_wide_sync:
            raise RuntimeContractError("ListenAI does not support cooperative grid launches.")
        if diagnostic_resources is not None:
            raise RuntimeContractError("ListenAI runtime does not expose the NVIDIA resource diagnostic ABI.")
        capacity = min(
            self.shared_memory_capacity(target, capability_snapshot),
            self.query_device_properties(device, target).max_shared_memory_bytes,
        )
        return replace(
            super().build_resource_contract(
                codegen,
                target,
                requires_grid_wide_sync=False,
                capability_snapshot={"max_shared_memory_bytes": capacity},
            ),
            warp_size=self.warp_size,
            reports_ptxas_resource_fields=False,
            uses_gpu_occupancy=False,
        )

    def compilation_options(self, contract, target, *, floating_point_contract=None, num_stages=None, launch_pdl=None):
        if launch_pdl is not None:
            raise RuntimeContractError("ListenAI does not support NVIDIA launch_pdl.")
        options = {"num_warps": contract.compute_num_warps}
        if floating_point_contract == "strict":
            options["enable_fp_fusion"] = False
        if num_stages is not None:
            if type(num_stages) is not int or not 1 <= num_stages <= 32:
                raise RuntimeContractError(f"ListenAI num_stages must be between 1 and 32, got {num_stages!r}.")
            options["num_stages"] = num_stages
        return options

    def supports_triton_step_graph(self, device):
        return False

    def verify_triton_program_resources(self, spec, instance, context):
        # prepare_jit_kernel validates the compiled target before this hook.
        # FlagTree revisions expose that NPU target as either ``npu`` or
        # ``listenai`` depending on which compiler wrapper produced metadata.
        # The HAL selection is already bound to the artifact target here.
        compiled = getattr(instance, "compiled_kernel", instance)
        metadata = getattr(compiled, "metadata", None)
        if getattr(metadata, "launch_cooperative_grid", False):
            raise RuntimeContractError("ListenAI kernel metadata requests a cooperative grid launch.")

    def validate_compiled_resources(self, compiled, contract):
        validate_compiled_resources(compiled, contract)

    def materialize_source_roots(self, torch, pool_values, views):
        from flagmega.abi.platforms.listenai.typed_pool_views import materialize_source_roots

        runtime = None
        try:
            from triton.runtime import driver

            active = driver.active
            if getattr(active, "runtime_enabled", False):
                runtime = active.runtime
        except (ImportError, AttributeError, RuntimeError):
            runtime = None

        return materialize_source_roots(
            torch,
            pool_values,
            views,
            device_runtime=runtime,
            device_allocations=self._source_root_allocations,
            device_storages=frozenset({"rdata", "workspace"}),
            device_stats=self._source_root_stats,
        )

    def release_source_roots(self):
        """Release per-call-graph mutable workspace staging buffers."""
        workspace_keys = [
            key for key in self._source_root_allocations if key[1] == "workspace"
        ]
        for key in workspace_keys:
            buffer = self._source_root_allocations.pop(key)
            with suppress(RuntimeError, ValueError, OSError):
                buffer.runtime.free(buffer)

    def close_source_root_session(self):
        """Release process-session rdata staging buffers at shutdown."""
        if os.environ.get("FLAGMEGA_LISTENAI_H2D_STATS") == "1":
            print(
                "LISTENAI_RDATA_H2D "
                f"calls={self._source_root_stats['h2d_calls']} "
                f"bytes={self._source_root_stats['h2d_bytes']} "
                f"cache_hits={self._source_root_stats['cache_hits']}",
                file=sys.stderr,
            )
        allocations = tuple(self._source_root_allocations.values())
        self._source_root_allocations.clear()
        for buffer in allocations:
            with suppress(RuntimeError, ValueError, OSError):
                buffer.runtime.free(buffer)

    @contextmanager
    def compilation_knobs(self, target):
        yield


def validate_compiled_resources(compiled, contract):
    """Validate ListenAI metadata before materializing the native launcher."""
    metadata = compiled.metadata
    # FlagTree exposes the NPU target as either label depending on which
    # compiler wrapper produced the metadata; anything else is another
    # backend's kernel and must be rejected before touching the launcher.
    backend = getattr(getattr(metadata, "target", None), "backend", None)
    if backend not in _FLAGTREE_NPU_BACKENDS:
        raise RuntimeContractError(
            f"ListenAI resource admission requires an NPU kernel; got backend {backend!r}."
        )
    if hasattr(metadata, "tle_flags_launch_contract"):
        raise RuntimeContractError("ListenAI does not support GPU tle_flags_launch_contract metadata.")
    if contract.requires_grid_wide_sync or getattr(metadata, "launch_cooperative_grid", False):
        raise RuntimeContractError("ListenAI does not support cooperative grid launches.")
    required_bytes = max(
        (int(getattr(metadata, "required_ub_bits", 0) or 0) + 7) // 8,
        int(getattr(metadata, "shared", 0) or 0),
    )
    if required_bytes > contract.shared_memory_capacity_bytes:
        raise RuntimeContractError(
            f"ListenAI kernel requires {required_bytes} SRAM bytes, limit is "
            f"{contract.shared_memory_capacity_bytes}."
        )
    _ = compiled.run
