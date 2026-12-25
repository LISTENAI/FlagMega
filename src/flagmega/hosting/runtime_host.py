# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compose device HALs and executable package adapters."""

import os
from functools import lru_cache
from pathlib import Path

from flagmega.errors import ArtifactError
from flagmega.runtime.backends.cpp.platforms.spacemit.k3.runtime import (
    SpacemitK3CallGraphRuntime,
    create_spacemit_k3_runtime,
)
from flagmega.runtime.backends.cpp.runtime import CppCallGraphRuntime, create_cpp_tir_runtime
from flagmega.runtime.backends.triton.runtime import TritonCallGraphRuntime, create_triton_tir_runtime
from flagmega.runtime.core.loader import load_with_registry
from flagmega.runtime.core.registry import RuntimePackageRegistry, package_registry
from flagmega.runtime.hal import builtin_device_hals
from flagmega.runtime.hal.base import DeviceHal


class RuntimeHost:
    def __init__(self) -> None:
        self.hals: list[DeviceHal] = []
        self.packages = RuntimePackageRegistry()

    @classmethod
    def create_default(cls, *, packages: RuntimePackageRegistry | None = None) -> "RuntimeHost":
        host = cls()
        if packages is not None:
            host.packages = packages
        for hal in builtin_device_hals():
            host.register_hal(hal)
        host.packages.register("tir_call_graph/v1", "*", create_triton_tir_runtime,
                               configure_host=True, supports_specializations=True)
        host.packages.register("multi_bucket.tir_call_graph/v1", "*", TritonCallGraphRuntime,
                               configure_host=True, supports_specializations=True)
        for pattern in ("nvidia-*", "iluvatar-*", "amd-*"):
            host.packages.register("tir_call_graph_cpp/v1", pattern, create_cpp_tir_runtime,
                                   configure_host=True, python_source=False)
            host.packages.register("multi_bucket.tir_call_graph_cpp/v1", pattern, CppCallGraphRuntime,
                                   configure_host=True, python_source=False)
        # The CPU target's package is a host shared library; its device handling
        # lives inside the adapter, so it needs no host HAL configuration.
        host.packages.register("tir_call_graph_cpp/v1", "cpu-aarch64", create_cpp_tir_runtime,
                               python_source=False)
        host.packages.register("tir_call_graph_cpp/v1", "spacemit-*", create_spacemit_k3_runtime,
                               configure_host=True, python_source=False)
        host.packages.register("multi_bucket.tir_call_graph_cpp/v1", "spacemit-*", SpacemitK3CallGraphRuntime,
                               configure_host=True, python_source=False)
        return host

    def register_hal(self, hal: DeviceHal) -> None:
        self.hals.append(hal)

    def resolve_hal(self, target: str) -> DeviceHal:
        for hal in reversed(self.hals):
            if hal.supports_target(target):
                return hal
        raise ArtifactError(f"Runtime has no device HAL for target {target!r}.")

    def load(self, path: str | Path, *, device: str | None = None, **kwargs):
        runtime = load_with_registry(path, self.packages, self.resolve_hal, device=device, **kwargs)
        if getattr(runtime, "has_dflash2_verify", False):
            head = _verification_head(runtime)
            runtime.bind_verify_head(head, head.compute_logits)
        return runtime


def _verification_head(runtime):
    import torch

    from flagmega.hosting.verify_head import (
        head_m8_workspace,
        head_plane_views,
        launch_screened_head_m8,
        materialize_verify_logits,
    )

    resources = None
    graph = captured = None

    def weights(hidden):
        nonlocal resources
        if resources is None:
            packed, scales = runtime.verify_head_weights()
            resources = (head_plane_views(packed), scales, head_m8_workspace(hidden, scales.shape[0]))
        return resources

    def compute_logits(hidden, output):
        planes, scales, _ = weights(hidden)
        materialize_verify_logits(hidden, planes, scales, output)

    def run(hidden, preseed_ids, output):
        nonlocal graph, captured
        planes, scales, workspace = weights(hidden)
        stream = torch.cuda.current_stream(hidden.device)
        bindings = (hidden, preseed_ids, output)

        def launch():
            launch_screened_head_m8(hidden, planes, scales, preseed_ids, workspace, result_out=output)

        if os.environ.get("FLAGMEGA_DISABLE_CUDA_GRAPH") == "1" or torch.cuda.is_current_stream_capturing():
            launch()
            return
        if captured is None or any(a is not b for a, b in zip(captured, bindings, strict=True)):
            launch()
            captured = bindings
            graph = None
            return
        if graph is None:
            pending_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(pending_graph, stream=stream, capture_error_mode="thread_local"):
                launch()
            graph = pending_graph
        graph.replay()

    run.compute_logits = compute_logits
    return run


@lru_cache(maxsize=1)
def default_runtime_host() -> RuntimeHost:
    return RuntimeHost.create_default(packages=package_registry)
