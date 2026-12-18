# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from flagmega.errors import RuntimeContractError
from flagmega.runtime.core import module


def scratch_runtime(monkeypatch):
    runtime = object.__new__(module.GeneratedTirCallGraphModule)
    runtime.manifest = {"target": "nvidia-sm120"}
    runtime.codegen = {}
    runtime.runtime_binding = {"pools": [{"name": "workspace", "storage": "workspace", "nbytes": 256}]}
    runtime.buffer_plan = SimpleNamespace(alignment=64, memory_space_map={}, buffers=())
    runtime._needs_device_dptr = False
    runtime._phase_binding = False
    runtime._function_offset_specs = ()
    runtime._mark_loaded = lambda device: None
    runtime.hal = SimpleNamespace(prepare_process_environment=lambda *args: None,
                                  minimum_workspace_bytes=lambda codegen: 0,
                                  validate_device=lambda *args: None)
    return runtime


def test_serial_runtimes_reuse_caller_workspace(monkeypatch):
    storage = torch.empty(512, dtype=torch.uint8)
    first, second = scratch_runtime(monkeypatch), scratch_runtime(monkeypatch)
    second.runtime_binding["pools"][0]["nbytes"] = 512
    first.load("cpu", workspace=storage)
    second.load("cpu", workspace=storage)
    assert first._pool_values["workspace"].numel() == 256
    assert second._pool_values["workspace"].numel() == 512
    assert first._pool_values["workspace"].data_ptr() == second._pool_values["workspace"].data_ptr()


@pytest.mark.parametrize("invalid", ["short", "misaligned", "persistent"])
def test_shared_workspace_rejects_incompatible_storage(monkeypatch, invalid):
    runtime = scratch_runtime(monkeypatch)
    storage = torch.empty(513, dtype=torch.uint8)
    if invalid == "short":
        storage = storage[:255]
    elif invalid == "misaligned":
        storage = storage[1:]
    else:
        runtime.buffer_plan.buffers = (SimpleNamespace(role="kernel_workspace_zeroed", storage="workspace"),)
    with pytest.raises(RuntimeContractError, match="workspace"):
        runtime.load("cpu", workspace=storage)
