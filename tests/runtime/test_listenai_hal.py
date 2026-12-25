# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from flagmega.errors import RuntimeContractError
from flagmega.runtime import ResourceContract
from flagmega.runtime.core.prepared import _validate_resources
from flagmega.runtime.hal import builtin_device_hal


def test_listenai_target_resolves_its_device_hal():
    hal = builtin_device_hal("listenai-nebula")

    assert hal.platform == "listenai"
    assert hal.supports_target("listenai-nebula")


def test_listenai_hal_requires_runtime_and_cpu_tensors(monkeypatch):
    hal = builtin_device_hal("listenai-nebula")
    monkeypatch.delenv("LISTENAI_NPU_RUNTIME_LIBRARY", raising=False)
    monkeypatch.delenv("LISTENAI_RUNTIME_LIBRARY", raising=False)

    with pytest.raises(RuntimeContractError, match="LISTENAI_RUNTIME_LIBRARY"):
        hal.validate_device(object(), "cpu", "listenai-nebula")

    monkeypatch.setenv("LISTENAI_NPU_RUNTIME_LIBRARY", "/tmp/liblistenai_runtime.so")
    with pytest.raises(RuntimeContractError, match="LISTENAI_RUNTIME_LIBRARY"):
        hal.validate_device(object(), "cpu", "listenai-nebula")
    monkeypatch.setenv("LISTENAI_RUNTIME_LIBRARY", "/tmp/liblistenai_runtime.so")
    hal.validate_device(object(), "cpu", "listenai-nebula")
    with pytest.raises(RuntimeContractError, match="CPU tensors"):
        hal.validate_device(object(), "cuda:0", "listenai-nebula")

    monkeypatch.delenv("LISTENAI_NPU_RUNTIME_LIBRARY")
    monkeypatch.setenv("LISTENAI_RUNTIME_LIBRARY", "/tmp/liblistenai_runtime.so")
    hal.validate_device(object(), "cpu", "listenai-nebula")


def test_listenai_runtime_geometry_and_resource_contract(monkeypatch):
    hal = builtin_device_hal("listenai-nebula")
    monkeypatch.setenv("LISTENAI_NPU_DEVICE", "2")
    monkeypatch.setenv("LISTENAI_NPU_CORE_COUNT", "4")
    monkeypatch.setenv("LISTENAI_NPU_SRAM_BYTES", "1048576")

    properties = hal.query_device_properties("cpu", "listenai-nebula")
    contract = hal.build_resource_contract({"num_warps": 1}, "listenai-nebula")

    assert (properties.device_index, properties.sm_count, properties.max_shared_memory_bytes) == (2, 4, 1048576)
    assert contract.warp_size == 1
    assert contract.shared_memory_capacity_bytes == 1048576
    assert contract.uses_gpu_occupancy is False
    assert contract.reports_ptxas_resource_fields is False


@pytest.mark.parametrize("backend", ["listenai", "npu"])
def test_listenai_hal_accepts_flagtree_npu_target_metadata(backend):
    hal = builtin_device_hal("listenai-nebula")
    instance = SimpleNamespace(
        metadata=SimpleNamespace(
            target=SimpleNamespace(backend=backend),
            launch_cooperative_grid=False,
        ),
    )

    hal.verify_triton_program_resources({}, instance, None)


@pytest.mark.parametrize("backend", ["listenai", "npu"])
@pytest.mark.parametrize("shared_bytes", [2 * 1024 * 1024, 2 * 1024 * 1024 + 1])
def test_listenai_resource_admission_uses_resolved_hal_for_either_flagtree_label(backend, shared_bytes):
    hal = builtin_device_hal("listenai-nebula")
    compiled = SimpleNamespace(
        metadata=SimpleNamespace(
            target=SimpleNamespace(backend=backend),
            launch_cooperative_grid=False,
            shared=shared_bytes,
            required_ub_bits=0,
        ),
        run=lambda: None,
    )
    contract = ResourceContract(
        1, 1, uses_gpu_occupancy=False, reports_ptxas_resource_fields=False,
        shared_memory_capacity_bytes=2 * 1024 * 1024,
    )

    if shared_bytes == 2 * 1024 * 1024:
        _validate_resources(compiled, contract, device_hal=hal)
    else:
        with pytest.raises(RuntimeContractError, match="2097153 SRAM bytes, limit is 2097152"):
            _validate_resources(compiled, contract, device_hal=hal)


def test_listenai_hal_resource_hook_uses_bound_artifact_target():
    hal = builtin_device_hal("listenai-nebula")
    instance = SimpleNamespace(metadata=SimpleNamespace(launch_cooperative_grid=False))

    hal.verify_triton_program_resources({}, instance, None)


def test_listenai_hal_resource_hook_inspects_prepared_kernel_metadata():
    hal = builtin_device_hal("listenai-nebula")
    instance = SimpleNamespace(
        compiled_kernel=SimpleNamespace(
            metadata=SimpleNamespace(launch_cooperative_grid=True),
        ),
    )

    with pytest.raises(RuntimeContractError, match="cooperative grid"):
        hal.verify_triton_program_resources({}, instance, None)


def test_listenai_sram_capacity_is_checked_without_gpu_occupancy():
    class Compiled:
        metadata = SimpleNamespace(
            target=SimpleNamespace(backend="listenai"),
            shared=513,
            required_ub_bits=4096,
        )
        run_reads = 0

        @property
        def run(self):
            self.run_reads += 1
            return lambda: None

    compiled = Compiled()
    contract = ResourceContract(
        1,
        1,
        shared_memory_capacity_bytes=512,
        reports_ptxas_resource_fields=False,
        uses_gpu_occupancy=False,
    )

    with pytest.raises(RuntimeContractError, match="513 SRAM bytes, limit is 512"):
        _validate_resources(compiled, contract, device_hal=builtin_device_hal("listenai-nebula"))
    assert compiled.run_reads == 0

    compiled.metadata.shared = 512
    _validate_resources(compiled, contract, device_hal=builtin_device_hal("listenai-nebula"))
    assert compiled.run_reads == 1


@pytest.mark.parametrize("metadata_flag", ["launch_cooperative_grid", "tle_flags_launch_contract"])
def test_listenai_resource_admission_rejects_gpu_launch_metadata(metadata_flag):
    metadata = SimpleNamespace(target=SimpleNamespace(backend="listenai"), shared=0)
    setattr(metadata, metadata_flag, True)
    compiled = SimpleNamespace(metadata=metadata, run=lambda: None)
    contract = ResourceContract(
        1, 1, reports_ptxas_resource_fields=False, uses_gpu_occupancy=False,
    )
    with pytest.raises(RuntimeContractError, match="ListenAI does not support"):
        _validate_resources(compiled, contract, device_hal=builtin_device_hal("listenai-nebula"))


def test_listenai_resource_admission_rejects_grid_wide_sync_contract():
    compiled = SimpleNamespace(
        metadata=SimpleNamespace(target=SimpleNamespace(backend="listenai"), shared=0),
        run=lambda: None,
    )
    contract = ResourceContract(
        1, 1, requires_grid_wide_sync=True,
        reports_ptxas_resource_fields=False, uses_gpu_occupancy=False,
    )
    with pytest.raises(RuntimeContractError, match="ListenAI does not support"):
        _validate_resources(compiled, contract, device_hal=builtin_device_hal("listenai-nebula"))


@pytest.mark.parametrize("backend", ["cuda", "hip", "nvidia", "amd", None])
def test_listenai_resource_admission_rejects_foreign_backends_before_launcher(backend):
    hal = builtin_device_hal("listenai-nebula")
    launcher_reads = []

    class Compiled:
        metadata = SimpleNamespace(
            target=SimpleNamespace(backend=backend),
            launch_cooperative_grid=False,
            shared=16,
            required_ub_bits=0,
        )

        @property
        def run(self):
            launcher_reads.append(backend)
            return lambda: None

    contract = ResourceContract(
        1, 1, uses_gpu_occupancy=False, reports_ptxas_resource_fields=False,
        shared_memory_capacity_bytes=2 * 1024 * 1024,
    )

    with pytest.raises(RuntimeContractError, match="requires an NPU kernel"):
        _validate_resources(Compiled(), contract, device_hal=hal)
    assert launcher_reads == []


@pytest.mark.parametrize("backend", ["listenai", "npu"])
def test_listenai_preparation_path_admits_flagtree_labels(backend):
    hal = builtin_device_hal("listenai-nebula")
    compiled = SimpleNamespace(
        metadata=SimpleNamespace(
            target=SimpleNamespace(backend=backend),
            launch_cooperative_grid=False,
            shared=16,
            required_ub_bits=0,
        ),
        run=lambda: None,
    )
    contract = ResourceContract(
        1, 1, uses_gpu_occupancy=False, reports_ptxas_resource_fields=False,
        shared_memory_capacity_bytes=2 * 1024 * 1024,
    )

    _validate_resources(compiled, contract, device_hal=hal)


@pytest.mark.parametrize("backend,accepted", [
    ("listenai", True), ("npu", True), ("cuda", False), ("hip", False),
])
def test_listenai_prepare_jit_kernel_gates_backend_labels(backend, accepted):
    from flagmega.runtime.core.prepared import prepare_jit_kernel

    hal = builtin_device_hal("listenai-nebula")
    compiled = SimpleNamespace(
        metadata=SimpleNamespace(
            target=SimpleNamespace(backend=backend),
            launch_cooperative_grid=False,
            shared=16,
            required_ub_bits=0,
        ),
        run=lambda: None,
        name="mock_kernel",
    )

    def kernel_run(*args, **kwargs):
        return compiled

    kernel = SimpleNamespace(run=kernel_run, is_direct_cubin_proxy=False)
    contract = ResourceContract(
        1, 1, uses_gpu_occupancy=False, reports_ptxas_resource_fields=False,
        shared_memory_capacity_bytes=2 * 1024 * 1024,
    )

    if accepted:
        prepared = prepare_jit_kernel(
            kernel, (), (), grid=(1,), contract=contract, device_hal=hal,
        )
        assert prepared.compiled_kernel is compiled
    else:
        with pytest.raises(RuntimeContractError, match="requires an NPU kernel"):
            prepare_jit_kernel(kernel, (), (), grid=(1,), contract=contract, device_hal=hal)
