# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""RDNA grid-barrier launches keep HIP's cooperative admission when it admits
the grid. When HIP's 64 KiB-per-WGP LDS estimate rejects a grid that fits the
128 KiB WGP, an ordinary launch is used only on the caller's statement that the
device is exclusive, after proving that every block is resident; the chosen
mode belongs to each prepared instance."""

import time
from types import SimpleNamespace

import pytest

from flagmega.errors import RuntimeContractError
from flagmega.runtime.hal.amd import launch as amd_launch
from flagmega.runtime.hal.amd.launch import RDNA_LDS_BYTES_PER_WGP, rdna_resident_launch

torch = pytest.importorskip("torch")


def _compiled(shared, *, cooperative=True, warps=4):
    metadata = SimpleNamespace(launch_cooperative_grid=cooperative, num_ctas=1, num_warps=warps, warp_size=32,
                               shared=shared)
    return SimpleNamespace(metadata=metadata, function=0x1234)


def _hip(register_blocks, lds_budget=64 * 1024):
    # HIP's estimate: register/wave-limited blocks, further capped by a 64 KiB LDS budget per WGP.
    def occupancy(function, threads, shared):
        assert function == 0x1234 and threads == 128
        return register_blocks if shared == 0 else min(register_blocks, lds_budget // shared)
    return occupancy


@pytest.fixture
def rdna(monkeypatch):
    def device(wgps, arch):
        monkeypatch.setattr(torch.version, "hip", "7.2", raising=False)
        monkeypatch.setattr(torch.cuda, "get_device_properties",
                            lambda _device: SimpleNamespace(gcnArchName=f"{arch}:sramecc-:xnack-",
                                                            multi_processor_count=wgps))
    return device


def test_hip_admission_is_kept_when_it_admits_the_grid(rdna):
    rdna(48, "gfx1100")
    admission = rdna_resident_launch(_compiled(8192), (192, 1, 1), 0, occupancy=_hip(5))
    assert not admission.ordinary_launch
    assert admission.report["launch_admission"] == "hip-cooperative"


@pytest.mark.parametrize("wgps,arch,grid", [(48, "gfx1100", 192), (32, "gfx1201", 128)])
def test_resident_grid_rejected_by_hip_launches_ordinarily_on_an_exclusive_device(rdna, monkeypatch, wgps, arch,
                                                                                    grid):
    # The Qwen3.8-27B IQ4 megakernel: 26,688 LDS bytes, 5 blocks per WGP by registers.
    rdna(wgps, arch)
    monkeypatch.setenv("FLAGMEGA_RDNA_RESIDENT_LAUNCH", "1")
    admission = rdna_resident_launch(_compiled(26688), (grid, 1, 1), 0, occupancy=_hip(5))
    assert admission.ordinary_launch
    assert admission.hip_blocks_per_wgp == 2
    assert admission.resident_blocks_per_wgp == RDNA_LDS_BYTES_PER_WGP // 26688 == 4
    assert admission.report["launch_admission"] == "rdna-resident"
    assert "exclusive device" in admission.report["residency_assumption"]


@pytest.mark.parametrize("setting", [None, "0"])
def test_without_an_exclusive_device_hip_rejection_stands(rdna, monkeypatch, setting):
    # Concurrent kernels could hold the WGPs an ordinary launch needs, so the
    # cooperative guarantee is kept unless the caller states exclusivity.
    rdna(48, "gfx1100")
    if setting is None:
        monkeypatch.delenv("FLAGMEGA_RDNA_RESIDENT_LAUNCH", raising=False)
    else:
        monkeypatch.setenv("FLAGMEGA_RDNA_RESIDENT_LAUNCH", setting)
    with pytest.raises(RuntimeContractError, match="FLAGMEGA_RDNA_RESIDENT_LAUNCH=1"):
        rdna_resident_launch(_compiled(26688), (192, 1, 1), 0, occupancy=_hip(5))
    # HIP's own admission needs no statement.
    assert not rdna_resident_launch(_compiled(8192), (192, 1, 1), 0, occupancy=_hip(5)).ordinary_launch


def test_a_grid_that_does_not_fit_is_rejected(rdna, monkeypatch):
    rdna(48, "gfx1100")
    monkeypatch.setenv("FLAGMEGA_RDNA_RESIDENT_LAUNCH", "1")
    with pytest.raises(RuntimeContractError, match="only 4 per WGP"):
        rdna_resident_launch(_compiled(26688), (240, 1, 1), 0, occupancy=_hip(5))
    with pytest.raises(RuntimeContractError, match="only 3 per WGP"):
        rdna_resident_launch(_compiled(8192), (192, 1, 1), 0, occupancy=_hip(3, lds_budget=8192))


def test_only_cooperative_kernels_on_rdna_are_considered(rdna):
    rdna(48, "gfx1100")
    assert rdna_resident_launch(_compiled(26688, cooperative=False), (192, 1, 1), 0, occupancy=_hip(5)) is None
    rdna(304, "gfx950")
    assert rdna_resident_launch(_compiled(26688), (192, 1, 1), 0, occupancy=_hip(5)) is None


def test_hip_occupancy_query_is_the_default():
    assert rdna_resident_launch.__kwdefaults__["occupancy"] is amd_launch._hip_occupancy


def _prepared(compiled, grid, admission):
    """A prepared instance as PreparedKernel.__init__ leaves it, without a device."""
    from flagmega.runtime.core import prepared as prepared_module
    from flagmega.runtime.core.prepared import PreparedKernel, ResourceContract

    prepared = object.__new__(PreparedKernel)
    prepared.contract = ResourceContract(compute_num_warps=4, resident_blocks_per_sm=2)
    prepared._allocation_device = None
    prepared.compiled_kernel, prepared.grid = compiled, grid
    prepared._arguments, prepared._dynamic_indices, prepared._pointer_alignments = (), (), {}
    prepared._global_scratch, prepared._scratch_stream = None, None
    prepared._launch_admission = admission
    prepared._launcher = prepared_module._instance_launcher(compiled, admission)
    return prepared


def test_each_prepared_instance_launches_in_its_own_admitted_mode(rdna, monkeypatch):
    # Preparing a larger, HIP-rejected grid on the same compiled kernel must not
    # turn an earlier cooperative instance into an ordinary launch.
    import sys
    from types import ModuleType

    distributed = ModuleType("triton.runtime._distributed")
    distributed.DistributedRtContext = lambda: SimpleNamespace(is_lite_mode=False)
    monkeypatch.setitem(sys.modules, "triton.runtime._distributed", distributed)
    rdna(48, "gfx1100")
    monkeypatch.setenv("FLAGMEGA_RDNA_RESIDENT_LAUNCH", "1")
    modes = []

    class Launcher:
        launch_cooperative_grid = True

        def __call__(self, *arguments):
            modes.append((id(self), self.launch_cooperative_grid))
            # Give a concurrent launch the chance to interleave.
            time.sleep(0.001)
            modes.append((id(self), self.launch_cooperative_grid))

    compiled = _compiled(26688)
    compiled.run, compiled.packed_metadata = Launcher(), None
    compiled.launch_metadata = lambda *arguments: None
    from flagmega.runtime.core import prepared as prepared_module

    monkeypatch.setattr(amd_launch, "_hip_occupancy", _hip(5))
    monkeypatch.setattr(prepared_module, "_rdna_launch_admission", lambda kernel, grid, device: rdna_resident_launch(
        kernel, grid, device, occupancy=_hip(5)))
    small = _prepared(compiled, (96, 1, 1), prepared_module._rdna_launch_admission(compiled, (96, 1, 1), 0))
    large = _prepared(compiled, (192, 1, 1), prepared_module._rdna_launch_admission(compiled, (192, 1, 1), 0))
    assert not small._launch_admission.ordinary_launch and large._launch_admission.ordinary_launch
    small.launch(stream=0)
    large.launch(stream=0)
    small.launch(stream=0)
    assert [mode for _, mode in modes] == [True, True, False, False, True, True]
    # The shared launcher is left as compiled.
    assert compiled.run.launch_cooperative_grid is True

    # Two host threads launching the two instances at once: each launch observes its own
    # admitted mode for its whole duration.
    import threading

    seen = []

    def launch(name, instance):
        for _ in range(20):
            before = len(modes)
            instance.launch(stream=0)
            seen.append((name, tuple(modes[before:before + 2])))

    del modes[:]
    threads = [threading.Thread(target=launch, args=item) for item in (("small", small), ("large", large))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    # Every launcher call reads its own instance's mode at entry and after a yield.
    by_launcher = {}
    for record in list(modes):
        by_launcher.setdefault(record[0], set()).add(record[1])
    assert by_launcher == {id(small._launcher): {True}, id(large._launcher): {False}}
    assert small._launcher is not large._launcher and compiled.run.launch_cooperative_grid is True


def test_admission_does_not_change_the_shared_launcher(rdna, monkeypatch):
    from flagmega.runtime.core import prepared as prepared_module

    rdna(48, "gfx1100")
    monkeypatch.setenv("FLAGMEGA_RDNA_RESIDENT_LAUNCH", "1")
    monkeypatch.setattr(amd_launch, "_hip_occupancy", _hip(5))
    monkeypatch.setattr(amd_launch.rdna_resident_launch, "__kwdefaults__",
                        {"occupancy": _hip(5), "exclusive_device": None})
    compiled = _compiled(26688)
    compiled.run = SimpleNamespace(launch_cooperative_grid=True)
    admission = prepared_module._rdna_launch_admission(compiled, (192, 1, 1), 0)
    assert admission.ordinary_launch and compiled.run.launch_cooperative_grid is True
