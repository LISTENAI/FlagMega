# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Cross-vendor machine inheritance is decoupled through a neutral geometry base.

The CPU aarch64 machine used to inherit the Iluvatar BI-V150 machine, which in
turn inherited NVIDIA SM90, so one vendor's machine became another's namespace.
The geometry-driven services now live in ``FttGeometryMachine``; each vendor
keeps only its own identity, capability, catalog, and operation-cost model.

The structural assertions fail on the pre-refactor inheritance chain (CPU is a
subclass of Iluvatar/NVIDIA and inherits ``memory_synchronization_protocol``);
the equality assertions guard that the refactor moved the geometry verbatim and
preserved the BI-V150 cost numbers and identity pinned into proposal metadata.
"""

from dataclasses import replace

from flagmega.targets.core.geometry import FttGeometryMachine
from flagmega.targets.cpu.aarch64.target import CpuAarch64Machine, CpuAarch64Target
from flagmega.targets.iluvatar.machine import IluvatarBiV150Machine, bi_v150_cost_model
from flagmega.targets.nvidia.machine import NvidiaSm90Machine
from flagmega.targets.nvidia.memory import sm90_bufferization_options

_BI_V150_COST_IDENTITY = "iluvatar.bi-v150-target-op-cost/v1"
_CPU_BLOCK_LOCAL_CAP = 1024 * 1024 * 1024


def test_cpu_machine_no_longer_inherits_a_vendor_machine():
    assert not issubclass(CpuAarch64Machine, IluvatarBiV150Machine)
    assert not issubclass(CpuAarch64Machine, NvidiaSm90Machine)
    assert not issubclass(IluvatarBiV150Machine, NvidiaSm90Machine)


def test_all_three_machines_share_the_neutral_geometry_base():
    assert issubclass(CpuAarch64Machine, FttGeometryMachine)
    assert issubclass(IluvatarBiV150Machine, FttGeometryMachine)
    assert issubclass(NvidiaSm90Machine, FttGeometryMachine)


def test_non_nvidia_machines_own_a_none_synchronization_protocol():
    # The SM90 guard returned None for every non-nvidia platform. After
    # decoupling, each foreign machine declares that None itself instead of
    # inheriting the NVIDIA method, so the resolved protocol is unchanged and
    # the upstream direct-call contract still holds.
    module = object()
    assert IluvatarBiV150Machine().memory_synchronization_protocol(module) is None
    assert CpuAarch64Machine().memory_synchronization_protocol(module) is None
    assert (IluvatarBiV150Machine.memory_synchronization_protocol
            is not NvidiaSm90Machine.memory_synchronization_protocol)
    assert (CpuAarch64Machine.memory_synchronization_protocol
            is not NvidiaSm90Machine.memory_synchronization_protocol)
    assert hasattr(NvidiaSm90Machine, "memory_synchronization_protocol")


def test_cpu_machine_has_no_topology():
    assert not hasattr(CpuAarch64Machine(), "topology")


def test_cpu_operation_cost_matches_iluvatar_verbatim():
    cpu_cost = CpuAarch64Machine().distributed_operation_cost_model()
    iluvatar_cost = IluvatarBiV150Machine().distributed_operation_cost_model()
    assert cpu_cost.identity == _BI_V150_COST_IDENTITY
    assert cpu_cost == iluvatar_cost
    assert cpu_cost == bi_v150_cost_model()


def test_cpu_inherits_the_geometry_members_verbatim():
    for member in (
        "plan_launch", "plan_codegen_package", "verify", "selection_policy",
        "annotate_workspaces", "distributed_reshard_cost_model",
    ):
        assert getattr(CpuAarch64Machine, member) is getattr(FttGeometryMachine, member)
    assert CpuAarch64Machine.forms_interleaved_projection is True


def test_cpu_bufferization_matches_the_pre_refactor_snapshot():
    # The old chain resolved super().bufferization_options() to the SM90 helper;
    # the CPU override then raised the block_local_data cap to 1 GiB of host heap.
    machine = CpuAarch64Machine()
    base = sm90_bufferization_options(machine.capability)
    spaces = tuple(
        replace(space, maximum_bytes=_CPU_BLOCK_LOCAL_CAP)
        if space.name == "block_local_data" else space
        for space in base.memory_spaces
    )
    assert machine.bufferization_options() == replace(base, memory_spaces=spaces)


def test_cpu_synchronization_protocol_provider_resolves_none():
    target = CpuAarch64Target()
    provider = target.bufferization_policy.synchronization_protocol_provider
    assert provider(object()) is None