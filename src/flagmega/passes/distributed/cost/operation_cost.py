# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hierarchical target aggregation for AutoDistribution operation factors."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, prod

from flagmega.ir import DistributedType, IRType, OpCostFactors, TupleType


@dataclass(frozen=True)
class DistributedOperationCostModel:
    """Map op-local factors to target cycles without owning graph policy.

    This is the Python counterpart of nncase's ``TritonTargetOpCostModel``.
    Block-local work is evaluated both against the nearest block memory and
    against aggregate chip-global traffic across the active blocks of one
    chip. Different chips have independent bandwidth budgets. Compute and
    memory paths overlap; synchronization is serialized.

    The defaults form a deterministic unit machine for isolated provider
    tests. Production targets inject their physical machine profile.

    A placement may name more physical ``b`` axes than one device can hold
    resident. When ``physical_sm_count`` is non-zero, per-block work is
    quantized into waves of ``physical_sm_count * resident_ctas_per_sm``
    concurrently resident blocks. Chip-global traffic stays aggregate: the
    device still moves the same total bytes, only the block-local and compute
    phases serialize. ``physical_sm_count=0`` keeps the flat model used by
    providers that only need a relative ordering.
    """

    block_local_read_bytes_per_cycle: int = 1
    block_local_write_bytes_per_cycle: int = 1
    block_local_latency_cycles: int = 0
    elementwise_elements_per_cycle: int = 1
    simt_fma_per_cycle: int = 1
    chip_global_read_bytes_per_cycle: int = 1
    chip_global_write_bytes_per_cycle: int = 1
    chip_global_latency_cycles: int = 0
    block_synchronization_cycles: int = 1
    grid_synchronization_cycles: int = 1
    physical_sm_count: int = 0
    resident_ctas_per_sm: int = 1
    wave_launch_cycles: int = 0
    identity: str = "flagmega.target-op-cost.unit/v2"

    tensor_core_mac_per_cycle: int = 1
    dp4a_mac_per_cycle: int = 1
    inter_chip_read_bytes_per_cycle: int = 1
    inter_chip_write_bytes_per_cycle: int = 1
    inter_chip_collective_latency_cycles: int = 0

    def __post_init__(self) -> None:
        rates = (
            self.block_local_read_bytes_per_cycle,
            self.block_local_write_bytes_per_cycle,
            self.elementwise_elements_per_cycle,
            self.simt_fma_per_cycle,
            self.tensor_core_mac_per_cycle,
            self.dp4a_mac_per_cycle,
            self.inter_chip_read_bytes_per_cycle,
            self.inter_chip_write_bytes_per_cycle,
            self.chip_global_read_bytes_per_cycle,
            self.chip_global_write_bytes_per_cycle,
        )
        latencies = (
            self.block_local_latency_cycles,
            self.chip_global_latency_cycles,
            self.block_synchronization_cycles,
            self.grid_synchronization_cycles,
            self.wave_launch_cycles,
            self.inter_chip_collective_latency_cycles,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in rates):
            raise ValueError("Distributed operation bandwidths must be positive integers.")
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in latencies):
            raise ValueError("Distributed operation latencies must be non-negative integers.")
        if (
            isinstance(self.physical_sm_count, bool)
            or not isinstance(self.physical_sm_count, int)
            or self.physical_sm_count < 0
        ):
            raise ValueError("physical_sm_count must be a non-negative integer.")
        if (
            isinstance(self.resident_ctas_per_sm, bool)
            or not isinstance(self.resident_ctas_per_sm, int)
            or self.resident_ctas_per_sm <= 0
        ):
            raise ValueError("resident_ctas_per_sm must be a positive integer.")
        if not self.identity:
            raise ValueError("DistributedOperationCostModel requires an identity.")

    def get_latency(self, factors: OpCostFactors, result_type: IRType) -> int:
        active_blocks = _active_block_count(result_type)
        waves = _execution_waves(active_blocks, self)
        chip_parallelism = 1
        if (self.physical_sm_count > 1 and _is_distributed(result_type)
                and not _has_physical_block_axis(result_type)):
            chip_parallelism = self.physical_sm_count
        local_load = factors.block_local_memory_load_bytes
        local_store = factors.block_local_memory_store_bytes
        chip_load = factors.chip_global_memory_load_bytes
        chip_store = factors.chip_global_memory_store_bytes

        block_memory_cycles = (
            local_load / self.block_local_read_bytes_per_cycle
            + local_store / self.block_local_write_bytes_per_cycle
            + (
                self.block_local_latency_cycles
                if local_load + local_store > 0
                else 0
            )
        )
        chip_read_bytes = (local_load + chip_load) * active_blocks + factors.chip_aggregate_memory_load_bytes
        chip_write_bytes = (local_store + chip_store) * active_blocks + factors.chip_aggregate_memory_store_bytes
        chip_memory_cycles = (
            chip_read_bytes / self.chip_global_read_bytes_per_cycle
            + chip_write_bytes / self.chip_global_write_bytes_per_cycle
            + (self.chip_global_latency_cycles if chip_read_bytes + chip_write_bytes > 0 else 0)
        )
        compute_cycles = (
            factors.cpu_cycles
            + ceil(
                factors.elementwise_operations
                / self.elementwise_elements_per_cycle
            )
            + ceil(factors.simt_fma_operations / self.simt_fma_per_cycle)
            + ceil(factors.tensor_core_mac_operations / self.tensor_core_mac_per_cycle)
            + ceil(factors.dp4a_mac_operations / self.dp4a_mac_per_cycle)
        )
        inter_chip_cycles = (
            factors.inter_chip_load_bytes / self.inter_chip_read_bytes_per_cycle
            + factors.inter_chip_store_bytes / self.inter_chip_write_bytes_per_cycle
        )
        overlapped_cycles = max(
            compute_cycles * waves / chip_parallelism,
            block_memory_cycles * waves / chip_parallelism,
            chip_memory_cycles,
            inter_chip_cycles,
        )
        latency = (
            overlapped_cycles
            + waves * self.wave_launch_cycles
            + factors.block_synchronizations
            * self.block_synchronization_cycles
            + factors.grid_synchronizations
            * self.grid_synchronization_cycles
            + factors.inter_chip_synchronizations * self.inter_chip_collective_latency_cycles
            + factors.communication_cycles
        )
        return min(max(ceil(latency), 0), 2_000_000_000)


def _execution_waves(active_blocks: int, model: DistributedOperationCostModel) -> int:
    if model.physical_sm_count == 0:
        return 1
    resident = model.physical_sm_count * model.resident_ctas_per_sm
    return max((active_blocks + resident - 1) // resident, 1)


def _active_block_count(value: IRType) -> int:
    if isinstance(value, DistributedType):
        exclusive_axes = () if value.exclusive is None else value.exclusive.axes
        return prod(extent for axis, extent in enumerate(value.placement.hierarchy)
                    if value.placement.is_physical_block_axis(axis) and axis not in exclusive_axes)
    if isinstance(value, TupleType):
        return max((_active_block_count(field) for field in value.fields), default=1)
    return 1


def _has_physical_block_axis(value: IRType) -> bool:
    if isinstance(value, DistributedType):
        return "b" in value.placement.hierarchy_levels
    return isinstance(value, TupleType) and any(_has_physical_block_axis(field) for field in value.fields)


def _is_distributed(value: IRType) -> bool:
    return isinstance(value, DistributedType) or (
        isinstance(value, TupleType) and any(_is_distributed(field) for field in value.fields)
    )


__all__ = ["DistributedOperationCostModel"]
