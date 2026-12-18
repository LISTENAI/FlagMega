# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Execution package resource and layout contracts."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypeAlias

from flagmega.abi.diagnostics.diagnostic_resources import BoundDiagnosticEntry
from flagmega.errors import RuntimeContractError


@dataclass(frozen=True)
class ResourceContract:
    compute_num_warps: int
    resident_blocks_per_sm: int
    registers_per_thread_limit: int = 255
    register_file_capacity_per_sm: int = 65536
    shared_memory_capacity_bytes: int = 227328
    warp_size: int = 32
    forbid_spills: bool = True
    # Spills at or below this many bytes are tolerated even when
    # forbid_spills is True. Default 0 preserves the original all-or-nothing
    # behavior. Backends whose compiler has a known, bounded, content- and
    # maxnreg-independent baseline spill (see _spill_resource_report and the
    # investigation this documents) can raise this instead of disabling the
    # check outright, so a *new*, much larger spill still raises.
    spill_tolerance_bytes: int = 0
    # Whether this kernel synchronizes across its entire launch grid (e.g. via
    # a distributed/grid-wide barrier), and whether the backend's launcher can
    # get the driver's cooperative-launch admission guarantee for that grid.
    # A backend without admission (`cooperative_launch_admission=False`) must
    # instead prove the launch grid physically fits without oversubscription
    # by comparing it against ``available_sm_count`` -- see NOTE below.
    requires_grid_wide_sync: bool = False
    cooperative_launch_admission: bool = True
    available_sm_count: int | None = None
    # Whether the compiled kernel's assembler resource report carries
    # NVIDIA ptxas' per-function ``ptxas_stack_frame_bytes`` /
    # ``ptxas_spill_store_bytes`` / ``ptxas_spill_load_bytes`` fields. False
    # for backends (e.g. COREX) whose compiler only reports the aggregate
    # ``n_spills`` count -- see _spill_resource_report. This must be an
    # explicit, backend-declared fact, not inferred from ``hasattr(compiled,
    # "n_spills")``: every Triton CompiledKernel has that attribute, so a
    # bare presence check can't tell "this backend genuinely only reports
    # n_spills" apart from "this ptxas-reporting backend's metadata is
    # missing/broken" -- which is exactly the case that must still raise.
    reports_ptxas_resource_fields: bool = True
    diagnostic_resources: BoundDiagnosticEntry | None = None
    # The Ascend compiler uses a separate unified-buffer and launch ABI.
    uses_gpu_occupancy: bool = True

    def __post_init__(self) -> None:
        positive = (
            self.compute_num_warps,
            self.resident_blocks_per_sm,
            self.registers_per_thread_limit,
            self.register_file_capacity_per_sm,
            self.shared_memory_capacity_bytes,
            self.warp_size,
        )
        if any(value <= 0 for value in positive):
            raise RuntimeContractError("Prepared launch resource requirements and capacities must be positive.")
        if self.available_sm_count is not None and self.available_sm_count <= 0:
            raise RuntimeContractError("Prepared launch available_sm_count must be positive.")
        if self.spill_tolerance_bytes < 0:
            raise RuntimeContractError("Prepared launch spill_tolerance_bytes must not be negative.")
        if self.diagnostic_resources is not None:
            if type(self.diagnostic_resources) is not BoundDiagnosticEntry:
                raise RuntimeContractError("Diagnostic resource policy requires a bound typed entry.")
            self.diagnostic_resources.require_bound()
            if not self.reports_ptxas_resource_fields or not self.forbid_spills or self.spill_tolerance_bytes != 0:
                raise RuntimeContractError("Diagnostic resources preserve the ordinary zero-spill/PTXAS policy.")


TargetCapabilitySnapshot: TypeAlias = Mapping[str, object]
ReadonlyLayoutContract: TypeAlias = Mapping[str, object]
