# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fixed fork/join execution with per-program scratch and resource admission."""

from math import prod

from flagmega.errors import RuntimeContractError
from flagmega.ir.program_order import program_ancestors
from flagmega.runtime.program_resources import maximum_antichain_weight


_NVIDIA_CAPABILITIES = {"nvidia-sm89": (8, 9), "nvidia-sm90": (9, 0), "nvidia-sm120": (12, 0)}


def verify_joint_resources(
    specs, prepared, sm_count, *, target="nvidia-sm90", max_threads_per_sm=2048,
    max_blocks_per_sm=32, warpgroup_warps=4, cta_shared_overhead_bytes=1024,
):
    """Bound each SM resource over the actual dependency/stream frontiers."""
    if program_ancestors(specs) is None:
        raise RuntimeContractError("Joint resource admission requires an explicit dependency DAG.")
    architecture = target.removeprefix("nvidia-").upper()
    group_size = "four" if warpgroup_warps == 4 else str(warpgroup_warps)
    ancestors, tails, footprints = {}, {}, {}
    rounded = lambda value, unit: -(-value // unit) * unit
    for spec, kernel in zip(specs, prepared, strict=True):
        report, contract = kernel.resource_report, kernel.contract
        if contract.warp_size != 32:
            raise RuntimeContractError(f"Joint {architecture} residency requires 32-thread warps.")
        warps = report["num_warps"]
        grid_sync = spec["requires_grid_wide_sync"]
        # Whole warp groups are required by the joint placement model for grids
        # that must be resident together. Ordinary CTAs can run in waves.
        if grid_sync and warps % warpgroup_warps:
            raise RuntimeContractError(
                f"Joint {architecture} residency currently requires complete {group_size}-warp groups."
            )
        resident = -(-prod(spec["grid"]) // sm_count) if grid_sync else 1
        threads = warps * contract.warp_size
        footprint = (
            rounded(report["registers_per_thread"], 8) * threads * resident,
            (rounded(report["shared_memory_bytes"], 256) + cta_shared_overhead_bytes) * resident,
            threads * resident,
            resident,
        )
        parents = set(spec["depends_on"])
        previous = tails.get(spec["stream_index"])
        if previous is not None:
            parents.add(previous)
        symbol = spec["symbol"]
        ancestors[symbol] = frozenset(parents).union(*(ancestors[p] for p in parents))
        tails[spec["stream_index"]] = symbol
        footprints[symbol] = footprint
    totals = tuple(maximum_antichain_weight(ancestors, {name: value[i] for name, value in footprints.items()})
                   for i in range(4))
    register_limit = min(p.contract.register_file_capacity_per_sm for p in prepared)
    shared_limit = min(p.contract.shared_memory_capacity_bytes for p in prepared)
    if any(total > limit for total, limit in zip(
        totals, (register_limit, shared_limit, max_threads_per_sm, max_blocks_per_sm), strict=True,
    )):
        raise RuntimeContractError(
            f"Concurrent kernel programs exceed their joint {architecture} residency contract: "
            f"registers={totals[0]}, shared={totals[1]}, threads={totals[2]}."
        )
    return {
        "registers": totals[0],
        "shared_bytes": totals[1],
        "threads": totals[2],
        "blocks": totals[3],
        "streams": len(tails),
    }


class ProgramDAG:
    def __init__(self, specs, prepared, *, device, target):
        import torch

        expected_cc = _NVIDIA_CAPABILITIES.get(target)
        if expected_cc is None:
            raise RuntimeContractError(f"Concurrent kernel programs require a supported NVIDIA target, got {target!r}.")
        self.specs, self.prepared, self.device = specs, prepared, device
        properties = torch.cuda.get_device_properties(device)
        if (properties.major, properties.minor) != expected_cc:
            architecture = target.removeprefix("nvidia-").upper()
            raise RuntimeContractError(f"Concurrent kernel programs require an {architecture} device.")
        self.resource_report = verify_joint_resources(
            specs, prepared, properties.multi_processor_count, target=target,
            max_threads_per_sm=int(getattr(properties, "max_threads_per_multiprocessor",
                                           2048 if expected_cc == (9, 0) else 1536)),
            max_blocks_per_sm=int(getattr(properties, "max_blocks_per_multiprocessor",
                                          24 if expected_cc == (8, 9) else 32)),
        )
        shared_capacity = properties.shared_memory_per_multiprocessor
        shared_bytes = self.resource_report["shared_bytes"]
        if shared_capacity <= 0 or shared_bytes > shared_capacity:
            raise RuntimeContractError(
                "Joint program residency exceeds or lacks a physical shared-memory capacity."
            )
        self.serial = self.resource_report["streams"] == 1
        # Concurrent streams and cooperative grids need a uniform carveout
        # for admission. Independent serial kernels use the driver's preference.
        if not self.serial or any(s["requires_grid_wide_sync"] for s in specs):
            from flagmega.runtime.nvidia_function_config import configure_joint_shared_carveout

            with torch.cuda.device(device):
                self.resource_report["shared_carveout_percent"] = configure_joint_shared_carveout(
                    prepared, shared_bytes, shared_capacity,
                )
        self.streams, self.events = (), {}
        if not self.serial:
            self.streams = tuple(torch.cuda.Stream(device=device)
                                 for _ in range(max(s["stream_index"] for s in specs) + 1))
            self.events = {s["symbol"]: torch.cuda.Event(enable_timing=False) for s in specs}
        self.mutable = frozenset(index for s in specs for index in s["external_writes"])
        parents = {parent for s in specs for parent in s["depends_on"]}
        self.sinks = tuple(s["symbol"] for s in specs if s["symbol"] not in parents)
        self.caller_stream = None

    def _verify_external_aliases(self, arguments):
        spans = []
        for index, value in enumerate(arguments):
            if hasattr(value, "data_ptr"):
                begin = value.data_ptr()
                spans.append((index, begin, begin + value.numel() * value.element_size()))
        for position, (left, lo, hi) in enumerate(spans):
            for right, other_lo, other_hi in spans[position + 1 :]:
                if (left in self.mutable or right in self.mutable) and lo < other_hi and other_lo < hi:
                    raise RuntimeContractError(
                        "Concurrent kernel programs cannot bind undeclared writable external aliases."
                    )

    def launch(self, external_arguments, descriptors, *, stream=None):
        import torch

        caller = (
            torch.cuda.current_stream(self.device)
            if stream is None
            else stream
            if isinstance(stream, torch.cuda.Stream)
            else torch.cuda.ExternalStream(stream, device=self.device)
        )
        if self.caller_stream is not None and self.caller_stream != caller.cuda_stream:
            raise RuntimeContractError(
                "A concurrent program instance is bound to its first caller stream; prepare another instance."
            )
        self.caller_stream = caller.cuda_stream
        self._verify_external_aliases(external_arguments)
        if self.serial:
            # Ordered kernels on the caller stream already observe all DAG dependencies.
            for prepared in self.prepared:
                prepared.launch(*external_arguments, *descriptors, stream=caller.cuda_stream)
            return
        for branch in self.streams:
            branch.wait_stream(caller)
        for spec, prepared in zip(self.specs, self.prepared, strict=True):
            branch = self.streams[spec["stream_index"]]
            for parent in spec["depends_on"]:
                branch.wait_event(self.events[parent])
            prepared.launch(*external_arguments, *descriptors, stream=branch.cuda_stream)
            self.events[spec["symbol"]].record(branch)
        for sink in self.sinks:
            caller.wait_event(self.events[sink])
