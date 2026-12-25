# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Per-sequence launch ABI derived from a structured program's argument bindings."""

from __future__ import annotations

from dataclasses import dataclass

from flagmega.abi.native.program_abi import identity
from flagmega.abi.package.package_plan import plain_package_value
from flagmega.errors import ArtifactError


@dataclass(frozen=True)
class SequenceRoot:
    buffer: str
    role: str
    index: int
    dynamic_position: int | None


@dataclass(frozen=True)
class WorkspaceView:
    argument: int
    root: int
    byte_offset: int
    dtype: str | None


@dataclass(frozen=True)
class SequenceEntry:
    symbol: str
    calls: tuple[str, ...]
    views: tuple[WorkspaceView, ...]


@dataclass(frozen=True)
class SequenceLaunchPlan:
    roots: tuple[SequenceRoot, ...]
    entries: tuple[SequenceEntry, ...]

    @classmethod
    def derive(cls, package):
        names = tuple(package["signature_arguments"])
        dynamic = tuple(package["dynamic_argument_indices"])
        positions = {index: pos for pos, index in enumerate(dynamic)}
        external = {arg["name"]: arg for arg in package["runtime_binding"]["arguments"]}
        pools = package["pool_arguments"]
        roots = []
        for index, name in enumerate(names):
            if index in positions:
                arg = external.get(name)
                if not arg or arg["role"] not in ("parameter", "result"):
                    raise ArtifactError("Sequence launch requires named external buffers.")
                roots.append(SequenceRoot(arg["buffer"], arg["role"], index, positions[index]))
            elif name in pools:
                pool = pools[name]
                role = "readonly" if pool == "rdata" else "workspace"
                roots.append(SequenceRoot(pool, role, index, None))
            else:
                roots.append(SequenceRoot(name, "constant", index, None))
        if (len({r.buffer for r in roots}) != len(roots) or len(positions) != len(dynamic)
                or any(type(i) is not int or not 0 <= i < len(roots) for i in dynamic)):
            raise ArtifactError("Invalid or ambiguous sequence launch roots.")
        entries = tuple(_entry(kernel, roots) for kernel in package["kernels"])
        return cls(tuple(roots), entries)

    def to_data(self):
        return {
            "schema": "flagmega.sequence-launch/v1",
            "roots": [vars(root).copy() for root in self.roots],
            "entries": [
                {"symbol": entry.symbol, "calls": list(entry.calls),
                 "views": [vars(view).copy() for view in entry.views]}
                for entry in self.entries
            ],
        }

    @classmethod
    def verified(cls, package):
        supplied = package.get("sequence_launch_plan")
        if supplied is None:
            raise ArtifactError("Missing compiler-emitted sequence launch plan. Recompile the artifact.")
        try:
            plan = cls.derive(package)
            matches = identity(plain_package_value(supplied)) == identity(plan.to_data())
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise ArtifactError("Malformed sequence launch plan or program bindings.") from exc
        if not matches:
            raise ArtifactError("Sequence launch plan differs from the program bindings.")
        return plan


def _entry(kernel, roots):
    views = []
    for index, binding in enumerate(kernel["argument_bindings"]):
        if binding["kind"] == "immediate":
            continue
        source = binding["source"]
        if type(source) is not int or not 0 <= source < len(roots):
            raise ArtifactError("Invalid sequence argument source.")
        if roots[source].role != "workspace":
            continue
        if binding["kind"] == "argument":
            views.append(WorkspaceView(index, source, 0, None))
        elif binding["kind"] == "pointer" and "linear_source" not in binding:
            offset = binding["byte_offset"]
            if type(offset) is not int or offset < 0 or not binding["dtype"]:
                raise ArtifactError("Invalid workspace pointer in sequence launch.")
            views.append(WorkspaceView(index, source, offset, binding["dtype"]))
        else:
            raise ArtifactError("Unsupported sequence workspace projection.")
    return SequenceEntry(kernel["entry_symbol"], tuple(kernel["calls"]), tuple(views))
