# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Launch geometry over an already fixed data distribution.

A launch geometry changes how one kernel program executes, never which
values it owns. It is applied by the TIR lowering after the distribution
search has fixed every SBP and mesh choice, so selecting a variant can
never silently reshard a tensor. Implementations may declare the exact
warp counts and register budgets their renderer accepts; those become
target-proven candidates. A candidate authored later at the checkpoint is
accepted structurally and must prove itself through the numerical gate and
artifact verification; lowering still enforces the base candidate's
minimum warps.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import cast

from flagmega.errors import IRSchemaError
from flagmega.ir.schemas.execution_mesh import KernelProgramKind
from flagmega.ir.schemas.launch_recipe import (
    _SUPPORTED_WARP_COUNTS,
    _TRANSPORT_KINDS,
    TASK_LAUNCH_SCHEMA,
    StagedTaskLaunchRecipe,
    TaskLaunchRecipe,
    _validate_stage_resources,
    _validate_warp_resources,
)

LAUNCH_GEOMETRY_SCHEMA = "flagmega.launch-geometry/v1"
SCHEDULE_GEOMETRY_SCHEMA = "flagmega.launch-geometry/v2"


def is_register_budget(value: object) -> bool:
    return type(value) is int and (value == 255 or 8 <= value <= 256 and value % 8 == 0)


_GEOMETRY_FIELDS = frozenset(
    ("schema", "num_warps", "maxnreg", "task_mapping", "base_candidate"))
_SCHEDULE_KNOBS = {
    "tile_n": "tile-n",
    "tile_k": "tile-k",
    "split_factor": "split",
    "consumer_warps": "cwarps",
    "producer_warps": "pwarps",
    "producer_registers": "pregs",
    "transport_kind": "transport",
    "stage_capacity": "stages",
    "prefetch_window": "prefetch",
}
_COMPACT_MAPPING_FIELDS = {"schema", "program_kind", "max_ctas", "ctas_per_sm"}


@dataclass(frozen=True)
class LaunchGeometry:
    """One reviewed execution geometry for a selected kernel candidate.

    ``num_warps`` and ``maxnreg`` are exact overrides. ``task_mapping`` may
    only refine the base independent-task schema by changing ``max_ctas``:
    the task domain, tile size, program kind, and resident-CTA count stay
    the implementation's contract. ``base_candidate`` binds the geometry to
    the TIR candidate it was proposed for so a later candidate change fails
    loudly instead of applying an incompatible launch.
    """

    num_warps: int | None = None
    maxnreg: int | None = None
    task_mapping: Mapping[str, object] | TaskLaunchRecipe | None = None
    base_candidate: str | None = None
    tile_n: int | None = field(default=None, kw_only=True)
    tile_k: int | None = field(default=None, kw_only=True)
    split_factor: int | None = field(default=None, kw_only=True)
    consumer_warps: int | None = field(default=None, kw_only=True)
    producer_warps: int | None = field(default=None, kw_only=True)
    producer_registers: int | None = field(default=None, kw_only=True)
    transport_kind: str | None = field(default=None, kw_only=True)
    stage_capacity: int | None = field(default=None, kw_only=True)
    prefetch_window: int | None = field(default=None, kw_only=True)
    _schema: str = field(default=LAUNCH_GEOMETRY_SCHEMA, init=False, repr=False)
    _recipe: TaskLaunchRecipe | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        schedule = self._schedule_data()
        if schedule:
            object.__setattr__(self, "_schema", SCHEDULE_GEOMETRY_SCHEMA)
        if self.num_warps is None and self.maxnreg is None and self.task_mapping is None and not schedule:
            raise IRSchemaError("Launch geometry must change at least one launch knob.")
        if self.num_warps is not None and (
                type(self.num_warps) is not int or self.num_warps not in _SUPPORTED_WARP_COUNTS):
            raise IRSchemaError("Launch geometry num_warps must be a power of two in [1, 32].")
        if self.maxnreg is not None and not is_register_budget(self.maxnreg):
            raise IRSchemaError("Launch geometry maxnreg must be 255 or a multiple of eight in [8, 256].")
        if self.base_candidate is not None and (
                not isinstance(self.base_candidate, str) or not self.base_candidate.strip()):
            raise IRSchemaError("Launch geometry base_candidate must be a non-empty string.")
        for name, value in schedule.items():
            if name == "transport_kind":
                if not isinstance(value, str) or value not in _TRANSPORT_KINDS:
                    raise IRSchemaError("Unsupported launch geometry transport_kind.")
            elif type(value) is not int or value < (0 if name in ("producer_warps", "prefetch_window") else 1):
                raise IRSchemaError(f"Launch geometry {name} has an invalid integer bound.")
            elif name == "consumer_warps" and value not in _SUPPORTED_WARP_COUNTS:
                raise IRSchemaError("Launch geometry consumer_warps must be a power of two in [1, 32].")
        self._normalize_task_launch_mapping()

    def _normalize_task_launch_mapping(self):
        if self.task_mapping is not None:
            raw = self.task_mapping
            if isinstance(raw, TaskLaunchRecipe):
                raw = raw.to_data()
            if not isinstance(raw, Mapping):
                raise IRSchemaError("Launch geometry task_mapping must be a mapping.")
            mapping = dict(raw)
            if mapping.get("schema") == TASK_LAUNCH_SCHEMA and set(mapping) == _COMPACT_MAPPING_FIELDS:
                # The compact independent-task mapping is expanded against the
                # node's vector schedule when the kernel is rendered; here it
                # must already carry the persistent CTA cap that will change.
                try:
                    recipe = TaskLaunchRecipe(
                        1, 1, cast(KernelProgramKind, mapping["program_kind"]),
                        cast("int | None", mapping["max_ctas"]),
                        cast(int, mapping["ctas_per_sm"]))
                except (IRSchemaError, KeyError, TypeError, ValueError) as error:
                    raise IRSchemaError(
                        "Launch geometry compact task mapping is not a task launch recipe.") from error
            else:
                try:
                    recipe = TaskLaunchRecipe.from_data(mapping)
                except (IRSchemaError, KeyError, TypeError, ValueError) as error:
                    raise IRSchemaError(
                        "Launch geometry task_mapping is not a task launch recipe.") from error
            if type(recipe) is StagedTaskLaunchRecipe:
                object.__setattr__(self, "_schema", SCHEDULE_GEOMETRY_SCHEMA)
            elif type(recipe) is not TaskLaunchRecipe:
                raise IRSchemaError(
                    "Launch geometry only refines the base independent-task mapping.")
            if self._schema == LAUNCH_GEOMETRY_SCHEMA and recipe.max_ctas is None:
                raise IRSchemaError(
                    "Launch geometry task_mapping must set max_ctas; the uncapped mapping is the default.")
            if self._schema == SCHEDULE_GEOMETRY_SCHEMA and set(mapping) != _COMPACT_MAPPING_FIELDS:
                mapping = recipe.to_data()
            object.__setattr__(self, "task_mapping", MappingProxyType(mapping))
            object.__setattr__(self, "_recipe", recipe)

    def _schedule_data(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in _SCHEDULE_KNOBS if getattr(self, name) is not None}

    def validate_resources(self, capability) -> None:
        recipe = self._recipe
        staged = recipe if isinstance(recipe, StagedTaskLaunchRecipe) else None
        _validate_warp_resources(
            capability,
            consumer_warps=self.consumer_warps or self.num_warps or (staged.consumer_warps if staged else 0),
            producer_warps=self.producer_warps
            if self.producer_warps is not None
            else (staged.producer_warps if staged else 0),
            register_budget=self.maxnreg or (staged.register_budget if staged else None),
            producer_registers=self.producer_registers or (staged.producer_registers if staged else None),
            ctas_per_sm=recipe.ctas_per_sm if recipe else 1,
        )
        if staged is not None:
            _validate_stage_resources(capability, staged.stage_bytes, self.stage_capacity or staged.stage_capacity)

    @property
    def variant(self) -> str:
        """Stable candidate suffix for this geometry."""
        parts = []
        if self.num_warps is not None:
            parts.append(f"warps-{self.num_warps}")
        if self.maxnreg is not None:
            parts.append(f"maxnreg-{self.maxnreg}")
        if self._recipe is not None and self._recipe.max_ctas is not None:
            parts.append(f"ctas-{self._recipe.max_ctas}")
        schedule = self._schedule_data()
        if isinstance(self._recipe, StagedTaskLaunchRecipe):
            for name in _SCHEDULE_KNOBS:
                if name == "tile_n":
                    continue
                value = getattr(self._recipe, name)
                if value is not None:
                    schedule.setdefault(name, value)
        parts.extend(f"{label}-{schedule[name]}" for name, label in _SCHEDULE_KNOBS.items() if name in schedule)
        return "-".join(parts)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LaunchGeometry):
            return NotImplemented
        return self.to_data() == other.to_data()

    def __hash__(self) -> int:
        return hash(json.dumps(self.to_data(), sort_keys=True))

    def candidate_id(self, base_candidate: str) -> str:
        return f"{base_candidate}.{self.variant}"

    def to_data(self) -> dict[str, object]:
        return {
            "schema": self._schema,
            "num_warps": self.num_warps,
            "maxnreg": self.maxnreg,
            "task_mapping": None if self.task_mapping is None else dict(self.task_mapping),
            "base_candidate": self.base_candidate,
            **self._schedule_data(),
        }

    @classmethod
    def from_data(cls, data) -> LaunchGeometry:
        if not isinstance(data, Mapping):
            raise IRSchemaError("Launch geometry must be a mapping.")
        schema = data.get("schema")
        if schema == LAUNCH_GEOMETRY_SCHEMA:
            if set(data) != _GEOMETRY_FIELDS:
                raise IRSchemaError("Launch geometry has unknown or missing fields.")
            mapping = data["task_mapping"]
            if mapping is not None and (
                    not isinstance(mapping, Mapping) or mapping.get("schema") != TASK_LAUNCH_SCHEMA):
                raise IRSchemaError("Launch geometry only refines the base independent-task mapping.")
            return LaunchGeometry(**{name: data[name] for name in _GEOMETRY_FIELDS - {"schema"}})
        if schema == SCHEDULE_GEOMETRY_SCHEMA:
            if not data.keys() <= _GEOMETRY_FIELDS | _SCHEDULE_KNOBS.keys():
                raise IRSchemaError("Schedule geometry has unknown fields.")
            return ScheduleGeometry(**{name: value for name, value in data.items() if name != "schema"})
        raise IRSchemaError("Unsupported launch geometry schema.")


@dataclass(frozen=True, eq=False)
class ScheduleGeometry(LaunchGeometry):
    """Version two launch geometry with explicit scheduling knobs."""

    _schema: str = field(default=SCHEDULE_GEOMETRY_SCHEMA, init=False, repr=False)


__all__ = ["LAUNCH_GEOMETRY_SCHEMA", "SCHEDULE_GEOMETRY_SCHEMA", "LaunchGeometry", "ScheduleGeometry"]
