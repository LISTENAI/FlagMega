# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Runtime launch recipes for independent tasks over one chip-local value."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from threading import RLock

from flagmega.errors import IRSchemaError
from flagmega.ir.schemas.execution_mesh import KernelProgramKind
from flagmega.ir.types.dim_expr import Dimension, ceil_div, evaluate_dim

TASK_LAUNCH_SCHEMA = 'flagmega.independent-linear-tiles/v1'


def _positive_work_extent(name: str, value: int | Dimension) -> int | Dimension:
    if type(value) is int and value > 0:
        return value
    if (isinstance(value, Dimension) and type(value.minimum) is int
            and value.minimum >= 1 and type(value.maximum) is int):
        return value.fixed_value if value.is_fixed else value
    raise IRSchemaError(f"Task launch {name} must be a positive integer or a bounded positive dimension.")


def _extent_from_data(value):
    return Dimension.from_data(value) if isinstance(value, Mapping) else value


@dataclass(frozen=True)
class TaskLaunchRecipe:
    work_size: int | Dimension
    tile_size: int
    program_kind: KernelProgramKind
    max_ctas: int | None = None
    ctas_per_sm: int = 1

    def __post_init__(self):
        object.__setattr__(self, "work_size", _positive_work_extent("work_size", self.work_size))
        for name in ('tile_size', 'ctas_per_sm'):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise IRSchemaError(f'Task launch {name} must be a positive integer.')
        if self.max_ctas is not None and (type(self.max_ctas) is not int or self.max_ctas <= 0):
            raise IRSchemaError('Task launch max_ctas must be a positive integer.')
        try:
            object.__setattr__(self, 'program_kind', KernelProgramKind(self.program_kind))
        except (ValueError, TypeError) as exc:
            raise IRSchemaError('Unknown task launch program kind.') from exc
        if self.program_kind is KernelProgramKind.ORDINARY and self.max_ctas is not None:
            raise IRSchemaError('Ordinary linear tiles launch one CTA per task; a CTA cap requires persistent mapping.')

    @property
    def task_count(self) -> int | Dimension:
        if isinstance(self.work_size, Dimension):
            return ceil_div(self.work_size, self.tile_size)
        return (self.work_size + self.tile_size - 1) // self.tile_size

    @property
    def grid_upper_bound(self) -> tuple[int, int, int]:
        tasks = self.task_count
        count = tasks.maximum if isinstance(tasks, Dimension) else tasks
        assert count is not None
        return min(count, self.max_ctas or count), 1, 1

    def resolve(
        self, *, sm_count: int, max_ctas: int | None = None, runtime_dims: Mapping[str, int] | None = None,
    ) -> tuple[int, int, int]:
        """No device reads or CPU synchronization; SM count is host metadata.

        Independent persistent tasks have no all-grid residency requirement.
        SM count is a scheduling choice, not a progress proof for algorithms
        with cross-CTA waits; those require a different explicit recipe.
        """
        if type(sm_count) is not int or sm_count <= 0:
            raise IRSchemaError('Task launch requires a positive runtime SM count.')
        if max_ctas is not None and (type(max_ctas) is not int or max_ctas <= 0):
            raise IRSchemaError('Runtime CTA cap must be a positive integer.')
        count = self.task_count
        if isinstance(count, Dimension):
            if count.is_fixed:
                count = count.fixed_value
            elif runtime_dims is not None:
                count = evaluate_dim(count, runtime_dims)
            else:
                raise IRSchemaError("Symbolic task launch requires runtime dimension bindings.")
        if self.program_kind is KernelProgramKind.ORDINARY:
            if max_ctas is not None:
                raise IRSchemaError('Ordinary mapping cannot change its one-CTA-per-task grid.')
        else:
            count = min(count, sm_count * self.ctas_per_sm, self.max_ctas or count, max_ctas or count)
        return count, 1, 1

    def to_data(self):
        work_size = self.work_size
        return {'schema': TASK_LAUNCH_SCHEMA,
                'work_size': work_size.to_data() if isinstance(work_size, Dimension) else work_size,
                'tile_size': self.tile_size,
                'program_kind': self.program_kind.value, 'max_ctas': self.max_ctas, 'ctas_per_sm': self.ctas_per_sm}

    @classmethod
    def from_data(cls, data):
        schema = data.get('schema') if isinstance(data, Mapping) else None
        if schema == STAGED_TASK_LAUNCH_SCHEMA:
            return StagedTaskLaunchRecipe.from_data(data)
        if isinstance(schema, str) and schema != TASK_LAUNCH_SCHEMA:
            recipe_cls = _LAUNCH_RECIPE_SCHEMAS.get(schema)
            if recipe_cls is None:
                _ensure_launch_recipes()
                recipe_cls = _LAUNCH_RECIPE_SCHEMAS.get(schema)
            if recipe_cls is not None:
                return recipe_cls.from_data(data)
        fields = {'schema', 'work_size', 'tile_size', 'program_kind', 'max_ctas', 'ctas_per_sm'}
        if not isinstance(data, Mapping) or set(data) != fields or data.get('schema') != TASK_LAUNCH_SCHEMA:
            raise IRSchemaError('Invalid or unsupported independent-task launch recipe.')
        return cls(_extent_from_data(data['work_size']), data['tile_size'], data['program_kind'],
                   data['max_ctas'], data['ctas_per_sm'])


STAGED_TASK_LAUNCH_SCHEMA = "flagmega.staged-task-launch/v1"
_SUPPORTED_WARP_COUNTS = frozenset((1, 2, 4, 8, 16, 32))
_TRANSPORT_KINDS = ("direct", "cp_async", "tma", "l2_prefetch")
_STAGED_FIELDS = (
    "tile_k", "split_factor", "consumer_warps", "producer_warps", "producer_registers",
    "register_budget", "transport_kind", "stage_capacity", "stage_bytes", "prefetch_window", "token_rows",
)


def _validate_warp_resources(
    capability, *, consumer_warps: int, producer_warps: int, register_budget: int | None,
    producer_registers: int | None, ctas_per_sm: int,
) -> None:
    warp_size = capability.warp_size
    if (consumer_warps + producer_warps) * warp_size > capability.max_threads_per_block:
        raise IRSchemaError("Launch requires more threads than the target allows per block.")
    if register_budget is not None:
        per_warp = consumer_warps * register_budget + producer_warps * (producer_registers or register_budget)
        if per_warp * warp_size * ctas_per_sm > capability.max_registers_per_sm:
            raise IRSchemaError("Launch register demand exceeds the target's register capacity per SM.")


def _validate_stage_resources(capability, stage_bytes: int, stage_capacity: int) -> None:
    if stage_bytes * stage_capacity > capability.max_shared_memory_bytes:
        raise IRSchemaError("Launch stages exceed the target's shared memory capacity.")


@dataclass(frozen=True)
class StagedTaskLaunchRecipe(TaskLaunchRecipe):
    """Independent tiles with an explicit producer, consumer, and transport schedule."""

    tile_k: int | None = None
    split_factor: int = 1
    consumer_warps: int = 4
    producer_warps: int = 0
    producer_registers: int | None = None
    register_budget: int | None = None
    transport_kind: str = "direct"
    stage_capacity: int = 1
    stage_bytes: int = 0
    prefetch_window: int = 0
    token_rows: int | Dimension = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "token_rows", _positive_work_extent("token_rows", self.token_rows))
        for name in ("tile_k", "producer_registers", "register_budget"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise IRSchemaError(f"Staged task launch {name} must be a positive integer.")
        for name in ("split_factor", "stage_capacity"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise IRSchemaError(f"Staged task launch {name} must be a positive integer.")
        for name in ("producer_warps", "stage_bytes", "prefetch_window"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise IRSchemaError(f"Staged task launch {name} must be a non-negative integer.")
        if type(self.consumer_warps) is not int or self.consumer_warps not in _SUPPORTED_WARP_COUNTS:
            raise IRSchemaError("Staged task launch consumer_warps must be a power of two in [1, 32].")
        if not isinstance(self.transport_kind, str) or self.transport_kind not in _TRANSPORT_KINDS:
            raise IRSchemaError("Unsupported staged task launch transport_kind.")
        if self.transport_kind in ("cp_async", "tma") and self.stage_bytes and self.stage_capacity < 2:
            raise IRSchemaError("Staged async transport with a payload requires stage_capacity of at least two.")

    def validate_against_capability(self, capability) -> None:
        _validate_warp_resources(
            capability, consumer_warps=self.consumer_warps, producer_warps=self.producer_warps,
            register_budget=self.register_budget, producer_registers=self.producer_registers,
            ctas_per_sm=self.ctas_per_sm,
        )
        _validate_stage_resources(capability, self.stage_bytes, self.stage_capacity)

    def to_data(self) -> dict[str, object]:
        token_rows = self.token_rows
        return {
            **super().to_data(),
            "schema": STAGED_TASK_LAUNCH_SCHEMA,
            **{name: getattr(self, name) for name in _STAGED_FIELDS},
            "token_rows": token_rows.to_data() if isinstance(token_rows, Dimension) else token_rows,
        }

    @classmethod
    def from_data(cls, data) -> StagedTaskLaunchRecipe:
        required = {"schema", "work_size", "tile_size", "program_kind"}
        allowed = required | {"max_ctas", "ctas_per_sm", *_STAGED_FIELDS}
        if (not isinstance(data, Mapping) or data.get("schema") != STAGED_TASK_LAUNCH_SCHEMA
                or not required <= data.keys() <= allowed):
            raise IRSchemaError("Invalid or unsupported staged task launch recipe.")
        fields = {name: value for name, value in data.items() if name != "schema"}
        for name in ("work_size", "token_rows"):
            if name in fields:
                fields[name] = _extent_from_data(fields[name])
        return cls(**fields)


_LAUNCH_RECIPE_SCHEMAS: dict[str, type[TaskLaunchRecipe]] = {}
_LAUNCH_RECIPE_BOOTSTRAPPER: Callable[[], None] | None = None
_LAUNCH_RECIPE_BOOTSTRAPPED = False
_LAUNCH_RECIPE_LOCK = RLock()


def register_launch_recipe_bootstrapper(loader: Callable[[], None]) -> None:
    global _LAUNCH_RECIPE_BOOTSTRAPPER
    _LAUNCH_RECIPE_BOOTSTRAPPER = loader


def register_launch_recipe_schema(schema: str, recipe_cls: type[TaskLaunchRecipe]) -> None:
    with _LAUNCH_RECIPE_LOCK:
        existing = _LAUNCH_RECIPE_SCHEMAS.get(schema)
        if existing is not None and existing is not recipe_cls:
            raise ValueError(f"Launch recipe schema {schema!r} is already registered to {existing}.")
        _LAUNCH_RECIPE_SCHEMAS[schema] = recipe_cls


def _ensure_launch_recipes() -> None:
    global _LAUNCH_RECIPE_BOOTSTRAPPED
    with _LAUNCH_RECIPE_LOCK:
        if not _LAUNCH_RECIPE_BOOTSTRAPPED and _LAUNCH_RECIPE_BOOTSTRAPPER is not None:
            _LAUNCH_RECIPE_BOOTSTRAPPER()
            _LAUNCH_RECIPE_BOOTSTRAPPED = True
