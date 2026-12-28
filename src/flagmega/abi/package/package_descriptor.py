# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Backend-independent execution package description and serialization."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from types import MappingProxyType

from flagmega.abi.memory.function_pool_abi import bank_row_strides, function_pool_origins
from flagmega.abi.package.conventions import pool_function_arguments_for_module
from flagmega.abi.package.package_plan import plain_package_value, require_package_plan
from flagmega.abi.package.runtime_binding import describe_function_runtime_binding
from flagmega.abi.programs.schedule import describe_function_schedule
from flagmega.errors import CodegenError, IRVerificationError
from flagmega.ir import IRModule, verify_buffer_plan, verify_module

EXECUTION_PACKAGE_ABI_SCHEMA = "flagmega.execution-package-abi/v1"
TIR_PACKAGE_DESCRIPTOR_SCHEMA = "flagmega.triton-package-descriptor/v1"


@dataclass(frozen=True)
class ExecutionPackageDescriptor:
    schema: str
    target_platform: str
    target_architecture: str
    entry: str
    reachable_functions: tuple[str, ...]
    root_schedule: Mapping[str, object]
    runtime_bindings: Mapping[str, Mapping[str, object]]
    owned_pool_origins: Mapping[str, object]
    package_plan: Mapping[str, object]
    launch_contract: Mapping[str, object]
    cooperative_grid: bool
    capability_snapshot: Mapping[str, object]

    def __post_init__(self) -> None:
        if self.schema != EXECUTION_PACKAGE_ABI_SCHEMA:
            raise ValueError("Unsupported execution package ABI schema.")
        for name in ("target_platform", "target_architecture", "entry"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"Invalid execution package ABI {name}.")
        reachable = self.reachable_functions
        if (not isinstance(reachable, (list, tuple))
                or any(not isinstance(name, str) or not name for name in reachable)
                or len(set(reachable)) != len(reachable) or self.entry in reachable):
            raise ValueError("Invalid execution package ABI reachable functions.")
        object.__setattr__(self, "reachable_functions", tuple(reachable))
        if type(self.cooperative_grid) is not bool:
            raise ValueError("Invalid execution package ABI cooperative grid flag.")
        for name in ("root_schedule", "runtime_bindings", "owned_pool_origins",
                     "package_plan", "launch_contract", "capability_snapshot"):
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                raise ValueError(f"Invalid execution package ABI {name}.")
            object.__setattr__(self, name, _freeze(value))
        if (self.runtime_bindings.keys() != {self.entry, *reachable}
                or any(not isinstance(binding, Mapping) for binding in self.runtime_bindings.values())):
            raise ValueError("Execution package ABI runtime bindings differ from the reachable functions.")

    def to_data(self) -> dict[str, object]:
        return {field.name: plain_package_value(getattr(self, field.name)) for field in fields(self)}

    def source_data(self) -> dict[str, object]:
        """Make a mutable projection while retaining the original ABI sequence types."""
        return {field.name: _thaw(getattr(self, field.name)) for field in fields(self)}

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> ExecutionPackageDescriptor:
        if not isinstance(data, Mapping) or data.keys() != {field.name for field in fields(cls)}:
            raise ValueError("Invalid execution package ABI fields.")
        return cls(**data)


class _FrozenList(tuple):
    """Retain the source ABI's distinction between arrays and tuples."""


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return _FrozenList(_freeze(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value):
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, _FrozenList):
        return [_thaw(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_thaw(item) for item in value)
    return value


def describe_execution_package(
    module: IRModule, *, pool_function_arguments: bool | None = None,
    capability_snapshot: Mapping[str, object] | None = None,
) -> ExecutionPackageDescriptor:
    """Project verified TIR and its launch plan into a portable ABI.

    ``pool_function_arguments`` explicitly overrides the convention. When it is
    ``None``, the value is derived from the template target's ``platform`` and
    ``architecture`` fields through ``flagmega.abi.platforms``. A per-model
    calling-convention override in metadata is not consulted.
    """
    try:
        verify_module(module)
    except IRVerificationError as error:
        raise CodegenError(str(error), stage=error.stage, node_id=error.node_id) from error
    buffer_plan = verify_buffer_plan(module)
    target = module.metadata.get("codegen_template_target")
    if not isinstance(target, Mapping):
        raise CodegenError("Selected TIR has no target-owned codegen_template_target metadata.", stage=module.stage)
    if pool_function_arguments is None:
        pool_function_arguments = pool_function_arguments_for_module(module)
    platform = str(target.get("platform", ""))
    architecture = str(target.get("architecture", ""))
    package_plan = require_package_plan(module, "tir_call_graph")
    launch = module.metadata.get("launch_contract")
    if not isinstance(launch, Mapping):
        raise CodegenError("Bufferized TIR has no target launch contract.", stage=module.stage)
    plan_launch = package_plan.get("launch")
    if not isinstance(plan_launch, Mapping):
        raise CodegenError("TIR package plan has no launch resource contract.")

    call_abis: dict[str, dict[str, object]] = {}
    schedule = describe_function_schedule(module, call_abi_cache=call_abis)
    reachable = tuple(schedule["reachable_functions"])
    bindings = {
        name: describe_function_runtime_binding(module, function_name=name, call_abi=call_abis.get(name))
        for name in (module.entry, *reachable)
    }
    _verify_package_call_closure(package_plan, bindings)
    origins = (
        function_pool_origins(bindings, bank_row_strides(module, buffer_plan), entry=module.entry)
        if pool_function_arguments else {}
    )
    return ExecutionPackageDescriptor(
        schema=EXECUTION_PACKAGE_ABI_SCHEMA,
        target_platform=platform,
        target_architecture=architecture,
        entry=module.entry,
        reachable_functions=reachable,
        root_schedule=schedule,
        runtime_bindings=bindings,
        owned_pool_origins=origins,
        package_plan=package_plan,
        launch_contract=launch,
        cooperative_grid=bool(plan_launch.get("cooperative_grid", False)),
        capability_snapshot=(
            module.metadata.get("target_capability", {}) if capability_snapshot is None else capability_snapshot
        ),
    )


def _verify_package_call_closure(
    package_plan: Mapping[str, object],
    bindings: Mapping[str, Mapping[str, object]],
) -> None:
    raw_calls = package_plan.get("calls")
    if not isinstance(raw_calls, (tuple, list)):
        raise CodegenError("TIR package plan has no selected call closure.")
    planned = _call_closure(raw_calls, source="target package plan")
    actual = _call_closure(
        (
            call
            for binding in bindings.values()
            for call in binding["call_abi"]["kernel_calls"]
        ),
        source="bufferized function graph",
    )
    if planned != actual:
        raise CodegenError(
            "Target TIR package call closure differs from the bufferized "
            f"function graph: planned={planned}, actual={actual}."
        )


def _call_closure(values, *, source: str) -> dict[str, tuple[str, str]]:
    """Return an order-independent implementation closure keyed by call id.

    A module stores functions in structural order while the runtime binding
    walks them in call-graph order.  Neither ordering is an execution schedule;
    execution order lives in each function ABI.  Requiring those two incidental
    orders to agree made otherwise identical multi-function packages fail.
    """

    result: dict[str, tuple[str, str]] = {}
    for value in values:
        call = str(value["call"])
        implementation = (str(value["family"]), str(value["variant"]))
        if call in result:
            raise CodegenError(
                f"Duplicate TIR call id {call!r} in {source}."
            )
        result[call] = implementation
    return result
