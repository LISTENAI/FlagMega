# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Cross-check native launch descriptors against typed signature roots and IR."""

from collections.abc import Mapping
from dataclasses import replace
from math import prod

from flagmega.abi.native.config import CppCodegenConfig
from flagmega.abi.native.program_abi import (
    PROGRAM_SCHEMA,
    SCALAR_TAGS,
    ArgTag,
    external_span_expression,
    identity,
    runtime_dimension_formal,
    slot,
)
from flagmega.abi.native.program_profile import MODE, RECORD_BYTES, SCHEMA
from flagmega.abi.package.call_abi import dynamic_grid_expressions
from flagmega.abi.package.launch_attestation import verify_launch_identity
from flagmega.abi.package.package_plan import plain_package_value
from flagmega.abi.package.runtime_binding import describe_function_runtime_binding, runtime_dimension_arguments
from flagmega.abi.programs.validation import verify_runtime_binding, verify_structured_schedule
from flagmega.errors import ArtifactError, CodegenError, IRSchemaError, IRVerificationError, RuntimeContractError
from flagmega.ir import verify_buffer_plan
from flagmega.ir.schemas.counter_epoch_plan import CounterEpochPlan, verify_counter_epoch_plan
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.schemas.program_execution import verify_program_execution

_PLAN_ERROR = "Native program manifest differs from authoritative typed TIR."


def _require(condition, message=_PLAN_ERROR):
    if not condition:
        raise ArtifactError(message)


def verify_native_programs(codegen, module, *, package=None, config=None):
    """Verify the manifest, program proof, typed roots, and diagnostic ranges."""
    try:
        return _verify_native_programs(codegen, module, package, config)
    except (KeyError, IndexError, TypeError, ValueError, CodegenError, IRSchemaError,
            IRVerificationError, RuntimeContractError) as error:
        raise ArtifactError(_PLAN_ERROR) from error


def _verify_native_programs(codegen, module, package, config):
    actual = codegen.get("cpp_programs")
    _require(isinstance(actual, Mapping) and actual.get("schema") == PROGRAM_SCHEMA)
    _require(actual.get("plan_sha256") == identity({k: v for k, v in actual.items() if k != "plan_sha256"}))
    epoch = module.metadata.get("counter_epoch_plan")
    execution_module = module
    if epoch is not None:
        execution_module = replace(
            module, metadata={k: v for k, v in module.metadata.items() if k != "counter_epoch_plan"}
        )
    _require(actual.get("semantic_hash") == execution_module.semantic_hash)
    verify_launch_identity(codegen, module, package=package, message=_PLAN_ERROR)

    if config is None:
        config = (
            CppCodegenConfig.from_data(codegen["cpp_codegen_config"])
            if "cpp_codegen_config" in codegen
            else CppCodegenConfig()
        )
    requested = module.metadata.get("kernel_program_partition", ())
    _require(bool(requested))
    request_by_call = {tuple(request["calls"]): request for request in requested}
    typed_execution = verify_program_execution(module)
    if typed_execution is None:
        _require(actual.get("program_execution") is None)
    else:
        verify_structured_schedule(module, actual.get("program_execution"), [
            {**invocation, **{key: actual["entries"][invocation["entry_id"]][key]
                             for key in ("calls", "requires_grid_wide_sync")}}
            for invocation in actual["invocations"]
        ], message=_PLAN_ERROR)

    binding = (package.abi.runtime_bindings[module.entry] if package is not None
               else describe_function_runtime_binding(module))
    plan = verify_buffer_plan(module)
    args = {arg["name"]: plan.buffer_map[arg["buffer"]] for arg in binding["arguments"]}
    roots = tuple(args.get(name) for name in binding["signature"])
    dimensions = tuple(runtime_dimension_arguments(binding).items())
    root_dimensions = dict(enumerate(dimensions, start=len(roots)))
    root_count = len(roots) + len(dimensions)
    manifest_binding = codegen.get("runtime_binding")
    if manifest_binding is not None:
        verify_runtime_binding(manifest_binding, binding, message=_PLAN_ERROR)

    entries = actual["entries"]
    is_amd = (
        codegen.get("platform") == "amd"
        or (package is not None and package.abi.target_platform == "amd")
        or str(module.metadata.get("target", "")).startswith("amd-")
    )
    _verify_native_entries(entries, request_by_call, config, is_amd=is_amd)
    amd_package_plan = actual.get("amd_package_plan")
    if amd_package_plan is not None:
        _require(is_amd and isinstance(amd_package_plan, Mapping))
        for key in ("fp16_mid_pairs", "fp16_routes_pairs"):
            pairs = amd_package_plan.get(key, ())
            _require(isinstance(pairs, (tuple, list)))
            for pair in pairs:
                _require(
                    isinstance(pair, (tuple, list))
                    and len(pair) == 2
                    and all(type(eid) is int and 0 <= eid < len(entries) for eid in pair)
                )

    invocations = actual["invocations"]
    _require(isinstance(invocations, (tuple, list)) and bool(invocations))
    seen = set()
    external = {edge["name"]: edge for edge in binding.get("external_dim_bindings", ())}
    for index, invocation in enumerate(invocations):
        entry_id = invocation["entry_id"]
        _require(type(entry_id) is int and 0 <= entry_id < len(entries) and invocation["ordinal"] == index)
        seen.add(entry_id)
        bindings = invocation["argument_bindings"]
        _require(invocation["frame_identity"] == identity(bindings))
        for arg, formal in zip(bindings, entries[entry_id]["signature"], strict=True):
            kind = arg["kind"]
            tag = ArgTag(formal["tag"])
            _require(formal["pointer"] is (tag is ArgTag.POINTER))
            if kind == "immediate":
                _require(SCALAR_TAGS[arg["dtype"]] == tag)
                slot(tag, arg["value"])
                continue
            source = arg["source"]
            _require(type(source) is int and 0 <= source < root_count)
            if source in root_dimensions:
                symbol, name = root_dimensions[source]
                _require(kind == "argument" and formal == runtime_dimension_formal(name, binding["dim_bounds"][symbol]))
                continue
            _require("runtime_dim_bounds" not in formal)
            buffer = roots[source]
            if dimensions and kind == "argument" and buffer is not None and buffer.storage != "scalar":
                edge = external[binding["signature"][source]]
                expected_span = external_span_expression(edge, buffer.dtype.itemsize)
                _require(formal.get("min_nbytes_expression") == expected_span)
            scalar = buffer is not None and buffer.storage == "scalar"
            if kind in {"argument", "scalar_argument"} and scalar:
                dtype = buffer.dtype.value
                _require(tag == SCALAR_TAGS[dtype] and (kind == "argument" or arg["dtype"] == dtype))
            else:
                _require(not scalar and tag is ArgTag.POINTER and kind in {"argument", "pointer"})
                if kind == "pointer":
                    _require(all(type(arg[key]) is int and arg[key] >= 0
                                 for key in ("byte_offset", "scope_stride_bytes")))
    _require(seen == set(range(len(entries))))

    profile = codegen.get("program_profile")
    if profile is not None:
        _verify_profile(profile, actual)
    recorded_epoch = codegen.get("cpp_counter_epoch_plan")
    message = "Counter epoch plan differs from authoritative typed TIR."
    _require(plain_package_value(epoch) == recorded_epoch, message)
    if recorded_epoch is not None:
        typed = CounterEpochPlan.from_data(recorded_epoch)
        verify_counter_epoch_plan(typed, actual, recorded_epoch["device_source_sha256"])
    return actual


def _verify_native_entries(entries, request_by_call, config, *, is_amd=False):
    _require(isinstance(entries, (tuple, list)) and bool(entries))
    for index, entry in enumerate(entries):
        launch = request_by_call.get(tuple(entry["calls"]))
        _require(entry["entry_id"] == index and entry["warp_size"] == 32)
        if config.block_threads is not None:
            _require(entry["block_threads"] == config.block_threads)
        elif launch is not None:
            planned = launch["num_warps"] * entry["warp_size"]
            expected = max(planned, 256) if is_amd else planned
            _require(entry["block_threads"] in ({planned, expected} if is_amd else {planned}))
        _require(type(entry["block_threads"]) is int and entry["block_threads"] > 0
                 and entry["block_threads"] % entry["warp_size"] == 0)
        grid = entry["grid"]
        _require(len(grid) == 3 and all(type(axis) is int and axis > 0 for axis in grid))
        recipe = entry.get("launch_recipe")
        if recipe is not None:
            typed_recipe = TaskLaunchRecipe.from_data(recipe)
            _require(tuple(grid) == typed_recipe.grid_upper_bound)
            dynamic_grid = dynamic_grid_expressions(typed_recipe)
            if dynamic_grid is not None:
                _require(launch is not None and plain_package_value(launch["launch_recipe"]) == recipe
                         and entry["launch_kind"] == "ordinary")
        else:
            dynamic_grid = None
        _require(entry.get("dynamic_grid_expressions") == dynamic_grid)
        if launch is not None and launch.get("launch_recipe") is not None and dynamic_grid_expressions(
            TaskLaunchRecipe.from_data(launch["launch_recipe"])
        ) is not None:
            _require(recipe is not None)


def _verify_profile(profile, programs):
    message = "Native trace profile differs from its typed entry census."
    _require(profile.get("schema") == SCHEMA and profile.get("mode") == MODE
             and profile.get("record_bytes") == RECORD_BYTES
             and profile.get("plan_sha256") == programs["plan_sha256"]
             and profile.get("identity") == identity({k: v for k, v in profile.items() if k != "identity"}), message)
    offset = 0
    sites_by_entry = {}
    for scope, invocation in zip(profile["ranges"], programs["invocations"], strict=True):
        entry = programs["entries"][invocation["entry_id"]]
        sites = scope["sites"]
        warps = prod(entry["grid"]) * entry["block_threads"] // entry["warp_size"]
        capacity = warps * len(sites)
        nbytes = 16 + capacity * RECORD_BYTES
        _require(sites[:2] == [{"id": 0, "name": "entry"}, {"id": 1, "name": "exit"}]
                 and len({site["id"] for site in sites}) == len(sites)
                 and sites_by_entry.setdefault(entry["entry_id"], sites) == sites, message)
        _require(scope == dict(entry_id=entry["entry_id"], invocation=invocation["ordinal"],
                 call_path=invocation["call_path"], frame_identity=invocation["frame_identity"],
                 grid=entry["grid"], block_threads=entry["block_threads"], launch_kind=entry["launch_kind"],
                 warps=warps, sites=sites, offset=offset, capacity=capacity, nbytes=nbytes), message)
        offset += nbytes
    _require(profile["trace_nbytes"] == offset, message)
