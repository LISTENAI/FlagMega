# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Cross-check native launch descriptors against typed signature roots and IR."""

from collections.abc import Mapping
from dataclasses import replace
from math import prod

from flagmega.abi.native.config import CppCodegenConfig
from flagmega.abi.native.program_abi import PROGRAM_SCHEMA, SCALAR_TAGS, ArgTag, identity, slot
from flagmega.abi.native.program_profile import MODE, RECORD_BYTES, SCHEMA
from flagmega.abi.package.launch_attestation import verify_launch_identity
from flagmega.abi.package.package_plan import plain_package_value
from flagmega.abi.package.runtime_binding import describe_function_runtime_binding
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
    root_count = len(roots)
    manifest_binding = codegen.get("runtime_binding")
    if manifest_binding is not None:
        verify_runtime_binding(manifest_binding, binding, message=_PLAN_ERROR)

    entries = actual["entries"]
    _require(isinstance(entries, (tuple, list)) and bool(entries))
    for index, entry in enumerate(entries):
        launch = request_by_call.get(tuple(entry["calls"]))
        _require(entry["entry_id"] == index and entry["warp_size"] == 32)
        if config.block_threads is not None:
            _require(entry["block_threads"] == config.block_threads)
        elif launch is not None:
            _require(entry["block_threads"] == launch["num_warps"] * entry["warp_size"])
        _require(type(entry["block_threads"]) is int and entry["block_threads"] > 0
                 and entry["block_threads"] % entry["warp_size"] == 0)
        grid = entry["grid"]
        _require(len(grid) == 3 and all(type(axis) is int and axis > 0 for axis in grid))
        recipe = entry.get("launch_recipe")
        if recipe is not None:
            _require(tuple(grid) == TaskLaunchRecipe.from_data(recipe).grid_upper_bound)

    invocations = actual["invocations"]
    _require(isinstance(invocations, (tuple, list)) and bool(invocations))
    seen = set()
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
            buffer = roots[source]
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
