# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify persisted backend projections against the executable language ABI."""

from collections import Counter
from collections.abc import Mapping
from math import prod

from flagmega.abi.package.call_abi import dynamic_grid_expressions
from flagmega.abi.package.package_plan import plain_package_value, verify_program_mesh
from flagmega.abi.package.runtime_binding import (
    DEVICE_CONTEXT_ARGUMENTS,
    DEVICE_CONTEXT_HANDLES,
    runtime_dimension_arguments,
)
from flagmega.abi.programs.contracts import (
    ASCEND_PROGRAM_OPTIONS,
    KERNEL_PROGRAM_DAG_COMPLETION_SCHEMA,
    KERNEL_PROGRAM_DAG_SCHEMA,
    KERNEL_PROGRAM_FUNCTION_SCHEMA,
    KERNEL_PROGRAM_MESH_DAG_SCHEMA,
    KERNEL_PROGRAM_MESH_SCHEMA,
    KERNEL_PROGRAM_SCHEMA,
    KERNEL_PROGRAM_STRUCTURED_SCHEMA,
    ascend_launch_options,
    ascend_program_options,
)
from flagmega.abi.programs.dependencies import verify_program_dependencies
from flagmega.abi.programs.prefill_projection import (
    HC8_TILE,
    Q6_K_TILE,
    hc8_affine_projection,
    hc8_prefill_tile,
    hc8_unpack_tasks,
    prefill_projection_recipe,
    prefill_slice_recipe,
    q6_k_prefill_tile,
    q6_k_unpack_tasks,
)
from flagmega.errors import ArtifactError
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.schemas.program_execution import CallInvocation, LoopInvocation, verify_program_execution
from flagmega.ir.schemas.program_order import program_stream_indices
from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_for_call
from flagmega.ir.types.distributed_inference import tensor_of


def verify_structured_schedule(module, execution, launches, *, message):
    plan = verify_program_execution(module)
    if plan is None:
        raise ArtifactError(message)
    typed = plain_package_value(module.metadata["kernel_program_execution"])
    actual = plain_package_value(execution)
    _verify_invocation_paths(plan, launches, message)
    if actual == typed:
        return
    if not isinstance(actual, Mapping) or actual.keys() != typed.keys():
        raise ArtifactError(message)
    if any(actual[key] != value for key, value in typed.items() if key != "functions"):
        raise ArtifactError(message)
    if not isinstance(actual["functions"], list) or len(actual["functions"]) != len(typed["functions"]):
        raise ArtifactError(message)

    requests = {request["symbol"]: request for request in module.metadata["kernel_program_partition"]}
    for original, projected in zip(typed["functions"], actual["functions"], strict=True):
        if not isinstance(projected, Mapping) or projected.keys() != original.keys() or any(
                projected[key] != value for key, value in original.items() if key != "steps"):
            raise ArtifactError(message)
        kept = iter(projected["steps"])
        following = next(kept, None)
        previous = None
        for step in original["steps"]:
            if step == following:
                previous = step
                following = next(kept, None)
                continue
            # HC epilogue folding may publish two typed calls through one
            # backend entry. Only adjacent program steps can collapse.
            if step["kind"] != "program" or previous is None or previous["kind"] != "program":
                raise ArtifactError(message)
            before, after = (tuple(requests[item["symbol"]]["calls"]) for item in (previous, step))
            if not any(tuple(launch["calls"]) == (*before, *after) for launch in launches):
                raise ArtifactError(message)
            previous = None
        if following is not None:
            raise ArtifactError(message)


def _verify_invocation_paths(plan, launches, message):
    """Resolve the published call path using typed For bounds and call edges."""
    functions = {function.function: function.steps for function in plan.functions}
    transfers = {
        "initial": ("initial", "current"), "result": ("current", "result"),
        "stage": ("yielded", "staging"), "commit": ("staging", "current"),
    }

    def scope(path, *, stop_at_loop=False):
        name = plan.entry
        cursor = iter(path)
        for call in cursor:
            step = next((step for step in functions[name]
                         if isinstance(step, (CallInvocation, LoopInvocation)) and step.call == call), None)
            if step is None:
                raise ArtifactError(message)
            if isinstance(step, LoopInvocation):
                iteration = next(cursor, None)
                if stop_at_loop and iteration is None:
                    return step
                try:
                    index = int(iteration)
                except (TypeError, ValueError) as error:
                    raise ArtifactError(message) from error
                if str(index) != iteration or index not in range(step.start, step.stop, step.step):
                    raise ArtifactError(message)
                if stop_at_loop and path[-2:] == (call, iteration):
                    return step
            name = step.callee
        if stop_at_loop:
            raise ArtifactError(message)
        return name

    for launch in launches:
        path = launch.get("call_path")
        if not isinstance(path, (list, tuple)) or any(not isinstance(key, str) for key in path):
            raise ArtifactError(message)
        path = tuple(path)
        kind = launch.get("invocation_kind", "program")
        if kind == "program":
            scope(path)
        elif kind == "loop_copy":
            if (not path or path[-1] not in transfers or
                    tuple(launch.get("transfer", ())) != transfers[path[-1]]):
                raise ArtifactError(message)
            scope(path[:-1], stop_at_loop=True)
        elif kind != "device_completion" or launch.get("calls") or launch.get("requires_grid_wide_sync") is not True:
            raise ArtifactError(message)


def verify_runtime_binding(binding, typed, *, message="Runtime binding differs from the typed physical call ABI."):
    if not isinstance(binding, Mapping):
        raise ArtifactError(message)
    # The source expands device context and counters outside the root pools.
    expected = plain_package_value(typed)
    expected["signature"] = [name for name in expected["signature"]
                             if name not in {"device_dptr", "_flagmega_counters"}]
    actual = plain_package_value(binding)
    # Derived source roots are source/runtime aliases declared separately
    # from the physical byte-pool allocation ABI. Their exact table is checked
    # by _verify_root_signature after this physical binding comparison.
    if isinstance(actual, dict):
        actual.pop("source_root_views", None)
    if actual != expected:
        raise ArtifactError(message)


_MESH_SCHEMAS = {KERNEL_PROGRAM_MESH_SCHEMA, "flagmega.kernel-programs/v6-mesh", KERNEL_PROGRAM_MESH_DAG_SCHEMA}
_STRUCTURED_SCHEMAS = {KERNEL_PROGRAM_STRUCTURED_SCHEMA, "flagmega.kernel-programs/v5-structured"}
_PARTITION_SCHEMAS = _MESH_SCHEMAS | {
    KERNEL_PROGRAM_SCHEMA, KERNEL_PROGRAM_DAG_SCHEMA, KERNEL_PROGRAM_DAG_COMPLETION_SCHEMA,
    KERNEL_PROGRAM_FUNCTION_SCHEMA,
}


def verify_triton_programs(codegen, module, abi, *, allow_launch_options=True):
    """Verify launch resources without importing or executing generated Python."""
    schema = codegen.get("kernel_program_schema")
    raw = codegen.get("kernels")
    requests = module.metadata.get("kernel_program_partition")
    if requests is None:
        if raw or schema is not None or codegen.get("program_execution") is not None:
            raise ArtifactError("Kernel programs have no typed TIR partition.")
        return ()
    if not isinstance(raw, (tuple, list)) or not raw or any(not isinstance(spec, Mapping) for spec in raw):
        raise ArtifactError("Kernel program entries differ from the typed TIR partition.")
    if plain_package_value(abi.package_plan.get("programs")) != plain_package_value(requests):
        raise ArtifactError("Kernel program partition differs from the typed package plan.")
    if schema in _STRUCTURED_SCHEMAS:
        return _verify_structured_programs(codegen, module, abi, raw, requests)
    if schema not in _PARTITION_SCHEMAS or len(raw) != len(requests) or codegen.get("program_execution") is not None:
        raise ArtifactError("Kernel program resource schema differs from its typed TIR partition.")
    return _verify_flat_programs(codegen, module, abi, raw, requests, schema, allow_launch_options)


def _verify_flat_programs(codegen, module, abi, raw, requests, schema, allow_launch_options):
    mesh_programs = schema in _MESH_SCHEMAS
    mesh_dag = schema == KERNEL_PROGRAM_MESH_DAG_SCHEMA
    shared = schema == KERNEL_PROGRAM_FUNCTION_SCHEMA or mesh_dag and module.metadata.get("expert_bank") is not None
    completion = shared or mesh_dag or schema == KERNEL_PROGRAM_DAG_COMPLETION_SCHEMA
    dag = completion or schema == KERNEL_PROGRAM_DAG_SCHEMA
    streams = program_stream_indices(requests, policy=module.metadata.get(
        "kernel_program_stream_policy", "minimum_chains_v1"))
    if dag != (streams is not None):
        raise ArtifactError("Kernel program dependency schema differs from its TIR request.")
    if dag:
        external_writes, device_completion = verify_program_dependencies(
            module, requests, codegen["runtime_binding"], with_device_completion=True)
    selected = _selected_parameters(module)
    result = []
    for spec, request in zip(raw, requests, strict=True):
        grid_fields = _verify_dynamic_grid(spec, request)
        options = _program_options(spec, request, selected, abi.target_platform, allow_launch_options)
        if mesh_programs:
            verify_program_mesh(module, request)
        _verify_task_owner(spec, request, abi)
        if (
            not isinstance(spec, Mapping)
            or set(spec)
            != ({"symbol", "grid", "num_warps", "dynamic_argument_indices", "requires_grid_wide_sync", "calls"}
                | ({"depends_on", "stream_index", "external_writes"} if dag else set())
                | ({"device_completion"} if completion else set())
                | ({"entry_function", "entry_symbol", "argument_bindings"} if shared else set())
                | ({"task_owner_partition"} if request.get("tasks_per_owner", 1) > 1 else set())
                | ({'execution_mesh', 'program_kind', 'data_placement'} if mesh_programs else set())
                | ({'launch_recipe'} if mesh_programs and 'launch_recipe' in request else set())
                | ({'maxnreg'} if 'maxnreg' in request else set())
                | grid_fields | options)
            or spec.get("symbol") != request.get("symbol")
            or spec.get("num_warps") != request.get("num_warps")
            or spec.get('maxnreg') != request.get('maxnreg')
            or any(plain_package_value(spec.get(key)) != plain_package_value(request.get(key))
                   for key in ('execution_mesh', 'program_kind', 'data_placement', 'launch_recipe')
                   if mesh_programs)
            or plain_package_value(spec.get("calls")) != plain_package_value(request.get("calls"))
        ):
            raise ArtifactError("Kernel program resources differ from the typed TIR request.")
        if dag and (
            plain_package_value(spec.get("depends_on")) != plain_package_value(request["depends_on"])
            or type(spec.get("stream_index")) is not int
            or spec["stream_index"] != streams[spec["symbol"]]
            or not isinstance(spec.get("external_writes"), (tuple, list))
            or any(type(v) is not int or v < 0 or v >= len(codegen["runtime_binding"]["arguments"])
                   for v in spec["external_writes"])
            or tuple(spec["external_writes"]) != external_writes[spec["symbol"]]
        ):
            raise ArtifactError("Kernel program dependencies differ from the typed program plan.")
        if completion and (type(spec.get("device_completion")) is not bool
                           or spec["device_completion"] != device_completion[spec["symbol"]]
                           or spec["device_completion"] and spec["requires_grid_wide_sync"] is not True):
            raise ArtifactError("Kernel program device completion differs from its typed peer effects.")
        if ("requires_grid_wide_sync" in request
                and spec.get("requires_grid_wide_sync") is not request["requires_grid_wide_sync"]):
            raise ArtifactError("Program synchronization differs from the typed TIR request.")
        warps = spec["num_warps"]
        grid = spec["grid"]
        dynamic = spec["dynamic_argument_indices"]
        if (
            type(warps) is not int
            or warps not in (1, 2, 4, 8, 16, 32)
            or not isinstance(grid, (tuple, list))
            or len(grid) != 3
            or any(type(v) is not int or v <= 0 for v in grid)
            or not isinstance(dynamic, (tuple, list))
            or any(type(v) is not int or v < 0 for v in dynamic)
            or tuple(dynamic) != _expected_dynamic(spec, codegen)
            or type(spec["requires_grid_wide_sync"]) is not bool
        ):
            raise ArtifactError("Invalid kernel program physical launch resources.")
        result.append({**spec, "grid": tuple(grid), "dynamic_argument_indices": tuple(dynamic)})
    return tuple(result)



def _verify_dynamic_grid(spec, request):
    raw_recipe = request.get("launch_recipe")
    expected = dynamic_grid_expressions(TaskLaunchRecipe.from_data(raw_recipe)) if raw_recipe else None
    if plain_package_value(spec.get("dynamic_grid_expressions")) != expected:
        raise ArtifactError("Kernel program dynamic grid differs from the typed task recipe.")
    if expected is None:
        return set()
    if (plain_package_value(spec.get("launch_recipe")) != plain_package_value(raw_recipe)
            or tuple(spec["grid"]) != TaskLaunchRecipe.from_data(raw_recipe).grid_upper_bound
            or spec.get("requires_grid_wide_sync")):
        raise ArtifactError("Symbolic task recipe requires a verified upper grid and an independent launch.")
    return {"dynamic_grid_expressions"}


def _selected_parameters(module):
    return {node.id: dispatch.microkernel.parameters for node in module.nodes
            if (dispatch := kernel_dispatch_for_call(module, node)) is not None and dispatch.microkernel is not None}


def _program_options(spec, request, selected, platform, allowed, *, structured=False):
    expected = {key: request[key] for key in ("launch_pdl", "enable_static_shared") if key in request}
    if any(type(value) is not bool for value in expected.values()):
        raise ArtifactError("Invalid typed program launch options.")
    if expected.get("launch_pdl") and spec.get("requires_grid_wide_sync"):
        raise ArtifactError("PDL is incompatible with program grid synchronization.")
    if not structured:
        calls = [{"parameters": selected[call]} for call in request["calls"] if call in selected]
        expected.update(ascend_program_options(platform, calls))
    actual = ascend_launch_options(spec, error_type=ArtifactError)
    actual.update({key: spec[key] for key in ("launch_pdl", "enable_static_shared") if key in spec})
    if structured:
        # Structured lowering can add per-phase Ascend selections.
        actual = {key: value for key, value in actual.items() if key not in ASCEND_PROGRAM_OPTIONS}
    if (actual and not allowed or actual.keys() != expected.keys()
            or any(type(actual[key]) is not type(value) or actual[key] != value for key, value in expected.items())):
        raise ArtifactError("Program options/resources differ from the rebuilt typed package.")
    extras = set(expected)
    if "compile_options" in spec:
        if not isinstance(spec["compile_options"], Mapping):
            raise ArtifactError("Invalid program compile options.")
        extras.add("compile_options")
    prefill_stages = {
        params["num_stages"] for call in request["calls"] if (params := selected.get(call, {})).get("variant")
        in ("sm120_chunked_wy", "sm120_token_scan", "sm120_paged_flash") and "num_stages" in params
    }
    if prefill_stages:
        (stages,) = prefill_stages
        if spec.get("compile_options") != {"num_stages": stages}:
            raise ArtifactError("SM120 prefill pipeline stage count differs from the selected variant.")
    return extras


def _verify_task_owner(spec, request, abi, *, grid_override=None, check_grid=True):
    tasks = request.get("tasks_per_owner", 1)
    partition = spec.get("task_owner_partition")
    grid = (list(request.get("grid", abi.package_plan["launch"]["grid"]))
            if grid_override is None else grid_override)
    if tasks > 1:
        if not isinstance(partition, Mapping) or type(partition.get("tasks_per_owner")) is not int:
            raise ArtifactError("Missing typed program task ownership.")
        if partition["tasks_per_owner"] != tasks:
            raise ArtifactError("Kernel program task ownership differs from its typed callee write partition.")
        if partition.get("persistent_ascend"):
            cores = abi.capability_snapshot.get("vector_core_num")
            if abi.target_platform != "ascend" or type(cores) is not int or cores < 1:
                raise ArtifactError("Invalid persistent vector-core task ownership.")
            grid = [min(cores, tasks), 1, 1]
        owner_count = partition.get("owner_count")
        if owner_count is not None and (
                type(owner_count) is not int or owner_count < 1
                or grid_override is None and not partition.get("persistent_ascend") and grid[0] != owner_count * tasks):
            raise ArtifactError("Kernel program grid differs from its task owner count.")
    elif partition is not None:
        raise ArtifactError("Undeclared kernel program task ownership.")
    if check_grid and plain_package_value(spec.get("grid")) != grid:
        raise ArtifactError("Kernel program grid differs from the typed TIR request.")


def _expected_dynamic(spec, codegen):
    dynamic = tuple(codegen["dynamic_argument_indices"])
    bindings = spec.get("argument_bindings")
    if bindings is None:
        return dynamic
    if not isinstance(bindings, (list, tuple)):
        raise ArtifactError("Invalid shared entry argument bindings.")
    count = len(codegen["signature_arguments"])
    indices = []
    for index, binding in enumerate(bindings):
        kind = binding.get("kind")
        if kind == "immediate":
            continue
        source = binding.get("source")
        if kind not in {"argument", "pointer", "scalar_argument"} or type(source) is not int or not 0 <= source < count:
            raise ArtifactError("Shared entry argument binding has no typed signature root.")
        linear_source = binding.get("linear_source")
        if linear_source is not None and (type(linear_source) is not int or not 0 <= linear_source < count):
            raise ArtifactError("Shared entry linear pointer binding has no typed dimension root.")
        if source in dynamic or linear_source in dynamic:
            indices.append(index)
    return tuple(indices)


def _verify_structured_programs(codegen, module, abi, raw, requests):
    message = "Structured invocations or physical bindings differ from the typed TIR plan."
    verify_structured_schedule(module, codegen.get("program_execution"), raw, message=message)
    by_calls = {(request["function"], tuple(request["calls"])): request for request in requests}
    selected = _selected_parameters(module)
    call_phases = Counter(
        (call, tuple(spec["call_path"]))
        for spec in raw if spec.get("invocation_kind") == "program"
        for call in spec.get("calls", ())
    )
    result = []
    for index, spec in enumerate(raw):
        grid = spec["grid"]
        if (not isinstance(grid, (list, tuple)) or len(grid) != 3
                or any(type(axis) is not int or axis <= 0 for axis in grid)
                or type(spec["num_warps"]) is not int or spec["num_warps"] not in {1, 2, 4, 8, 16, 32}
                or tuple(spec["dynamic_argument_indices"]) != _expected_dynamic(spec, codegen)):
            raise ArtifactError(message)
        calls, path = _invocation_key(spec)
        # Program IDs can recur in different host call scopes. The source
        # projection may also combine adjacent typed program steps.
        matches = [request for (_, owned), request in by_calls.items() if calls == owned]
        if len(matches) == 1:
            phase_count = max((call_phases[call, path] for call in calls), default=1)
            _verify_structured_launch(spec, matches[0], abi, selected, phase_count, message)
            if _is_prefill_cache_update(matches[0], selected, abi.target_platform):
                _verify_prefill_cache_update(raw, index, matches[0], phase_count, module)
            elif _is_sm120_paged_flash_union(matches[0], selected, abi.target_platform, module):
                _verify_sm120_paged_flash_union(raw, index, matches[0], phase_count, module)
            elif _is_pooled_qsa_indexer(matches[0], selected, abi.target_platform, module):
                _verify_pooled_qsa_indexer(raw, index, matches[0], phase_count, module, selected)
            elif unpack := _block_unpack_geometry(matches[0], selected, abi.target_platform):
                _verify_sm120_projection(raw, index, matches[0], phase_count, module, *unpack)
            elif wy := _sm120_wy_parameters(matches[0], selected, abi.target_platform):
                _verify_sm120_wy(raw, index, matches[0], phase_count, wy)
            else:
                request = matches[0]
                if (codegen.get("target_architecture") == "sm120" and len(calls) == 1
                        and selected.get(calls[0], {}).get("family") == "slice" and phase_count == 1):
                    tuned = prefill_slice_recipe(request.get("launch_recipe"))
                    if tuned and plain_package_value(spec.get("launch_recipe")) == tuned.to_data():
                        request = {**request, "launch_recipe": tuned.to_data()}
                _verify_dynamic_grid(spec, request)
        elif "dynamic_grid_expressions" in spec:
            raise ArtifactError("Dynamic launch has no unique typed program.")
        result.append({**spec, "grid": tuple(grid),
                       "dynamic_argument_indices": tuple(spec["dynamic_argument_indices"])})
    return tuple(result)


def _is_prefill_cache_update(request, selected, platform):
    if platform != "nvidia" or len(request["calls"]) != 1:
        return False
    params = selected.get(request["calls"][0], {})
    return (
        params.get("variant") == "sm120_prefill"
        and params.get("family") in ("update_paged_attention_kv_cache", "update_paged_attention_kv_cache_pair")
    )


def _block_unpack_geometry(request, selected, platform):
    if platform != "nvidia" or len(request["calls"]) != 1:
        return None
    params = selected.get(request["calls"][0], {})
    warps = {"prefill_mma": 8, "sm120_mma": 8, "hc8_mma": 4}.get(params.get("variant"))
    if params.get("family") == "block_fp8" and warps is not None and params.get("unpack_tasks"):
        return params, warps
    return None


def _verify_sm120_projection(raw, index, request, phase_count, module, params, warps):
    call, = request["calls"]
    node = module.node_map[call]
    q6 = params["variant"] in ("prefill_mma", "sm120_mma")
    legacy_tasks = params["unpack_tasks"]
    dispatch = kernel_dispatch_for_call(module, node)
    value = tensor_of(module.node_map[node.inputs[0]].type)
    result = tensor_of(node.type)
    rows, k = value.shape
    width = result.shape[-1].fixed_value * prod(dispatch.semantic_attrs.get("output_lanes", ()))
    paired = dispatch.semantic_attrs.get("paired_swiglu", False)
    tile = q6_k_prefill_tile(width, k.fixed_value, paired) if q6 else hc8_prefill_tile(width, k.fixed_value)
    recipe = prefill_projection_recipe(rows, width, tile, paired)
    tuned_request = {**request, "launch_recipe": recipe.to_data()}
    if not q6 and phase_count == 1:
        spec = raw[index]
        for alt_tile in (HC8_TILE, (64, 64, 128), (32, 256, 64)):
            previous = prefill_projection_recipe(rows, width, alt_tile)
            if plain_package_value(spec.get("launch_recipe")) == previous.to_data():
                recipe = previous
                tuned_request = {**request, "launch_recipe": recipe.to_data()}
                break
        if (spec.get("entry_symbol") != request["symbol"] or spec["requires_grid_wide_sync"]
                or tuple(spec["grid"]) != recipe.grid_upper_bound):
            raise ArtifactError("SM120 HC8 fused projection differs from its verified schedule.")
        _verify_dynamic_grid(spec, tuned_request)
        return

    prepare_index = index if raw[index].get("entry_symbol") == f'{request["symbol"]}_unpack' else index - 1
    if (not q6 and hc8_affine_projection(width, k.fixed_value)
            and 0 <= prepare_index < len(raw) - 1
            and tuple(raw[prepare_index]["grid"]) == (hc8_unpack_tasks(rows.maximum, width), 1, 1)):
        _verify_ordered_prefill_phase(
            raw, index, tuned_request, phase_count, "unpack", hc8_unpack_tasks(rows.maximum, width), 8,
        )
        if tuple(raw[prepare_index + 1]["grid"]) != recipe.grid_upper_bound:
            raise ArtifactError("SM120 HC8 affine compute grid differs from its verified task recipe.")
        return
    tuned_tasks = q6_k_unpack_tasks(rows.maximum, width, k.fixed_value, paired) if q6 else None
    if (q6 and 0 <= prepare_index < len(raw) - 1
            and tuple(raw[prepare_index]["grid"]) == (tuned_tasks, 1, 1)):
        accepted_tiles = (tile, Q6_K_TILE)
        if not paired and width >= 2048 and k.fixed_value >= 2048:
            accepted_tiles += ((64, 64, 64),)
        for accepted_tile in accepted_tiles:
            accepted = prefill_projection_recipe(rows, width, accepted_tile, paired)
            if plain_package_value(raw[prepare_index + 1].get("launch_recipe")) == accepted.to_data():
                actual_warps = raw[prepare_index + 1].get("num_warps")
                compute_warps = (
                    actual_warps
                    if accepted_tile in ((128, 128, 128), (64, 128, 64)) and actual_warps in (request["num_warps"], 8)
                    else request["num_warps"]
                )
                _verify_ordered_prefill_phase(
                    raw, index, {**request, "num_warps": compute_warps, "launch_recipe": accepted.to_data()},
                    phase_count, "unpack", tuned_tasks, warps,
                )
                if tuple(raw[prepare_index + 1]["grid"]) != accepted.grid_upper_bound:
                    raise ArtifactError("SM120 Q6_K compute grid differs from its verified task recipe.")
                return
    _verify_ordered_prefill_phase(raw, index, request, phase_count, "unpack", legacy_tasks, warps)


def _sm120_wy_parameters(request, selected, platform):
    if platform != "nvidia" or len(request["calls"]) != 1:
        return None
    params = selected.get(request["calls"][0], {})
    return params if params.get("variant") == "sm120_chunked_wy" and params.get("wy_chunk_recipe") else None


def _verify_sm120_wy(raw, index, request, phase_count, params):
    parent = request["symbol"]
    symbols = (f"{parent}_prepare", parent, f"{parent}_finish")
    entry = raw[index].get("entry_symbol")
    first = index - symbols.index(entry) if entry in symbols else -1
    phases = raw[first:first + 3] if first >= 0 else ()
    if (phase_count != 3 or len(phases) != 3
            or tuple(phase.get("entry_symbol") for phase in phases) != symbols):
        raise ArtifactError("SM120 chunked WY requires three ordered launches.")
    recipe = params["wy_chunk_recipe"]
    update_tasks = 32 * (128 // params["tile_state"][1])
    for phase in phases:
        if (_invocation_key(phase) != _invocation_key(raw[index])
                or phase["requires_grid_wide_sync"] or phase["num_warps"] != request["num_warps"]):
            raise ArtifactError("SM120 chunked WY launch differs from its typed schedule.")
    if tuple(phases[1]["grid"]) != (update_tasks, 1, 1) or "launch_recipe" in phases[1]:
        raise ArtifactError("SM120 chunked WY update grid differs from its state stripes.")
    _verify_dynamic_grid(phases[0], {"launch_recipe": recipe})
    _verify_dynamic_grid(phases[1], {})
    _verify_dynamic_grid(phases[2], {"launch_recipe": recipe})


def _verify_prefill_cache_update(raw, index, request, phase_count, module=None):
    # Publish the old base and any length advance before writing cache rows.
    if phase_count == 3 and module is not None:
        from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type

        node = module.node_map[request["calls"][0]]
        config = paged_attention_state_config_from_type(module.node_map[node.inputs[1]].type)
        if config.pooled_ratio is not None:
            parent = request["symbol"]
            symbols = (f"{parent}_metadata", parent, f"{parent}_tail")
            entry = raw[index].get("entry_symbol")
            first = index - symbols.index(entry) if entry in symbols else -1
            phases = raw[first:first + 3] if first >= 0 else ()
            if len(phases) != 3 or tuple(p.get("entry_symbol") for p in phases) != symbols:
                raise ArtifactError("SM120 pooled prefill cache update requires three ordered launches.")
            for phase in phases:
                if (_invocation_key(phase) != _invocation_key(raw[index])
                        or phase["requires_grid_wide_sync"] or phase["num_warps"] != request["num_warps"]):
                    raise ArtifactError("SM120 pooled prefill cache update differs from its typed schedule.")
            if tuple(phases[0]["grid"]) != (1, 1, 1) or tuple(phases[2]["grid"]) != (1, 1, 1):
                raise ArtifactError("SM120 pooled prefill metadata/tail grid must be [1, 1, 1].")
            _verify_dynamic_grid(phases[0], {})
            _verify_dynamic_grid(phases[1], request)
            _verify_dynamic_grid(phases[2], {})
            return
    _verify_ordered_prefill_phase(raw, index, request, phase_count, "metadata", 1, request["num_warps"])


def _is_sm120_paged_flash_union(request, selected, platform, module):
    if platform != "nvidia" or len(request["calls"]) != 1:
        return False
    params = selected.get(request["calls"][0], {})
    if params.get("family") != "dsa_paged_attention" or params.get("variant") != "sm120_paged_flash":
        return False
    from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type

    node = module.node_map[request["calls"][0]]
    return paged_attention_state_config_from_type(module.node_map[node.inputs[2]].type).max_sequence_length > 2048


def _verify_sm120_paged_flash_union(raw, index, request, phase_count, module):
    from flagmega.ir import ceil_div
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

    parent = request["symbol"]
    symbols = (f"{parent}_union", parent)
    entry = raw[index].get("entry_symbol")
    first = index - symbols.index(entry) if entry in symbols else -1
    phases = raw[first:first + 2] if first >= 0 else ()
    if phase_count != 2 or len(phases) != 2 or tuple(p.get("entry_symbol") for p in phases) != symbols:
        raise ArtifactError("SM120 sparse union flash attention requires two ordered launches.")
    node = module.node_map[request["calls"][0]]
    tokens = tensor_of(module.node_map[node.inputs[0]].type).shape[0]
    union_recipe = TaskLaunchRecipe(ceil_div(tokens, 4), 1, "ordinary").to_data()
    if (any(_invocation_key(phase) != _invocation_key(raw[index]) or phase["requires_grid_wide_sync"]
            for phase in phases)
            or phases[0]["num_warps"] != 8 or phases[1]["num_warps"] not in (4, 8)):
        raise ArtifactError("SM120 sparse union flash launch differs from its typed schedule.")
    _verify_dynamic_grid(phases[0], {"launch_recipe": union_recipe})
    _verify_dynamic_grid(phases[1], request)


def _is_pooled_qsa_indexer(request, selected, platform, module):
    if platform != "nvidia" or len(request["calls"]) != 1:
        return False
    params = selected.get(request["calls"][0], {})
    if params.get("family") != "qsa_indexer":
        return False
    from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type

    node = module.node_map[request["calls"][0]]
    return paged_attention_state_config_from_type(module.node_map[node.inputs[1]].type).pooled_ratio is not None


def _verify_pooled_qsa_indexer(raw, index, request, phase_count, module, selected):
    from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type

    call = request["calls"][0]
    params = selected[call]
    node = module.node_map[call]
    config = paged_attention_state_config_from_type(module.node_map[node.inputs[1]].type)
    parent = request["symbol"]
    if params.get("variant") == "sm120_prefill":
        max_tokens = tensor_of(module.node_map[node.inputs[0]].type).shape[0].maximum
        strip = min(max_tokens, 512)
        strips = (max_tokens + strip - 1) // strip
        symbols = [f"{parent}_commit"]
        for s in range(strips):
            symbols.append(f"{parent}_score_{s}")
            symbols.append(parent if s == strips - 1 else f"{parent}_radix_{s}")
        entry = raw[index].get("entry_symbol")
        first = index - symbols.index(entry) if entry in symbols else -1
        phases = raw[first:first + len(symbols)] if first >= 0 else ()
        if (phase_count != len(symbols) or len(phases) != len(symbols)
                or [p.get("entry_symbol") for p in phases] != symbols):
            raise ArtifactError("SM120 pooled prefill QSA requires ordered commit/score/radix launches.")
        for phase in phases:
            if _invocation_key(phase) != _invocation_key(raw[index]) or phase["requires_grid_wide_sync"]:
                raise ArtifactError("SM120 pooled prefill QSA launch differs from its typed schedule.")
        _verify_dynamic_grid(phases[0], request)
        score_grids = (
            (((strip + 31) // 32) * ((config.num_blocks + 15) // 16), 1, 1),
            (((strip + 31) // 32) * ((config.num_blocks + 7) // 8), 1, 1),
            (((strip + 63) // 64) * ((config.num_blocks + 7) // 8), 1, 1),
            (((strip + 63) // 64) * ((config.num_blocks + 3) // 4), 1, 1),
        )
        for s in range(strips):
            score_p, radix_p = phases[1 + 2 * s], phases[2 + 2 * s]
            if tuple(score_p["grid"]) not in score_grids or tuple(radix_p["grid"]) != (strip, 1, 1):
                raise ArtifactError("SM120 pooled prefill QSA strip grid differs from its verified schedule.")
            _verify_dynamic_grid(score_p, {})
            _verify_dynamic_grid(radix_p, {})
        return
    # Decode pooled QSA: commit -> (optional score) -> radix
    can_rank = config.max_sequence_length > int(node.attrs["token_budget"])
    symbols = [f"{parent}_commit"] + ([f"{parent}_score"] if can_rank else []) + [parent]
    entry = raw[index].get("entry_symbol")
    first = index - symbols.index(entry) if entry in symbols else -1
    phases = raw[first:first + len(symbols)] if first >= 0 else ()
    if phase_count != len(symbols) or len(phases) != len(symbols) or [p.get("entry_symbol") for p in phases] != symbols:
        raise ArtifactError("Pooled decode QSA requires ordered commit/score/radix launches.")
    for phase in phases:
        if _invocation_key(phase) != _invocation_key(raw[index]) or phase["requires_grid_wide_sync"]:
            raise ArtifactError("Pooled decode QSA launch differs from its typed schedule.")
        _verify_dynamic_grid(phase, {})


def _verify_ordered_prefill_phase(raw, index, request, phase_count, suffix, tasks, warps):
    spec = raw[index]
    prepare_symbol = f'{request["symbol"]}_{suffix}'
    first = index if spec.get("entry_symbol") == prepare_symbol else max(0, index - 1)
    phases = raw[first:first + 2]
    if phase_count != 2 or len(phases) != 2:
        raise ArtifactError(f"SM120 prefill {suffix} requires two ordered launches.")
    prepare, compute = phases
    if (_invocation_key(prepare) != _invocation_key(compute)
            or prepare.get("entry_symbol") != prepare_symbol
            or compute.get("entry_symbol") != request["symbol"]
            or tuple(prepare["grid"]) != (tasks, 1, 1) or prepare["num_warps"] != warps
            or prepare["requires_grid_wide_sync"] or compute["num_warps"] != request["num_warps"]
            or "launch_recipe" in prepare or "dynamic_grid_expressions" in prepare):
        raise ArtifactError(f"SM120 prefill {suffix} launch differs from the typed compute schedule.")
    _verify_dynamic_grid(compute, request)


def _invocation_key(spec):
    return tuple(spec.get("calls", ())), tuple(spec["call_path"])


def _verify_structured_launch(spec, request, abi, selected, phase_count, message):
    _program_options(spec, request, selected, abi.target_platform, True, structured=True)
    if phase_count != 1:
        # A typed call can project to several source entries with their own
        # grids and warp geometry. Validate each saved phase's source literal.
        return
    if "grid" not in request and request["function"] != abi.entry:
        return
    tasks = spec.get("task_owner_partition", {})
    grid_override = None
    if (abi.target_platform == "ascend" and request.get("tasks_per_owner", 1) > 1
            and tasks.get("ascend_num_stages") is not None):
        cores = abi.capability_snapshot.get("vector_core_num")
        if type(cores) is int and cores > 0:
            grid_override = [min(cores, request["tasks_per_owner"]), 1, 1]
    _verify_task_owner(spec, request, abi, grid_override=grid_override, check_grid=False)
    screened_argmax = (
        len(request["calls"]) == 1
        and selected.get(request["calls"][0], {}).get("family") == "greedy_sample"
        and selected.get(request["calls"][0], {}).get("variant") == "distributed_argmax"
        and list(spec["grid"]) == [1, 1, 1]
        and spec["num_warps"] == 1
    )
    if spec["num_warps"] != request["num_warps"] and not screened_argmax:
        raise ArtifactError(message)


def verify_launch_resources(codegen, abi, *, backend):
    """Compare the manifest's root launch geometry and signature to the typed plan."""
    launch = abi.package_plan["launch"]
    for key in ("grid", "num_warps"):
        expected = plain_package_value(launch[key])
        actual = codegen.get(key)
        if key == "grid":
            if (not isinstance(actual, (tuple, list)) or not all(type(axis) is int for axis in actual)
                    or list(actual) != expected):
                raise ArtifactError("Executable grid differs from the typed TIR package plan.")
        elif (backend == "triton" or key in codegen) and (type(actual) is not int or actual != expected):
            raise ArtifactError("Executable num_warps differs from the typed TIR package plan.")
    if codegen.get("symbol") != abi.launch_contract.get("entry"):
        raise ArtifactError("Executable entry symbol differs from the typed TIR launch contract.")
    binding = abi.runtime_bindings[abi.entry]
    verify_runtime_binding(codegen.get("runtime_binding"), binding)
    if backend == "cpp":
        _verify_cpp_root_threads(codegen, abi)
        if runtime_dimension_arguments(binding):
            _verify_root_signature(codegen, binding, device_context=False)
        return
    warp_size = abi.capability_snapshot.get("warp_size")
    if "block_threads" in codegen and (
            type(warp_size) is not int or type(codegen["block_threads"]) is not int
            or codegen["block_threads"] != launch["num_warps"] * warp_size):
        raise ArtifactError("Executable block_threads differs from the typed TIR package plan.")
    mesh = abi.launch_contract.get("grid_mesh") or {}
    device_context = any(
        size > 1 and level in {"c", "d"}
        for size, level in zip(mesh.get("hierarchy", ()), mesh.get("hierarchy_levels", ""), strict=True)
    )
    _verify_root_signature(codegen, binding, device_context=device_context)


def _verify_cpp_root_threads(codegen, abi):
    from flagmega.abi.native.config import CppCodegenConfig

    config = CppCodegenConfig.from_data(codegen["cpp_codegen_config"]) if "cpp_codegen_config" in codegen else None
    planned = abi.package_plan["launch"]["num_warps"]
    warp_size = abi.capability_snapshot.get("warp_size", codegen.get("warp_size"))
    expected = config.block_threads if config and config.block_threads is not None else (
        1024 if abi.target_platform == "iluvatar"
        else warp_size if abi.target_platform == "cpu"
        else 1 if abi.target_platform == "hexagon"
        else max(planned * warp_size, 256) if abi.target_platform == "amd"
        else planned * warp_size
    )
    if type(codegen.get("block_threads")) is not int or codegen["block_threads"] != expected:
        raise ArtifactError("Executable block_threads differs from the typed TIR package plan.")


def _verify_root_signature(codegen, binding, *, device_context):
    source_root_views = tuple(codegen.get("source_root_views", ()))
    typed_storages = {str(view["storage"]) for view in source_root_views}
    typed_pool_names = {
        str(pool["name"]) for pool in binding.get("pools", ())
        if str(pool["storage"]) in typed_storages
    }
    root = [str(name) for name in binding["signature"] if str(name) not in typed_pool_names]
    runtime_binding = codegen.get("runtime_binding", {})
    binding_views = tuple(runtime_binding.get("source_root_views", ()))
    if source_root_views != binding_views:
        raise ArtifactError("Source root views differ from the typed runtime binding.")
    root.extend(str(view["name"]) for view in source_root_views)
    if bool(codegen.get("distributed_device_dptr")) != device_context:
        raise ArtifactError("Executable device context differs from the typed TIR launch contract.")
    if device_context and "device_dptr" not in root:
        root.append("device_dptr")
    if codegen.get("counter_slots") and "_flagmega_counters" not in root:
        root.append("_flagmega_counters")
    handles = (DEVICE_CONTEXT_ARGUMENTS if codegen.get("device_context_abi") == "runtime-handles/v2"
               else DEVICE_CONTEXT_HANDLES)
    physical = [part for name in root for part in (handles if name == "device_dptr" else (name,))]
    descriptors = codegen.get("host_tensor_descriptor_specs", ())
    tables = codegen.get("function_offset_tables", ())
    dimensions = tuple(runtime_dimension_arguments(binding).values())
    signature = [*physical, *(spec["name"] for spec in descriptors), *(table["name"] for table in tables), *dimensions]
    if list(codegen["signature_arguments"]) != signature:
        raise ArtifactError("Executable signature_arguments differs from its typed runtime binding.")
    external = {arg["name"] for arg in binding["arguments"]}
    expected = [*range(len(external)), *(len(physical) + i for i, desc in enumerate(descriptors)
                                       if desc["source"] in external),
                *range(len(signature) - len(dimensions), len(signature))]
    dynamic = codegen["dynamic_argument_indices"]
    if not isinstance(dynamic, (tuple, list)) or any(type(i) is not int for i in dynamic) or list(dynamic) != expected:
        raise ArtifactError("Executable dynamic_argument_indices differs from its typed runtime binding.")
