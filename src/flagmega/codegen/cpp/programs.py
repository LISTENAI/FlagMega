# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native definition contexts and serial invocations from verified typed TIR."""
import hashlib
from copy import deepcopy
from dataclasses import replace

from flagmega.abi.native.program_abi import (
    C_TYPES,
    PROGRAM_SCHEMA,
    SCALAR_TAGS,
    ArgTag,
    canonical_json,
    external_span_expression,
    identity,
    runtime_dimension_formal,
)
from flagmega.abi.package.dim_format import emit_cpp_dimension
from flagmega.abi.package.runtime_binding import runtime_dimension_arguments
from flagmega.errors import CodegenError
from flagmega.ir.types.dim_expr import Dimension, dim

# Launched as ordinary grids whose CTAs each own one independent linear tile.
_INDEPENDENT_TASK_FAMILIES = frozenset({"ple_grouped_gate", "ple_gated_norm", "ple_short_conv"})
_TASK_LOOP_FAMILIES = frozenset({
    "elementwise", "reduce_sum", "staged_routing", "norm_stats", "norm_apply", "rope",
    "slice", "pad", "concat", "broadcast_to",
})
_READONLY_TABLES = ("kernels", "runtime_binding", "function_schedule")


def _events(values):
    for value in values:
        yield value
        if value['kind'] == 'loop':
            yield from _events(value['events'])


def _check_controls(program, ordinary):
    for events in [program['entry_events'], *(f['schedule']['consumer_events'] for f in program['device_functions'])]:
        for event in _events(events):
            if event['kind'] not in {'barrier', 'tir.kernel_call', 'function_call', 'loop_copy'}:
                raise CodegenError('Native serial programs require explicitly lowered controls/carry copies.')
            if event['kind'] == 'barrier' and event['scope'] not in {'block', 'grid'}:
                raise CodegenError('Native serial programs do not implement peer-device completion.')
            if ordinary and (event['kind'] == 'barrier' and event['scope'] == 'grid' or
                             event.get('barrier_before') and event.get('barrier_scope', 'grid') != 'block'):
                raise CodegenError('Ordinary native entry cannot contain grid/device waits.')
    if ordinary and any(c.get('internal_grid_barriers') or 'grid_sync' in c.get('facts', {}).get('requires', ())
                        for c in program['render_calls']):
        raise CodegenError('Ordinary native entry has an internal grid wait.')


def _type_from_binding(binding, root_types, root_names):
    from .expressions import cpp_scalar_type
    kind = binding['kind']
    if kind == 'argument':
        return root_types[root_names[binding['source']]]
    if kind == 'pointer':
        return {'type': cpp_scalar_type(binding['dtype']), 'pointer': True}
    if kind in {'immediate', 'scalar_argument'}:
        try:
            SCALAR_TAGS[binding['dtype']]
            return {'type': cpp_scalar_type(binding['dtype']), 'pointer': False}
        except KeyError as error:
            raise CodegenError('Native program scalar type is outside the closed ABI.') from error
    raise CodegenError('Unknown native typed argument binding.')


def describe_cpp_programs(module, descriptor, describe_entry):
    from flagmega.abi.package.runtime_binding import describe_function_runtime_binding
    from flagmega.ir import verify_buffer_plan

    from .renderer import _argument_types
    buffer_plan = verify_buffer_plan(module)
    if descriptor['platform'] not in ('nvidia', 'amd'):
        raise CodegenError('Native serial programs require NVIDIA or AMD.')
    if any('stream_index' in launch or 'depends_on' in launch for launch in descriptor['kernels']):
        raise CodegenError('Native serial programs do not implement multistream DAG control.')
    root_types = _argument_types(descriptor, module)
    definitions = {p['symbol']: p for p in descriptor['programs'] if not p.get('entry_alias')}
    launches = descriptor['kernels']
    contexts, entries, symbols, invocations = [], [], {}, []
    runtime_bindings = {}
    for ordinal, launch in enumerate(launches):
        if launch.get('maxnreg') is not None:
            raise CodegenError('Native v3 does not implement per-entry register caps.')
        symbol = launch.get('entry_symbol', launch['symbol'])
        program = deepcopy(definitions[symbol])
        names = program.get('signature_arguments', descriptor['signature_arguments'])
        bindings = launch.get('argument_bindings', [{'kind': 'argument', 'source': i} for i in range(len(names))])
        if launch.get('execution_mesh', {}).get('kind') == 'dynamic':
            needed = {name for call in program['render_calls'] for name in call['arguments']}
            selected = [(n, b) for n, b in zip(names, bindings, strict=True) if n in needed]
            names, bindings = [p[0] for p in selected], [p[1] for p in selected]
            program["scoped_entry_arguments"] = [
                p for p in program.get("scoped_entry_arguments", ()) if p["name"] in needed
            ]
        if len(bindings) != len(names):
            raise CodegenError('Native program argument count mismatch.')
        native_types = {name: _type_from_binding(b, root_types, descriptor['signature_arguments'])
                        for name, b in zip(names, bindings, strict=True)}
        if symbol not in symbols:
            _project_native_program_entry(
                entries,
                symbols,
                symbol,
                launch,
                program,
                descriptor,
                names,
                native_types,
                describe_entry,
                module,
                describe_function_runtime_binding,
                buffer_plan,
                bindings,
                contexts,
                runtime_bindings,
            )
        entry_id = symbols[symbol]
        context = contexts[entry_id]
        if any(context['argument_types'][n] != t for n, t in native_types.items()):
            raise CodegenError('Shared native definition changes parameter type between invocations.')
        for b in bindings:
            if b['kind'] == 'pointer' and context['launch_kind'] == 'ordinary' and b.get('scope_stride_bytes', 0):
                raise CodegenError('Ordinary canonical operands cannot inherit fixed CTA-private strides.')
        invocations.append(dict(entry_id=entry_id, ordinal=ordinal, call_path=launch.get('call_path', []),
            argument_bindings=bindings, invocation_kind=launch.get('invocation_kind', 'program'),
            transfer=launch.get('transfer'), frame_identity=identity(bindings)))
    # A companion contains the execution hash it binds, so it cannot be part
    # of that hash itself. All other module metadata remains in the identity;
    # the full IR/artifact semantic hash still includes the companion.
    execution_module = module
    if 'counter_epoch_plan' in module.metadata:
        execution_module = replace(module, metadata={key: value for key, value in module.metadata.items()
                                                     if key != 'counter_epoch_plan'})
    manifest = dict(schema=PROGRAM_SCHEMA, entries=entries, invocations=invocations,
                    program_execution=descriptor.get('program_execution'), semantic_hash=execution_module.semantic_hash)
    package = {**descriptor, 'schema': 'flagmega.cpp-package-descriptor/v1', 'launch_abi_version': 3,
        'launch_admission': 'cuda-program-resources/v3', 'cpp_programs': manifest,
        'native_program_contexts': contexts, 'block_threads': contexts[0]['block_threads'],
        'argument_types': root_types, 'kernel_templates': (), 'entry_template': '', 'launch_scratch': None}
    if descriptor.get('platform') == 'amd':
        from flagmega.codegen.cpp.platforms.amd import configure_amd_package
        amd_package_plan = configure_amd_package(package)
        if amd_package_plan:
            manifest['amd_package_plan'] = amd_package_plan
    manifest['plan_sha256'] = identity(manifest)
    if 'counter_epoch_plan' in module.metadata:
        package = configure_counter_epoch_descriptor(package, module.metadata['counter_epoch_plan'])
    return package


def _project_native_program_entry(
    entries,
    symbols,
    symbol,
    launch,
    program,
    descriptor,
    names,
    native_types,
    describe_entry,
    module,
    describe_function_runtime_binding,
    buffer_plan,
    bindings,
    contexts,
    runtime_bindings,
):
    entry_id = len(entries)
    symbols[symbol] = entry_id
    dynamic = launch.get("execution_mesh", {}).get("kind") == "dynamic"
    sync = bool(launch["requires_grid_wide_sync"])
    kind = launch.get("program_kind", "persistent" if sync else "ordinary")
    independent = kind == "ordinary" and program.get("render_calls") and all(
        c.get("cpp_task_mapping") == "independent-cta" for c in program["render_calls"]
    )
    ordinary = not sync and (
        dynamic
        or independent
        or not program.get("mesh_context", {}).get("distributed_entry", descriptor.get("distributed_entry"))
    )
    _check_controls(program, ordinary)
    if dynamic and sync:
        raise CodegenError('Dynamic native task entries cannot contain grid waits.')
    recipe = launch.get('launch_recipe')
    if recipe:
        from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
        typed = TaskLaunchRecipe.from_data(recipe)
        if typed.program_kind.value != "ordinary":
            raise CodegenError(
                "Native v3 supports the exact ordinary task grid; persistent recipes need a grid ABI."
            )
        if tuple(launch["grid"]) != typed.grid_upper_bound:
            raise CodegenError("Native entry grid disagrees with its task recipe.")
    merged = {
        **descriptor,
        **program,
        **program.get("mesh_context", {}),
        "grid": launch["grid"],
        "programs": [],
        "signature_arguments": names,
        "native_argument_types": native_types,
        "cpp_program_entry": True,
    }
    shared = {key: merged.pop(key) for key in _READONLY_TABLES
              if key in merged and merged[key] is descriptor.get(key)}
    context = deepcopy(merged)
    context.update(shared)
    # Only reachable families contribute templates or shared resources.
    used = {(c["family"], c["variant"]) for c in context["render_calls"]}
    context["kernel_template_specs"] = [
        s for s in descriptor["kernel_template_specs"] if (s["kernel"], s["variant"]) in used
    ]
    # Addressing remains distributed; barrier ABI is a separate fact.
    if dynamic and any(
        c["family"] not in _TASK_LOOP_FAMILIES and c["family"] not in _INDEPENDENT_TASK_FAMILIES
        and c.get("cpp_task_mapping") != "independent-cta"
        for c in context["render_calls"]
    ):
        raise CodegenError('Native dynamic family must declare an independent CTA task mapping.')
    context['native_task_recipe'] = recipe
    context['cpp_task_loop'] = dynamic and all(c['family'] in _TASK_LOOP_FAMILIES for c in context['render_calls'])
    context['requires_grid_wide_sync'] = sync
    context['barrier_abi'] = not ordinary
    context = describe_entry(module, context)
    context.update(entry_id=entry_id, launch_kind='ordinary' if ordinary else 'cooperative',
                   dynamic_shared_bytes=0, program_kind=kind)
    if ordinary:
        context.update(launch_scratch=None, grid_barrier_counter_slots=0, grid_barrier_group_bases={},
                       grid_barrier_axis_groups=[])
    bounds = _native_pointer_bounds(
        program, module, buffer_plan, names, bindings, describe_function_runtime_binding, runtime_bindings
    )
    signature = []
    root_runtime = descriptor["runtime_binding"]
    root_dimensions = {name: sym for sym, name in runtime_dimension_arguments(root_runtime).items()}
    for name in names:
        if name in root_dimensions:
            signature.append(runtime_dimension_formal(name, root_runtime["dim_bounds"][root_dimensions[name]]))
            continue
        info = context["argument_types"][name]
        tag = (
            ArgTag.POINTER
            if info["pointer"]
            else next((t for t, c in C_TYPES.items() if c == info["type"]), None)
        )
        if tag is None:
            # Core C spellings can differ from the ABI's fixed width aliases.
            tag = {'int': ArgTag.I32, 'unsigned int': ArgTag.U32, 'long long': ArgTag.I64,
                   'unsigned long long': ArgTag.U64}.get(info['type'])
        if tag is None:
            raise CodegenError("Unsupported native program scalar type " + str(info))
        signature.append(
            {
                "name": name,
                "tag": int(tag),
                "c_type": info["type"],
                "pointer": info["pointer"],
                **bounds.get(name, {}),
            }
        )
    entry = {
        k: context[k]
        for k in (
            "entry_id",
            "symbol",
            "block_threads",
            "grid",
            "warp_size",
            "launch_kind",
            "program_kind",
            "dynamic_shared_bytes",
            "launch_resource_limits",
        )
    }
    entry.update(
        signature=signature,
        requires_grid_wide_sync=sync,
        scratch_nbytes=0 if ordinary else context["launch_scratch"]["nbytes"],
        execution_mesh=launch.get("execution_mesh"),
        data_placement=launch.get("data_placement"),
        launch_recipe=recipe,
        scoped_entry_arguments=program.get("scoped_entry_arguments", []),
        definition_sha256=identity(program),
        calls=launch["calls"],
    )
    if context.get("amd_plan") is not None:
        entry["amd_plan"] = context["amd_plan"]
    if runtime_dimension_arguments(descriptor["runtime_binding"]):
        _project_runtime_dimensions(context, entry, signature, launch)
    context["native_signature"] = signature
    entries.append(entry)
    contexts.append(context)


def _native_pointer_bounds(
    program, module, buffer_plan, names, bindings, describe_function_runtime_binding, runtime_bindings,
):
    owner = program.get('owning_function')
    bounds = {}
    if owner is not None or not program.get('scoped_entry_arguments'):
        function = owner or module.entry
        if function not in runtime_bindings:
            runtime_bindings[function] = describe_function_runtime_binding(module, function_name=function)
        runtime = runtime_bindings[function]
        external = {edge["name"]: edge for edge in runtime.get("external_dim_bindings", ())}
        for arg in runtime["arguments"]:
            buffer = buffer_plan.buffer_map[arg["buffer"]]
            if buffer.storage != "scalar":
                edge = external.get(arg["name"])
                span = external_span_expression(edge, buffer.dtype.itemsize) if edge is not None else None
                bounds[arg["name"]] = {
                    "alignment": max(buffer.dtype.itemsize, buffer_plan.proven_buffer_alignments[buffer.id]),
                    **({"min_nbytes": buffer.mem_span.size.fixed_value} if span is None else
                       {"min_nbytes_expression": span}),
                }
        for pool in runtime["pools"]:
            b = next((b for n, b in zip(names, bindings, strict=True) if n == pool["name"]), {})
            stride = b.get("scope_stride_bytes", 0)
            bounds[pool["name"]] = dict(
                min_nbytes=(
                    stride * (pool.get("scope_count", 1) - 1) + pool.get("scope_nbytes", pool["nbytes"])
                )
                if stride
                else pool["nbytes"],
                alignment=buffer_plan.function_map[owner or module.entry]
                .memory_pool_map[pool["storage"]]
                .alignment
                if pool["storage"] in buffer_plan.function_map[owner or module.entry].memory_pool_map
                else buffer_plan.memory_space_map[pool["storage"]].granularity,
            )
    return bounds


def _project_runtime_dimensions(context, entry, signature, launch):
    names = {
        formal["name"].removeprefix("dim_"): f"host_{formal['name']}"
        for formal in signature if "runtime_dim_bounds" in formal
    }
    if (grid := launch.get("dynamic_grid_expressions")) is not None:
        if entry["program_kind"] != "ordinary":
            raise CodegenError("Native dynamic task recipes require ordinary launches.")
        entry["dynamic_grid_expressions"] = grid
        context["host_grid"] = [
            emit_cpp_dimension(Dimension.from_data(axis) if isinstance(axis, dict) else dim(axis), symbols=names)
            for axis in grid
        ]
    context["native_span_expressions"] = {
        formal["name"]: emit_cpp_dimension(Dimension.from_data(formal["min_nbytes_expression"]), symbols=names)
        for formal in signature if "min_nbytes_expression" in formal
    }


def _render_device_programs(descriptor):
    from flagmega.codegen.cpp.platforms.amd import share_kernel_bodies

    from .renderer import CppTemplateRegistry
    registry = CppTemplateRegistry()
    includes, parts = [], []
    for context in descriptor['native_program_contexts']:
        kernels = []
        parts.append('namespace flagmega_entry_'+str(context['entry_id'])+' {')
        if context.get('cpp_prefetch_code'):
            parts.append(
                'static __device__ __attribute__((noinline, used)) void ftt_code_begin() { __asm__ __volatile__(""); }'
            )
        for template in context['kernel_templates']:
            source = registry.render(template, context)
            lines = []
            for line in source.splitlines():
                if line.startswith('#include '):
                    if line not in includes:
                        includes.append(line)
                else:
                    lines.append(line)
            kernels.append('\n'.join(lines))
        body = '\n'.join(kernels)
        amd = descriptor['platform'] == 'amd'
        body += '\n' if amd else ''
        parts.append(share_kernel_bodies(body) if amd and context.get('launch_scratch') is not None else body)
        parts.append(registry.render('entrypoints/call_graph.cpp.jinja', context))
        parts.append('}')
    return includes, parts


def device_source_identity(descriptor):
    """Identity of actual selected device text/includes, excluding host launch ABI."""
    includes, parts = _render_device_programs(descriptor)
    return hashlib.sha256(('\n'.join(includes + parts)+'\n').encode()).hexdigest()


def configure_counter_epoch_descriptor(descriptor, plan_data):
    from flagmega.errors import IRSchemaError, IRVerificationError
    from flagmega.ir.schemas.counter_epoch_plan import CounterEpochPlan, verify_counter_epoch_plan
    if descriptor.get('program_profile') or descriptor.get('platform') != 'nvidia':
        raise CodegenError('Counter epoch plans require a normal NVIDIA descriptor.')
    try:
        plan = CounterEpochPlan.from_data(plan_data)
        proof = verify_counter_epoch_plan(plan, descriptor['cpp_programs'], device_source_identity(descriptor))
    except (IRSchemaError, IRVerificationError) as error:
        raise CodegenError('Invalid explicit counter epoch plan: '+str(error)) from error
    return {**descriptor, 'cpp_counter_epoch_plan': plan.to_data(), 'counter_epoch_proof': proof}


def render_program_package(descriptor, renderer_version):
    from .renderer import CppTemplateRegistry
    registry = CppTemplateRegistry()
    if 'cpp_counter_epoch_plan' in descriptor:
        # Profiling mutates device bodies after ordinary description; never
        # transfer the ordinary effect proof to a diagnostic instrumentation.
        descriptor = configure_counter_epoch_descriptor(descriptor, descriptor['cpp_counter_epoch_plan'])
    includes, parts = _render_device_programs(descriptor)
    result = [
        "// Generated by " + renderer_version,
        "#include <ftt/ftt.h>",
        "#include <ftt/runtime.h>",
        "#include <ftt/program_abi.h>",
        "#include <ftt/program_trace.h>",
        "#include <cstring>",
        "#include <cstdint>",
    ]
    context = {**descriptor, "native_manifest_literal": canonical_json(canonical_json(descriptor["cpp_programs"]))}
    if "cpp_counter_epoch_plan" in descriptor:
        context["native_counter_epoch_manifest_literal"] = canonical_json(
            canonical_json(descriptor["cpp_counter_epoch_plan"])
        )
    if runtime_dimension_arguments(descriptor["runtime_binding"]):
        result.extend(["#include <algorithm>", "#include <cstdlib>"])
    if descriptor.get("platform") == "amd":
        from flagmega.codegen.cpp.platforms.amd import LDS_ARENA_DECLARATION
        result.append(LDS_ARENA_DECLARATION)
    result += includes + parts
    result.append(registry.render('entrypoints/program_launch.cpp.jinja', context))
    return '\n'.join(result)+'\n'
