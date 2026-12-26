# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Lower typed structured control to shared code and physical invocations.

The invocation trace is a backend lowering of constant bounded control, not an
IR rewrite. Address recipes come from the verified physical function ABI; source
expressions are used only by ordinary device codegen, never parsed by runtime.
"""
import json
import re
from itertools import pairwise, takewhile
from math import prod

from flagmega.abi.memory.function_pool_abi import (
    CALL_RECORD,
    OFFSET_TABLE,
    ROW_INDEX,
    constant_binding_value,
    pool_parameter,
)
from flagmega.abi.package.package_plan import plain_package_value
from flagmega.abi.package.runtime_binding import (
    DEVICE_CONTEXT_ARGUMENTS,
    DEVICE_CONTEXT_HANDLES,
    DEVICE_CONTEXT_MODE,
    describe_function_runtime_binding,
    runtime_dimension_arguments,
)
from flagmega.abi.programs.contracts import KERNEL_PROGRAM_STRUCTURED_SCHEMA, pdl_ordered_entries
from flagmega.codegen.triton.candidates.norm.platforms.nvidia.sm120.norm_q8 import native_norm_entry
from flagmega.codegen.triton.layout.physical_access import emit_triton_scalar_type
from flagmega.codegen.triton.programs.kernel_programs import (
    _describe_program_partition,
    _entry_item_id,
    ascend_program_options,
)
from flagmega.codegen.triton.programs.loop_carry import loop_copy
from flagmega.codegen.triton.programs.synchronization import corex_single_owner
from flagmega.errors import CodegenError
from flagmega.ir import For, synchronization_scope_name
from flagmega.ir.schemas.program_execution import (
    CallInvocation,
    LoopInvocation,
    ProgramInvocation,
    verify_program_execution,
)
from flagmega.ir.tir import KernelInvoke, PrimFunctionCall
from flagmega.ir.tir.serde_verify.visitor import iter_tir_children


def _split_call_args(text: str) -> list[str]:
    arguments = []
    depth = start = 0
    for index, character in enumerate(text):
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
        elif character == "," and depth == 0:
            arguments.append(text[start:index].strip())
            start = index + 1
    if text[start:].strip():
        arguments.append(text[start:].strip())
    return arguments



def _bind_cold_stage_layer(program):
    calls = program["render_calls"]
    if len(calls) != 1 or "cold_stage_phase" not in calls[0] or not calls[0]["grouped_layer_operand"]:
        return program
    call, = calls
    arguments = _split_call_args(program["entry_events"][0]["arguments"])
    layer = arguments[call["arguments"].index(call["grouped_layer"])]
    if layer not in program["signature_arguments"]:
        raise CodegenError("A reusable cold expert phase requires a directly bound layer scalar.")
    return {**program, "render_calls": [{**call, "grouped_entry_layer": layer}]}


def _walk(statement):
    yield statement
    for child in iter_tir_children(statement):
        yield from _walk(child)


def _pointer(base, dtype, offset=0, stride=0, *, linear_source=None, linear_stride=0):
    if base['kind'] not in {'argument', 'pointer'}:
        raise CodegenError('Structured pointer bindings require a physical root allocation.')
    previous = base.get('scope_stride_bytes', 0)
    if previous and stride and previous != stride:
        raise CodegenError('Structured frames have incompatible physical scope strides.')
    prev_lin_source = base.get('linear_source')
    prev_lin_stride = int(base.get('linear_stride_bytes', 0))
    if prev_lin_stride and linear_stride and prev_lin_source != linear_source:
        raise CodegenError('Structured frames have incompatible symbolic linear offset sources.')
    binding = dict(kind='pointer', source=base['source'], dtype=dtype,
                   byte_offset=base.get('byte_offset', 0)+offset, scope_stride_bytes=previous or stride)
    total_linear = prev_lin_stride + int(linear_stride)
    if total_linear:
        binding['linear_source'] = prev_lin_source if prev_lin_stride else linear_source
        binding['linear_stride_bytes'] = total_linear
    return binding


def _compose(binding, environment):
    if binding['kind'] == 'immediate':
        return dict(binding)
    base = environment[binding['source']]
    if binding['kind'] == 'argument':
        return dict(base)
    if binding['kind'] == 'pointer':
        linear_source = binding.get('linear_source')
        if linear_source is not None and linear_source in environment:
            linear_source = environment[linear_source]['source']
        return _pointer(base, binding['dtype'], binding['byte_offset'], binding['scope_stride_bytes'],
                        linear_source=linear_source, linear_stride=int(binding.get('linear_stride_bytes', 0)))
    if binding['kind'] == 'scalar_argument':
        if base['kind'] == 'immediate':
            return {**base, 'value': base['value']+binding['add'] if binding['add'] else base['value']}
        return dict(kind='scalar_argument', source=base['source'], dtype=binding['dtype'],
                    add=base.get('add', 0)+binding['add'])
    raise CodegenError('Unknown typed structured argument binding.')


class _StructuredPrograms:
    def __init__(self, module, descriptor):
        self.module, self.descriptor = module, descriptor
        self.plan = verify_program_execution(module)
        self.functions = {f.function: f for f in self.plan.functions}
        self.bindings = {}
        for name in self.functions:
            binding = describe_function_runtime_binding(module, function_name=name)
            if descriptor.get("source_root_views"):
                from flagmega.abi.package.source_roots import annotate_source_binding

                annotate_source_binding(binding, tuple(descriptor.get("source_root_views", ())))
            self.bindings[name] = binding
        self.definitions = {d['function']: d for d in descriptor['device_functions']}
        self.programs, self.launches = [], []
        self.templates, self.variants, self.utilities = {}, {}, {}
        self.norm_entries = {}
        self.native_entries = {}
        self.pdl_projection_entries = set()
        self.symbols = {p['symbol'] for p in module.metadata['kernel_program_partition']}
        self.controls, self.program_controls, self.trailing_controls = {}, {}, {}
        self.loops = {name: {v.call_id: v for v in _walk(module.execution_function_map[name].body)
                             if isinstance(v, For)} for name in self.functions}
        self.dynamic = set(descriptor['dynamic_argument_indices'])
        self.root_environment = {name: dict(kind='argument', source=i)
                                 for i, name in enumerate(descriptor['signature_arguments'])}

    def fresh_symbol(self, prefix):
        index = 0
        while f'{prefix}{index}' in self.symbols:
            index += 1
        symbol = f'{prefix}{index}'
        self.symbols.add(symbol)
        return symbol

    def function_descriptor(self, name):
        if name == self.module.entry:
            return self.descriptor
        definition = self.definitions[name]
        names = []
        for value in definition["signature_arguments"]:
            context = (
                DEVICE_CONTEXT_ARGUMENTS
                if self.descriptor["device_context_abi"] == "runtime-handles/v2"
                else DEVICE_CONTEXT_HANDLES
            )
            names.extend(context if value == "device_dptr" else (value,))
        scalars = {
            v["name"]: v["scalar_dtype"]
            for v in self.bindings[name]["arguments"]
            if v.get("runtime_value_kind") == "scalar" and v["name"] in names
        }
        scalars.update({key: "int64" for key in (CALL_RECORD, ROW_INDEX, *DEVICE_CONTEXT_HANDLES) if key in names})
        typed = [
            f"{value}: {emit_triton_scalar_type(scalars[value])}"
            if value in scalars
            else f"{value}: tl.constexpr"
            if value == DEVICE_CONTEXT_MODE
            else value
            for value in names
        ]
        schedule = definition["schedule"]
        return {
            **self.descriptor,
            "signature_arguments": names,
            "typed_signature_arguments": typed,
            "signature": ",\n    ".join(typed),
            "scalar_arguments": [*scalars, *runtime_dimension_arguments(self.bindings[name]).values()],
            "runtime_binding": self.bindings[name],
            "entry_events": schedule["consumer_events"],
            "pipeline_schedule": schedule if schedule["stages"] else None,
        }

    def prepare_definitions(self, requests):
        for name in self.functions:
            local = [plain_package_value(p) for p in requests if p['function'] == name]
            descriptor = self.function_descriptor(name)
            owned = {value for p in local for value in p['calls']}
            from flagmega.codegen.triton.candidates.recurrent.platforms.nvidia.sm120.gdn import VARIANTS

            split_calls = {
                call["call"]
                for call in descriptor["render_calls"]
                if call["variant"] in (*VARIANTS, "sm120_two_pass")
                or call["family"] in {"gqa_decode_attn", "gdn_fused_q8", "rms_qkv_proj", "rope_kv_cache_gqa_decode"}
                or "routed_grid" in call
                or native_norm_entry(call)
            }

            independent_entries = {
                p['calls'][0]: p['symbol'] for p in local
                if p.get('execution_mesh', {}).get('kind') == 'dynamic'
                or (len(p['calls']) == 1 and p['calls'][0] in split_calls)
                or (p.get('tasks_per_owner', 1) > 1 and p['program_kind'] == 'ordinary'
                    and (len(p['calls']) == 1 or descriptor.get('platform') == 'ascend'))
            }
            projected_events, pending = [], []
            for event in descriptor['entry_events']:
                if event['kind'] in {'barrier', 'drain', 'handoff', 'pipe_close'}:
                    pending.append(event)
                    continue
                identity = _entry_item_id(event, name)
                if identity in owned:
                    # A first-call rendezvous is an incoming boundary, rather
                    # than part of the independent dynamic task algorithm.
                    # Preserve true peer completion as its own device entry.
                    if identity in independent_entries and all(e['kind'] == 'barrier' for e in pending):
                        self.program_controls[name, independent_entries[identity]] = tuple(pending)
                        pending = []
                    projected_events.extend((*pending, event))
                else:
                    self.controls[name, identity] = tuple(pending)
                pending = []
            self.trailing_controls[name] = tuple(pending)
            if not local:
                continue
            if pending and not (local[-1]['symbol'] in independent_entries.values()
                                and all(e['kind'] == 'barrier' for e in pending)):
                projected_events.extend(pending)
                self.trailing_controls[name] = ()
            native = self.definitions.get(name, {}).get('native_program_schedules')
            projections = []
            if native is not None:
                for request in local:
                    schedule = native[request['symbol']]
                    events = schedule['consumer_events']
                    if request['symbol'] in independent_entries.values():
                        incoming = tuple(takewhile(lambda event: event['kind'] == 'barrier', events))
                        self.program_controls[name, request['symbol']] = incoming
                        events = events[len(incoming):]
                        schedule = {**schedule, 'consumer_events': events}
                    projections.append(
                        _describe_program_partition(
                            self.module, [request], {
                                **descriptor, 'entry_events': events, 'pipeline_schedule':
                                schedule if schedule['stages'] else None
                            }, function_name=name, complete_scope=True))
            else:
                projections.append(_describe_program_partition(self.module, local,
                    {**descriptor, 'entry_events': projected_events}, function_name=name,
                    complete_scope=not any(n == name for n, _ in self.controls)))
            for projected in projections:
                for program, launch in zip(projected["programs"], projected["kernels"], strict=True):
                    parent = program.get("phased_parent", program["symbol"])
                    if program["symbol"] != parent:
                        if program["symbol"] in self.symbols:
                            raise CodegenError("Phased whole-head GDN entry symbol collides with another program.")
                        self.symbols.add(program["symbol"])
                    self.templates.setdefault(parent, []).append(
                        (
                            {
                                **program,
                                **{
                                    key: descriptor[key]
                                    for key in (
                                        "signature_arguments",
                                        "typed_signature_arguments",
                                        "signature",
                                        "scalar_arguments",
                                    )
                                },
                            },
                            launch,
                        )
                    )

    def edge_value(self, edge, environment, induction):
        kind, abi = edge['actual_runtime_value_kind'], edge['actual_abi']
        if edge['actual'] in induction:
            return dict(kind='immediate', dtype=edge['formal_abi']['scalar_dtype'], value=induction[edge['actual']])
        if kind == 'immediate':
            return dict(kind='immediate', dtype=edge['formal_abi']['scalar_dtype'],
                        value=constant_binding_value(self.module, edge['actual']))
        typed_root = abi.get('source_root_argument')
        base_name = str(typed_root or edge['actual_runtime_argument'])
        base = environment[base_name]
        if kind == 'scalar':
            return _compose(dict(kind='scalar_argument', source=base_name,
                                 dtype=edge['formal_abi']['scalar_dtype'], add=0), environment)
        if 'view_byte_offset' in abi:
            raise CodegenError('Structured entries require a typed root-addressable view offset.')
        linear = abi.get('pool_byte_offset_linear')
        itemsize = int(abi.get('scalar_itemsize', 1)) if typed_root else 1
        byte_offset = int(abi.get('pool_byte_offset', 0))
        scope_stride = int(abi.get('pool_scope_stride_bytes', 0))
        linear_stride = 0 if linear is None else int(linear['stride_bytes'])
        if typed_root and any(value % itemsize for value in (byte_offset, scope_stride, linear_stride)):
            raise CodegenError('Source-root call frame is not element aligned.')
        linear_source = environment[f"dim_{linear['symbol']}"]['source'] if linear else None
        # Program bindings and runtime projection keep physical offsets in
        # bytes. Source-root element arithmetic is emitted later, at the
        # source expression boundary. Dividing here would make byte-addressed
        # program ABI fields look like element offsets to runtime projection.
        return _pointer(base, abi['scalar_dtype'], byte_offset,
                        scope_stride,
                        linear_source=linear_source, linear_stride=linear_stride)

    def call_environment(self, caller, call, environment, induction):
        parent, callee = self.bindings[caller], self.bindings[call.callee]
        physical = next(e for e in parent['call_abi']['events']
                        if e['kind'] == 'function_call' and e['call'] == call.call)
        edges = {e['formal']: e for e in (*physical['arguments'], *physical['results'])}
        actuals = {argument['name']: self.edge_value(edges[argument['buffer']], environment, induction)
                   for argument in callee['arguments']}
        pools = {p['storage']: p for p in parent['pools']}
        frames = {f['memory_space']: f for f in physical['memory_pools']}
        typed_storages = {
            str(view['storage']) for view in callee.get('source_root_views', ())
        }
        for pool in callee['pools']:
            if str(pool['storage']) in typed_storages:
                continue
            frame = frames.get(pool['storage'])
            parent_pool = pools[pool['storage']]
            stride = int(parent_pool.get('scope_nbytes', 0)) if int(parent_pool.get('scope_count', 1)) > 1 else 0
            linear = frame.get('offset_linear') if frame else None
            linear_source = environment[f"dim_{linear['symbol']}"]['source'] if linear else None
            linear_stride = int(linear['stride_bytes']) if linear else 0
            actuals[pool['name']] = _pointer(environment[parent_pool['name']], 'uint8',
                                             int(frame['offset']) if frame else 0, stride,
                                             linear_source=linear_source, linear_stride=linear_stride)
        if callee.get("source_root_views"):
            from flagmega.abi.package.source_roots import source_root_call_binding

            for view in callee["source_root_views"]:
                actuals[str(view["name"])] = _compose(
                    source_root_call_binding(parent, view, physical), environment,
                )
        for name in runtime_dimension_arguments(callee).values():
            actuals[name] = dict(environment[name])
        definition = self.definitions[call.callee]
        abi = definition['function_pool_abi']
        if abi is not None:
            for pool in abi['pools']:
                actuals[pool_parameter(pool['storage'])] = dict(environment[pools[pool['storage']]['name']])
            if abi['record_width']:
                row = next(r for r in abi['calls'] if r['caller'] == caller and r['call'] == call.call)
                actuals[CALL_RECORD] = dict(kind='immediate', dtype='int64', value=row['record_offset'])
        if ROW_INDEX in definition['signature_arguments']:
            if ROW_INDEX in environment:
                actuals[ROW_INDEX] = dict(environment[ROW_INDEX])
            elif induction:
                actuals[ROW_INDEX] = dict(kind='immediate', dtype='int64', value=next(iter(induction.values())))
            else:
                raise CodegenError('A structured parameter-bank call requires its typed loop induction value.')
        for name in (OFFSET_TABLE, *DEVICE_CONTEXT_ARGUMENTS):
            if name in environment:
                actuals[name] = dict(environment[name])
        # Descriptors remain actual typed resource projections, rather than
        # parsed function_call.argument_expressions.
        def events(values):
            for event in values:
                yield event
                if event['kind'] == 'loop':
                    yield from events(event['events'])
        source_events = self.function_descriptor(caller)['entry_events']
        event = next(e for e in events(source_events) if e['kind'] == 'function_call' and e['call'] == call.call)
        actuals.update({key: _compose(value, environment)
                        for key, value in event['descriptor_argument_bindings'].items()})
        return actuals

    def invoke(self, name, program, launch, environment, *, kind='program', transfer=None, path=()):
        if self.module.metadata.get("sm90_pdl_ordinary_decode"):
            if launch["requires_grid_wide_sync"]:
                raise CodegenError("PDL programs cannot require grid-wide synchronization.")
            launch = {**launch, "launch_pdl": launch.get("launch_pdl", True), "program_kind": "ordinary"}
            program = {**program, "launch_pdl": launch["launch_pdl"], "program_kind": "ordinary"}
            if {call["family"] for call in program["render_calls"]} == {"embedding", "rotary_embedding"}:
                # The next projection can prefetch its immutable weights while the prologue runs.
                program["pdl_release_before_events"] = True
            if not program["symbol"].startswith(f"flagmega_{self.module.entry}_"):
                program["symbol"] = program["symbol"].replace(
                    "flagmega_", f"flagmega_{self.module.entry}_", 1)
        bindings = [dict(environment[value]) for value in program['signature_arguments']]
        scoped = tuple((value, b['scope_stride_bytes'], b['dtype'])
                       for value, b in zip(program['signature_arguments'], bindings, strict=True)
                       if program.get('tasks_per_owner', 1) == 1 and name != self.module.entry
                       and b['kind'] == 'pointer' and b['scope_stride_bytes'])
        prefetch = tuple(c.get("prefetch_history") for c in program["render_calls"])
        key = (program['symbol'], scoped, prefetch)
        symbol = self.variants.get(key)
        if symbol is None:
            program = _bind_cold_stage_layer(program)
            index = sum(k[0] == program['symbol'] for k in self.variants)
            symbol = program['symbol'] if not index else self.fresh_symbol(f"{program['symbol']}_abi")
            self.variants[key] = symbol
            self.programs.append(
                {
                    **program,
                    "symbol": symbol,
                    "owning_function": name,
                    "scoped_entry_arguments": [
                        dict(name=v, stride=s, dtype=emit_triton_scalar_type(d), scalar_dtype=d) for v, s, d in scoped
                    ],
                }
            )
        dynamic = [
            i
            for i, binding in enumerate(bindings)
            if binding["kind"] != "immediate"
            and (binding["source"] in self.dynamic or binding.get("linear_source") in self.dynamic)
        ]
        prefix = (
            f"flagmega_{self.module.entry}_invocation_"
            if (
                self.module.metadata.get("sm120_ordinary_decode")
                or self.module.metadata.get("sm90_pdl_ordinary_decode")
            )
            else "flagmega_invocation_"
        )
        self.launches.append(
            {
                **launch,
                "symbol": self.fresh_symbol(prefix),
                "entry_symbol": symbol,
                "argument_bindings": bindings,
                "dynamic_argument_indices": dynamic,
                "invocation_kind": kind,
                "call_path": list(path),
                **({"transfer": list(transfer)} if transfer else {}),
            }
        )

    def copy(self, name, carry, source_field, result_field, environment, path):
        from flagmega.codegen.triton.tir_package import _mesh_context
        buffers = self.bindings[name]['call_abi']['loop_buffers']
        source, result = (buffers[getattr(carry, field)] for field in (source_field, result_field))
        actuals = {}
        formal = []
        for parameter, value in zip(('_fm_loop_src', '_fm_loop_dst'), (source, result), strict=True):
            edge = {'actual': value['actual'], 'actual_abi': value['abi'], 'formal_abi': value['abi'],
                    'actual_runtime_argument': value['runtime_argument'],
                    'actual_runtime_value_kind': value['runtime_value_kind']}
            actuals[parameter] = self.edge_value(edge, environment, {})
            abi = dict(value['abi'])
            for key in ('view_byte_offset', 'pool_scope_stride_bytes', 'pool_scope_index'):
                if key == 'view_byte_offset' and key in abi:
                    raise CodegenError('Structured loop copies require a physical root-addressable view.')
                abi.pop(key, None)
            abi.update(pool_byte_offset=0, pool_scope_count=1)
            formal.append(
                {
                    **value,
                    "abi": abi,
                    "runtime_argument": parameter,
                    "runtime_value_kind": "scalar"
                    if value["runtime_value_kind"] == "immediate"
                    else value["runtime_value_kind"],
                }
            )
        event = loop_copy(*formal)
        distributed = result["abi"].get("distributed_type")
        placement = (
            distributed["placement"] if distributed else {"hierarchy": [1], "name": "x", "hierarchy_levels": "b"}
        )
        mesh = {**_mesh_context(placement), "distributed_entry": True, "use_tle": True, "dynamic_execution": False}
        key = json.dumps([event, mesh], sort_keys=True)
        if key not in self.utilities:
            symbol = self.fresh_symbol('flagmega_loop_transfer_')
            names = ['_fm_loop_src', '_fm_loop_dst']
            dtype = result['abi']['scalar_dtype']
            scalars = ['_fm_loop_src'] if formal[0]['runtime_value_kind'] in {'scalar', 'immediate'} else []
            typed = [f'{v}: {emit_triton_scalar_type(dtype)}' if v in scalars else v for v in names]
            for v in DEVICE_CONTEXT_ARGUMENTS:
                if v in self.root_environment and mesh.get('mesh_requires_device_dptr'):
                    names.append(v)
                    typed.append(f'{v}: tl.constexpr' if v == DEVICE_CONTEXT_MODE else f'{v}: tl.int64')
                    if v != DEVICE_CONTEXT_MODE:
                        scalars.append(v)
            program = dict(symbol=symbol, num_warps=4, entry_events=[event], render_calls=[], device_functions=[],
                           pipeline_schedule=None, mesh_context=mesh, signature_arguments=names,
                           typed_signature_arguments=typed, signature=',\n    '.join(typed), scalar_arguments=scalars,
                           device_context_abi=self.descriptor['device_context_abi']
                           if mesh.get('mesh_requires_device_dptr') else None)
            grid = [prod(v for v, level in zip(placement['hierarchy'], placement['hierarchy_levels'], strict=True)
                         if level == 'b'), 1, 1]
            launch = dict(symbol=symbol, num_warps=4, grid=grid, requires_grid_wide_sync=False, calls=[])
            self.utilities[key] = (program, launch)
        program, launch = self.utilities[key]
        actuals.update({v: environment[v] for v in program['signature_arguments'] if v in environment})
        self.invoke(None, program, launch, actuals, kind='loop_copy', transfer=(source_field, result_field), path=path)

    def device_completion(self, environment, path, event):
        """A true peer rendezvous cannot be replaced by one chip's stream."""
        from flagmega.codegen.triton.tir_package import _mesh_context
        key = json.dumps(['device_completion', event], sort_keys=True)
        if key not in self.utilities:
            names = [v for v in DEVICE_CONTEXT_ARGUMENTS if v in self.root_environment]
            typed = [f'{v}: tl.constexpr' if v == DEVICE_CONTEXT_MODE else f'{v}: tl.int64' for v in names]
            placement = self.module.metadata['launch_contract']['grid_mesh']
            mesh = {**_mesh_context(placement), 'distributed_entry': True, 'use_tle': True,
                    'dynamic_execution': False}
            program = dict(symbol=self.fresh_symbol('flagmega_structured_device_completion_'), num_warps=4,
                           entry_events=[dict(event)], render_calls=[], device_functions=[],
                           pipeline_schedule=None, mesh_context=mesh, signature_arguments=names,
                           typed_signature_arguments=typed, signature=',\n    '.join(typed),
                           scalar_arguments=[v for v in names if v != DEVICE_CONTEXT_MODE])
            grid = [prod(v for v, level in zip(placement['hierarchy'], placement['hierarchy_levels'], strict=True)
                         if level == 'b'), 1, 1]
            launch = dict(symbol=program['symbol'], num_warps=4, grid=grid,
                          requires_grid_wide_sync=True, calls=[])
            self.utilities[key] = program, launch
        program, launch = self.utilities[key]
        self.invoke(self.module.entry, program, launch, environment, kind='device_completion', path=path)

    def control(self, events, environment, path):
        for event in events:
            if event['kind'] != 'barrier':
                raise CodegenError('Structured kernel boundaries require a complete pipe/handoff lifetime ABI.')
            if event['scope'] == 'device':
                self.device_completion(environment, path, event)
            elif event['scope'] not in {'block', 'grid'}:
                raise CodegenError('Unsupported structured boundary synchronization scope.')
            # Every preceding launch completes on the same caller stream.
            # This orders chip/global writes without an in-kernel grid wait.

    def invoke_program(self, name, program, launch, environment, path):
        from flagmega.codegen.triton.candidates.recurrent.platforms.nvidia.sm120.gdn import (
            CONVOLUTION,
            RECURRENT,
            VARIANTS,
        )
        launch = {**launch, **ascend_program_options(self.descriptor.get("platform"), program["render_calls"])}
        if any(call["family"] == "gdn_recurrent" and call.get("corex_gdn_tiles") for call in program["render_calls"]):
            program, environment = _bind_corex_recurrent_scan(program, environment)
        calls = [call for call in program["render_calls"] if call["variant"] in (*VARIANTS, "sm120_two_pass")
                 or call["family"] in {"gqa_decode_attn", "gdn_fused_q8", "rms_qkv_proj", "rope_kv_cache_gqa_decode"}
                 or native_norm_entry(call)]
        if not calls:
            self.invoke(name, program, launch, environment, path=path)
            return

        # The coarse call retains its physical buffers and invocation lifetime.
        # Its phase entries run serially on the same stream.
        from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
        architecture = self.descriptor["target_architecture"]
        if (len(calls) != 1 or len(program["render_calls"]) != 1 or program["pipeline_schedule"] is not None
                or len(program["entry_events"]) != 1 or program["device_functions"]
                or launch["requires_grid_wide_sync"] or launch["grid"] != [1, 1, 1]
                or architecture not in {"sm90", "sm120"}):
            raise CodegenError("Native phases require one isolated, complete data owner.")
        call, = calls
        norm_entry = native_norm_entry(call)
        if norm_entry:
            self._invoke_native_norm(program, name, call, launch, environment, path, norm_entry)
            return
        tile = call.get("value_tile")
        warps = launch["num_warps"]
        default_cap = (
            None if call["family"] == "gqa_decode_attn" or call["variant"] == "sm120_two_pass"
            else 80 if call["variant"] == RECURRENT and (tile, warps) == (16, 2)
            else call["parameters"]["maxnreg"]
        )
        maxnreg = launch.get("maxnreg", default_cap)
        phases = _native_phase_geometry(architecture, call, warps, maxnreg, environment, launch, tile, CONVOLUTION)
        template = TritonTemplateRegistry().resolve(
            KernelTemplateSpec(call["family"], call["variant"], "nvidia", architecture))
        self._launch_native_phases(phases, call, architecture, environment, program, template, launch, name, path)

    def _invoke_native_norm(self, program, name, call, launch, environment, path, norm_entry):
        if program["symbol"] not in self.norm_entries:
            # The representative linear layer owns the canonical S2 trace entry.
            canonical_linear_rms = name == "decode_linear_0" and call["family"] == "add_rms_norm_q8"
            if name != self.module.entry and not canonical_linear_rms:
                norm_entry += "_" + re.sub(r"\W", "_", name)
            # Multiple same-family calls in one function each own an ABI.
            if norm_entry in self.symbols:
                norm_entry = self.fresh_symbol(norm_entry + "_")
            else:
                self.symbols.add(norm_entry)
            self.norm_entries[program["symbol"]] = norm_entry
        norm_entry = self.norm_entries[program["symbol"]]
        params = call["parameters"]
        warps, width, rows = params["num_warps"], params["hidden_size"], call["rows"]
        if call["family"] == "norm_apply_q8":
            grid = (width // (warps * 32 * call["groups_per_warp"]), 1 if call["col_share"] else rows, 1)
        elif call["family"] == "dual_rms_norm_q8":
            grid = (rows, 2, 1)
        elif call["family"] == "norm_apply":
            tile = params["tile"]
            grid = ((width + tile - 1) // tile, rows, 1)
        else:
            grid = (rows, 1, 1)
        compile_options = dict(num_warps=warps, num_ctas=1, num_stages=call["num_stages"],
                               maxnreg=None, enable_fp_fusion=False, enable_static_shared=False,
                               ptx_options="--minnctapersm=1")
        self.invoke(name, {**program, "symbol": norm_entry},
                    {**launch, "grid": list(grid), "compile_options": compile_options}, environment, path=path)

    def _launch_native_phases(self, phases, call, architecture, environment, program, template, launch, name, path):
        for phase, grid, num_warps, cap in phases:
            phase_call = {**call, "native_phase": phase}
            entry_phase = phase
            specialize = None
            if architecture == "sm90" and phase == "rope_kv_cache_gqa_decode":
                advance = environment.get(call["advance"])
                if (call["parameters"].get("specialize_advance", False) and advance
                        and advance["kind"] == "immediate" and type(advance["value"]) is bool):
                    specialize = advance["value"]
                    phase_call["advance"] = str(specialize)
                    if specialize:
                        entry_phase += "_advance"
            if architecture == "sm90" or call["family"] in {"gdn_fused_q8", "gqa_decode_attn"}:
                key = (program["symbol"], entry_phase, specialize)
                if key not in self.native_entries:
                    canonical = f"flagmega_{self.module.entry}_{entry_phase}"
                    if canonical in self.symbols:
                        canonical = self.fresh_symbol(canonical + "_")
                    else:
                        self.symbols.add(canonical)
                    self.native_entries[key] = canonical
                symbol = self.native_entries[key]
            else:
                symbol = f"{program['symbol']}_{phase}"
            if architecture == "sm90" and phase == "rope_kv_cache_gqa_decode":
                # The projection leaves the table and historical cache slots
                # untouched, so the attention CTA can prefetch history.
                phase_call["prefetch_history"] = bool(
                    self.launches and self.launches[-1]["entry_symbol"] in self.pdl_projection_entries
                )
            if architecture == "sm90" and phase == "rms_qkv_proj":
                phase_call["persistent"] = grid[0] < call["n_total"] // call["parameters"]["tile_n"]
                self.pdl_projection_entries.add(symbol)
            phase_program = {**program, "symbol": symbol, "num_warps": num_warps,
                             "render_calls": [phase_call],
                             "kernel_templates": (template,)}
            phase_launch = {**launch, "grid": list(grid), "num_warps": num_warps,
                            **({"maxnreg": cap} if cap is not None else {}), "program_kind": "ordinary"}
            if (architecture == "sm90" or call["family"] == "gdn_fused_q8") and cap is None:
                phase_launch.pop("maxnreg", None)
            self.invoke(name, phase_program, phase_launch, environment, path=path)

    def route_norm_sum_sq(self):
        """Reuse two shard slots only for a complete, ordered residual/norm chain."""
        programs = {p["symbol"]: p for p in self.programs}
        entries = [programs[launch["entry_symbol"]] for launch in self.launches]
        plan_calls = {
            name: {stmt.call_id: stmt for stmt in _walk(function.body)
                   if isinstance(stmt, (KernelInvoke, PrimFunctionCall))}
            for name, function in self.module.execution_function_map.items()
        }
        root = self.module.entry

        def actual(launch, formal, result=False):
            name = root
            frames = []
            for part in launch["call_path"]:
                frame = plan_calls[name].get(part)
                if not isinstance(frame, PrimFunctionCall):
                    return None
                frames.append((name, frame))
                name = frame.callee
            statement = plan_calls[name].get(launch["calls"][0])
            if not isinstance(statement, KernelInvoke):
                return None
            bindings = statement.results if result else statement.arguments
            value = next((b.actual for b in bindings if b.formal == formal), None)
            if value is None:
                return None
            while frames:
                parent, frame = frames[-1]
                outer = next((b.actual for b in (*frame.arguments, *frame.results) if b.formal == value), None)
                if outer is None:
                    break
                frames.pop()
                name, value = parent, outer
            return name, tuple(launch["call_path"][:len(frames)]), value

        def feeds(producer, consumer, formal):
            value = actual(self.launches[producer], "result", result=True)
            return value is not None and value == actual(self.launches[consumer], formal)

        layer_roles = ("rms_qkv_proj", "rope_kv_cache_gqa_decode", "matmul_residual",
                       "rms_dense_matmul_glu", "matmul_residual")
        if (len(entries) >= 4 and (len(entries) - 1) % 3 == 0
                and all(len(entry["render_calls"]) == 1 for entry in entries[1:])):
            roles = tuple(call["variant"] if call["family"] == "sm90_pdl_gemv" else call["family"]
                          for (call,) in (entry["render_calls"] for entry in entries[1:]))
            if roles == layer_roles[:3] * ((len(entries) - 1) // 3):
                self.fuse_sm90_pdl_start(entries, feeds)
                return

        calls = [p["render_calls"][0] for p in entries[1:] if len(p["render_calls"]) == 1]
        head_launches = 1 if calls and calls[-1].get("inline_merge", False) else 2
        head_index = len(entries) - head_launches
        if (len(calls) != len(entries) - 1 or len(calls) < 5 + head_launches
                or (len(calls) - head_launches) % 5
                or not all(launch["launch_pdl"] for launch in self.launches)
                or {c["family"] for c in entries[0]["render_calls"]} != {"embedding", "rotary_embedding"}):
            return
        head = calls[head_index - 1]
        scratch = head.get("norm_shards_workspace")
        if (not scratch or head["phase"] != "body"
                or (head_launches == 2 and calls[-1].get("phase") != "merge")):
            return
        specs = {}
        for first in range(1, head_index, 5):
            qkv, attn, output, glu, down = range(first, first + 5)
            roles = tuple(c["variant"] if c["family"] == "sm90_pdl_gemv" else c["family"]
                          for c in calls[qkv - 1:down])
            if (roles != layer_roles or not calls[attn - 1].get("pre_rotated")
                    or calls[glu - 1]["norm_mode"] != "smem_1bar"
                    or not feeds(output, glu, "value") or not feeds(glu, down, "value")
                    or not feeds(output, down, "residual")
                    or (qkv > 1 and not feeds(qkv - 1, qkv, "hidden"))):
                return
            specs.update({qkv: ("qkv", qkv > 1), output: ("output", qkv > 1),
                          glu: ("glu", None), down: ("down", None)})
        if (head["norm_mode"] != "smem_1bar"
                or not feeds(head_index - 1, head_index, "value")):
            return
        specs.update((index, ("head", None)) for index in range(head_index, len(entries)))
        if any((not entries[i]["entry_events"] or len(entries[i]["entry_events"]) != 1)
               for i in specs):
            return

        # The head owns the entry-frame allocation for the entire invocation.
        # Each residual clears the slot last read by the opposite norm, and
        # the head merge clears the final slot after consuming its partials.
        workspace = _pointer(self.root_environment[scratch[0]], "float32", scratch[1])
        bound_roles = {}
        self._bind_routed_norm_phases(specs, entries, bound_roles, workspace)

        self.fuse_sm90_pdl_start(entries, feeds)

    def _bind_routed_norm_phases(self, specs, entries, bound_roles, workspace):
        for index, (role, _active) in specs.items():
            launch, program = self.launches[index], entries[index]
            symbol = program["symbol"]
            previous_role = bound_roles.setdefault(symbol, role)
            if previous_role != role:
                return
        for index, (role, active) in specs.items():
            launch, program = self.launches[index], entries[index]
            call, = program["render_calls"]
            sharded_tasks = call.get("sharded_tasks")
            if sharded_tasks is not None and call.get("phase") != "merge":
                launch["grid"] = [sharded_tasks, *launch["grid"][1:]]
                if "task_owner_partition" in launch:
                    launch["task_owner_partition"] = {
                        **launch["task_owner_partition"],
                        "tasks_per_owner": sharded_tasks,
                    }
            sharded_maxnreg = call.get("sharded_maxnreg")
            if sharded_maxnreg is not None and call.get("phase") != "merge":
                launch["maxnreg"] = sharded_maxnreg
            argument = "_flagmega_norm_sum_sq"
            bound = ["_flagmega_norm_shards_active"] if active is not None else []
            launch["argument_bindings"].append(dict(workspace))
            if bound:
                launch["argument_bindings"].append(dict(kind="immediate", dtype="bool", value=active))
            if argument in program["signature_arguments"]:
                continue
            names = [argument, *bound]
            formals = [argument, *(f"{name}: tl.int1" for name in bound)]
            program["signature_arguments"] = [*program["signature_arguments"], *names]
            program["typed_signature_arguments"] = [*program["typed_signature_arguments"], *formals]
            program["scalar_arguments"] = [*program["scalar_arguments"], *bound]
            program["signature"] = ",\n    ".join(program["typed_signature_arguments"])
            call, = program["render_calls"]
            call = {**call, "arguments": [*call["arguments"], *names],
                    "signature": ", ".join([*call["arguments"], *names])}
            program["render_calls"] = [call]
            event, = program["entry_events"]
            program["entry_events"] = [{**event, "arguments": ", ".join([event["arguments"], *names])}]
            if role == "qkv":
                call.update(sum_sq_input=f"({argument} + 32)", norm_shards_active=bound[0])
            elif role == "output":
                call.update(sharded_sum_output=True, sum_sq_output=argument,
                            sharded_sum_input=True, sum_sq_input=f"({argument} + 32)", clear_shards=bound[0])
            elif role == "down":
                call.update(sharded_sum_output=True, sum_sq_output=f"({argument} + 32)",
                            sharded_sum_input=True, sum_sq_input=argument)
            else:
                call.update(sharded_sum_input=True, sum_sq_input=f"({argument} + 32)" if role == "head" else argument)
            if sharded_tasks is not None:
                call["partials"] = sharded_tasks

    def fuse_sm90_pdl_start(self, entries, feeds):
        """Publish the initial hidden row and RoPE table from the first projection."""
        from copy import deepcopy

        if len(entries) < 4 or not all(launch["launch_pdl"] for launch in self.launches[:4]):
            return
        prologue, projection, attention, output = entries[:4]
        prelude = {call["family"]: call for call in prologue["render_calls"]}
        if (len(prologue["render_calls"]) != 2 or prelude.keys() != {"embedding", "rotary_embedding"}
                or any(len(program["render_calls"]) != 1 or len(program["entry_events"]) != 1
                       for program in (projection, attention, output))):
            return
        embedding, rotary = prelude["embedding"], prelude["rotary_embedding"]
        qkv, = projection["render_calls"]
        gqa, = attention["render_calls"]
        o_proj, = output["render_calls"]
        initial, first_qkv, _, first_output = self.launches[:4]
        parameters = qkv["parameters"]
        # Older artifacts reconstruct their original invocation trace from TIR.
        # Newly selected QKV implementations carry the explicit startup setting.
        if (qkv["family"] != "rms_qkv_proj" or gqa["family"] != "rope_kv_cache_gqa_decode"
                or not gqa.get("pre_rotated") or gqa.get("fuse_output_projection")
                or o_proj["family"] != "sm90_pdl_gemv" or o_proj["variant"] != "matmul_residual"
                or len(prologue["entry_events"]) != 2 or prologue["device_functions"]
                or not {"input_ids", "rdata"} <= set(prologue["signature_arguments"])
                or initial["grid"] != [1, 1, 1]
                or not parameters.get("fuse_startup", False) or not qkv.get("fused_rope_kv")
                or not parameters.get("norm_in_registers") or parameters.get("ctas_per_sm") is not None
                or qkv["head_dim"] != qkv["rotary_dim"]
                or qkv["width"] != embedding["local_capacity"] or qkv["width"] != embedding["weight_hidden"]
                or qkv["n_q"] < qkv["head_dim"]
                or embedding["rows"] != 1 or embedding["weight_encoding"] is not None
                or embedding["weight_scalar_dtype"] != "tl.bfloat16" or embedding["indices"] != "input_ids"
                or embedding.get("fusion_post_lines") or embedding["padding_idx"] >= 0
                or embedding["weight"] != "rdata.to(tl.pointer_type(tl.bfloat16))"
                or rotary["cache_table"] or len(rotary["inverse_frequencies"]) != qkv["rotary_dim"] // 2
                or first_qkv["calls"] != [qkv["call"]] or not feeds(0, 1, "hidden")
                or not feeds(0, 3, "residual")):
            return
        if any(launch["entry_symbol"] == prologue["symbol"] for launch in self.launches[1:]):
            return

        def specialize(program, launch):
            variant = deepcopy(program)
            symbol = f"{program['symbol']}_startup"
            if symbol in self.symbols:
                symbol = self.fresh_symbol(symbol + "_")
            else:
                self.symbols.add(symbol)
            variant["symbol"] = symbol
            self.programs.append(variant)
            launch["entry_symbol"] = symbol
            return variant

        startup = specialize(projection, first_qkv)
        startup_qkv, = startup["render_calls"]
        startup_qkv.pop("sum_sq_input", None)
        startup_qkv.update(startup_embedding=embedding, startup_rotary=rotary)
        if (startup_block_k := parameters.get("startup_block_k")) is not None:
            startup_qkv["parameters"]["block_k"] = startup_block_k
        if parameters.get("startup_maxnreg") is not None:
            first_qkv["maxnreg"] = parameters["startup_maxnreg"]
        arguments = ["_startup_ids", "_startup_rdata"]
        for source in ("input_ids", "rdata"):
            index = prologue["signature_arguments"].index(source)
            if index in initial["dynamic_argument_indices"]:
                first_qkv["dynamic_argument_indices"].append(len(first_qkv["argument_bindings"]))
            first_qkv["argument_bindings"].append(initial["argument_bindings"][index])
        for field in ("signature_arguments", "typed_signature_arguments"):
            startup[field] = [*startup[field], *arguments]
        startup["signature"] = ",\n    ".join(startup["typed_signature_arguments"])
        startup_qkv["arguments"] = [*startup_qkv["arguments"], *arguments]
        startup_qkv["signature"] += ", " + ", ".join(arguments)
        startup["entry_events"][0]["arguments"] += ", " + ", ".join(arguments)
        first_qkv["calls"] = [*initial["calls"], *first_qkv["calls"]]
        specialize(output, first_output)["render_calls"][0]["prefetch_residual"] = False

        remaining = [launch for launch in self.launches[2:] if launch["entry_symbol"] == projection["symbol"]]
        if parameters.get("fold_norm_shards", False) and remaining and qkv.get("sum_sq_input"):
            index = projection["signature_arguments"].index(qkv["norm_shards_active"])
            if all(launch["argument_bindings"][index] == dict(kind="immediate", dtype="bool", value=True)
                   for launch in remaining):
                qkv["norm_shards_active"] = True

        self.launches.pop(0)
        used = {launch["entry_symbol"] for launch in self.launches}
        self.programs = [program for program in self.programs if program["symbol"] in used]

    def specialize_sm90_pdl_final_residual(self):
        """Specialize residual launches that immediately precede a PDL vocabulary head."""
        from copy import deepcopy

        programs = {program["symbol"]: program for program in self.programs}
        specialized = {}
        for previous, following in pairwise(self.launches):
            if not (previous["launch_pdl"] and following["launch_pdl"]):
                continue
            program = programs[previous["entry_symbol"]]
            residual = program["render_calls"]
            head = programs[following["entry_symbol"]]["render_calls"]
            if len(residual) != 1 or len(head) != 1:
                continue
            residual, head = residual[0], head[0]
            if (residual["family"] != "sm90_pdl_gemv" or residual["variant"] != "matmul_residual"
                    or head["family"] != "sm90_pdl_gemv" or head["variant"] != "rms_lm_head_argmax"):
                continue
            mode = residual.get("final_release_mode")
            if mode is None or mode == residual.get("release_mode"):
                continue
            original = program["symbol"]
            if original not in specialized:
                clone = deepcopy(program)
                symbol = f"{original}_final"
                if symbol in self.symbols:
                    symbol = self.fresh_symbol(symbol + "_")
                else:
                    self.symbols.add(symbol)
                clone["symbol"] = symbol
                clone["render_calls"][0]["release_mode"] = mode
                self.programs.append(clone)
                specialized[original] = symbol
            previous["entry_symbol"] = specialized[original]

        if specialized:
            used = {launch["entry_symbol"] for launch in self.launches}
            self.programs = [program for program in self.programs if program["symbol"] in used]

    def fuse_sm90_pdl_attn_output(self):
        """Coalesce a PDL QKV, attention and residual projection chain."""
        if not all(launch["launch_pdl"] for launch in self.launches):
            return
        programs = {p["symbol"]: p for p in self.programs}
        entries = [programs[launch["entry_symbol"]] for launch in self.launches]
        kernel_abis = {
            (name, call["call"]): call
            for name, binding in self.bindings.items()
            for call in binding["call_abi"]["kernel_calls"]
        }

        def buffer(program, call, group, formal):
            abi = kernel_abis[program["owning_function"], call["call"]]
            binding, = next(parameter["buffers"] for parameter in abi[group] if parameter["formal"] == formal)
            return binding["abi"]["physical_buffer"]

        def arguments(program, call):
            return dict(zip(call["arguments"], _split_call_args(program["entry_events"][0]["arguments"]),
                            strict=True))

        matches = {}
        roles = {}
        for index in range(1, len(entries) - 1):
            qkv, attn, output = entries[index - 1:index + 2]
            if any(len(p["render_calls"]) != 1 or len(p["entry_events"]) != 1 for p in (qkv, attn, output)):
                continue
            q, a, o = (p["render_calls"][0] for p in (qkv, attn, output))
            if (a["family"] != "rope_kv_cache_gqa_decode"
                    or a.get("native_phase") != "rope_kv_cache_gqa_decode"
                    or not a.get("fuse_output_projection") or not a.get("pre_rotated")
                    or not {"pdl_layer_epoch", "gqa_oproj_ready"} <= a.keys()
                    or attn["num_warps"] not in (4, 8) or not a.get("prefetch_history", True)
                    or a["softmax_mode"] not in ("quad_2d_1d_tail", "tri_2d_1d_tail", "2d_1d_tail")
                    or q["family"] != "rms_qkv_proj" or not q.get("fused_rope_kv")
                    or o["family"] != "sm90_pdl_gemv" or o["variant"] != "matmul_residual"
                    or o["collaborative"] or o["persistent"] or o["work_queue"]
                    or o["tile_n"] < 4 or o["tile_n"] % 4 or o["k"] % o["block_k"]
                    or o["k"] != a["num_q_heads"] * a["head_dim"]
                    or a["result"] != o["x"]):
                continue
            q_launch, a_launch, o_launch = self.launches[index - 1:index + 2]
            names = attn["signature_arguments"]
            bindings = a_launch["argument_bindings"]
            if (q_launch["call_path"] != a_launch["call_path"] or a_launch["call_path"] != o_launch["call_path"]
                    or names != output["signature_arguments"][:len(names)]
                    or bindings != o_launch["argument_bindings"][:len(bindings)]
                    or qkv["owning_function"] != attn["owning_function"]
                    or attn["owning_function"] != output["owning_function"]
                    or buffer(attn, a, "outputs", "result_0") != buffer(output, o, "inputs", "value")):
                continue
            q_args, a_args, o_args = (arguments(p, c) for p, c in ((qkv, q), (attn, a), (output, o)))
            workspace = a_args.get("workspace")
            if (workspace is None or workspace != q_args.get("workspace") or workspace != o_args.get("workspace")
                    or any(a_args[name] != o_args[name] for name in a_args.keys() & o_args.keys())):
                continue
            chunks = a["oproj_handoff_chunks"]
            if chunks > 1 and (o["k"] // o["block_k"] != chunks
                               or (a["num_q_heads"] // a["q_heads_per_cta"]) % chunks):
                continue
            sm_count = a.get("sm_count") or q["parameters"]["sm_count"]
            gqa_ctas = a_launch["grid"][0]
            warps = attn["num_warps"]
            ctas_per_sm = 65536 // (warps * 32 * 128)
            wave_slots = ctas_per_sm * sm_count
            tile_scale = warps // 4
            if wave_slots < gqa_ctas + 64 // tile_scale:
                return
            tile_n = o["tile_n"] * tile_scale
            tiles = (o["n"] + tile_n - 1) // tile_n
            ctas = min(tiles, wave_slots - gqa_ctas)
            matches[index] = (a_args, o_args, gqa_ctas, tile_n, tiles, ctas)
            for offset, program in enumerate((qkv, attn, output), index - 1):
                roles.setdefault(program["symbol"], set()).add(offset)

        # A shared program can only change if every invocation follows the same chain.
        for index, program in enumerate(entries):
            if program["symbol"] in roles and index not in roles[program["symbol"]]:
                return
        chains = {}
        epochs = {}
        for index in matches:
            qkv, attn, output = entries[index - 1:index + 2]
            chain = (output["symbol"], *matches[index][2:])
            epoch = attn["render_calls"][0]["pdl_layer_epoch"]
            if (chains.setdefault(attn["symbol"], chain) != chain
                    or epochs.setdefault(qkv["symbol"], epoch) != epoch):
                return

        removed = set()
        fused = set()
        self._apply_sm90_attention_output_fusions(matches, entries, fused, removed)
        self.launches = [launch for i, launch in enumerate(self.launches) if i not in removed]
        referenced = {launch["entry_symbol"] for launch in self.launches}
        self.programs = [program for program in self.programs if program["symbol"] in referenced]

    def _apply_sm90_attention_output_fusions(self, matches, entries, fused, removed):
        for index, (a_args, o_args, gqa_ctas, tile_n, tiles, ctas) in matches.items():
            qkv, attn, output = entries[index - 1:index + 2]
            q, a, o = (p["render_calls"][0] for p in (qkv, attn, output))
            q["pdl_layer_epoch"] = a["pdl_layer_epoch"]
            if attn["symbol"] not in fused:
                extra_names = output["signature_arguments"][len(attn["signature_arguments"]):]
                attn["signature_arguments"] = [*attn["signature_arguments"], *extra_names]
                attn["typed_signature_arguments"] = list(output["typed_signature_arguments"])
                attn["scalar_arguments"] = list(dict.fromkeys([*attn["scalar_arguments"], *output["scalar_arguments"]]))
                attn["signature"] = ",\n    ".join(attn["typed_signature_arguments"])
                actuals = {**a_args, **o_args}
                a.update(arguments=list(actuals), signature=", ".join(actuals), fused_oproj=True,
                         gqa_ctas=gqa_ctas, oproj_tile_n=tile_n, oproj_tiles=tiles,
                         oproj_ctas=ctas, oproj_persistent=ctas < tiles)
                for name in ("n", "k", "block_k", "prefetch_k", "unroll", "prefetch_residual",
                             "x", "weight", "residual", "out", "sharded_sum_output", "sum_sq_output",
                             "sharded_sum_input", "sum_sq_input", "clear_shards"):
                    a[f"oproj_{name}"] = o.get(name)
                a["oproj_cache_mode"] = a["oproj_cache_mode"] or o["cache_mode"]
                event, = attn["entry_events"]
                attn["entry_events"] = [{**event, "arguments": ", ".join(actuals.values())}]
                attn["maxnreg"] = 128
                fused.add(attn["symbol"])
            a_launch, o_launch = self.launches[index:index + 2]
            a_launch.update(grid=[gqa_ctas + ctas, 1, 1], num_warps=attn["num_warps"], maxnreg=128,
                            calls=[*a_launch["calls"], *o_launch["calls"]],
                            argument_bindings=list(o_launch["argument_bindings"]),
                            dynamic_argument_indices=sorted(set(a_launch["dynamic_argument_indices"])
                                                            | set(o_launch["dynamic_argument_indices"])))
            removed.add(index + 1)

    def execute(self, name, environment, path=()):
        for step in self.functions[name].steps:
            if isinstance(step, ProgramInvocation):
                self.control(self.program_controls.get((name, step.symbol), ()), environment,
                             (*path, step.symbol, 'incoming'))
                for program, launch in self.templates[step.symbol]:
                    self.invoke_program(name, program, launch, environment, path)
            elif isinstance(step, CallInvocation):
                self.control(self.controls.get((name, step.call), ()), environment, path)
                self.execute(step.callee, self.call_environment(name, step, environment, {}), (*path, step.call))
            elif isinstance(step, LoopInvocation):
                loop = self.loops[name][step.call]
                self.control(self.controls.get((name, f"{name}.{loop.loop_var.name}"), ()), environment, path)
                carry_controls = (
                    (dict(kind="barrier", scope=synchronization_scope_name(loop.carry_scope)),)
                    if loop.carry_bindings
                    else ()
                )
                for carry in loop.carry_bindings:
                    self.copy(name, carry, 'initial', 'current', environment, (*path, step.call, 'initial'))
                self.control(carry_controls, environment, (*path, step.call, 'initialized'))
                for iteration in range(step.start, step.stop, step.step):
                    induction = {loop.loop_var.name: iteration}
                    # Physical argument edges use the body induction buffer id.
                    induction[self.module.function_map[step.callee].parameters[0]] = iteration
                    self.execute(step.callee, self.call_environment(name, step, environment, induction),
                                 (*path, step.call, str(iteration)))
                    self.control(carry_controls, environment, (*path, step.call, str(iteration), 'yield_ready'))
                    for carry in loop.carry_bindings:
                        self.copy(
                            name, carry, "yielded", "staging", environment, (*path, step.call, str(iteration), "stage")
                        )
                    self.control(carry_controls, environment, (*path, step.call, str(iteration), "staged"))
                    for carry in loop.carry_bindings:
                        self.copy(
                            name, carry, "staging", "current", environment, (*path, step.call, str(iteration), "commit")
                        )
                    self.control(carry_controls, environment, (*path, step.call, str(iteration), "committed"))
                for carry in loop.carry_bindings:
                    self.copy(name, carry, 'current', 'result', environment, (*path, step.call, 'result'))
                self.control(carry_controls, environment, (*path, step.call, 'published'))
        self.control(self.trailing_controls[name], environment, path)


def _native_phase_geometry(architecture, call, warps, maxnreg, environment, launch, tile, convolution_variant):
    if architecture == "sm90":
        if call["family"] == "rms_qkv_proj":
            parameters = call["parameters"]
            tiles = call["n_total"] // parameters["tile_n"]
            ctas_per_sm = parameters.get("ctas_per_sm")
            if ctas_per_sm is not None:
                tiles = min(tiles, parameters["sm_count"] * ctas_per_sm)
            phases = [("rms_qkv_proj", (tiles, 1, 1), warps, maxnreg)]
        elif call["family"] == "rope_kv_cache_gqa_decode":
            heads_per_cta = call.get("q_heads_per_cta", call["num_q_heads"] // call["num_kv_heads"]
                                     if call.get("group_gqa") else 1)
            grid_x = (call["num_q_heads"] // heads_per_cta) * call.get("split_kv", 1)
            phases = [("rope_kv_cache_gqa_decode", (grid_x, 1, 1), warps, maxnreg)]
            advance = environment.get(call["advance"])
            if not call.get("inline_advance_seq") and call["advance"] != "False" and not (
                    advance and advance["kind"] == "immediate" and advance["value"] is False):
                phases.append(("gqa_advance_seq", (1, 1, 1), 1, None))
        else:
            raise CodegenError("Unsupported native SM90 phase family.")
    elif call["family"] == "gqa_decode_attn":
        rows = call.get("rows", 1)
        if rows == 1:
            phases = [("gqa_decode_attn_fused", (call["num_q_heads"], 1, 1), warps, None)]
        else:
            parameters = call["parameters"]
            heads, row_tile = parameters["heads_per_cta"], parameters["rows_per_cta"]
            grid = (call["num_q_heads"] // heads, (rows + row_tile - 1) // row_tile, 1)
            cap = launch.get("maxnreg", parameters["maxnreg"])
            phases = [("gqa_decode_attn_fused_m", grid, parameters["num_warps"], cap)]
        advance = environment.get(call["advance"])
        if not (advance and advance["kind"] == "immediate" and not advance["value"]):
            phases.append(("gqa_advance_seq", (1, 1, 1), 1, None))
    elif call["family"] == "gdn_fused_q8":
        parameters = call["parameters"]
        prep_grid = call["prep_grid"]
        prep_warps = parameters.get("prep_num_warps", 4)
        prep_cap = parameters.get("prep_maxnreg", 64)
        phases = (("program_6_prep_fused", (prep_grid, 1, 1), prep_warps, prep_cap),
                  ("program_6_core_fused", (call["num_value_heads"], call["value_dim"] // tile, 1), warps, maxnreg))
    elif call["variant"] == "sm120_two_pass":
        phases = (("partials", (call["partials"], call["batch"], 1), warps, None),
                  ("finalize", (call["batch"], 1, 1), 4, None))
    elif call["variant"] == convolution_variant:
        phases = (("conv", (80, 1, 1), warps, maxnreg),)
    else:
        phases = (("prep", (128, 1, 1), 4, 64),
                  ("core", (48, 128 // tile, 1), warps, maxnreg),
                  ("rms", (48, 1, 1), 1, 64))
    return phases


def _bind_corex_recurrent_scan(program, environment):
    """Give both CoreX buckets a plain, unspecialized token-count parameter."""
    call, = program["render_calls"]
    tokens = call["active_rows"]
    names = program["signature_arguments"]
    typed = program["typed_signature_arguments"]
    scalars = program["scalar_arguments"]
    if call["local_m"] == 1:
        if tokens in names or tokens in environment:
            raise CodegenError("CoreX GDN decode scan argument collides with the function ABI.")
        event, = program["entry_events"]
        arguments = [*call["arguments"], tokens]
        program = {**program,
                   "render_calls": [{**call, "arguments": arguments, "signature": ", ".join(arguments)}],
                   "entry_events": [{**event, "arguments": ", ".join([event["arguments"], tokens])}]}
        names = [*names, tokens]
        typed = [*typed, tokens]
        scalars = [*scalars, tokens]
        environment = {**environment, tokens: dict(kind="immediate", dtype="int32", value=1)}
    if tokens not in scalars or tokens not in names or tokens not in environment:
        raise CodegenError("CoreX GDN recurrence requires an unspecialized token count.")
    return {**program, "signature_arguments": names, "typed_signature_arguments": typed,
            "scalar_arguments": scalars, "signature": ",\n    ".join(typed)}, environment


def enable_bounded_pdl(projected):
    """Enable PDL after all stream routing and program rewrites are known."""
    launches = projected["kernels"]
    entries = pdl_ordered_entries(launches)
    shared_entries = {launch["entry_symbol"] for launch in launches if launch.get("stream_index") == 2}
    for program in projected["programs"]:
        calls = program["render_calls"]
        if program.get("pipeline_schedule") is not None or any(
            "native_phase" in call or "cold_stage_phase" in call for call in calls
        ):
            entries.discard(program["symbol"])
        if program["symbol"] not in entries:
            continue
        program["launch_pdl"] = True
        if len(calls) == 1:
            call, = calls
            if (call.get("q6_verify_m8") and not call.get("verify_prepare")
                    or call.get("hc8_mix_phase") in ("_hc8_down", "collapse")
                    or call.get("hc8_verify_m8") and not call.get("hc8_mix_phase")
                    or call.get("family") == "fp32_router_logits"
                    and (call.get("variant") == "warp_fma"
                         or call.get("parameters", {}).get("mma_verify_pipeline")
                         or (call.get("variant") == "mma" and program["symbol"] in shared_entries))
                    or call.get("jit_entry") == "grouped_project_compact_m8"
                    or call.get("compact_resident_down_prefetch") and call.get("jit_entry") == "quantize_activated_m8"):
                program["handles_pdl"] = True
    for launch in launches:
        if launch["entry_symbol"] in entries:
            launch["launch_pdl"] = True


def describe_structured_programs(module, plan, descriptor):
    requests = plan.get('programs')
    if plain_package_value(requests) != plain_package_value(module.metadata['kernel_program_partition']):
        raise CodegenError('Structured program plan differs from its typed partition.')
    builder = _StructuredPrograms(module, descriptor)
    builder.prepare_definitions(requests)
    builder.execute(module.entry, builder.root_environment)
    if (
        corex_single_owner(module.metadata["launch_contract"].get("grid_mesh") or {}, descriptor["platform"])
        and any(spec["requires_grid_wide_sync"] for spec in builder.launches)
    ):
        raise CodegenError("CoreX single-owner execution cannot launch a kernel with grid or device waits.")
    if module.metadata.get("sm90_pdl_ordinary_decode"):
        builder.route_norm_sum_sq()
        builder.specialize_sm90_pdl_final_residual()
        builder.fuse_sm90_pdl_attn_output()
    return {'kernel_program_schema': KERNEL_PROGRAM_STRUCTURED_SCHEMA,
            'program_execution': plain_package_value(module.metadata['kernel_program_execution']),
            'kernels': builder.launches, 'programs': builder.programs}
