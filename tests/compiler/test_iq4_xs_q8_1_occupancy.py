# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import ast
import runpy
from collections import Counter
from pathlib import Path
import hashlib
from math import prod

import pytest

from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import occupancy as r047
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import projection as accepted
from flagmega.codegen.triton.programs.kernel_programs import _q8_program_options
from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
from flagmega.errors import CodegenError
from flagmega.ir import tensor_type
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe


FAMILY = 'iq4_q8_glu'
D16 = ('cp_async', 16, 2, 128, 36, 15, 1)


def _binding(name, dtype, shape):
    abi = dict(scalar_dtype=dtype, scalar_itemsize=1 if dtype == 'uint8' else 2,
               scalar_lane_count=1, logical_shape=shape, local_capacity_shape=shape,
               active_shape_expressions=shape, coordinate_space='local', storage='workspace',
               scalar_storage_strides=tuple(prod(shape[i + 1:]) for i in range(len(shape))),
               alignment_bytes=16, pool_byte_offset=0, physical_buffer=name)
    return dict(formal=name, buffers=[dict(abi=abi, actual=name, runtime_argument=name)])


def _raw(config):
    rows = 4
    groups = r047.K // 32
    attrs = dict(graph_schema=accepted.GRAPH_SCHEMA, plan_hash=accepted.PLAN_SHA256,
                 numerical_profile='H003-N-v2', numerical_profile_hash=accepted.NUMERICAL_SUBJECT_SHA256,
                 native_interface=accepted.NATIVE_INTERFACE, q8_abi=accepted.Q8_ABI,
                 logical_k=r047.K, logical_n=r047.N, padded_k=r047.K, group_size=32,
                 group_count=groups, record_bytes=36, source_dtype='bfloat16', source_version_key='q8',
                 weight_block_n=1, weight_block_k=256, gate_weight_encoding='IQ4_XS',
                 up_weight_encoding='IQ4_XS', output_data_type='bfloat16', output_lanes=(), activation='silu')
    inputs = [_binding('q8', 'uint8', (rows, groups, 36))]
    for bank in ('gate_weight', 'up_weight'):
        inputs.append(_binding(bank, 'uint8', (r047.N, r047.ROW_BYTES)))
        inputs.append(dict(formal=bank + '_scale', actual_value=bank + '_scale', role='metadata', buffers=[],
                           type=tensor_type('float32', (r047.N, r047.K // 256)).to_data()))
    return dict(variant=r047.VARIANT, family=FAMILY, semantic_attrs=attrs, execution_kind='local_shard',
                facts=dict(internal_grid_barriers=0, required_codegen_backend='triton'), inputs=inputs,
                outputs=[_binding('result', 'bfloat16', (rows, r047.N))], shared_workspaces=[],
                parameters={**r047.parameters(FAMILY, rows, config),
                            'task_mapping': r047.recipe(rows, config=config).to_data()})


def test_r047_explicit_split_render_and_validation():
    raw = _raw(D16)
    call = r047.materialize(raw)
    assert (call['consumer_warps'], call['producer_warps'], call['cta_warps']) == (15, 1, 16)
    assert call['consumer_partitions'] == (8, 1, 1, 1, 1, 1, 1, 1)
    assert call['grid'] == [36, 1, 1]
    assert call['compile_options']['num_warps'] == 8
    assert call['compile_options']['maxnreg'] == 128
    assert call['compile_options']['enable_static_shared'] is False
    recipe = TaskLaunchRecipe.from_data(call['persistent_row_recipe'])
    assert recipe.to_data()['stage_bytes'] == 17408
    context = dict(**call, family=FAMILY, variant=r047.VARIANT, symbol='glu',
                   signature='q8, gate_weight, up_weight, result', parameters=raw['parameters'])
    launch = dict(grid=[36, 1, 1], program_kind='persistent', num_warps=8, maxnreg=128,
                  enable_static_shared=False)
    _q8_program_options([context], launch)
    assert launch['compile_options'] == call['compile_options']
    with pytest.raises(CodegenError):
        _q8_program_options([context], {**launch, 'num_warps': 16})
    source = TritonTemplateRegistry().render_kernel(KernelTemplateSpec(FAMILY, r047.VARIANT),
                                                     {'render_calls': [context]}).source
    compile(source, '<r047-explicit>', 'exec')
    assert source.count('gpu.alloc((2, 16,') == 4
    assert source.count('gpu.alloc((34816,),') == 1
    assert source.count('alias=arena') == 4
    assert source.count('tle.pipe(capacity=2') == 2
    assert source.count('gate_ring.reader(') == source.count('up_ring.reader(') == 8
    assert 'gate_reader.release(epoch)\n    up_reader.release(epoch)' in source
    assert ', 1, 14))' in source

    for key, value in [('consumer_warps', 14), ('producer_warps', True), ('threads', 512)]:
        bad = {**raw, 'parameters': {**raw['parameters'], key: value}}
        with pytest.raises(CodegenError):
            r047.validate_raw(bad)
    for bad_config in (D16[:3] + (136,) + D16[4:], D16[:-2] + (14, 1), D16[:-1] + (0,)):
        with pytest.raises(CodegenError):
            r047.checked_config(bad_config)


def _prior_source_sha256(source):
    for module, prior_module in (
        ("common", "iq4_q8_kernels"),
        ("batch_reduce", "iq4_q8_batch_reduce"),
        ("persistent_reduce", "iq4_q8_persistent_reduce"),
    ):
        relocated = f"from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.{module} import "
        assert source.count(relocated) == 1
        source = source.replace(relocated, f"from flagmega.codegen.triton.{prior_module} import ", 1)
    return hashlib.sha256(source.encode()).hexdigest()


def test_r047_legacy_warp_specialized_render_is_byte_identical():
    params = r047.parameters(FAMILY)
    assert 'consumer_warps' not in params
    assert (params['num_warps'], params['producer_warps'], params['maxnreg']) == (4, 1, 40)
    channels = [dict(name=bank, reader_parameter=bank + '_reader', writer_parameter=bank + '_writer')
                for bank in ('gate', 'up')]
    signature = ('q8', 'gate', 'up', 'out')
    call = dict(family=FAMILY, variant=r047.VARIANT, cta_warps=8, symbol='glu',
                signature=', '.join(signature), pointers=signature, constexprs=dict(ROWS=2),
                transport_n=r047.N, transport_k=r047.K, transport_kind='cp_async', transport_descriptors=(),
                pipeline_channels=channels, pipeline_consumer_parameters=('gate_reader', 'up_reader'),
                pipeline_producer_parameters=('gate_writer', 'up_writer'))
    source = TritonTemplateRegistry().render_kernel(KernelTemplateSpec(FAMILY, r047.VARIANT),
                                                     {'render_calls': [call]}).source
    assert _prior_source_sha256(source) == '98cdf264361c324b3b4e7ac54db6a7006dc3c8e074b6347e1b16ca42a33147ef'


def test_r047_three_producers_render_and_validate_column_banks():
    config = ('cp_async', 16, 2, 128, 36, 13, 3)
    raw = _raw(config)
    r047.validate_raw(raw)
    params = raw['parameters']
    assert (params['consumer_warps'], params['producer_warps'], params['threads']) == (13, 3, 512)
    assert (params['maxnreg'], params['producer_registers'], params['bank_count']) == (128, 32, 3)
    assert params['transfer_block_shape'] == [8, 32, 16]
    call = r047.materialize(raw)
    mapping = TaskLaunchRecipe.from_data(call['persistent_row_recipe']).to_data()
    assert mapping['stage_bytes'] == 3 * 8 * 1088
    context = dict(call, family=FAMILY, variant=r047.VARIANT, symbol='glu',
                   signature='q8, gate_weight, up_weight, result',
                   pointers=('q8', 'gate_weight', 'up_weight', 'result'))
    source = TritonTemplateRegistry().render_kernel(KernelTemplateSpec(FAMILY, r047.VARIANT),
                                                     {'render_calls': [context]}).source
    compile(source, '<r047-three-producers>', 'exec')
    assert source.count('tle.pipe(capacity=2') == 3
    assert source.count('__produce, (bank') == 3
    assert 'reader.release(epoch)' in source
    assert all(f'gate_weight, up_weight, {first}, {size}))' in source
               for first, size in ((0, 5), (5, 5), (10, 3)))
    for key, value in [('bank_count', 2), ('consumer_warps', 12), ('maxnreg', 129), ('threads', 256)]:
        with pytest.raises(CodegenError):
            r047.validate_raw({**raw, 'parameters': {**params, key: value}})
    for config_over_limit in (config[:3] + (129,) + config[4:],
                              ('cp_async', 24, 2, 80, 36, 20, 4)):
        with pytest.raises(CodegenError):
            r047.checked_config(config_over_limit)



def test_r047_four_plus_one_control_render_matches_baseline():
    signature = ('q8', 'gate', 'up', 'out')
    channels = [dict(name=bank, reader_parameter=bank + '_reader', writer_parameter=bank + '_writer')
                for bank in ('gate', 'up')]
    call = dict(family=FAMILY, variant=r047.VARIANT, cta_warps=8, symbol='r047_glu',
                signature=', '.join(signature), pointers=signature, constexprs=dict(ROWS=4),
                transport_n=r047.N, transport_k=r047.K, transport_kind='cp_async', transport_descriptors=(),
                pipeline_channels=channels, pipeline_consumer_parameters=('gate_reader', 'up_reader'),
                pipeline_producer_parameters=('gate_writer', 'up_writer'))
    source = TritonTemplateRegistry().render_kernel(KernelTemplateSpec(FAMILY, r047.VARIANT),
                                                     {'render_calls': [call]}).source
    assert _prior_source_sha256(source) == 'd56a70270d207b635aab649784f5d561559953d3297dfb9dba4bfb9a94ba5955'


@pytest.mark.parametrize(('config', 'released_warps'), [
    (('cp_async', 16, 2, 128, 36, 13, 3), (5, 5, 3)),
    (('cp_async', 16, 2, 128, 36, 12, 4), (4, 3, 3, 2)),
    (('cp_async', 16, 3, 128, 36, 12, 4), (4, 3, 3, 2)),
    (('cp_async', 20, 2, 102, 36, 16, 4), (4, 4, 4, 4)),
])
def test_r047_column_bank_arrivals_follow_column_ownership(config, released_warps):
    call = r047.materialize(_raw(config))
    signature = ('q8', 'gate', 'up', 'out')
    context = dict(call, family=FAMILY, variant=r047.VARIANT, symbol='glu',
                   signature=', '.join((*signature, *((call['producer_tensor_map']['parameter'],)
                                                     if 'producer_tensor_map' in call else ()))),
                       pointers=signature)
    source = TritonTemplateRegistry().render_kernel(KernelTemplateSpec(FAMILY, r047.VARIANT),
                                                     {'render_calls': [context]}).source
    functions = {node.name: node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
    entry = functions['glu']
    pipes = {node.targets[0].id: node.value for node in entry.body
             if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
             and node.value.func.attr == 'pipe'}
    partitions, warps, _ = entry.body[-1].value.args
    physical_warps = (call['compile_options']['num_warps'], *ast.literal_eval(warps))
    assert sum(physical_warps) == config[1]
    readers = {name: [] for name in pipes}
    writers = {}
    for part, physical in zip(partitions.elts, physical_warps, strict=True):
        fn, args = part.elts
        endpoint, _, _, *geometry = args.elts
        bank = endpoint.func.value.id
        if fn.id == 'glu__consumer':
            width, first, bank_first = map(ast.literal_eval, geometry)
            assert endpoint.func.attr == 'reader' and width == physical
            readers[bank].append((ast.literal_eval(endpoint.args[0]), first, width, bank_first))
        else:
            assert fn.id == 'glu__produce' and physical == 1 and bank not in writers
            assert endpoint.func.attr == 'writer'
            writers[bank] = tuple(map(ast.literal_eval, geometry))

    cursor = 0
    for bank, expected_warps in zip(pipes, released_warps, strict=True):
        args = {arg.arg: ast.literal_eval(arg.value) for arg in pipes[bank].keywords
                if arg.arg in ('capacity', 'readers')}
        assert args['capacity'] == config[2]
        assert args['readers'] == tuple(reader for reader, *_ in readers[bank])
        assert writers[bank] == (cursor, expected_warps)
        bank_first = cursor
        for _, first, width, reader_bank_first in readers[bank]:
            assert first == cursor and reader_bank_first == bank_first
            cursor += width
        assert cursor == bank_first + expected_warps
    assert cursor == config[-2] <= 16
    consumer_loop = next(node for node in functions['glu__consumer'].body if isinstance(node, ast.For)
                         and isinstance(node.target, ast.Name) and node.target.id == 'tile')
    partial_loop = next(node for node in consumer_loop.body if isinstance(node, ast.For)
                        and isinstance(node.target, ast.Name) and node.target.id == 'partial')
    assert ast.literal_eval(partial_loop.iter.args[0]) == 5
    assert sum(isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
               and isinstance(node.value.func, ast.Name) and node.value.func.id == 'glu__consume_slice'
               for node in partial_loop.body) == 1

    consumer = functions['glu__consume_slice']
    assert sorted(node.func.attr for node in ast.walk(consumer)
                  if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                  and isinstance(node.func.value, ast.Name) and node.func.value.id == 'reader') == [
                      'release', 'wait']
    assert consumer.body[0].value.value.func.attr == 'wait'
    assert consumer.body[-2].value.func.attr == 'release'
    producer_loop = next(node for node in functions['glu__produce'].body if isinstance(node, ast.For))
    assert producer_loop.body[2].value.func.attr == 'acquire'
    assert producer_loop.body[-1].value.func.attr == 'commit'
    assert sum(isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
               and isinstance(node.value.func, ast.Name) and node.value.func.id == 'glu__copy'
               for node in producer_loop.body) == 4


def test_r047_rejects_a_consumer_without_one_of_the_sixteen_columns():
    with pytest.raises(CodegenError):
        r047.checked_config(('cp_async', 20, 2, 96, 36, 17, 3))


def test_r047_producer_transport_is_opt_in():
    config = ('cp_async', 12, 2, 170, 36, 8, 4)
    signature = ('q8', 'gate', 'up', 'out')
    for transport in (None, 'cp_async', 'tma'):
        selected = config + (transport,) if transport else config
        raw = _raw(selected)
        call = r047.materialize(raw)
        assert call.get('producer_transport') == raw['parameters'].get('producer_transport') == transport
        launch = TaskLaunchRecipe.from_data(call['persistent_row_recipe'])
        assert launch.producer_transport == transport
        context = dict(call, family=FAMILY, variant=r047.VARIANT, symbol='glu',
                       signature=', '.join((*signature, *((call['producer_tensor_map']['parameter'],)
                                                     if 'producer_tensor_map' in call else ()))),
                       pointers=signature)
        source = TritonTemplateRegistry().render_kernel(KernelTemplateSpec(FAMILY, r047.VARIANT),
                                                         {'render_calls': [context]}).source
        compile(source, '<r047-producer-transport>', 'exec')
        assert 'tl.make_tensor_descriptor' not in source
        assert ('gpu.reinterpret_tensor_map' in source) == (transport == 'tma')
        assert ("cache_modifier='.cg'" in source) == (transport != 'tma')
        if transport == 'tma':
            assert source.count('barrier=bank[4][stage], expect_bytes=2048') == 2
            assert source.count('barrier=bank[4][stage], expect_bytes=128') == 2
            assert source.count('arrive_count=4, expect_bytes=4352') == 4
            assert source.count('gpu.tensor_map_fenceproxy_acquire') == 4
            with pytest.raises(CodegenError):
                r047.validate_raw({**raw, 'parameters': {**raw['parameters'], 'producer_transport': 'cp_async'}})
    with pytest.raises(CodegenError):
        r047.checked_config(config + ('invalid',))


@pytest.mark.parametrize(('warps', 'consumers', 'registers'), [(12, 8, 170), (20, 16, 102)])
@pytest.mark.parametrize('transport', ['cp_async', 'tma'])
def test_r047_sixteen_columns_release_only_owned_banks(warps, consumers, registers, transport):
    config = ('cp_async', warps, 2, registers, 36, consumers, 4, transport)
    call = r047.materialize(_raw(config))
    signature = ('q8', 'gate', 'up', 'out')
    context = dict(call, family=FAMILY, variant=r047.VARIANT, symbol='glu',
                   signature=', '.join((*signature, *((call['producer_tensor_map']['parameter'],)
                                                     if 'producer_tensor_map' in call else ()))),
                       pointers=signature)
    source = TritonTemplateRegistry().render_kernel(KernelTemplateSpec(FAMILY, r047.VARIANT),
                                                     {'render_calls': [context]}).source
    functions = {node.name: node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
    partitions, worker_warps, _ = functions['glu'].body[-1].value.args
    physical = (call['compile_options']['num_warps'], *ast.literal_eval(worker_warps))
    assert sum(physical) == warps
    owned = [[] for _ in range(4)]
    producers = []
    consumer_columns = []
    for part, width in zip(partitions.elts, physical, strict=True):
        function, arguments = part.elts
        if function.id == 'glu__owned_columns':
            buffers, _, _, warp_count, row, first, size = arguments.elts
            warp_count, row, first, size = map(ast.literal_eval, (warp_count, row, first, size))
            assert warp_count == width
            banks = tuple(range(first, first + size))
            assert [node.id for node in buffers.elts] == [f'bank{bank}' for bank in banks]
            for warp in range(width):
                columns = [4 * bank + row + warp for bank in banks]
                assert len(columns) == 16 // consumers
                consumer_columns.append(columns)
                for bank, column in zip(banks, columns, strict=True):
                    owned[bank].append(column)
        else:
            assert function.id == 'glu__produce_columns' and width == 1
            bank, releases, *weights, first = arguments.elts
            assert [arg.id for arg in weights] == (['weight_maps'] if transport == 'tma' else ['gate', 'up'])
            producers.append((bank.id, releases.id, ast.literal_eval(first)))
    assert len(consumer_columns) == consumers
    assert [sorted(columns) for columns in owned] == [list(range(4 * b, 4 * b + 4)) for b in range(4)]
    assert producers == [(f'bank{b}', 'releases', 4 * b) for b in range(4)]
    assert call['bank_release_warps'] == (4, 4, 4, 4)
    assert call['persistent_row_recipe']['stage_bytes'] == 16 * 1088


def _called(node, target):
    return [call for call in ast.walk(node) if isinstance(call, ast.Call)
            and ast.unparse(call.func) == target]


@pytest.mark.parametrize("transport", ["cp_async", "tma"])
@pytest.mark.parametrize("iterations", [2, 7])
def test_r047_fixed_column_epoch_arrival_arithmetic(transport, iterations):
    config = ('cp_async', 12, 2, 170, 36, 8, 4, transport)
    call = r047.materialize(_raw(config))
    pointers = ('q8', 'gate', 'up', 'out')
    args = pointers + (('weight_maps',) if transport == 'tma' else ())
    source = TritonTemplateRegistry().render_kernel(KernelTemplateSpec(FAMILY, r047.VARIANT), {
        'render_calls': [dict(call, family=FAMILY, variant=r047.VARIANT, symbol='glu',
                              signature=', '.join(args), pointers=pointers)]
    }).source
    functions = {node.name: node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
    entry = functions['glu']
    alloc = {}
    for node in entry.body:
        if isinstance(node, ast.Assign) and _called(node, 'gpu.alloc_barriers'):
            alloc[node.targets[0].id] = {kw.arg: ast.literal_eval(kw.value) for kw in node.value.keywords}
    consumer = functions['glu__owned_columns']
    assert len(_called(consumer, 'gpu.barrier_wait')) == len(_called(consumer, 'gpu.barrier_arrive')) == 1
    owner_loop = next(loop for loop in ast.walk(consumer) if isinstance(loop, ast.For)
                      and ast.unparse(loop.iter) == 'tl.static_range(BANK_COUNT)'
                      and _called(loop, 'gpu.barrier_wait'))
    wait, = _called(owner_loop, 'gpu.barrier_wait')
    release, = _called(owner_loop, 'gpu.barrier_arrive')
    assert ast.unparse(wait.args[0]) == 'banks[i][4][stage]'
    assert ast.unparse(release.args[0]) == 'banks[i][5][stage]'
    assert {kw.arg: ast.unparse(kw.value) for kw in release.keywords} == {
        'arrive_count': 'WARPS', 'phaseIdx': 'phase'}
    assert ast.unparse(wait.keywords[0].value) == 'phase'
    assert owner_loop.body.index(next(stmt for stmt in owner_loop.body if _called(stmt, 'glu__accumulate_pair'))) < (
        owner_loop.body.index(next(stmt for stmt in owner_loop.body if _called(stmt, 'gpu.barrier_arrive'))))

    producer = functions['glu__produce_columns']
    epoch_loop = next(node for node in producer.body if isinstance(node, ast.For))
    recycle = next(node for node in epoch_loop.body if isinstance(node, ast.If))
    assert ast.unparse(recycle.test) == 'epoch >= 2'
    coordinator = recycle.body[0]
    assert ast.unparse(coordinator.test) == 'FIRST == 0'
    assert ast.unparse(coordinator.body[0].iter) == 'tl.static_range(4)'
    recycle_wait, = _called(producer, 'gpu.barrier_wait')
    assert _called(coordinator, 'gpu.barrier_wait') == [recycle_wait]
    assert ast.unparse(recycle_wait.args[0]) == 'releases[other_bank][stage]'
    assert ast.unparse(recycle_wait.keywords[0].value) == 'phase ^ 1'
    sync, = _called(recycle, 'tl.inline_asm_elementwise')
    sync_text = ast.literal_eval(sync.args[0])
    assert sync_text.startswith('barrier.sync 14, 128;')
    assert 'stage = epoch % 2' in ast.unparse(consumer) and 'stage = epoch % 2' in ast.unparse(producer)
    assert 'phase = epoch // 2 & 1' in ast.unparse(consumer) and 'phase = epoch // 2 & 1' in ast.unparse(producer)

    if transport == 'tma':
        fills = _called(epoch_loop, 'tle.gpu.copy')
        expected_bytes = [ast.literal_eval(next(kw.value for kw in fill.keywords if kw.arg == 'expect_bytes'))
                          for fill in fills]
        assert expected_bytes == [2048, 128, 2048, 128]
        assert all(ast.unparse(next(kw.value for kw in fill.keywords if kw.arg == 'barrier'))
                   == 'bank[4][stage]' for fill in fills)
        assert not _called(epoch_loop, 'gpu.barrier_arrive')
    else:
        assert len(_called(epoch_loop, 'glu__copy_columns')) == 4
        assert len(_called(epoch_loop, 'gpu.async_wait_group')) == 1
        fills = _called(epoch_loop, 'gpu.barrier_arrive')
        assert ast.unparse(fills[0].args[0]) == 'bank[4][stage]'
        assert ast.unparse(fills[0].keywords[0].value) == 'phase'
    assert all(not _called(stmt, 'tle.gpu.copy') and not _called(stmt, 'gpu.barrier_arrive')
               for stmt in epoch_loop.body[:epoch_loop.body.index(recycle) + 1])

    partitions, _, _ = _called(entry, 'gpu.warp_specialize')[0].args
    counts = Counter()
    consumers = 0
    for fn, arguments in (part.elts for part in partitions.elts):
        if fn.id == consumer.name:
            banks, _, _, width, _, _, size = arguments.elts
            assert ast.literal_eval(size) == len(banks.elts) == 2
            width = ast.literal_eval(width)
            consumers += width
            for bank in banks.elts:
                counts[bank.id, 'fill_wait'] += width * len(_called(owner_loop, 'gpu.barrier_wait'))
                counts[bank.id, 'release'] += width * len(_called(owner_loop, 'gpu.barrier_arrive'))
        else:
            bank, _, *_, first = arguments.elts
            counts[bank.id, 'fill'] += len(fills)
            if ast.literal_eval(first) == 0:
                for other in range(4):
                    counts[f'bank{other}', 'recycle_wait'] += len(_called(coordinator, 'gpu.barrier_wait'))
    assert consumers == 8
    for bank in range(4):
        fill, release = alloc[f'fill{bank}'], alloc[f'release{bank}']
        assert fill['num_barriers'] == release['num_barriers'] == 2
        assert 'init' not in fill and 'init' not in release
        assert release['arrive_count'] == 4
        assert counts[f'bank{bank}', 'fill'] * iterations == fill['arrive_count'] * iterations
        assert counts[f'bank{bank}', 'fill_wait'] * iterations == 4 * iterations
        assert counts[f'bank{bank}', 'release'] * iterations == 4 * iterations
        assert counts[f'bank{bank}', 'recycle_wait'] * max(0, iterations - 2) == max(0, iterations - 2)
        if transport == 'tma':
            assert sum(expected_bytes) * iterations == fill['expect_bytes'] * iterations


def test_r047_affine_tensor_map_resolves_both_packed_projections():
    from flagmega.codegen.triton.tir_package import _instantiate_descriptor_requests
    from flagmega.runtime.entries.tensor_descriptor import TensorDescriptorCache

    call = r047.materialize(_raw(('cp_async', 12, 2, 170, 36, 8, 4, 'tma')))
    specs = []
    _instantiate_descriptor_requests(call, {'gate_weight': ('packed', 0), 'up_weight': ('packed', 47349760)},
                                     specs, ('glu',))
    spec, = specs
    assert TensorDescriptorCache.validate_specs(specs, source_names=('packed',)) == (spec['name'],)
    assert spec['entry_size_bytes'] == 128
    entries = spec['entries']
    assert [entry['offset_bytes'] for entry in entries] == [0, 0, 47349760, 47349760]
    assert [entry['block_shape'] for entry in entries] == [(4, 32, 16), (4, 2, 16)] * 2
    assert all(entry['shape'] == (17408, 170, 16) and entry['strides'] == (2720, 16, 1)
               and entry['swizzle_mode'] == 0 for entry in entries)


def test_k1_probe_iterations_flag(tmp_path):
    script = (Path(__file__).resolve().parents[2] / 'examples' / '03-qwen3.8-27b'
              / 'nvidia-rtx5060ti-iq4' / '.local' / 'opt-run-mtp2' / 'bench' / 'k1_warp_axis.py')
    if not script.is_file():
        pytest.skip('local K1 benchmark is absent')
    parse_args = runpy.run_path(str(script))['parse_args']
    base = ['--job-dir', str(tmp_path), '--only', 'C8P4', '--probe']
    assert parse_args(base).probe_iterations == 1
    assert parse_args([*base, '--probe-iterations', '2']).probe_iterations == 2
    with pytest.raises(SystemExit):
        parse_args([*base, '--probe-iterations', '0'])
    with pytest.raises(SystemExit):
        parse_args([*base[:-1], '--probe-iterations', '2'])
