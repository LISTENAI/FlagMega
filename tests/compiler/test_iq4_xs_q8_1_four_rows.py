# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import hashlib
from math import prod

import pytest

from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import four_rows as four_rows
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import dispatch as iq4_q8_dispatch
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import projection as accepted
from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
from flagmega.codegen.triton.programs.kernel_programs import _q8_program_options
from flagmega.errors import CodegenError
from flagmega.ir import tensor_type
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe


def _binding(name, dtype, shape, storage='workspace'):
    abi = dict(scalar_dtype=dtype, scalar_itemsize={'uint8': 1, 'bfloat16': 2, 'float32': 4}[dtype],
               scalar_lane_count=1, logical_shape=shape, local_capacity_shape=shape,
               active_shape_expressions=shape, coordinate_space='local', storage=storage,
               scalar_storage_strides=tuple(prod(shape[i + 1:]) for i in range(len(shape))),
               alignment_bytes=16, pool_byte_offset=0, physical_buffer=name)
    return dict(formal=name, buffers=[dict(abi=abi, actual=name, runtime_argument=name)])


def _raw(qualification, variant=four_rows.VARIANT):
    impl = (four_rows.implementation(qualification) if variant == four_rows.VARIANT
            else four_rows.implementation(qualification, variant=variant))
    family, n, k = four_rows.SHAPES[qualification]
    groups = k // 32
    dtype = 'float32' if qualification == 'logits' else 'bfloat16'
    attrs = dict(graph_schema=accepted.GRAPH_SCHEMA, plan_hash=accepted.PLAN_SHA256,
                 numerical_profile='H003-N-v2', numerical_profile_hash=accepted.NUMERICAL_SUBJECT_SHA256,
                 native_interface=accepted.NATIVE_INTERFACE, q8_abi=accepted.Q8_ABI,
                 logical_k=k, logical_n=n, padded_k=k, group_size=32, group_count=groups,
                 record_bytes=36, source_dtype='bfloat16', source_version_key='q8',
                 weight_block_n=1, weight_block_k=256, weight_encoding='IQ4_XS',
                 output_data_type=dtype, output_lanes=())
    inputs = [_binding('q8', 'uint8', (4, groups, 36)),
              _binding('weight', 'uint8', (n, 136 * (k // 256)), 'rdata'),
              dict(formal='weight_scale', actual_value='weight_scale', role='metadata', buffers=[],
                   type=tensor_type('float32', (n, k // 256)).to_data())]
    return dict(variant=variant, family=family, semantic_attrs=attrs, execution_kind='local_shard',
                facts=impl.facts, inputs=inputs, outputs=[_binding('result', dtype, (4, n))],
                shared_workspaces=[], parameters={**impl.parameters,
                    'task_mapping': impl.contract['row_epoch_recipe']})


def _render(raw):
    call = iq4_q8_dispatch._dispatch(raw)
    context = dict(call, family=raw['family'], variant=raw['variant'], symbol='consume',
                   signature='q8, weight, result')
    source = TritonTemplateRegistry().render_kernel(
        KernelTemplateSpec(raw['family'], raw['variant']), {'render_calls': [context]}).source
    return call, source


# Frozen before adding v2, with a deterministic PTX body for CPU-only runs.
V1_SOURCE_HASHES = {
    'in_proj_qkv': '379c2cc4a304bdc19c193c0f6da1da7cd020fdb41b7533e02acb76c3471b21f5',
    'in_proj_z': '39a11460c78982fb1e61e42af8fe485d9462feec724fbb52a89af2039e4abf6f',
    'out_proj': 'd6980ab4cadaa799079389813ed64e11bbb405fc86531fd7876f9067badba020',
    'mlp_down': '4b1e084d350715539d94e94e9dde374ab34a970794b1b50a301d987f68fe551b',
    'logits': '4a8bfb90398a46e1c07a933fd9f0859394eb78f2fb08564e21a3019ec4ddc305',
}
V2 = 'four_rows_native_v2'


def _fixture_ptx(n, k, mode, f32, columns=2):
    return repr(f"{{ // N={n} K={k} MODE={mode} F32={f32}\nmov.u32 $0, 0;\n}}")


@pytest.mark.parametrize('qualification', V1_SOURCE_HASHES)
def test_four_rows_native_v1_render_bytes(monkeypatch, qualification):
    monkeypatch.setattr(four_rows, 'inline_ptx', _fixture_ptx)
    raw = _raw(qualification)
    call, source = _render(raw)
    assert hashlib.sha256(source.encode()).hexdigest() == V1_SOURCE_HASHES[qualification]
    assert raw['parameters']['tile_n'] == 2
    assert raw['parameters']['task_mapping']['tile_size'] == 2
    assert call['compile_options']['maxnreg'] == 80
    assert call['compile_options']['ptx_options'] == '--minnctapersm=6'


def test_four_rows_native_v2_mlp_down_launch(monkeypatch):
    def lower(n, k, mode, f32, *, columns):
        assert (n, k, mode, f32, columns) == (5120, 17408, 0, 0, 1)
        return _fixture_ptx(n, k, mode, f32, columns)

    monkeypatch.setattr(four_rows, 'inline_ptx', lower)
    raw = _raw('mlp_down', V2)
    call, source = _render(raw)
    mapping = TaskLaunchRecipe(5120, 1, 'ordinary').to_data()
    assert raw['parameters']['tile_n'] == 1
    assert raw['parameters']['task_mapping'] == mapping
    assert call['grid'] == [5120, 1, 1]
    assert call['constexprs']['COLS'] == 1
    assert call['logical_static_shared_bytes'] == 2048
    assert call['dynamic_shared_bytes'] == 0
    assert call['compile_options'] == dict(num_warps=4, num_ctas=1, num_stages=1,
                                           maxnreg=48, enable_fp_fusion=False,
                                           enable_static_shared=True, ptx_options='--minnctapersm=10')
    launch = dict(grid=[5120, 1, 1], program_kind='ordinary', launch_recipe=mapping,
                  num_warps=4, maxnreg=80, enable_static_shared=True)
    _q8_program_options([dict(call, family=raw['family'], variant=V2)], launch)
    assert launch['maxnreg'] == 48
    assert launch['compile_options'] == call['compile_options']
    compile(source, '<four_rows_native_v2>', 'exec')


def test_four_rows_native_v2_rejects_two_columns():
    raw = _raw('mlp_down', V2)
    with pytest.raises(CodegenError, match='parameter mismatch: tile_n'):
        iq4_q8_dispatch._dispatch_validate({**raw, 'parameters': {**raw['parameters'], 'tile_n': 2}})
    mapping = TaskLaunchRecipe(5120, 2, 'ordinary').to_data()
    with pytest.raises(CodegenError, match='task mapping mismatch'):
        iq4_q8_dispatch._dispatch_validate({**raw, 'parameters': {**raw['parameters'], 'task_mapping': mapping}})


def test_four_rows_native_v2_rejects_other_qualifications():
    for qualification in V1_SOURCE_HASHES.keys() - {'mlp_down'}:
        with pytest.raises(CodegenError, match='Unqualified four-row implementation'):
            four_rows.implementation(qualification, variant=V2)
        with pytest.raises(CodegenError, match='v2 consumer requires a qualified projection'):
            iq4_q8_dispatch._dispatch_validate({**_raw(qualification), 'variant': V2})
