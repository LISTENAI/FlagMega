# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Mixed execution domains retain fork/join lifetimes, launches and graphs."""
from tests.compiler_host import compiler_for_target

from copy import deepcopy
from dataclasses import replace
import importlib.util

import pytest
from flagmega import ir as fm
from flagmega.artifacts import write_artifact
from flagmega.codegen.triton import render_triton_package
from flagmega.targets.core.execution_programs import plan_execution_programs
from flagmega.abi.programs.kernel_dispatch import selected_kernel_nodes
from flagmega.compiler import Compiler
from flagmega.errors import ArtifactError
from flagmega.runtime import load
from flagmega.runtime.programs.kernel_programs import verified_kernel_programs
from flagmega.runtime.core.module import GeneratedTirCallGraphModule as Runtime
from flagmega.targets import NvidiaSm90Target, NvidiaSm120Target
from tests.devices import is_nvidia_sm90


def test_sm90_splits_single_owner_q6_k_gemv(tmp_path):
    class Graph(fm.Module):
        def forward(self):
            value = self.input('value', fm.tensor_type('float32', (1, 256)), id='value')
            weight = self.input('weight', fm.tensor_type('uint8', (32, 210)), id='weight')
            scale = self.input('scale', fm.tensor_type('float32', (32, 1)), id='scale')
            prefix = fm.F.math.add(value, value, name='prefix')
            gemv = fm.F.math.block_scaled_matmul(
                prefix, weight, scale, weight_block_n=1, weight_block_k=256,
                weight_encoding='Q6_K', name='gemv')
            tail = fm.F.math.add(gemv, gemv, name='tail')
            self.function('main', (value, weight, scale), (tail,))

    compiler = compiler_for_target(NvidiaSm90Target().with_placement(fm.Placement((1,), 'x', 'b')))
    module = compiler.compile(Graph(
        dialect='nn', stage='imported', entry='main',
        metadata={'execution_mesh': (1,), 'tokens_per_call': 1}).build()).module
    fm.verify_module(module)
    assert len(module.metadata['kernel_program_partition']) == 3
    package = render_triton_package(module, tmp_path)
    prefix, gemv, tail = package['kernels']
    assert gemv['calls'] == ['gemv.packed']
    assert gemv['grid'] == [4, 1, 1]
    assert gemv['num_warps'] == 2
    assert gemv['task_owner_partition']['tasks_per_owner'] == 4
    assert gemv['program_kind'] == 'ordinary'
    assert gemv['requires_grid_wide_sync'] is False
    assert [p['depends_on'] for p in (prefix, gemv, tail)] == [[], [prefix['symbol']], [gemv['symbol']]]


def test_ordinary_decode_fuses_compatible_single_cta_entry_calls(tmp_path):
    class Graph(fm.Module):
        def forward(self):
            value = self.input('value', fm.tensor_type('float32', (4096,)), id='value')
            prefix = fm.F.math.add(value, value, name='prefix')
            middle = fm.F.math.mul(prefix, value, name='middle')
            tail = fm.F.math.add(middle, value, name='tail', metadata={'kernel_num_warps': 8})
            self.function('main', (value,), (tail,))

    options = replace(NvidiaSm120Target().options, placements=(fm.Placement((1,), 'x', 'b'),))
    compiler = compiler_for_target(NvidiaSm120Target(options=options, ordinary_decode=True))
    module = compiler.compile(Graph(dialect='nn', stage='imported', entry='main').build()).module
    fm.verify_module(module)
    package = render_triton_package(module, tmp_path)
    fused, tail = package['kernels']
    assert fused['calls'] == ['prefix.vectorized.compute', 'middle.vectorized.compute']
    assert tail['calls'] == ['tail.vectorized.compute']
    assert [k['grid'] for k in package['kernels']] == [[1, 1, 1], [1, 1, 1]]
    assert [k['num_warps'] for k in package['kernels']] == [4, 8]
    assert all(k['program_kind'] == 'ordinary' and not k['requires_grid_wide_sync'] for k in package['kernels'])
    source = (tmp_path / 'program_sources' / f"{fused['entry_symbol']}.py").read_text()
    entry = source.split(f"def {fused['entry_symbol']}(", 1)[1]
    assert (
        entry.index('# tir.call prefix.vectorized.compute')
        < entry.index('tl.debug_barrier()')
        < entry.index('# tir.call middle.vectorized.compute')
    )


def compile_mesh_fork():

    class Graph(fm.Module):

        def forward(self):
            kind = fm.tensor_type('float32', (4096, ))
            x, y = self.input('x', kind, id='x'), self.input('y', kind, id='y')
            a = fm.F.math.add(x, y, name='prefix', metadata={'execution_mesh': (4, 8)})
            b = fm.F.math.add(a, x, name='left', metadata={'execution_mesh': (8, 16)})
            c = fm.F.math.mul(
                a, y, name='right',
                metadata={'execution_mesh': '*', 'kernel_program_kind': 'ordinary', 'kernel_num_warps': 4})
            d = fm.F.math.add(b, c, name='join', metadata={'execution_mesh': (4, 16)})
            self.function('main', (x, y), (d, ))

    class Target(NvidiaSm90Target):

        def select_microkernels(self, module):
            module = super().select_microkernels(module)
            kernels = selected_kernel_nodes(module)
            module = replace(
                module, metadata={
                    **module.metadata, 'launch_contract':
                    {**module.metadata.get('launch_contract', {}), **self.plan_launch(module, kernels)}
                })
            module = plan_execution_programs(module, self, kernels)
            requests = module.metadata['kernel_program_partition']
            assert len(requests) == 4
            parents = ((), (0, ), (0, ), (1, 2))
            return replace(
                module, metadata={
                    **module.metadata, 'kernel_program_partition':
                    tuple({**request, 'depends_on': tuple(requests[p]['symbol']
                                                          for p in dependencies)}
                          for request, dependencies in zip(requests, parents, strict=True))
                })

    compiler = compiler_for_target(Target())
    return compiler.compile(Graph(dialect='nn', stage='imported', entry='main').build()).module


def test_mesh_dag_render_reload_and_typed_launch_verification(tmp_path):
    module = compile_mesh_fork()
    package = render_triton_package(module, tmp_path)
    assert package['kernel_program_schema'] == 'flagmega.kernel-programs/v7-mesh-dag'
    specs = package['kernels']
    assert specs[1]['stream_index'] != specs[2]['stream_index']
    assert specs[3]['depends_on'] == [specs[1]['symbol'], specs[2]['symbol']]
    assert [s['grid'] for s in specs] == [[32, 1, 1], [128, 1, 1], [32, 1, 1], [64, 1, 1]]
    spec = importlib.util.spec_from_file_location('mesh_dag_source', tmp_path / 'generated_kernels.py')
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    kernels = tuple(getattr(source, s['symbol']) for s in specs)
    assert len(verified_kernel_programs(package, kernels, module)) == 4
    reloaded = fm.load_module(fm.emit_module(module, tmp_path / 'module.py'))
    assert reloaded.semantic_hash == module.semantic_hash
    assert len(verified_kernel_programs(package, kernels, reloaded)) == 4
    forged = deepcopy(package)
    forged['kernels'][2]['stream_index'] = specs[1]['stream_index']
    source.FLAGMEGA_KERNEL_PROGRAMS = forged['kernels']
    with pytest.raises(ArtifactError, match='typed program plan'):
        verified_kernel_programs(forged, kernels, module)


@pytest.mark.gpu
def test_mesh_dag_device_independent_numerics_and_cuda_graph(tmp_path):
    torch = pytest.importorskip('torch')
    if not is_nvidia_sm90():
        pytest.skip('requires SM90')
    module = compile_mesh_fork()
    runtime = load(write_artifact(module, tmp_path / 'artifact', target='nvidia-sm90', emit_executable=True),
                   device='cuda:0')
    x = torch.linspace(-1., 1., 4096, device='cuda')
    y = torch.linspace(.25, .75, 4096, device='cuda')
    output = torch.full_like(x, float('nan'))
    try:
        arguments = tuple(output if s['role'] == 'result' else {'x': x, 'y': y}[s['value']]
                          for s in runtime.external_arguments)
        Runtime.prepare(runtime, *arguments)
        assert runtime._program_dag is not None
        assert len(runtime._program_dag.streams) == 2
        caller = torch.cuda.Stream()
        caller.wait_stream(torch.cuda.current_stream())
        Runtime.run_into(runtime, *arguments, stream=caller)
        torch.cuda.synchronize()
        reference = ((x.double() + y.double()) + x.double()) + (x.double() + y.double()) * y.double()
        torch.testing.assert_close(output.double(), reference, rtol=2e-6, atol=2e-6)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=caller):
            Runtime.run_into(runtime, *arguments, stream=caller)
        output.fill_(float('nan'))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(output.double(), reference, rtol=2e-6, atol=2e-6)
    finally:
        runtime.close()
