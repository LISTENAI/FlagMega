# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Four-row native consumer, embedded in ordinary compiler-owned Triton entries.

NVCC lowers the bounded CUDA schedule to PTX at artifact generation time. The
renderer substitutes only entry parameters and return instructions. The normal
Triton compiler assembles and launches it with the existing physical pool ABI.
There is no runtime installer, shared library, or report dependency.
"""
import re
import shutil
import subprocess
import tempfile
from functools import cache
from pathlib import Path

from flagmega.abi.memory.residency_contracts import V2 as V2
from flagmega.abi.memory.residency_contracts import V2_MAXNREG as V2_MAXNREG
from flagmega.abi.memory.residency_contracts import V2_MIN_CTAS_PER_SM as V2_MIN_CTAS_PER_SM
from flagmega.abi.memory.residency_contracts import V2_PTX_OPTIONS as V2_PTX_OPTIONS
from flagmega.abi.memory.residency_contracts import V2_STATIC_SHARED_BYTES as V2_STATIC_SHARED_BYTES
from flagmega.abi.memory.residency_contracts import four_row_v2_compile_options
from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import projection as accepted
from flagmega.errors import CodegenError
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

VARIANT = 'four_rows_native_v1'
SCHEMA = 'flagmega.iq4-q8-four-rows/v1'
ABI = 'H003ConsumerPartial-f32-4x4x32/native-four-rows/v1'
SHAPES = {'in_proj_qkv': ('iq4_q8_projection', 10240, 5120),
          'in_proj_z': ('iq4_q8_projection', 6144, 5120),
          'out_proj': ('iq4_q8_projection', 5120, 6144),
          'mlp_down': ('iq4_q8_projection', 5120, 17408),
          'logits': ('iq4_q8_projection', 248320, 5120)}
QUALIFICATIONS = {VARIANT: frozenset(SHAPES), V2: frozenset({'mlp_down'})}
# SM120A offline assembly uses 46–47 registers and zero spill bytes at this cap.


def qualify(family, n, k):
    return next((q for q, shape in SHAPES.items() if shape == (family, n, k)), None)


def parameters(family):
    return {**accepted.implementation_parameters(family), 'tile_n': 2,
            'num_stages': 1, 'maxnreg': 80, 'ptx_options': '--minnctapersm=6'}


def v2_parameters(family):
    return {**parameters(family), **four_row_v2_compile_options(), 'tile_n': 1}


def implementation(qualification, *, variant=VARIANT):
    if qualification not in QUALIFICATIONS.get(variant, ()):
        raise CodegenError(f'Unqualified four-row implementation: {variant!r} for {qualification!r}.')
    family, n, _ = SHAPES[qualification]
    params = v2_parameters(family) if variant == V2 else parameters(family)
    return TritonImplementation(
        'tir.' + family + '.' + variant + '.' + qualification, family, variant,
        parameters=params,
        facts={'internal_grid_barriers': 0, 'required_codegen_backend': 'triton'},
        contract={'mapping_identity': variant,
                  'row_epoch_recipe': TaskLaunchRecipe(n, params['tile_n'], 'ordinary').to_data()})


def validate_raw(raw):
    if raw.get('variant') == V2:
        return _validate_v2(raw)
    attrs = raw['semantic_attrs']
    if (raw['variant'] != VARIANT or
            qualify(raw['family'], attrs['logical_n'], attrs['logical_k']) is None):
        raise CodegenError('Four-row consumer requires a qualified projection.')
    rows = accepted._shape(accepted._bindings(raw, 'inputs', 'q8')[0]['abi'], 'logical_shape')[0]
    if rows != 4:
        raise CodegenError('Four-row native consumer requires exactly four token rows.')
    for key, value in parameters(raw['family']).items():
        if accepted._canonical(raw['parameters'].get(key)) != accepted._canonical(value):
            raise CodegenError('Four-row native parameter mismatch: ' + key)
    mapping = TaskLaunchRecipe(attrs['logical_n'], 2, 'ordinary').to_data()
    if accepted._canonical(raw['parameters'].get('task_mapping')) != accepted._canonical(mapping):
        raise CodegenError('Four-row native task mapping mismatch.')
    accepted.validate_raw({**raw, 'variant': accepted.VARIANT,
                          'parameters': accepted.implementation_parameters(raw['family'])})


def _validate_v2(raw):
    attrs = raw['semantic_attrs']
    family, n, k = raw['family'], attrs['logical_n'], attrs['logical_k']
    if qualify(family, n, k) not in QUALIFICATIONS[V2]:
        raise CodegenError('Four-row v2 consumer requires a qualified projection.')
    rows = accepted._shape(accepted._bindings(raw, 'inputs', 'q8')[0]['abi'], 'logical_shape')[0]
    if rows != 4:
        raise CodegenError('Four-row native consumer requires exactly four token rows.')
    params = raw['parameters']
    for key, expected in v2_parameters(family).items():
        value = params.get(key)
        if type(value) is not type(expected) or accepted._canonical(value) != accepted._canonical(expected):
            raise CodegenError('Four-row v2 parameter mismatch: ' + key)
    expected = TaskLaunchRecipe(n, 1, 'ordinary').to_data()
    mapping = params.get('task_mapping')
    if (accepted._canonical(mapping) != expected
            or any(type(mapping[key]) is not type(value) for key, value in expected.items())):
        raise CodegenError('Four-row v2 task mapping mismatch.')
    accepted.validate_raw({**raw, 'variant': accepted.VARIANT,
                          'parameters': accepted.implementation_parameters(family)})


@cache
def inline_ptx(n, k, mode, f32, columns=2, *, virtual_cta=False):
    nvcc = shutil.which('nvcc')
    if nvcc is None:
        raise CodegenError('Four-row native code generation requires nvcc on PATH.')
    source = Path(__file__).parents[3] / "assets/cuda/nvidia/sm120/iq4_xs_q8_1_four_rows.cu"
    with tempfile.TemporaryDirectory(prefix='flagmega-four-rows-') as directory:
        output = Path(directory) / 'consumer.ptx'
        tile_options = ['-DFM_VIRTUAL_CTA'] if virtual_cta else []
        result = subprocess.run([nvcc, '-ptx', '-O3', '-arch=sm_120', *tile_options,
                                 '-DFM_N=' + str(n), '-DFM_K=' + str(k),
                                 '-DFM_MODE=' + str(mode), '-DFM_F32=' + str(f32),
                                 '-DFM_COLS=' + str(columns),
                                 str(source), '-o', str(output)], capture_output=True, text=True)
        if result.returncode:
            raise CodegenError('Four-row CUDA lowering failed: ' + result.stderr)
        ptx = output.read_text()
    start = ptx.index('{', ptx.index('.entry four_rows'))
    body = ptx[start:ptx.rindex('}') + 1].replace('$', 'FM_')
    # Inline operand registers belong to the outer LLVM-generated entry. Give
    # every NVCC virtual register a separate namespace so scoped declarations
    # cannot shadow the substituted pointer operands (for example %rd1).
    body = re.sub(r'%(rd|rs|r|p)(?=[0-9<])', r'%fm_\1', body)
    # Shared declarations inside the entry become scoped inline-PTX storage.
    # NVCC emits one load per used pointer; unused Z is legitimately absent.
    for index in range(4):
        body = re.sub(r'ld\.param\.[ub]64\s+(%\w+),\s*\[four_rows_param_' + str(index) + r'\];',
                      lambda m, index=index: 'mov.u64 ' + m[1] + ', $' + str(index + 1) + ';', body)
    if virtual_cta:
        body, count = re.subn(r'ld\.param\.[ubs]32\s+(%\w+),\s*\[four_rows_param_4\];',
                              lambda match: f'mov.u32 {match[1]}, $5;', body)
        if count == 0 or '%ctaid.x' in body or '%nctaid' in body:
            raise CodegenError('Four-row PTX does not bind a virtual CTA tile operand.')
    if 'ld.param' in body or re.search(r'\bcall(?:\.|\s)', body):
        raise CodegenError('Four-row PTX contains an unresolved parameter or device call.')
    body = re.sub(r'\bret;', 'bra FM_DONE;', body)
    body = body[:-1] + '\nFM_DONE:\nmov.u32 $0, 0;\n}'
    return repr(body)


def materialize(raw):
    validate_raw(raw)
    result = accepted.materialize({**raw, 'variant': accepted.VARIANT,
                                   'parameters': accepted.implementation_parameters(raw['family'])})
    c = result['constexprs']
    if raw['variant'] == V2:
        params = v2_parameters(raw['family'])
        mapping = TaskLaunchRecipe.from_data(raw['parameters']['task_mapping'])
        return {**result, 'schema': SCHEMA, 'grid': list(mapping.grid_upper_bound),
                'jit_module': '', 'jit_entry': '',
                'compile_options': {key: params[key] for key in result['compile_options']},
                'logical_static_shared_bytes': V2_STATIC_SHARED_BYTES,
                'constexprs': {**c, 'COLS': params['tile_n']},
                'native_ptx': inline_ptx(c['N'], c['K'], c['MODE'],
                                         int(raw['semantic_attrs']['output_data_type'] == 'float32'),
                                         columns=params['tile_n'])}
    options = {key: parameters(raw['family'])[key] for key in result['compile_options']}
    options['consumer_barrier_abi'] = ABI
    return {**result, 'schema': SCHEMA, 'grid': [c['N'] // 2, 1, 1],
            'jit_module': '', 'jit_entry': '', 'compile_options': options,
            'constexprs': {**c, 'COLS': 2},
            'native_output_f32': int(raw['semantic_attrs']['output_data_type'] == 'float32'),
            'native_ptx': inline_ptx(c['N'], c['K'], c['MODE'],
                                     int(raw['semantic_attrs']['output_data_type'] == 'float32'))}
