# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Schemas and validation for package instrumentation options."""

from collections.abc import Mapping

from flagmega.errors import CodegenError

TRITON_TRACE_SCHEMA = 'flagmega.triton-trace/v1'

def validate_triton_trace_option(config, *, target, codegen_backend='triton', emit_executable=True):
    if config is None:
        return
    if target != 'nvidia-sm90' or codegen_backend != 'triton' or not emit_executable:
        raise CodegenError('Typed diagnostic tracing requires an explicit NVIDIA SM90 Triton executable.')
    if isinstance(config, Mapping) and config.get('schema') == CENSUS_SCHEMA:
        _validate_census_option(config)
        return
    if not isinstance(config, Mapping) or set(config) != {
        'schema', 'base_semantic_hash', 'layer_bindings', 'detailed_calls', 'typed_ctas', 'capacity', 'coarse_calls'
    } or config.get('schema') != TRITON_TRACE_SCHEMA:
        raise CodegenError('Invalid typed diagnostic trace configuration schema.')
    if not isinstance(config['base_semantic_hash'], str) or len(config['base_semantic_hash']) != 64:
        raise CodegenError('Trace configuration requires the complete base semantic hash.')
    if config['coarse_calls'] is not True:
        raise CodegenError('Trace v1 requires complete caller envelopes.')
    if type(config['capacity']) is not int or config['capacity'] <= 0:
        raise CodegenError('Trace capacity must be a positive integer.')
    ctas = config['typed_ctas']
    if (not isinstance(ctas, (list, tuple)) or not ctas or
            any(type(value) is not int or not 0 <= value <= 0x7fffffff for value in ctas)
            or list(ctas) != sorted(set(ctas))):
        raise CodegenError('Trace CTA allowlist must contain unique sorted nonnegative i32 IDs.')
    if not isinstance(config['layer_bindings'], Mapping) or not isinstance(config['detailed_calls'], (tuple, list)):
        raise CodegenError('Trace context and detailed calls must be explicit structured bindings.')

CENSUS_SCHEMA = 'flagmega.triton-census/v1'

def _validate_census_option(config):
    if set(config) != {'schema', 'base_semantic_hash', 'layer_bindings', 'service_calls',
                       'expected_occurrences', 'ctas'}:
        raise CodegenError('Invalid census configuration schema.')
    identity = config['base_semantic_hash']
    if (not isinstance(identity, str) or len(identity) != 64
            or any(c not in '0123456789abcdef' for c in identity)):
        raise CodegenError('Census configuration requires the complete base semantic hash.')
    for key, label in (('ctas', 'CTA'), ('expected_occurrences', 'occurrence')):
        if type(config[key]) is not int or not 0 < config[key] <= 65536:
            raise CodegenError(f'Census {label} count must be a positive i32 integer up to65536.')
    if 64 + config['expected_occurrences'] * config['ctas'] * 32 + config['ctas'] * 16 > (1 << 30):
        raise CodegenError('Census fixed buffer exceeds the native 1 GiB limit.')
    if not isinstance(config['layer_bindings'], Mapping) or not config['layer_bindings']:
        raise CodegenError('Census requires explicit layer bindings.')
    for specification in config['layer_bindings'].values():
        if not isinstance(specification, Mapping):
            raise CodegenError('Census layer binding must be structured.')
        if set(specification) == {'constant'}:
            value = specification['constant']
            if type(value) is not int or not -(1 << 31) <= value < (1 << 31):
                raise CodegenError('Census constant must be an exact int32 value.')
        elif set(specification) == {'formal', 'values'}:
            values = specification['values']
            if (not isinstance(specification['formal'], str) or not specification['formal']
                    or not isinstance(values, (list, tuple)) or not values
                    or any(type(v) is not int for v in values)
                    or list(values) != list(range(len(values)))):
                raise CodegenError('Census formal values must be a complete zero-based unique i32 domain.')
        else:
            raise CodegenError('Census binding must select a constant or a formal with its exact value domain.')
    if not isinstance(config['service_calls'], (tuple, list)):
        raise CodegenError('Census service calls must be an explicit structured selection.')
    selected = set()
    for selection in config['service_calls']:
        if (not isinstance(selection, Mapping) or set(selection) != {'function', 'call'}
                or any(not isinstance(v, str) or not v for v in selection.values())):
            raise CodegenError('Census service selection requires exact function/call identities.')
        key = selection['function'], selection['call']
        if key in selected:
            raise CodegenError('Duplicate census service call.')
        selected.add(key)


MODE = 'cta-globaltimer-v1'

MODE_V2 = 'cta-globaltimer-v2'

MODE_V3 = 'cta-globaltimer-v3'

MODES = (MODE, MODE_V2, MODE_V3)

def validate_cpp_operator_profile_option(mode, *, target, codegen_backend='cpp', emit_executable=True):
    if mode is None:
        return
    if mode not in MODES or target != 'nvidia-sm120' or codegen_backend != 'cpp' or not emit_executable:
        raise ValueError(
            "CPP operator profiling requires a supported mode matching its target and executable C++ output."
        )


CPP_PROGRAM_TRACE_SCHEMA = 'flagmega.cpp-program-trace/v1'


TRITON_TRACE_SCHEMAS = frozenset({TRITON_TRACE_SCHEMA, CENSUS_SCHEMA})

LAYER_ARGUMENT = '_flagmega_trace_layer_id'

CENSUS_LAYER_ARGUMENT = '_flagmega_census_layer_id'
