# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Residency and compile-option checks for native quantized programs."""

from collections.abc import Mapping
from dataclasses import replace

from flagmega.abi.formats.iq4_xs_q8_1.launch_recipes import (
    OCCUPANCY_ROW_IDENTITY,
    PERSISTENT_ROW_IDENTITY,
    ROW_PROTOCOL_SM_COUNT,
    TRANSPORT_ROW_SCHEMA,
    OccupancyStagingRowLaunchRecipe,
)
from flagmega.abi.memory.residency_contracts import (
    MULTIROW_ABI,
    OCCUPANCY_PTX_OPTIONS,
    SM120_MAX_SHARED_MEMORY_BYTES,
    V2,
    V2_MIN_CTAS_PER_SM,
    V2_STATIC_SHARED_BYTES,
    four_row_v2_compile_options,
    occupancy_barrier_abi,
)
from flagmega.errors import ArtifactError
from flagmega.ir.schemas.decode_geometry import entry_token_dimension
from flagmega.ir.types.dim_expr import DimConst


def four_row_calls(ir_module):

    return {call["call"] for call in ir_module.metadata.get("codegen_package_plan", {}).get("calls", ())
            if call.get("variant") == V2}


def residency_contract(module, spec, target, grid, contract, v2_calls):
    declared_occupancy = spec.get("compile_options", {})
    if v2_calls.intersection(spec.get('calls', ())):
        params = four_row_v2_compile_options()
        if (target != 'nvidia-sm120' or contract.requires_grid_wide_sync
                or tuple(grid) != (5120, 1, 1)
                or any(declared_occupancy.get(key) != params[key]
                       for key in ('num_warps', 'num_ctas', 'maxnreg', 'ptx_options'))):
            raise ArtifactError('Invalid four-row v2 residency contract.')
        # The cubin owns the inline PTX allocation, which is absent from
        # Triton's shared-memory metadata. Budget it before prepare.
        contract = replace(contract, resident_blocks_per_sm=V2_MIN_CTAS_PER_SM,
                           shared_memory_capacity_bytes=SM120_MAX_SHARED_MEMORY_BYTES)
        if contract.shared_memory_capacity_bytes < V2_STATIC_SHARED_BYTES * V2_MIN_CTAS_PER_SM:
            raise ArtifactError('Four-row v2 static shared memory exceeds SM capacity.')
    if declared_occupancy.get("ptx_options") == "--minnctapersm=6":
        recipe = spec.get("launch_recipe", {})
        native_four_rows = (
            declared_occupancy.get("consumer_barrier_abi") == "H003ConsumerPartial-f32-4x4x32/native-four-rows/v1"
        )
        if native_four_rows:
            if (target != 'nvidia-sm120' or declared_occupancy.get('num_warps') != 4
                    or declared_occupancy.get('num_ctas') != 1
                    or declared_occupancy.get('maxnreg') != 80
                    or entry_token_dimension(module) != DimConst(4)
                    or recipe.get('schema') != 'flagmega.independent-linear-tiles/v1'
                    or recipe.get('tile_size') != 2
                    or recipe.get('work_size') not in (5120, 6144, 10240, 248320)):
                raise ArtifactError('Invalid native four-row residency contract.')
            contract = replace(contract, resident_blocks_per_sm=6,
                               registers_per_thread_limit=80)
        elif (target != "nvidia-sm120"
            or declared_occupancy.get("consumer_barrier_abi") not in (
                'H003ConsumerPartial-f32-3x32/bar3-count128/v4-compact-padding',
                'H003ConsumerPartial-f32-3x32/bar3-count128/v5-producer64-padding2',
                'H003ConsumerPartial-f32-3x32/bar3-count128/v6-dual-independent',
                'H003ConsumerPartial-f32-3x32/bar5-count128/v7-named-transport160',
            )
            or declared_occupancy.get("num_warps") != 4
            or declared_occupancy.get("num_ctas") != 1
            or recipe.get("schema") != TRANSPORT_ROW_SCHEMA
            or recipe.get("ctas_per_sm")
            != (recipe.get("max_ctas", 0) + ROW_PROTOCOL_SM_COUNT - 1) // ROW_PROTOCOL_SM_COUNT
            or recipe.get("max_ctas") not in (216,432,864,1728,3456,8640,17408)
            or recipe.get("capacity") not in (1, 2)):
            raise ArtifactError("Invalid compact six-CTA residency contract.")
        if not native_four_rows:
            contract = replace(contract, resident_blocks_per_sm=6,
                               registers_per_thread_limit=40,
                               shared_memory_capacity_bytes=SM120_MAX_SHARED_MEMORY_BYTES)
    return contract


def register_limit(spec, contract):
    # R27: v26-global-pf2 transport kernel is warp-specialized (total-num-warps=8,
    # num-warps=4). With the tle.static_shared single-CTA relaxation, it compiles
    # without register limiting and uses 255 registers.  Raise the contract limit
    # to match; the per-SM occupancy arithmetic uses the actual warp count (4).
    _co = spec.get('compile_options')
    if (isinstance(_co, Mapping) and
            _co.get('consumer_barrier_abi') == \
            'H003ConsumerPartial-f32-3x32/bar3-count128/v26-global-pf2'):
        contract = replace(contract, registers_per_thread_limit=256)
    return contract


def apply_program_compile_options(module, spec, target, options):
    if 'compile_options' in spec:
        declared = spec['compile_options']
        allowed = {'num_warps', 'num_ctas', 'num_stages', 'maxnreg',
                   'enable_fp_fusion', 'enable_static_shared', 'ptx_options'}
        if isinstance(declared, Mapping) and declared.get('cross_layer_registers') is True:
            allowed.add('cross_layer_registers')
        if isinstance(declared, Mapping) and 'consumer_barrier_abi' in declared:
            recipe = spec.get('launch_recipe', {})
            multirow_abi = (declared['consumer_barrier_abi'] == MULTIROW_ABI
                and recipe.get('identity') == PERSISTENT_ROW_IDENTITY
                and type(recipe.get('token_rows')) is int and recipe['token_rows'] > 1)
            native_four_rows = (
                declared["consumer_barrier_abi"] == "H003ConsumerPartial-f32-4x4x32/native-four-rows/v1"
                and declared.get("ptx_options") == "--minnctapersm=6"
            )
            if native_four_rows:
                options['ptx_options'] = '--minnctapersm=6'
            occupancy_staging = recipe.get('identity') == OCCUPANCY_ROW_IDENTITY
            dynamic_occupancy = False
            if occupancy_staging:
                occupancy_recipe = OccupancyStagingRowLaunchRecipe.from_data(recipe)
                dynamic_occupancy = occupancy_recipe.explicit_split
                expected_barrier_abi = occupancy_barrier_abi(
                    occupancy_recipe.cta_warps, explicit_split=dynamic_occupancy,
                )
                compile_warps = occupancy_recipe.compile_warps
                if (target != 'nvidia-sm120' or declared['consumer_barrier_abi'] != expected_barrier_abi
                        or declared.get('maxnreg') != occupancy_recipe.register_budget
                        or declared.get('num_stages') != occupancy_recipe.capacity
                        or declared.get('num_warps') != compile_warps
                        or declared.get('ptx_options') != OCCUPANCY_PTX_OPTIONS
                        or tuple(spec.get('grid', ())) != (occupancy_recipe.max_ctas, 1, 1)
                        or getattr(entry_token_dimension(module), 'maximum', None) != occupancy_recipe.token_rows):
                    raise ArtifactError('Occupancy staging compile/launch recipe mismatch.')
                options['ptx_options'] = OCCUPANCY_PTX_OPTIONS
            if ((declared['consumer_barrier_abi'] not in (
                'H003ConsumerPartial-f32-3x32/bar5-count128/v2',
                'H003ConsumerPartial-f32-3x32/bar3-count128/v9-continuous-stream',
                'H003ConsumerPartial-f32-3x32/bar3-count128/v26-global-pf2',
                'H003ConsumerPartial-f32-3x32/bar3-count128/v10-bounded-prefetch',
                'H003ConsumerPartial-f32-3x32/bar3-count128/v11-bounded-continuous',
                'H003ConsumerPartial-f32-3x32/bar3-count128/v13-q8-work-queue',
                'H003ConsumerPartial-f32-3x32/bar3-count128/v8-padding-prefetch',
                'H003ConsumerPartial-f32-3x32/bar3-count128/v4-compact-padding',
                'H003ConsumerPartial-f32-3x32/bar3-count128/v5-producer64-padding2',
                'H003ConsumerPartial-f32-3x32/bar3-count128/v6-dual-independent',
                'H003ConsumerPartial-f32-3x32/bar5-count128/v7-named-transport160',
                'H003ConsumerPartial-f32-3x32/bar5-count128/v3-persistent-recycle',
            ) and not multirow_abi and not occupancy_staging and not native_four_rows)
                or declared.get('enable_static_shared') is not (not dynamic_occupancy)
                or (declared.get('num_warps') != 4 and not occupancy_staging) or declared.get('num_ctas') != 1):
                raise ArtifactError('Invalid consumer barrier ABI declaration.')
            allowed.add('consumer_barrier_abi')
        simple_options = (
            isinstance(declared, Mapping) and bool(declared)
            and declared.keys() <= {"num_stages", "enable_fp_fusion"}
            and type(declared.get("num_stages", 1)) is int and declared.get("num_stages", 1) >= 1
            and type(declared.get("enable_fp_fusion", True)) is bool
        )
        if not isinstance(declared, Mapping) or (set(declared) != allowed and not simple_options):
            raise ArtifactError('Invalid checked program compile options.')
        for key, value in declared.items():
            overrides_ptx = (
                key == "ptx_options"
                and declared.get("consumer_barrier_abi") == "H003ConsumerPartial-f32-3x32/bar3-count128/v26-global-pf2"
            )
            if (key in options and (type(options[key]) is not type(value) or options[key] != value)
                    and not overrides_ptx):
                raise ArtifactError(f"Program compile option conflicts with normal prepare: {key}.")
            options[key] = value


def verify_prepared_residency(spec, instance):
    declared_occupancy = spec.get("compile_options", {})
    if spec.get('launch_recipe', {}).get('identity') == OCCUPANCY_ROW_IDENTITY:
        metadata = instance.compiled_kernel.metadata
        if metadata.ptxas_spill_store_bytes or metadata.ptxas_spill_load_bytes:
            raise ArtifactError('Occupancy staging requires zero ptxas spill bytes.')
        from flagmega.runtime.hal.nvidia.function_config import configure_joint_shared_carveout
        instance.compiled_kernel._init_handles()
        configure_joint_shared_carveout((instance,), 102400, 102400)
    if declared_occupancy.get("consumer_barrier_abi") == "H003ConsumerPartial-f32-3x32/bar3-count128/v26-global-pf2":
        from flagmega.runtime.hal.nvidia.function_config import configure_joint_shared_carveout
        instance.compiled_kernel._init_handles()
        configure_joint_shared_carveout((instance,),32768,102400)


def needs_trace_workspace(codegen):
    return codegen.get("no_shared_trace") is True and any(
        spec.get("compile_options", {}).get("consumer_barrier_abi")
        == "H003ConsumerPartial-f32-3x32/bar3-count128/v26-global-pf2"
        for spec in codegen.get("kernels", ())
    )
