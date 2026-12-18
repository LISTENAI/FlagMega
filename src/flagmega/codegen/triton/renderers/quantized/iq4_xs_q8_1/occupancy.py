# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit occupancy sweep for GLU byte staging.

Eight physical warps keep the producer/consumer ring and use counted
mbarriers for partial recycling. Smaller CTAs use an asynchronous CTA ring.
An explicit warp split uses a single ring of multi-column K slices. All
variants preserve the four logical partials and their reduction order.
"""
from dataclasses import replace

from flagmega.abi.formats.iq4_xs_q8_1.launch_recipes import ROW_PROTOCOL_SM_COUNT, OccupancyStagingRowLaunchRecipe
from flagmega.abi.memory.residency_contracts import OCCUPANCY_PTX_OPTIONS as PTX_OPTIONS
from flagmega.abi.memory.residency_contracts import occupancy_barrier_abi as barrier_abi
from flagmega.codegen.triton.descriptors.tensor_descriptor_planner import packed_affine_tensor_map_table_request
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import pipeline as pipeline
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import projection as accepted
from flagmega.errors import CodegenError, IRSchemaError
from flagmega.ir import tensor_type
from flagmega.ir.tir import TIRSharedWorkspaceDescriptor, TIRTransferPipelineChannel, TIRTransferPipelineContract

VARIANT = 'r047_glu_occupancy_v1'
SCHEMA = 'flagmega.iq4-q8-full-column-staging/r047-v1'
N, K, ROW_BYTES, CARRIER_VECTORS = 17408, 5120, 2720, 176
CONFIGURATIONS = tuple(('cp_async', warps, stages, registers, grid)
                       for warps in (2, 4, 8)
                       for stages in (2, 3, 4)
                       for registers in (32, 40, 48, 56)
                       for grid in (288, 432, 864, 2176))
DEFAULT_CONFIG = ('cp_async', 8, 2, 40, 2176)


def checked_config(config):
    """Accept the legacy sweep, an explicit warp split, or a split with producer_transport."""
    if (not isinstance(config, (tuple, list)) or len(config) not in (5, 7, 8)
            or type(config[0]) is not str or any(type(value) is not int for value in config[1:7])
            or len(config) == 8 and config[7] not in ('cp_async', 'tma')):
        raise CodegenError('unqualified R047 staging configuration')
    config = tuple(config)
    if len(config) == 5:
        if config not in CONFIGURATIONS:
            raise CodegenError('unqualified R047 staging configuration')
    else:
        _recipe(4 if len(config) == 8 else 2, config)
    return config


def _recipe(rows, config):
    transport, warps, stages, registers, grid, *split = config
    tile = 16 if len(split) == 3 else split[0] if split else 1
    ctas_per_sm = (grid + ROW_PROTOCOL_SM_COUNT - 1) // ROW_PROTOCOL_SM_COUNT
    try:
        return OccupancyStagingRowLaunchRecipe(
            N, tile, "persistent", grid, ctas_per_sm,
            stages, transport, registers, rows, warps, *split,
        )
    except IRSchemaError as error:
        raise CodegenError(str(error)) from error


def recipe(rows=2, qualification='glu', config=DEFAULT_CONFIG):
    if qualification != 'glu':
        raise CodegenError('R047 qualifies only GLU')
    return _recipe(rows, checked_config(config))


def parameters(family, rows=2, config=DEFAULT_CONFIG):
    if family != 'iq4_q8_glu':
        raise CodegenError('R047 qualifies only GLU')
    launch = recipe(rows, config=config)
    result = {**pipeline.parameters(family), 'num_stages': launch.capacity,
            'maxnreg': launch.register_budget, 'producer_registers': 32,
            'num_warps': launch.compile_warps, 'threads': launch.compile_warps * 32,
            'consumer_barrier_abi': barrier_abi(launch.cta_warps, explicit_split=launch.explicit_split),
            'ptx_options': PTX_OPTIONS,
            'transfer_schema': SCHEMA, 'transfer_block_shape': [1, 128, 16],
            'transfer_k256_blocks': 20, 'no_shared_staging': False,
            'transport_kind': launch.transport_kind, 'packet_mode': 'cached_tables',
            'staging_config': list(config), 'token_rows': rows,
            'persistent_row_protocol': launch.to_data()}
    if launch.explicit_split:
        result.update(consumer_warps=launch.consumer_warps, producer_warps=launch.producer_warps,
                      enable_static_shared=False, dynamic_shared_bytes=launch.ring_bytes,
                      transfer_block_shape=[launch.stage_columns, 32, 16], transfer_k256_blocks=4)
    if launch.column_banked:
        result.update(threads=32 * launch.cta_warps, bank_count=launch.producer_warps,
                      transfer_block_shape=[launch.bank_columns, 32, 16])
    if launch.producer_transport is not None:
        result['producer_transport'] = launch.producer_transport
    return result


def implementations(rows=2, config=DEFAULT_CONFIG):
    launch = recipe(rows, config=config)
    stages = launch.capacity
    use_transfer_pipeline = launch.cta_warps == 8 and not launch.explicit_split
    base = next(i for i in pipeline.implementations() if i.family == "iq4_q8_glu")
    spaces = tuple(
        TIRSharedWorkspaceDescriptor(
            bank + "_s" + str(tile), tensor_type("uint8", (stages, 1, size, 16)), 128, matrix_compatible=True
        )
        for bank in ("gate", "up")
        for tile, size in enumerate((128, 32, 8, 8))
    )
    channels = tuple(
        TIRTransferPipelineChannel(bank, (argument,), tuple(range(4 * i, 4 * i + 4)), 16)
        for i, (bank, argument) in enumerate((("gate", 1), ("up", 3)))
    )
    return (
        replace(
            base,
            id="tir.iq4_q8_glu." + VARIANT,
            variant=VARIANT,
            parameters=parameters(base.family, rows, config),
            requires=("warp_specialize",) if use_transfer_pipeline or launch.explicit_split else (),
            facts={
                **base.facts,
                "host_tensor_descriptor": launch.producer_transport == "tma",
                **({"transfer_pipeline": False} if launch.explicit_split else {}),
            },
            shared_workspaces=spaces if use_transfer_pipeline else (),
            transfer_pipeline=TIRTransferPipelineContract(channels, capacity=stages) if use_transfer_pipeline else None,
            contract={**base.contract, "mapping_identity": VARIANT, "row_epoch_recipe": launch.to_data()},
        ),
    )


def split_context(launch):
    """Describe the compiler partitions that make up the logical consumer cohort."""
    extra = launch.consumer_warps - launch.compile_warps
    # The backend may shrink worker partitions to a single warp. A one-warp
    # worker keeps both its column assignment and the pipeline reader count.
    groups = (launch.compile_warps,) + (1,) * extra
    context = {'consumer_partitions': groups, 'consumer_warps': launch.consumer_warps,
               'producer_warps': launch.producer_warps, 'producer_registers': 32,
               'consumer_registers': launch.register_budget, 'stage_columns': launch.stage_columns}
    if launch.producer_transport is not None:
        # The default partition has four warps. At eight consumers each warp
        # owns the same local column in two banks; at sixteen it owns one.
        if launch.consumer_warps == 8:
            partitions = [(4, 0, (0, 1)), *((1, row, (2, 3)) for row in range(4))]
        else:
            partitions = [(4, 0, (0,)), *((1, row, (bank,))
                                          for bank in range(1, 4) for row in range(4))]
        release_warps = tuple(sum(width for width, _, banks in partitions if bank in banks)
                              for bank in range(4))
        context.update(producer_transport=launch.producer_transport, column_owners=partitions,
                       consumer_partitions=tuple(width for width, _, _ in partitions),
                       bank_release_warps=release_warps, bank_count=4, bank_columns=4)
    elif launch.column_banked:
        readers_by_bank = []
        groups = []
        first = 0
        columns = launch.consumer_warps
        for bank in range(launch.producer_warps):
            # A full bank can use a four-warp partition. Keep partial banks
            # in one-warp partitions, which the backend cannot shrink.
            preferred = max(launch.compile_warps, launch.columns_per_bank) if bank == 0 else launch.columns_per_bank
            remaining_banks = launch.producer_warps - bank - 1
            size = min(preferred, columns - remaining_banks)
            end = first + size
            readers = []
            while first < end:
                warps = 4 if end - first >= 4 else 1
                readers.append((len(groups), first, warps))
                groups.append(warps)
                first += warps
            readers_by_bank.append(readers)
            columns -= size
        context.update(consumer_partitions=tuple(groups), bank_count=launch.producer_warps,
                       bank_columns=launch.bank_columns, columns_per_bank=launch.columns_per_bank,
                       readers_by_bank=readers_by_bank)
    return context


def fixed_column_tensor_map(gate_source, up_source):
    # Each disjoint projection needs a head (512 B) and a tail (32 B) box.
    # All four producers use those same maps at different column coordinates.
    return packed_affine_tensor_map_table_request(
        parameter='weight_maps', dtype='uint8',
        views=tuple((source, 0, (N, ROW_BYTES // 16, 16), (ROW_BYTES, 16, 1),
                     (4, vectors, 16))
                    for source in (gate_source, up_source) for vectors in (32, 2)))


def validate_raw(raw):
    if raw['variant'] != VARIANT or raw['family'] != 'iq4_q8_glu':
        raise CodegenError('wrong R047 staging subject')
    if (raw['semantic_attrs']['logical_n'], raw['semantic_attrs']['logical_k']) != (N, K):
        raise CodegenError('wrong R047 staging shape')
    rows = accepted._shape(accepted._bindings(raw, 'inputs', 'q8')[0]['abi'], 'logical_shape')[0]
    config = checked_config(raw['parameters'].get('staging_config', ()))
    launch = recipe(rows, config=config)
    if (('consumer_warps' in raw['parameters']) != launch.explicit_split
            or launch.explicit_split and any(type(raw['parameters'].get(key)) is not int
                                            for key in ('consumer_warps', 'producer_warps'))):
        raise CodegenError('R047 requires both explicit warp counts with the split configuration')
    if raw['parameters'].get('producer_transport') != launch.producer_transport:
        raise CodegenError('R047 staging parameter mismatch producer_transport')
    if launch.explicit_split:
        params = raw['parameters']
        consumers, producers = params['consumer_warps'], params['producer_warps']
        if not 1 <= producers <= 4 or consumers + producers != launch.cta_warps or launch.cta_warps > 20:
            raise CodegenError('R047 invalid consumer/producer warp split')
        if launch.column_banked and (type(params.get('bank_count')) is not int
                                     or params['bank_count'] != producers):
            raise CodegenError('R047 requires one column bank per producer')
    for key, value in parameters(raw['family'], rows, config).items():
        if accepted._canonical(raw['parameters'].get(key)) != accepted._canonical(value):
            raise CodegenError('R047 staging parameter mismatch ' + key)
    if accepted._canonical(raw['parameters'].get('task_mapping')) != accepted._canonical(launch.to_data()):
        raise CodegenError('R047 staging task mapping mismatch')
    accepted.validate_raw({**raw, 'variant': accepted.VARIANT,
                          'parameters': accepted.implementation_parameters(raw['family'])})
    for name in ('gate_weight', 'up_weight'):
        accepted._abi(accepted._bindings(raw, 'inputs', name)[0], dtype='uint8',
                      shape=(N, ROW_BYTES), alignment=16)
    if launch.cta_warps == 8 and not launch.explicit_split:
        pipeline.validate_transfer_contract(raw, implementations(rows, config)[0])
    elif raw.get('transfer_pipeline') is not None or raw.get('shared_workspaces'):
        raise CodegenError('R047 owns its CTA ring in the native template')


def materialize(raw):
    validate_raw(raw)
    params = raw['parameters']
    launch = recipe(params['token_rows'], config=params['staging_config'])
    transport, warps, stages, registers, grid = (launch.transport_kind, launch.cta_warps, launch.capacity,
                                                launch.register_budget, launch.max_ctas)
    use_transfer_pipeline = warps == 8 and not launch.explicit_split
    result = accepted.materialize(
        {**raw, "variant": accepted.VARIANT, "parameters": accepted.implementation_parameters(raw["family"])}
    )
    result = {
        **result,
        "schema": SCHEMA,
        "jit_module": "",
        "jit_entry": "",
        "grid": [grid, 1, 1],
        "program_kind": "persistent",
        "compile_options": {
            **result["compile_options"],
            "maxnreg": registers,
            "num_stages": stages,
            "num_warps": launch.compile_warps,
            "enable_static_shared": params["enable_static_shared"],
            "ptx_options": PTX_OPTIONS,
            "consumer_barrier_abi": params["consumer_barrier_abi"],
        },
        "pipeline_contract": dict(raw["transfer_pipeline"]) if use_transfer_pipeline else None,
        "shared_workspaces": tuple(raw["shared_workspaces"]),
        "num_stages": stages,
        "cta_warps": warps,
        "consumer_warps": 4 if warps == 8 else warps,
        "producer_warps": 1 if warps == 8 else 0,
        "producer_registers": 32,
        "host_tensor_descriptor_requests": (),
        "transport_descriptors": (),
        "staging_execution": "warp_specialized" if warps == 8 else "cta_ring",
        "transport_n": N,
        "transport_k": K,
        "transport_mode": 1,
        "transport_kind": transport,
        "no_shared_staging": False,
        "persistent_row_recipe": launch.to_data(),
        "transport_grid_cap": grid,
        "pipeline_commits_per_invocation": 0,
        "pipeline_epoch_contract": {
            "schema": SCHEMA,
            "weight_staging": True,
            "payload_bytes_per_bank": ROW_BYTES,
            "carrier_bytes_per_bank": CARRIER_VECTORS * 16,
            "stages": stages,
            "epoch": "row_iteration",
            "commits_per_output_column": 2,
            "release": "both K steps and all token accumulations complete",
            "completion": "cp.async commit/wait then pipe mbarrier"
            if warps == 8
            else "cp.async wait_group 2*(S-1), CTA consume/recycle barriers",
            "partial_recycle": "count128 mbarrier phases 0/1" if warps == 8 else "physical CTA-count named barrier",
        },
    }
    if launch.explicit_split:
        result.update(split_context(launch), staging_execution='warp_specialized',
                      logical_static_shared_bytes=0, dynamic_shared_bytes=launch.ring_bytes,
                      pipeline_epoch_contract={'schema': SCHEMA, 'weight_staging': True, 'stages': stages,
                          'epoch': 'four_k256_blocks_per_column_tile', 'commits_per_tile': K // 1024,
                          'stage_bytes': launch.to_data()['stage_bytes'],
                          'release': 'all named reader partitions release the stage',
                          'completion': 'cp.async commit/wait then producer arrivals at the ready mbarrier'})
        if launch.producer_transport == 'tma':
            gate, up = (accepted._bindings(raw, 'inputs', formal)[0]['runtime_argument']
                        for formal in ('gate_weight', 'up_weight'))
            tensor_map = fixed_column_tensor_map(gate, up)
            result.update(producer_tensor_map=tensor_map, host_tensor_descriptor_requests=(tensor_map,))
            result['pipeline_epoch_contract']['completion'] = 'TMA transaction completion on each bank fill barrier'
    return result
