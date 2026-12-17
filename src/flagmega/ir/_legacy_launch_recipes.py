# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility recipes for existing checkpoints and renderers."""
from dataclasses import dataclass

from flagmega.errors import IRSchemaError
from flagmega.ir.execution_mesh import KernelProgramKind
from flagmega.ir.launch_recipe import TaskLaunchRecipe

PERSISTENT_ROW_SCHEMA = 'flagmega.r006-glu-persistent-row/v1'

# Sealed single-CTA GDN launches from before channel tiling was introduced.
UNTILED_GDN_NUMERICAL_CONTRACTS = frozenset({"qwen4-modelopt-nvfp4-decode"})

# Explicit shape/mode and launch qualifications. The GLU entry preserves R038.
# Entries are (family, N, K, MODE, max_ctas, ctas_per_sm).
STATIC_PREFETCH_QUALIFICATIONS = {
    'glu': ('iq4_q8_glu', 17408, 5120, 1, 2176, 61),
    'mlp_down': ('iq4_q8_projection', 5120, 17408, 0, 1280, 36),
    'out_proj': ('iq4_q8_projection', 5120, 6144, 0, 1280, 36),
    'in_proj_qkv': ('iq4_q8_projection', 10240, 5120, 0, 1280, 36),
    'in_proj_z': ('iq4_q8_projection', 6144, 5120, 0, 768, 22),
    'interleaved_q': ('iq4_q8_interleaved', 12288, 5120, 2, 1536, 43),
    'logits': ('iq4_q8_projection', 248320, 5120, 0, 15520, 432),
    'packed_kv': ('iq4_q8_projection', 1024, 5120, 0, 128, 4),
}


@dataclass(frozen=True)
class StaticGlobalPrefetchLaunchRecipe(TaskLaunchRecipe):
    token_rows: int = 5
    qualification: str = 'glu'

    def __post_init__(self):
        super().__post_init__()
        qualified = STATIC_PREFETCH_QUALIFICATIONS.get(self.qualification)
        if (qualified is None or type(self.token_rows) is not int or not 2 <= self.token_rows <= 5
                or (self.work_size, self.tile_size, self.max_ctas, self.ctas_per_sm)
                != (qualified[1], 1, qualified[4], qualified[5])
                or self.program_kind is not KernelProgramKind.PERSISTENT):
            raise IRSchemaError('Static prefetch requires 2..5 tokens and a per-family qualified mapping.')

    def to_data(self):
        data = {**super().to_data(), 'schema': 'flagmega.r038-global-prefetch-row/v1',
                'identity': 'r038_glu_global_prefetch_v1', 'token_rows': self.token_rows,
                'row_mapping': 'pid + row_iteration * grid', 'prefetch_issue_window': 2,
                'weight_staging': False, 'k_steps_per_output_column': (STATIC_PREFETCH_QUALIFICATIONS[self.qualification][2] // 256 + 15) // 16,
                'token_mapping': 'all token rows reuse each decoded weight packet',
                'partial_recycle': 'all token partial reads -> count128 barrier -> next column'}
        if self.qualification != 'glu':
            data['qualification'] = self.qualification
        return data

    @classmethod
    def from_data(cls, data):
        qualification = data.get('qualification', 'glu')
        qualified = STATIC_PREFETCH_QUALIFICATIONS.get(qualification)
        if qualified is None:
            raise IRSchemaError('Unknown static prefetch family qualification.')
        expected = cls(qualified[1], 1, 'persistent', qualified[4], qualified[5], data.get('token_rows'), qualification)
        if dict(data) != expected.to_data():
            raise IRSchemaError('Invalid R038 global-prefetch launch recipe.')
        return expected

PERSISTENT_ROW_PROTOCOL = {'row_mapping': 'pid + row_iteration * grid',
    'epoch_mapping': '2 * row_iteration + it', 'k_steps_per_row': 2,
    'slot_capacity': 2, 'close_mapping': '2 * cdiv(work_size - pid, grid)',
    'partial_recycle': 'all consumer partial_read -> bar5,count128 -> next row partial_store'}

@dataclass(frozen=True)
class PersistentRowLaunchRecipe(TaskLaunchRecipe):
    token_rows: int = 1

    def __post_init__(self):
        super().__post_init__()
        if type(self.token_rows) is not int or self.token_rows <= 0:
            raise IRSchemaError('Persistent token_rows must be a positive static integer.')
        if (self.work_size not in (17408,5120) or self.tile_size != 1
            or self.program_kind is not KernelProgramKind.PERSISTENT
            or (self.token_rows == 1 and (self.max_ctas != 36 or self.ctas_per_sm != 1))
            or (self.token_rows > 1 and (self.max_ctas != 72 or self.ctas_per_sm != 2))):
            raise IRSchemaError('r006 persistent fixes one output column per task, with cap36/one CTA per SM for ROWS=1 and cap72/two CTAs per SM for ROWS>1.')
    def to_data(self):
        data = {**super().to_data(), 'schema': PERSISTENT_ROW_SCHEMA,
                'identity': 'r006_glu_persistent_v1', **PERSISTENT_ROW_PROTOCOL}
        if self.token_rows > 1:
            data.update(token_rows=self.token_rows,
                        token_mapping='all token rows reuse each decoded weight packet',
                        epoch_mapping='row_iteration', k_steps_per_row=2,
                        commits_per_output_column=1,
                        close_mapping='cdiv(work_size - pid, grid)',
                        queue_payload='column index after bounded L2 prefetch issue',
                        partial_recycle='all token partial reads -> count128 barrier -> next column partial stores')
        return data
    @classmethod
    def from_data(cls, data):
        rows = data.get('token_rows', 1)
        expected = cls(17408, 1, 'persistent', 36 if rows == 1 else 72, 1 if rows == 1 else 2, rows)
        if dict(data) != expected.to_data():
            raise IRSchemaError('Invalid r006 persistent row/epoch/recycle recipe.')
        return expected


@dataclass(frozen=True)
class TransportRowLaunchRecipe(TaskLaunchRecipe):
    capacity: int = 2
    whole_row: bool = False
    def __post_init__(self):
        super().__post_init__()
        if (self.work_size,self.tile_size) not in ((17408,1),(5120,1)) or self.max_ctas not in (544,272,136,68,36,72,108,144,180,216,252,288,324,432,864,1728,2176,3456,4352,8640,8704,17408) or self.ctas_per_sm != (self.max_ctas+35)//36 or self.program_kind is not KernelProgramKind.PERSISTENT:
            raise IRSchemaError('transport requires N17408 row1 and a declared grid')
        if self.capacity not in (1,2,3,4,8,16,17) or type(self.whole_row) is not bool:
            raise IRSchemaError('transport fix capacity/layout mismatch')
    def to_data(self):
        return {**super().to_data(),'schema':'flagmega.r006-glu-transport-row/v1','capacity':self.capacity,'whole_row':self.whole_row}
    @classmethod
    def from_data(cls,data):
        value=cls(data['work_size'],data['tile_size'],data['program_kind'],data['max_ctas'],data['ctas_per_sm'],data['capacity'],data['whole_row'])
        if dict(data)!=value.to_data():raise IRSchemaError('transport mapping keys')
        return value


@dataclass(frozen=True)
class OccupancyStagingRowLaunchRecipe(TaskLaunchRecipe):
    capacity: int = 2
    transport_kind: str = 'cp_async'
    register_budget: int = 56
    token_rows: int = 2
    cta_warps: int = 8
    consumer_warps: int | None = None
    producer_warps: int | None = None
    producer_transport: str | None = None

    @property
    def explicit_split(self):
        return self.consumer_warps is not None or self.producer_warps is not None

    @property
    def compile_warps(self):
        if self.column_banked:
            # NVIDIA warp specialization requires a four-warp default partition.
            return 4
        if self.explicit_split:
            return 8 if self.consumer_warps >= 8 else 4
        return 4 if self.cta_warps == 8 else self.cta_warps

    @property
    def stage_columns(self):
        if self.producer_transport is not None:
            return 16
        return 1 << (self.consumer_warps - 1).bit_length() if self.explicit_split else 1

    @property
    def column_banked(self):
        return self.explicit_split and self.producer_warps > 2

    @property
    def columns_per_bank(self):
        if self.producer_transport is not None:
            return 4
        return (self.consumer_warps + self.producer_warps - 1) // self.producer_warps

    @property
    def bank_columns(self):
        return max(self.compile_warps, 1 << (self.columns_per_bank - 1).bit_length())

    @property
    def ring_bytes(self):
        if self.column_banked:
            return self.capacity * self.producer_warps * (1088 * self.bank_columns + 16)
        # Four 136-byte blocks in each bank, plus two 8-byte barriers per bank.
        # TLE allocates the close tags and warp-specialization scratch separately.
        return self.capacity * (1088 * self.stage_columns + 32) if self.explicit_split else 0

    def __post_init__(self):
        super().__post_init__()
        if (self.work_size != 17408
                or self.program_kind is not KernelProgramKind.PERSISTENT
                or type(self.capacity) is not int or self.capacity not in (2, 3, 4)
                or self.transport_kind != 'cp_async'
                or type(self.register_budget) is not int
                or type(self.cta_warps) is not int
                or type(self.token_rows) is not int):
            raise IRSchemaError('R047 requires its exact shape, physical CTA, ring and register recipe')
        if self.producer_transport is not None and (
                self.producer_transport not in ('cp_async', 'tma')
                or self.producer_warps != 4 or self.consumer_warps not in (8, 16)
                or self.token_rows != 4 or self.capacity != 2):
            raise IRSchemaError('R047 producer transport requires a four-row, four-bank, two-stage split')
        if self.explicit_split:
            if (type(self.consumer_warps) is not int or type(self.producer_warps) is not int
                    or not 1 <= self.producer_warps <= 4
                    or not 1 <= self.consumer_warps <= 16
                    or (self.column_banked and self.consumer_warps < 4 + self.producer_warps - 1)
                    or self.cta_warps not in range(8, 21, 4)
                    or self.consumer_warps + self.producer_warps != self.cta_warps
                    or (self.tile_size, self.max_ctas, self.ctas_per_sm) != (16 if self.producer_transport is not None else self.consumer_warps, 36, 1)
                    or self.token_rows not in (2, 4)
                    or not 32 <= self.register_budget <= 65536 // (32 * self.cta_warps)
                    or (not self.column_banked and self.register_budget % 8 != 0)
                    or self.ring_bytes > 99 * 1024):
                raise IRSchemaError('R047 explicit warp split exceeds its launch or resource contract')
        elif (self.tile_size != 1 or self.max_ctas not in (288, 432, 864, 2176)
              or self.ctas_per_sm != (self.max_ctas + 35) // 36
              or self.register_budget not in (32, 40, 48, 56)
              or self.cta_warps not in (2, 4, 8) or self.token_rows != 2):
            raise IRSchemaError('R047 requires its exact shape, physical CTA, ring and register recipe')

    def to_data(self):
        data = {**super().to_data(), 'schema': 'flagmega.r047-glu-occupancy-row/v1',
                'identity': 'r047_glu_occupancy_v1', 'capacity': self.capacity,
                'transport_kind': self.transport_kind, 'register_budget': self.register_budget,
                'token_rows': self.token_rows, 'cta_warps': self.cta_warps,
                'consumer_warps': 4 if self.cta_warps == 8 else self.cta_warps,
                'preferred_shared_carveout_percent': 100,
                'partial_sync': 'mbarrier-count128' if self.cta_warps == 8 else 'named-physical-CTA-count',
                'payload_bytes_per_bank': 2720,
                'stage_bytes': 5632, 'weight_staging': True}
        if self.explicit_split:
            data.update(consumer_warps=self.consumer_warps, producer_warps=self.producer_warps,
                        partial_sync='mbarrier-ready-and-recycle', payload_bytes_per_bank=544 * self.consumer_warps,
                        stage_bytes=1088 * self.stage_columns)
        if self.column_banked:
            data.update(bank_count=self.producer_warps,
                        payload_bytes_per_bank=1088 * max(self.compile_warps, self.columns_per_bank),
                        stage_bytes=1088 * self.bank_columns * self.producer_warps)
        if self.producer_transport is not None:
            data['producer_transport'] = self.producer_transport
        return data

    @classmethod
    def from_data(cls, data):
        value = cls(data['work_size'], data['tile_size'], data['program_kind'],
                    data['max_ctas'], data['ctas_per_sm'], data['capacity'],
                    data['transport_kind'], data['register_budget'], data['token_rows'], data['cta_warps'],
                    data.get('consumer_warps') if 'producer_warps' in data else None,
                    data.get('producer_warps'), data.get('producer_transport'))
        if dict(data) != value.to_data():
            raise IRSchemaError('R047 mapping keys or payload mismatch')
        return value


LEGACY_LAUNCH_RECIPES = {
    'flagmega.r047-glu-occupancy-row/v1': OccupancyStagingRowLaunchRecipe,
    'flagmega.r038-global-prefetch-row/v1': StaticGlobalPrefetchLaunchRecipe,
    'flagmega.r006-glu-transport-row/v1': TransportRowLaunchRecipe,
    PERSISTENT_ROW_SCHEMA: PersistentRowLaunchRecipe,
}


# Compatibility source paths that still carry experiment identifiers.
LEGACY_EXPERIMENT_SOURCE_PATHS = frozenset({
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_glu/_r047_accumulate_pair.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_glu/_r047_fixed_columns.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_glu/_r047_multiwarp.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_glu/q8_r003_v2.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_glu/q8_r006_consumer_barrier_v3.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_glu/r006_glu_persistent_v1.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_glu/r006_glu_transport_t1.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_glu/r006_glu_transport_t2.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_glu/r006_glu_transport_t3.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_glu/r047_glu_occupancy_v1.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_glu/r047_glu_occupancy_ws_v1.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_interleaved/q8_r003_v2.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_interleaved/q8_r006_consumer_barrier_v3.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_projection/q8_r003_v2.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_projection/q8_r006_consumer_barrier_v3.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/iq4_q8_projection/r006_glu_transport_t3.py.jinja",
    "src/flagmega/codegen/triton/kernels/quantized/q8_1_prepare/q8_r003_v2.py.jinja",
})
