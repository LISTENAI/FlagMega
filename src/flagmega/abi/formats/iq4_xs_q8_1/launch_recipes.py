# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Launch recipe wire contracts shared by IQ4/Q8 codegen and runtime."""
from dataclasses import dataclass

from flagmega.errors import IRSchemaError
from flagmega.ir.schemas.execution_mesh import KernelProgramKind
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe, register_launch_recipe_schema

PERSISTENT_ROW_SCHEMA = "flagmega.r006-glu-persistent-row/v1"
TRANSPORT_ROW_SCHEMA = "flagmega.r006-glu-transport-row/v1"
OCCUPANCY_ROW_SCHEMA = "flagmega.r047-glu-occupancy-row/v1"

def _recipe_identity(schema: str) -> str:
    return schema.removeprefix("flagmega.").removesuffix("-row/v1").replace("-", "_") + "_v1"


PERSISTENT_ROW_IDENTITY = _recipe_identity(PERSISTENT_ROW_SCHEMA)
OCCUPANCY_ROW_IDENTITY = _recipe_identity(OCCUPANCY_ROW_SCHEMA)

# This topology is fixed by the row launch protocol.
ROW_PROTOCOL_SM_COUNT = 36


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
            raise IRSchemaError(
                "Persistent rows require one output column per task, with one CTA per SM for one token "
                "or two CTAs per SM for multiple tokens."
            )
    def to_data(self):
        data = {**super().to_data(), 'schema': PERSISTENT_ROW_SCHEMA,
                'identity': PERSISTENT_ROW_IDENTITY, **PERSISTENT_ROW_PROTOCOL}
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
        expected = cls(data["work_size"], 1, 'persistent', 36 if rows == 1 else 72, 1 if rows == 1 else 2, rows)
        if dict(data) != expected.to_data():
            raise IRSchemaError('Invalid persistent row/epoch/recycle recipe.')
        return expected


@dataclass(frozen=True)
class TransportRowLaunchRecipe(TaskLaunchRecipe):
    capacity: int = 2
    whole_row: bool = False
    def __post_init__(self):
        super().__post_init__()
        grids = (
            36, 68, 72, 108, 136, 144, 180, 216, 252, 272, 288, 324,
            432, 544, 864, 1728, 2176, 3456, 4352, 8640, 8704, 17408,
        )
        if (
            (self.work_size, self.tile_size) not in ((17408, 1), (5120, 1))
            or self.max_ctas not in grids
            or self.ctas_per_sm != _row_ctas_per_sm(self.max_ctas)
            or self.program_kind is not KernelProgramKind.PERSISTENT
        ):
            raise IRSchemaError('transport requires N17408 row1 and a declared grid')
        if self.capacity not in (1,2,3,4,8,16,17) or type(self.whole_row) is not bool:
            raise IRSchemaError('transport fix capacity/layout mismatch')
    def to_data(self):
        return {**super().to_data(),'schema':TRANSPORT_ROW_SCHEMA,'capacity':self.capacity,'whole_row':self.whole_row}
    @classmethod
    def from_data(cls,data):
        value = cls(
            data["work_size"], data["tile_size"], data["program_kind"], data["max_ctas"],
            data["ctas_per_sm"], data["capacity"], data["whole_row"],
        )
        if dict(data) != value.to_data():
            raise IRSchemaError('transport mapping keys')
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
            raise IRSchemaError('Occupancy staging requires its exact shape, physical CTA, ring and register recipe')
        if self.producer_transport is not None and (
                self.producer_transport not in ('cp_async', 'tma')
                or self.producer_warps != 4 or self.consumer_warps not in (8, 16)
                or self.token_rows != 4 or self.capacity != 2):
            raise IRSchemaError('Occupancy staging producer transport requires a four-row, four-bank, two-stage split')
        if self.explicit_split:
            if (type(self.consumer_warps) is not int or type(self.producer_warps) is not int
                    or not 1 <= self.producer_warps <= 4
                    or not 1 <= self.consumer_warps <= 16
                    or (self.column_banked and self.consumer_warps < 4 + self.producer_warps - 1)
                    or self.cta_warps not in range(8, 21, 4)
                    or self.consumer_warps + self.producer_warps != self.cta_warps
                    or self.tile_size != (16 if self.producer_transport is not None else self.consumer_warps)
                    or (self.max_ctas, self.ctas_per_sm) != (ROW_PROTOCOL_SM_COUNT, 1)
                    or self.token_rows not in (2, 4)
                    or not 32 <= self.register_budget <= 65536 // (32 * self.cta_warps)
                    or (not self.column_banked and self.register_budget % 8 != 0)
                    or self.ring_bytes > 99 * 1024):
                raise IRSchemaError('Occupancy staging explicit warp split exceeds its launch or resource contract')
        elif (self.tile_size != 1 or self.max_ctas not in (288, 432, 864, 2176)
              or self.ctas_per_sm != _row_ctas_per_sm(self.max_ctas)
              or self.register_budget not in (32, 40, 48, 56)
              or self.cta_warps not in (2, 4, 8) or self.token_rows != 2):
            raise IRSchemaError('Occupancy staging requires its exact shape, physical CTA, ring and register recipe')

    def to_data(self):
        data = {**super().to_data(), 'schema': OCCUPANCY_ROW_SCHEMA,
                'identity': OCCUPANCY_ROW_IDENTITY, 'capacity': self.capacity,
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
            raise IRSchemaError('Occupancy staging mapping keys or payload mismatch')
        return value


def _row_ctas_per_sm(max_ctas: int) -> int:
    return (max_ctas + ROW_PROTOCOL_SM_COUNT - 1) // ROW_PROTOCOL_SM_COUNT


def register_iq4_q8_launch_recipes() -> None:
    register_launch_recipe_schema(PERSISTENT_ROW_SCHEMA, PersistentRowLaunchRecipe)
    register_launch_recipe_schema(TRANSPORT_ROW_SCHEMA, TransportRowLaunchRecipe)
    register_launch_recipe_schema(OCCUPANCY_ROW_SCHEMA, OccupancyStagingRowLaunchRecipe)
