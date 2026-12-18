# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Versioned residency and compilation contracts for NVIDIA Q8 programs."""

from flagmega.abi.formats.iq4_xs_q8_1.contract import MLP_DOWN_MULTIROW_VARIANT as MLP_DOWN_MULTIROW
from flagmega.abi.formats.iq4_xs_q8_1.contract import MLP_DOWN_VARIANT as MLP_DOWN

SM120_MAX_SHARED_MEMORY_BYTES = 101376


V2 = 'four_rows_native_v2'

V2_MAXNREG = 48

V2_MIN_CTAS_PER_SM = 10

V2_PTX_OPTIONS = f'--minnctapersm={V2_MIN_CTAS_PER_SM}'

V2_STATIC_SHARED_BYTES = 2048


MULTIROW_ABI = 'H003ConsumerPartial-f32-ROWSx4x32/count128/v1-token-batch'


OCCUPANCY_PTX_OPTIONS = '--minnctapersm=1 --opt-level=2'

def occupancy_barrier_abi(warps, *, explicit_split=False):
    return MULTIROW_ABI if warps == 8 and not explicit_split else ''


def four_row_v2_compile_options():
    return {"num_warps": 4, "num_ctas": 1, "maxnreg": V2_MAXNREG, "ptx_options": V2_PTX_OPTIONS}


MLP_DOWN_PREPARE = "sm120_q8_prepare_v1"

MLP_DOWN_VARIANTS = {"iq4_q8_projection": MLP_DOWN, "q8_1_prepare": MLP_DOWN_PREPARE}

MLP_DOWN_PREPARE_MULTIROW = "sm120_q8_prepare_m6_v1"

MLP_DOWN_MULTIROW_VARIANTS = {"iq4_q8_projection": MLP_DOWN_MULTIROW, "q8_1_prepare": MLP_DOWN_PREPARE_MULTIROW}

MLP_DOWN_ALL_VARIANTS = frozenset((*MLP_DOWN_VARIANTS.values(), *MLP_DOWN_MULTIROW_VARIANTS.values()))
