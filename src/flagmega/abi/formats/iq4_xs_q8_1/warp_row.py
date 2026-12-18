# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The SM120 warp-row schedule, launch geometry and candidate contract."""

from dataclasses import dataclass, replace

from flagmega.abi.formats.iq4_xs_q8_1.contract import supports_projection_shape
from flagmega.errors import CodegenError
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

VARIANT = "warp_row_v1"
MULTIROW_VARIANT = "warp_row_m_v1"
VARIANTS = (VARIANT, MULTIROW_VARIANT)
FAMILIES = ("q8_1_prepare", "iq4_q8_projection", "iq4_q8_interleaved")
PTX_OPTIONS = "--minnctapersm=1"
# (num_warps, rows_per_warp, maxnreg, cache_mode, pipelined)
PROJECTION_CONFIGS = {
    (10240, 5120, 0): (4, 1, 56, 0, False),
    (6144, 5120, 0): (4, 1, 48, 1, False),
    (5120, 6144, 0): (2, 1, 64, 4, False),
    (12288, 5120, 2): (2, 1, 48, 1, False),
    (1024, 5120, 0): (2, 2, 48, 0, True),
    (5120, 10240, 0): (4, 1, 80, 4, True),
}
PREPARE_WARPS = {5120: 4, 6144: 4, 10240: 8}
WARP_COUNTS = (2, 4, 8)
REGISTER_BUDGETS = (48, 56, 64, 80)
MULTIROW_REGISTER_BUDGETS = (48, 56, 64, 80, 96, 112, 128)


def _shape(family, attrs):
    k = attrs["logical_k"]
    if family == "q8_1_prepare":
        return k
    return attrs["logical_n"], k, 2 if family == "iq4_q8_interleaved" else 0


@dataclass(frozen=True)
class MultirowConfig:
    algorithm: str
    num_warps: int
    maxnreg: int
    cache_mode: int
    rows_per_warp: int = 1
    pipelined: bool = False
    k_split: int = 1
    load_mode: int = 0
    k_order: int = 0
    min_ctas: int = 1
    unroll: int = 0
    stream_store: bool = False
    packed_store: bool = True
    q_evict_last: bool = True

    @property
    def ptx_options(self):
        return f"--minnctapersm={self.min_ctas}"

    @property
    def tile(self):
        return (16 * (self.num_warps // self.k_split) if self.algorithm == "mma"
                else self.num_warps * self.rows_per_warp)

    @property
    def shared_bytes(self):
        return (self.num_warps // self.k_split) * (self.k_split - 1) * 128 * 4

    @property
    def entry(self):
        return "iq4_q8_gemm_mma" if self.algorithm == "mma" else "iq4_q8_gemm_warp_row"

    def constexprs(self):
        if self.algorithm == "prepare":
            return dict(NUM_WARPS=self.num_warps, PACKED_STORE=self.packed_store)
        common = dict(NUM_WARPS=self.num_warps, CACHE_MODE=self.cache_mode)
        if self.algorithm == "mma":
            return dict(**common, K_SPLIT=self.k_split, LOAD_MODE=self.load_mode, K_ORDER=self.k_order)
        return dict(**common, ROWS_PER_WARP=self.rows_per_warp, PIPELINED=self.pipelined,
                    Q_EVICT_LAST=self.q_evict_last, UNROLL=self.unroll, STREAM_STORE=self.stream_store)


# Selected by the 336-launch M=6 graph sweep on SM120. The MTP shape is timed separately.
MULTIROW_PROJECTION_CONFIGS = {
    (10240, 5120, 0): MultirowConfig('dp4a', 2, 128, 4, rows_per_warp=2, unroll=1),
    (6144, 5120, 0): MultirowConfig("dp4a", 2, 128, 4, rows_per_warp=2, pipelined=True, unroll=1,
                                    stream_store=True, q_evict_last=False),
    (5120, 6144, 0): MultirowConfig('dp4a', 2, 128, 4, rows_per_warp=2, pipelined=True, unroll=1),
    (12288, 5120, 2): MultirowConfig('dp4a', 2, 128, 4, rows_per_warp=2, unroll=1),
    (1024, 5120, 0): MultirowConfig('dp4a', 8, 128, 1, rows_per_warp=2, pipelined=True, min_ctas=2, unroll=1),
    (5120, 10240, 0): MultirowConfig('dp4a', 2, 112, 1, rows_per_warp=2, min_ctas=2, q_evict_last=False),
}
MULTIROW_PREPARE_CONFIGS = {
    5120: MultirowConfig('prepare', 4, 48, 0, min_ctas=4, packed_store=False),
    6144: MultirowConfig('prepare', 8, 32, 0, min_ctas=4, packed_store=False),
    10240: MultirowConfig('prepare', 4, 80, 0, min_ctas=4, packed_store=False),
}


def variant_for(family, rows):
    if family in FAMILIES and type(rows) is int and 1 <= rows <= 6:
        return VARIANT if rows == 1 else MULTIROW_VARIANT
    return None


def supports_shape(family, n, k, dtype=None, *, rows=1, head_dim=256):
    if variant_for(family, rows) is None:
        return False
    if family == "q8_1_prepare":
        return type(k) is int and k > 0 and k % 32 == 0
    if family == "iq4_q8_projection":
        return (dtype in (None, "bfloat16") and type(n) is int and n < 65536
                and supports_projection_shape(n, k, 0, rows=rows))
    return dtype in (None, "bfloat16") and supports_projection_shape(n, k, 2, rows=rows, head_dim=head_dim)


def _config(family, shape, variant, *, head_dim=256):
    if family == "q8_1_prepare" and shape in PREPARE_WARPS:
        if variant == MULTIROW_VARIANT:
            return MULTIROW_PREPARE_CONFIGS[shape]
        return MultirowConfig("prepare", PREPARE_WARPS[shape], 48, 0)
    if family in FAMILIES[1:] and shape in PROJECTION_CONFIGS:
        if variant == MULTIROW_VARIANT:
            return MULTIROW_PROJECTION_CONFIGS[shape]
        warps, rpw, cap, cache, pipeline = PROJECTION_CONFIGS[shape]
        return MultirowConfig("dp4a", warps, cap, cache, rows_per_warp=rpw, pipelined=pipeline)
    if family == "q8_1_prepare" and supports_shape(family, None, shape):
        warps = 8 if shape >= 8192 else 4
        if variant == MULTIROW_VARIANT:
            return MultirowConfig("prepare", warps, 48, 0, min_ctas=4, packed_store=False)
        return MultirowConfig("prepare", warps, 48, 0)
    if family in FAMILIES[1:] and supports_projection_shape(*shape, head_dim=head_dim):
        n, _, _ = shape
        if variant == VARIANT:
            warps = 4 if n >= 4096 else 2
            rpw = 2 if n < 2048 and n % 2 == 0 else 1
            return MultirowConfig("dp4a", warps, 64, 0, rows_per_warp=rpw)
        rpw = 2 if n % 2 == 0 else 1
        warps = 4 if 512 <= n < 2048 else 2
        return MultirowConfig("dp4a", warps, 128, 4, rows_per_warp=rpw, unroll=1)
    raise CodegenError(f"{variant} has no qualified shape for {family}: {shape}")


def _warp_counts(config, variant):
    if config.algorithm == "prepare":
        return (4, 8) if variant == VARIANT else WARP_COUNTS
    if config.algorithm == "mma":
        return tuple(w for w in WARP_COUNTS if w >= config.k_split)
    paired_gemv = variant == VARIANT and config.rows_per_warp == 2
    return (2, 4) if paired_gemv or config.rows_per_warp == 4 else WARP_COUNTS


def _register_budgets(family, variant):
    if variant == VARIANT:
        return REGISTER_BUDGETS
    if family == "q8_1_prepare":
        return (32, *MULTIROW_REGISTER_BUDGETS)
    return MULTIROW_REGISTER_BUDGETS


def parameters(family, attrs, *, rows=1, variant=None, num_warps=None, maxnreg=None):
    selected = variant_for(family, rows)
    if selected is None or (variant is not None and variant != selected):
        raise CodegenError("Inconsistent warp-row variant or token row count.")
    config = _config(family, _shape(family, attrs), selected, head_dim=attrs.get("feature_shape", (0, 256))[1])
    warps = config.num_warps if num_warps is None else num_warps
    registers = config.maxnreg if maxnreg is None else maxnreg
    if (type(warps) is not int or warps not in _warp_counts(config, selected)
            or type(registers) is not int or registers not in _register_budgets(family, selected)):
        raise CodegenError(f"Invalid {selected} launch geometry.")
    config = replace(config, num_warps=warps, maxnreg=registers)
    work = rows * attrs["group_count"] if family == "q8_1_prepare" else attrs["logical_n"]
    recipe = TaskLaunchRecipe(work, config.tile, "ordinary")
    params = dict(num_warps=warps, maxnreg=registers, num_ctas=1, num_stages=1,
                  enable_fp_fusion=False, enable_static_shared=bool(config.shared_bytes), ptx_options=PTX_OPTIONS,
                  rows_per_warp=config.rows_per_warp, cache_mode=config.cache_mode, pipelined=config.pipelined,
                  task_mapping=recipe.to_data())
    if selected == MULTIROW_VARIANT:
        params.update(token_rows=rows, algorithm=config.algorithm, k_split=config.k_split,
                      load_mode=config.load_mode, k_order=config.k_order, ptx_options=config.ptx_options,
                      unroll=config.unroll, stream_store=config.stream_store,
                      packed_store=config.packed_store, q_evict_last=config.q_evict_last)
    return params
