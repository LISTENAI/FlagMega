# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native launch contract for the SM120 warp-local vocabulary projection."""
from collections.abc import Mapping
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import projection as accepted
from flagmega.errors import CodegenError
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

VARIANT = "lm_head_warp_row_v1"
FAMILY = "iq4_q8_projection"
JIT_MODULE = "flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.lm_head"
JIT_ENTRY = "iq4_q8_lm_head_warp_row"
PTX_OPTIONS = "--minnctapersm=1"
DEFAULT_CONFIG = (4, 2, 1, 0, 128, "no_allocate")
DEFAULT_STREAM_STORE = 0
DEFAULT_LOOP_MODE = 2
LAUNCH_GEOMETRY = {"num_warps": (4, 8), "maxnreg": (40, 48, 56, 64, 80, 96, 128)}


MULTIROW_VARIANT = "lm_head_warp_row_m_v1"
VARIANTS = (VARIANT, MULTIROW_VARIANT)
MULTIROW_LAUNCH_GEOMETRY = {"num_warps": (4, 8), "maxnreg": (80, 96, 128)}


@dataclass(frozen=True)
class MultirowConfig:
    family: str = "dp4a"
    warps: int = 4
    rows_per_warp: int = 1
    cache_mode: int = 0
    grid: int = 0
    stream_store: bool = False
    registers: int | None = 80
    min_ctas: int = 1
    k_split: int = 1
    load_mode: int = 1
    factor_dw: bool = False

    @property
    def jit_entry(self):
        return ("iq4_q8_lm_head_mma_m" if self.family == "mma"
                else "iq4_q8_lm_head_warp_row_m")

    @property
    def tile(self):
        return (16 * (self.warps // self.k_split) if self.family == "mma"
                else self.warps * self.rows_per_warp)

    @property
    def shared_bytes(self):
        return self.warps // self.k_split * 128 * 4 if self.k_split == 2 else 0

    def constexprs(self):
        tuning = (dict(K_SPLIT=self.k_split, LOAD_MODE=self.load_mode, FACTOR_DW=self.factor_dw)
                  if self.family == "mma" else dict(ROWS_PER_WARP=self.rows_per_warp))
        return dict(NUM_WARPS=self.warps, CACHE_MODE=self.cache_mode,
                    GRID_CTAS=self.grid, STREAM_STORE=self.stream_store, **tuning)

    def options(self):
        return {**compile_options(self.warps, self.registers),
                "enable_static_shared": bool(self.shared_bytes),
                "ptx_options": f"--minnctapersm={self.min_ctas}"}


MULTIROW_CONFIG = MultirowConfig(warps=4, rows_per_warp=2, registers=128)


def variant_for(rows):
    return VARIANT if rows == 1 else MULTIROW_VARIANT


def compile_options(warps, registers):
    return dict(num_warps=warps, num_ctas=1, num_stages=1, maxnreg=registers,
                enable_fp_fusion=False, enable_static_shared=False, ptx_options=PTX_OPTIONS)


def _parameters(variant=VARIANT):
    if variant == MULTIROW_VARIANT:
        config = MULTIROW_CONFIG
        return {**accepted.implementation_parameters(FAMILY), **config.options(),
                "threads": 32 * config.warps, "tile_n": config.tile}
    warps, rows, _, _, registers, _ = DEFAULT_CONFIG
    return {**accepted.implementation_parameters(FAMILY), **compile_options(warps, registers),
            "threads": 32 * warps, "tile_n": warps * rows}


def implementation(base, variant=VARIANT):
    if base.family != FAMILY or base.variant != accepted.VARIANT:
        raise CodegenError("Warp-row LM head requires the accepted Q8 projection")
    return replace(
        base, id=f"tir.{FAMILY}.{variant}", variant=variant, parameters=_parameters(variant),
        requires=(*base.requires, "ptx"),
        facts={**base.facts, "internal_grid_barriers": 0, "required_codegen_backend": "triton",
               "launch_geometry": _launch_geometry(variant)},
        contract={**base.contract, "mapping_identity": variant},
    )


def implementations(base):
    return tuple(implementation(base, variant) for variant in VARIANTS)


def _launch_geometry(variant):
    return MULTIROW_LAUNCH_GEOMETRY if variant == MULTIROW_VARIANT else LAUNCH_GEOMETRY


def task_mapping(n, warps=None, *, variant=VARIANT):
    if variant == MULTIROW_VARIANT:
        config = MULTIROW_CONFIG if warps is None else replace(MULTIROW_CONFIG, warps=warps)
        return (TaskLaunchRecipe(config.grid, 1, "ordinary") if config.grid else
                TaskLaunchRecipe(n, config.tile, "ordinary")).to_data()
    default_warps, rows, _, grid, _, _ = DEFAULT_CONFIG
    tile = (default_warps if warps is None else warps) * rows
    # A grid-strided CTA owns several interleaved row tiles. Model those
    # independent CTA tasks directly, including CTAs with a masked final tile.
    return (TaskLaunchRecipe(grid, 1, "ordinary") if grid else
            TaskLaunchRecipe(n, tile, "ordinary")).to_data()


def _geometry(parameters, variant):
    warps, _, _, _, registers, _ = DEFAULT_CONFIG
    if variant == MULTIROW_VARIANT:
        warps, registers = MULTIROW_CONFIG.warps, MULTIROW_CONFIG.registers
    allowed = _launch_geometry(variant)
    geometry = parameters.get("lm_head_geometry", {})
    if not isinstance(geometry, Mapping) or set(geometry) - allowed.keys():
        raise CodegenError("Invalid warp-row LM-head launch geometry")
    for key, value in geometry.items():
        if type(value) is not int or value not in allowed[key]:
            raise CodegenError(f"Unsupported warp-row LM-head {key}")
    return geometry.get("num_warps", warps), geometry.get("maxnreg", registers)


def apply_launch(n, parameters, metadata):
    """Resolve approved launch overrides separately from catalog parameters."""
    variant = parameters.get("variant", VARIANT)
    overrides = {key: metadata[f"kernel_{key}"] for key in _launch_geometry(variant)
                 if f"kernel_{key}" in metadata}
    if overrides:
        parameters["lm_head_geometry"] = overrides
    warps, registers = _geometry(parameters, variant)
    parameters["task_mapping"] = task_mapping(n, warps, variant=variant)
    metadata.update(kernel_num_warps=warps, kernel_maxnreg=registers,
                    kernel_enable_static_shared=bool(parameters.get("enable_static_shared", False)),
                    kernel_program_kind="ordinary")


def _accepted_view(raw):
    return {**raw, "variant": accepted.VARIANT,
            "parameters": {**raw["parameters"], **accepted.implementation_parameters(FAMILY)}}


def validate_raw(raw):
    variant = raw.get("variant")
    if variant not in VARIANTS or raw.get("family") != FAMILY:
        raise CodegenError("Wrong warp-row LM-head family or variant")
    params = raw["parameters"]
    for key, expected in _parameters(variant).items():
        value = accepted._canonical(params.get(key))
        if type(value) is not type(expected) or value != accepted._canonical(expected):
            raise CodegenError(f"Warp-row LM-head parameter mismatch for {key}")
    accepted.validate_raw(_accepted_view(raw))
    attrs = raw["semantic_attrs"]
    n, k = attrs["logical_n"], attrs["logical_k"]
    q8 = accepted._bindings(raw, "inputs", "q8")[0]
    rows = accepted._shape(q8["abi"], "logical_shape")[0]
    valid_rows = 2 <= rows <= 6 if variant == MULTIROW_VARIANT else rows == 1
    if not valid_rows or not applicable_shape(n, k, attrs["output_data_type"], rows):
        raise CodegenError("Warp-row LM head requires compatible token, vocabulary and K extents")
    weight = accepted._bindings(raw, "inputs", "weight")[0]
    accepted._abi(weight, dtype="uint8", shape=(n, 136 * (k // 256)), alignment=16)
    if raw.get("shared_workspaces") or raw.get("transfer_pipeline") is not None:
        raise CodegenError("Warp-row LM head has no shared workspaces or transfer pipeline")
    warps, _ = _geometry(params, variant)
    if accepted._canonical(params.get("task_mapping")) != task_mapping(n, warps, variant=variant):
        raise CodegenError("Warp-row LM-head task mapping mismatch")


def applicable_shape(n, k, dtype, rows):
    alignment = 16 if rows > 1 and MULTIROW_CONFIG.family == "mma" else 1
    return (n >= 131072 and n % alignment == 0 and k % 1024 == 0
            and n * (k // 256) * 136 < 2**31 and dtype == "float32")


def materialize(raw):
    validate_raw(raw)
    result = accepted.materialize(_accepted_view(raw))
    params = raw["parameters"]
    variant = raw["variant"]
    warps, registers = _geometry(params, variant)
    recipe = TaskLaunchRecipe.from_data(params["task_mapping"])
    source = Path(__file__).parents[5] / "runtime/backends/triton/kernels/nvidia/sm120/iq4_xs_q8_1/lm_head.py"
    source_hash = sha256(source.read_bytes()).hexdigest()
    if variant == MULTIROW_VARIANT:
        config = replace(MULTIROW_CONFIG, warps=warps, registers=registers)
        return {
            **result, "jit_module": JIT_MODULE, "jit_entry": config.jit_entry,
            "jit_source_sha256": source_hash,
            "constexprs": {**{key: result["constexprs"][key] for key in ("N", "K", "ROWS", "MODE")},
                           **config.constexprs()},
            "grid": list(recipe.grid_upper_bound), "compile_options": config.options(),
            "logical_static_shared_bytes": config.shared_bytes, "dynamic_shared_bytes": 0,
        }
    _, rows, batch, grid, _, cache = DEFAULT_CONFIG
    return {
        **result, "jit_module": JIT_MODULE, "jit_entry": JIT_ENTRY,
        "jit_source_sha256": source_hash,
        "constexprs": {**result["constexprs"], "NUM_WARPS": warps, "ROWS_PER_WARP": rows,
                       "LOAD_BATCH": batch, "GRID_CTAS": grid, "CACHE_MOD": cache,
                       "STREAM_STORE": DEFAULT_STREAM_STORE, "LOOP_MODE": DEFAULT_LOOP_MODE},
        "grid": list(recipe.grid_upper_bound), "compile_options": compile_options(warps, registers),
        "logical_static_shared_bytes": 0, "dynamic_shared_bytes": 0,
    }
