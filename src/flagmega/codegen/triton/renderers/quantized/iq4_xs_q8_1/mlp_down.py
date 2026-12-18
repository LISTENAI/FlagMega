# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Checked SM120 down-projection and Q8 preparation variants."""
from hashlib import sha256
from pathlib import Path

from flagmega.abi.memory.residency_contracts import MLP_DOWN as _MLP_DOWN
from flagmega.abi.memory.residency_contracts import MLP_DOWN_ALL_VARIANTS as _MLP_DOWN_ALL_VARIANTS
from flagmega.abi.memory.residency_contracts import MLP_DOWN_MULTIROW as _MLP_DOWN_MULTIROW
from flagmega.abi.memory.residency_contracts import MLP_DOWN_MULTIROW_VARIANTS as MULTIROW_VARIANTS
from flagmega.abi.memory.residency_contracts import MLP_DOWN_PREPARE as _MLP_DOWN_PREPARE
from flagmega.abi.memory.residency_contracts import MLP_DOWN_PREPARE_MULTIROW as _MLP_DOWN_PREPARE_MULTIROW
from flagmega.abi.memory.residency_contracts import MLP_DOWN_VARIANTS as VARIANTS
from flagmega.codegen.triton.implementation import TritonImplementation

DOWN = _MLP_DOWN
ALL_VARIANTS = _MLP_DOWN_ALL_VARIANTS
DOWN_MULTIROW = _MLP_DOWN_MULTIROW
PREPARE = _MLP_DOWN_PREPARE
PREPARE_MULTIROW = _MLP_DOWN_PREPARE_MULTIROW
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import projection as accepted
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

SUPPORTED_MULTIROW = (2, 3, 4, 5, 6)
N, K = 5120, 17408
PREP_WARPS, PREP_GROUPS = 4, 1
DOWN_CONFIG = (8, 1, 1, False, 56)
DOWN_BUDGETS = (32, 40, 48, 56)


DOWN_MULTIROW_BUDGETS = (32, 40, 48, 56, 64, 80, 96, 128)
# (warps, groups/warp, packed store, min CTAs, maxnreg).
PREP_MULTIROW_CONFIG = {
    2: (4, 1, True, 0, 32),
    3: (2, 1, True, 0, 32),
    4: (4, 2, False, 0, 32),
    5: (4, 2, False, 0, 48),
    6: (4, 2, False, 0, 32),
}
# WPR DP4A: (warps, output rows/warp, cache, unroll, pipeline, Q keep, min CTAs, maxnreg).
DOWN_MULTIROW_CONFIG = {
    2: ("wpr_dp4a", 8, 2, 4, 1, False, False, 0, 64),
    3: ("wpr_dp4a", 8, 2, 1, 1, False, True, 0, 80),
    4: ("wpr_dp4a", 8, 2, 1, 1, False, True, 2, 80),
    5: ("wpr_dp4a", 8, 2, 1, 1, False, False, 0, 80),
    6: ("wpr_dp4a", 8, 2, 1, 1, False, True, 2, 80),
}


def variant_for(family, rows):
    accepted._require(type(rows) is int and rows in (1, *SUPPORTED_MULTIROW),
                      "SM120 MLP down requires one to six static token rows")
    return (VARIANTS if rows == 1 else MULTIROW_VARIANTS)[family]


def prepare_geometry(rows):
    return (PREP_WARPS, PREP_GROUPS) if rows == 1 else PREP_MULTIROW_CONFIG[rows]


def projection_geometry(rows):
    if rows == 1:
        return "m1", *DOWN_CONFIG
    return DOWN_MULTIROW_CONFIG[rows]


def _geometry(family, rows):
    if family == "q8_1_prepare":
        warps, groups, *tuning = prepare_geometry(rows)
        return warps, warps * groups, 32 if rows == 1 else tuning[-1]
    kind, *geometry, budget = projection_geometry(rows)
    if kind == "mma":
        split, tiles, *_ = geometry
        return split * tiles, 16 * tiles, budget
    warps, rows_per_warp, *_ = geometry
    return warps, warps * rows_per_warp or 1, budget


def supports_shape(family, rows=1, *, k=K, n=N):
    if family not in VARIANTS or type(rows) is not int or not 1 <= rows <= 6 or type(k) is not int or k <= 0:
        return False
    if family == "q8_1_prepare":
        return k % 32 == 0
    _, tile, _ = _geometry(family, rows)
    kind, *geometry, _ = projection_geometry(rows)
    alignment = 256 * geometry[0] if kind == "mma" else 1024
    return k % 1024 == 0 and k % alignment == 0 and type(n) is int and n > 0 and n % tile == 0


def recipe(family, rows=1, *, k=K, n=N):
    variant_for(family, rows)
    accepted._require(supports_shape(family, rows, k=k, n=n), "unsupported SM120 MLP down K/N alignment")
    _, tile, _ = _geometry(family, rows)
    work = rows * (k // 32) if family == "q8_1_prepare" else n
    return TaskLaunchRecipe(work, tile, "ordinary")


def parameters(family, rows=1, *, k=K, n=N):
    mapping = recipe(family, rows, k=k, n=n)
    warps, _, maxnreg = _geometry(family, rows)
    params = accepted.implementation_parameters(family)
    min_ctas = 0
    if rows > 1:
        if family == "q8_1_prepare":
            min_ctas = prepare_geometry(rows)[-2]
        elif projection_geometry(rows)[0] == "wpr_dp4a":
            min_ctas = projection_geometry(rows)[-2]
    return {**params, "tile_n": mapping.tile_size, "num_warps": warps,
            "threads": warps * 32, "num_stages": 1, "maxnreg": maxnreg,
            "enable_static_shared": False,
            "ptx_options": f"--minnctapersm={min_ctas}" if min_ctas > 0 else "",
            "residency_encoding": {**params["residency_encoding"], "warps_per_cta": (warps, 1)},
            "task_mapping": mapping.to_data()}


def static_shared_bytes(family, rows):
    if family == "q8_1_prepare" or rows == 1:
        return 0
    kind, *geometry, _ = projection_geometry(rows)
    if kind == "wpr_dp4a":
        return 0
    if kind == "dp4a_smem":
        return rows * 288 * 4
    split, tiles, *_ = geometry
    return tiles * (split - 1) * 128 * 4


def implementations():
    result = []
    for rows, variants in ((1, VARIANTS), (2, MULTIROW_VARIANTS)):
        for family, variant in variants.items():
            params = parameters(family, rows)
            if rows > 1:
                # The catalog owns the invariant parameters. Selection binds
                # the remaining geometry to the static token extent.
                for other_rows in SUPPORTED_MULTIROW[1:]:
                    other = parameters(family, other_rows)
                    params = {key: value for key, value in params.items() if value == other[key]}
            facts = {"internal_grid_barriers": 0, "required_codegen_backend": "triton"}
            contract = {"architecture": "sm120", "logical_k": K, "mapping_identity": variant}
            if rows == 1:
                contract.update(rows=1, row_epoch_recipe=recipe(family).to_data())
            if family == "iq4_q8_projection":
                contract["logical_n"] = N
                facts["launch_geometry"] = {"maxnreg": DOWN_BUDGETS if rows == 1 else DOWN_MULTIROW_BUDGETS}
            result.append(TritonImplementation(
                f"tir.{family}.{variant}", family, variant, params, contract=contract, requires=("ptx",), facts=facts))
    return tuple(result)


def _old_view(raw):
    return {**raw, "variant": accepted.VARIANT,
            "parameters": accepted.implementation_parameters(raw["family"])}


def token_rows(raw):
    q = (accepted._results(raw)[0] if raw["family"] == "q8_1_prepare"
         else accepted._bindings(raw, "inputs", "q8")[0])
    return accepted._shape(q["abi"], "logical_shape")[0]


def validate_raw(raw):
    family = raw.get("family")
    accepted._require(family in VARIANTS, "wrong SM120 MLP down family")
    rows = token_rows(raw)
    accepted._require(raw.get("variant") == variant_for(family, rows),
                      "wrong SM120 MLP down variant for token rows")
    attrs = raw["semantic_attrs"]
    k, n = attrs["logical_k"], attrs.get("logical_n", N)
    for key, value in parameters(family, rows, k=k, n=n).items():
        actual = raw["parameters"].get(key)
        accepted._require(accepted._canonical(value) == accepted._canonical(actual)
                          and type(actual) is type(value),
                          "SM120 MLP down parameter mismatch: " + key)
    accepted.validate_raw(_old_view(raw))
    if family == "iq4_q8_projection":
        accepted._require(not attrs["output_lanes"],
                          "SM120 MLP down requires scalar output")
        weight = accepted._bindings(raw, "inputs", "weight")[0]
        accepted._abi(weight, dtype="uint8", shape=(n, k // 256 * 136), alignment=8)


def kernel_entry(family, rows, *, k=K, n=N):
    recipe(family, rows, k=k, n=n)
    if family == "q8_1_prepare":
        warps, groups, *tuning = prepare_geometry(rows)
        constants = dict(K=k, WARPS_PER_CTA=warps, GROUPS_PER_WARP=groups)
        if rows > 1:
            constants.update(ROWS=rows, PACKED_STORE=tuning[0])
        return "q8_prepare_mlp_down", constants

    kind, *geometry, _ = projection_geometry(rows)
    constants = dict(N=n, K=k, HAS_RESIDUAL=False)
    if kind == "m1":
        warps, rpw, unroll, ptx = geometry
        entry = "iq4_xs_q8_mlp_down" if rpw else "iq4_xs_q8_mlp_down_4w"
        constants.update(WARPS_PER_CTA=warps, ROWS_PER_WARP=rpw, UNROLL=unroll, USE_PTX_LD256=ptx)
    elif kind == "wpr_dp4a":
        warps, rpw, cache, unroll, pipelined, q_evict_last, _ = geometry
        entry = "iq4_xs_q8_mlp_down_wpr_dp4a"
        constants.update(ROWS=rows, NUM_WARPS=warps, ROWS_PER_WARP=rpw, CACHE_MODE=cache,
                         UNROLL=unroll, PIPELINED=pipelined, Q_EVICT_LAST=q_evict_last)
    elif kind == "dp4a_smem":
        warps, rpw = geometry
        entry = "iq4_xs_q8_mlp_down_dp4a_smem"
        constants.update(ROWS=rows, WARPS=warps, ROWS_PER_WARP=rpw)
    else:
        split, tiles, ld, order, unroll, subblock_unroll = geometry
        entry = "iq4_xs_q8_mlp_down_mma"
        constants.update(ROWS=rows, K_SPLIT=split, N_TILES_PER_CTA=tiles,
                         LOAD_MODE=ld, K_ORDER=order, UNROLL=unroll, SUBBLOCK_UNROLL=subblock_unroll)
    return entry, constants


def materialize(raw):
    validate_raw(raw)
    family = raw["family"]
    rows = token_rows(raw)
    old = accepted.materialize(_old_view(raw))
    attrs = raw["semantic_attrs"]
    dimensions = {"k": attrs["logical_k"], "n": attrs.get("logical_n", N)}
    params = parameters(family, rows, **dimensions)
    entry, constants = kernel_entry(family, rows, **dimensions)
    if family == "q8_1_prepare":
        pointers = old["pointers"]
    else:
        q, weight, _, y, _ = old["pointers"]
        # The projection op has no residual operand. H003-N-v2 rounds its
        # output to the declared dtype before any downstream residual op.
        pointers = [q, weight, y, y]
    source = Path(__file__).parents[5] / "runtime/backends/triton/kernels/nvidia/sm120/iq4_xs_q8_1/mlp_down.py"
    return {
        **old,
        "jit_module": "flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.mlp_down",
        "jit_entry": entry,
        "jit_source_sha256": sha256(source.read_bytes()).hexdigest(),
        "pointers": pointers,
        "constexprs": constants,
        "grid": list(recipe(family, rows, **dimensions).grid_upper_bound),
        "compile_options": {key: params[key] for key in old["compile_options"]},
        "logical_static_shared_bytes": static_shared_bytes(family, rows),
    }
