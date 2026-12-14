# Copyright 2026 FlagOS Contributors; SPDX-License-Identifier: Apache-2.0
"""Versioned ordinary launch contracts for SM120 warp-per-row Q8 GLU."""
from collections.abc import Mapping
import hashlib
from pathlib import Path

from flagmega.errors import CodegenError
from flagmega.ir.launch_recipe import TaskLaunchRecipe
from flagmega.ir.ops.math._iq4_q8 import OPS
from flagmega.ir.distributed_inference import tensor_of

from . import iq4_q8_renderer as accepted
from flagmega.codegen.triton.candidates.core import TritonCandidateProposal
from flagmega.codegen.triton.implementation import TritonImplementation

VARIANT = "iq4_q8_glu_wpr_v1"
MULTIROW_VARIANT = "iq4_q8_glu_wpr_m_v1"
PREPARE_VARIANT = "q8_prepare_w8_v1"
GLU_CONFIG = (8, True, 1, True, None, "--minnctapersm=2")
# Warps, pipeline, output rows per warp, weight eviction, maxnreg,
# minimum CTAs per SM, LD256, Q8 shared staging.
GLU_MULTIROW_CONFIG = (4, False, 1, True, 128, 4, False, 0)
PREPARE_WARPS = 8
VARIANTS = {"q8_1_prepare": PREPARE_VARIANT, "iq4_q8_glu": VARIANT}
WPR_VARIANTS = frozenset((*VARIANTS.values(), MULTIROW_VARIANT))
JIT_MODULE = "flagmega.codegen.triton.renderers.quantized.iq4_q8_glu_wpr"
JIT_SOURCE_SHA256 = hashlib.sha256(Path(__file__).with_name("iq4_q8_glu_wpr.py").read_bytes()).hexdigest()
COMPILE_OPTION_KEYS = ("num_warps", "num_ctas", "num_stages", "maxnreg",
                       "enable_fp_fusion", "enable_static_shared", "ptx_options")


def variant_for(family, rows):
    return MULTIROW_VARIANT if family == "iq4_q8_glu" and rows > 1 else VARIANTS[family]


def parameters(family, variant=None, *, rows=1):
    if family not in VARIANTS:
        raise CodegenError(f"No SM120 warp-per-row implementation for {family}.")
    variant = variant or variant_for(family, rows)
    warps, pipeline, rpw, evict, registers, ptx = GLU_CONFIG
    if variant == MULTIROW_VARIANT:
        warps, pipeline, rpw, evict, registers, min_ctas, ld256, stage = GLU_MULTIROW_CONFIG
        ptx = f"--minnctapersm={min_ctas}"
    result = accepted.implementation_parameters(family)
    if family == "q8_1_prepare":
        warps, rpw, registers, ptx = PREPARE_WARPS, 1, 80, "--minnctapersm=1"
        tile = warps
    else:
        tile = warps * rpw
        result.update(pipeline=pipeline, rows_per_warp=rpw, weight_evict_first=evict)
        if variant == MULTIROW_VARIANT:
            result.update(use_ptx_ld256=ld256, stage_q_smem=stage)
    return {**result, "num_warps": warps, "threads": warps * 32, "tile_n": tile,
            "residency_encoding": {**result["residency_encoding"], "warps_per_cta": (warps, 1)},
            "maxnreg": registers, "num_stages": 1, "ptx_options": ptx,
            "enable_static_shared": False, "logical_static_shared_bytes": 0}


def implementations():
    return tuple(TritonImplementation(
        f"tir.{family}.{variant}", family, variant, parameters(family, variant), {"architecture": "sm120"},
        requires=("ptx",), facts={"internal_grid_barriers": 0, "required_codegen_backend": "triton"},
    ) for family, variant in (*VARIANTS.items(), ("iq4_q8_glu", MULTIROW_VARIANT)))


def compile_options(family, variant=None, *, rows=1):
    params = parameters(family, variant, rows=rows)
    return {key: params[key] for key in COMPILE_OPTION_KEYS}


def recipe(family, attrs, *, rows=1):
    work = rows * attrs["group_count"] if family == "q8_1_prepare" else attrs["logical_n"]
    return TaskLaunchRecipe(work, parameters(family, rows=rows)["tile_n"], "ordinary")


def token_rows(raw):
    family = raw["family"]
    q8 = (accepted._results(raw)[0] if family == "q8_1_prepare"
          else accepted._bindings(raw, "inputs", "q8")[0])
    return accepted._shape(q8["abi"], "logical_shape")[0]


def _qualified(family, attrs, rows):
    k = attrs["logical_k"]
    if type(rows) is not int or not 1 <= rows <= 6:
        raise CodegenError("Warp-per-row Q8 requires one to six static token rows.")
    if family == "q8_1_prepare":
        if k % 32 != 0:
            raise CodegenError("Eight-warp Q8 prepare requires full K32 groups.")
    elif k % 1024 != 0 or attrs["logical_n"] * (k // 256 * 17) >= 2147483648:
        raise CodegenError("Warp-per-row GLU requires full K1024 tiles and int32 weight offsets.")


class WarpPerRowCandidateProvider:
    op_names = frozenset(op for op, family in OPS.items() if family in VARIANTS)

    def propose(self, node, context):
        family = OPS[node.op]
        rows = tensor_of(context.module.node_map[node.inputs[0]].type).shape[0].fixed_value
        _qualified(family, node.attrs, rows)
        variant = variant_for(family, rows)
        implementation = context.implementation_model.implementation(f"tir.{family}.{variant}")
        if implementation is None:
            return None
        candidate = context.configure_implementation(
            implementation,
            semantic_parameters={"task_mapping": recipe(family, node.attrs, rows=rows).to_data()},
            facts={"source_memory_scope": "chip", "result_memory_scope": "chip"})
        return TritonCandidateProposal((candidate,), candidate.id)


def _accepted_view(raw):
    params = raw["parameters"]
    baseline = accepted.implementation_parameters(raw["family"])
    geometry = {key: params[key] for key in ("row_origin", "active_rows", "local_n_capacity") if key in params}
    return {**raw, "variant": accepted.VARIANT, "parameters": {**baseline, **geometry}}


def validate_raw(raw):
    family = raw.get("family")
    if family not in VARIANTS:
        raise CodegenError("Wrong SM120 warp-per-row Q8 family/variant.")
    params = raw.get("parameters")
    if not isinstance(params, Mapping):
        raise CodegenError("Missing SM120 warp-per-row Q8 parameters.")
    accepted.validate_raw(_accepted_view(raw))
    attrs = raw["semantic_attrs"]
    rows = token_rows(raw)
    _qualified(family, attrs, rows)
    variant = variant_for(family, rows)
    if variant != raw.get("variant"):
        raise CodegenError("Wrong SM120 warp-per-row Q8 family/variant.")
    for key, expected in parameters(family, variant, rows=rows).items():
        if key not in params or type(params[key]) is not type(expected) or (
                accepted._canonical(params[key]) != accepted._canonical(expected)):
            raise CodegenError(f"SM120 warp-per-row Q8 parameter mismatch: {key}.")
    if raw.get("shared_workspaces") or raw.get("transfer_pipeline"):
        raise CodegenError("SM120 warp-per-row Q8 cannot use shared storage or a transfer pipeline.")
    if accepted._canonical(params.get("task_mapping")) != recipe(family, attrs, rows=rows).to_data():
        raise CodegenError("SM120 warp-per-row Q8 task mapping mismatch.")
    if family == "iq4_q8_glu":
        for formal in ("gate_weight", "up_weight"):
            binding, = accepted._bindings(raw, "inputs", formal)
            accepted._abi(binding, dtype="uint8",
                          shape=(attrs["logical_n"], attrs["logical_k"] // 256 * 136), alignment=16)


def materialize(raw):
    validate_raw(raw)
    family, attrs = raw["family"], raw["semantic_attrs"]
    result = accepted.materialize(_accepted_view(raw))
    rows, variant = token_rows(raw), raw["variant"]
    params = parameters(family, variant, rows=rows)
    if family == "q8_1_prepare":
        entry, constants = "q8_prepare_w8", result["constexprs"]
    else:
        entry = "iq4_q8_glu_wpr"
        constants = dict(N=attrs["logical_n"], K=attrs["logical_k"], WARPS=params["num_warps"],
                         PIPELINE=params["pipeline"], ROWS_PER_WARP=params["rows_per_warp"],
                         WEIGHT_EVICT_FIRST=params["weight_evict_first"])
        if variant == MULTIROW_VARIANT:
            entry = "iq4_q8_glu_wpr_m"
            constants.update(ROWS=rows, USE_PTX_LD256=params["use_ptx_ld256"],
                             STAGE_Q_SMEM=params["stage_q_smem"])
        result["pointers"].pop()  # The accepted GLU passes the same output as Y and Z.
    return {**result, "jit_module": JIT_MODULE, "jit_entry": entry,
            "jit_source_sha256": JIT_SOURCE_SHA256, "constexprs": constants,
            "grid": list(recipe(family, attrs, rows=rows).grid_upper_bound), "logical_static_shared_bytes": 0,
            "compile_options": compile_options(family, variant, rows=rows)}
