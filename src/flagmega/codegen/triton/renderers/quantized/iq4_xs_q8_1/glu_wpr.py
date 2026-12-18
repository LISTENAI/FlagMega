# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Versioned ordinary launch contracts for SM120 warp-per-row Q8 GLU."""
import hashlib
from collections.abc import Mapping
from pathlib import Path

from flagmega.abi.formats.iq4_xs_q8_1.warp_per_row import (
    COMPILE_OPTION_KEYS as COMPILE_OPTION_KEYS,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_per_row import (
    GLU_CONFIG as GLU_CONFIG,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_per_row import (
    GLU_MULTIROW_CONFIG as GLU_MULTIROW_CONFIG,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_per_row import (
    MULTIROW_VARIANT as MULTIROW_VARIANT,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_per_row import (
    PREPARE_VARIANT as PREPARE_VARIANT,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_per_row import (
    PREPARE_WARPS as PREPARE_WARPS,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_per_row import (
    VARIANT as VARIANT,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_per_row import (
    VARIANTS as VARIANTS,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_per_row import (
    WPR_VARIANTS as WPR_VARIANTS,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_per_row import (
    compile_options as compile_options,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_per_row import (
    launch_parameters,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_per_row import (
    recipe as recipe,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_per_row import (
    variant_for as variant_for,
)
from flagmega.codegen.triton.candidates.core import TritonCandidateProposal
from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import projection as accepted
from flagmega.dialects.quantized.iq4_xs_q8_1.ops.common import OPS
from flagmega.errors import CodegenError
from flagmega.ir.types.distributed_inference import tensor_of

# Warps, pipeline, output rows per warp, weight eviction, maxnreg,
# minimum CTAs per SM, LD256, Q8 shared staging.
JIT_MODULE = "flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.glu_wpr"
_JIT_SOURCE = Path(__file__).parents[5] / "runtime/backends/triton/kernels/nvidia/sm120/iq4_xs_q8_1/glu_wpr.py"
JIT_SOURCE_SHA256 = hashlib.sha256(_JIT_SOURCE.read_bytes()).hexdigest()


def parameters(family, variant=None, *, rows=1):
    base = accepted.implementation_parameters(family)
    launch = launch_parameters(family, variant, rows=rows)
    launch["residency_encoding"] = {**base["residency_encoding"], **launch["residency_encoding"]}
    return {**base, **launch}


def implementations():
    return tuple(TritonImplementation(
        f"tir.{family}.{variant}", family, variant, parameters(family, variant), {"architecture": "sm120"},
        requires=("ptx",), facts={"internal_grid_barriers": 0, "required_codegen_backend": "triton"},
    ) for family, variant in (*VARIANTS.items(), ("iq4_q8_glu", MULTIROW_VARIANT)))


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
