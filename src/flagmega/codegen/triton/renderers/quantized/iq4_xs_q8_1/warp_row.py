# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The SM120 warp-row schedule, selected independently of the Q8_1 byte ABI."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from flagmega.abi.formats.iq4_xs_q8_1.contract import supports_projection_shape as supports_projection_shape
from flagmega.codegen.triton.candidates.quantized.iq4_xs_q8_1_warp_row import (
    FAMILIES as FAMILIES,
)
from flagmega.codegen.triton.candidates.quantized.iq4_xs_q8_1_warp_row import (
    MULTIROW_PREPARE_CONFIGS as MULTIROW_PREPARE_CONFIGS,
)
from flagmega.codegen.triton.candidates.quantized.iq4_xs_q8_1_warp_row import (
    MULTIROW_PROJECTION_CONFIGS as MULTIROW_PROJECTION_CONFIGS,
)
from flagmega.codegen.triton.candidates.quantized.iq4_xs_q8_1_warp_row import (
    MULTIROW_REGISTER_BUDGETS as MULTIROW_REGISTER_BUDGETS,
)
from flagmega.codegen.triton.candidates.quantized.iq4_xs_q8_1_warp_row import (
    MULTIROW_VARIANT as MULTIROW_VARIANT,
)
from flagmega.codegen.triton.candidates.quantized.iq4_xs_q8_1_warp_row import (
    PREPARE_WARPS as PREPARE_WARPS,
)
from flagmega.codegen.triton.candidates.quantized.iq4_xs_q8_1_warp_row import (
    PROJECTION_CONFIGS as PROJECTION_CONFIGS,
)
from flagmega.codegen.triton.candidates.quantized.iq4_xs_q8_1_warp_row import (
    PTX_OPTIONS as PTX_OPTIONS,
)
from flagmega.codegen.triton.candidates.quantized.iq4_xs_q8_1_warp_row import (
    REGISTER_BUDGETS as REGISTER_BUDGETS,
)
from flagmega.codegen.triton.candidates.quantized.iq4_xs_q8_1_warp_row import (
    VARIANT as VARIANT,
)
from flagmega.codegen.triton.candidates.quantized.iq4_xs_q8_1_warp_row import (
    VARIANTS as VARIANTS,
)
from flagmega.codegen.triton.candidates.quantized.iq4_xs_q8_1_warp_row import (
    WARP_COUNTS as WARP_COUNTS,
)
from flagmega.codegen.triton.candidates.quantized.iq4_xs_q8_1_warp_row import (
    MultirowConfig as MultirowConfig,
)
from flagmega.codegen.triton.candidates.quantized.iq4_xs_q8_1_warp_row import (
    _config as _config,
)
from flagmega.codegen.triton.candidates.quantized.iq4_xs_q8_1_warp_row import (
    _register_budgets as _register_budgets,
)
from flagmega.codegen.triton.candidates.quantized.iq4_xs_q8_1_warp_row import (
    _shape as _shape,
)
from flagmega.codegen.triton.candidates.quantized.iq4_xs_q8_1_warp_row import (
    _warp_counts as _warp_counts,
)
from flagmega.codegen.triton.candidates.quantized.iq4_xs_q8_1_warp_row import (
    implementations as implementations,
)
from flagmega.codegen.triton.candidates.quantized.iq4_xs_q8_1_warp_row import (
    launch_geometries as launch_geometries,
)
from flagmega.codegen.triton.candidates.quantized.iq4_xs_q8_1_warp_row import (
    parameters as parameters,
)
from flagmega.codegen.triton.candidates.quantized.iq4_xs_q8_1_warp_row import (
    propose as propose,
)
from flagmega.codegen.triton.candidates.quantized.iq4_xs_q8_1_warp_row import (
    supports_shape as supports_shape,
)
from flagmega.codegen.triton.candidates.quantized.iq4_xs_q8_1_warp_row import (
    variant_for as variant_for,
)
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import projection as accepted
from flagmega.errors import CodegenError
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

JIT_MODULE = "flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.warp_row"


def token_rows(raw):
    family = raw["family"]
    q = (accepted._results(raw)[0] if family == "q8_1_prepare"
         else accepted._bindings(raw, "inputs", "q8")[0])
    return accepted._shape(q["abi"], "logical_shape")[0]


def _accepted_view(raw):
    family = raw["family"]
    params = {**raw["parameters"], **accepted.implementation_parameters(family)}
    return {**raw, "variant": accepted.VARIANT, "parameters": params}


def validate_raw(raw):
    family = raw.get("family")
    variant = raw.get("variant")
    if variant not in VARIANTS or family not in FAMILIES or raw.get("shared_workspaces"):
        raise CodegenError("Invalid warp-row family, variant or shared workspace.")
    accepted._validate_abi(_accepted_view(raw))
    p, a = raw["parameters"], raw["semantic_attrs"]
    expected = parameters(family, a, rows=token_rows(raw), variant=variant,
                          num_warps=p.get("num_warps"), maxnreg=p.get("maxnreg"))
    for name, value in expected.items():
        if type(p.get(name)) is not type(value) and name != "task_mapping":
            raise CodegenError(f"Invalid {variant} parameter type: {name}")
        if accepted._canonical(p.get(name)) != accepted._canonical(value):
            raise CodegenError(f"Inconsistent {variant} parameter: {name}")
    results = accepted._results(raw)
    if family != "q8_1_prepare":
        weight = accepted._bindings(raw, "inputs", "weight")[0]
        if weight["abi"]["alignment_bytes"] % 8 or weight["abi"]["pool_byte_offset"] % 8:
            raise CodegenError("warp_row_v1 needs eight-byte aligned IQ4_XS records.")
        if (
            (p["rows_per_warp"] in (2, 4) and a["output_data_type"] == "bfloat16")
            and (any(b["abi"]["alignment_bytes"] % 4 or b["abi"]["pool_byte_offset"] % 4 for b in results))
        ):
            raise CodegenError("warp_row_v1 needs four-byte aligned packed BF16 results.")


def materialize(raw):
    validate_raw(raw)
    previous = accepted._materialize(_accepted_view(raw))
    family, attrs, p = (raw[key] for key in ("family", "semantic_attrs", "parameters"))
    k, warps = attrs["logical_k"], p["num_warps"]
    rows = token_rows(raw)
    config = replace(
        _config(family, _shape(family, attrs), raw["variant"], head_dim=attrs.get("feature_shape", (0, 256))[1]),
        num_warps=warps,
    )
    if family == "q8_1_prepare":
        constants = dict(K=k, ROWS=rows, NUM_WARPS=warps)
        entry, pointers = "q8_prepare_warp_row", previous["pointers"]
        if raw["variant"] == MULTIROW_VARIANT:
            entry = "q8_prepare_warp_row_m"
            constants.update(config.constexprs())
    else:
        q, w, _, y, z = previous["pointers"]
        pointers = [q, w, y, z]
        constants = dict(N=attrs["logical_n"], K=k, MODE=2 if family == "iq4_q8_interleaved" else 0,
                         OUT_FP32=attrs["output_data_type"] == "float32")
        if family == "iq4_q8_interleaved" and attrs["feature_shape"][1] != 256:
            constants["HEAD_DIM"] = attrs["feature_shape"][1]
        if raw["variant"] == VARIANT:
            constants.update(NUM_WARPS=warps, ROWS_PER_WARP=p["rows_per_warp"],
                             CACHE_MODE=p["cache_mode"], PIPELINED=p["pipelined"])
            entry = "iq4_q8_gemv_warp_row"
        else:
            constants.update(ROWS=rows, **config.constexprs())
            entry = config.entry
    recipe = TaskLaunchRecipe.from_data(p["task_mapping"])
    source = Path(__file__).parents[5] / "runtime/backends/triton/kernels/nvidia/sm120/iq4_xs_q8_1/warp_row.py"
    return {**previous, "jit_module": JIT_MODULE, "jit_entry": entry,
            "jit_source_sha256": sha256(source.read_bytes()).hexdigest(),
            "constexprs": constants, "pointers": pointers, "grid": list(recipe.grid_upper_bound),
            "compile_options": {key: p[key] for key in previous["compile_options"]},
            "logical_static_shared_bytes": config.shared_bytes}
