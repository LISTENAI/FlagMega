# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The SM120 warp-row schedule, launch geometry and candidate contract."""

from dataclasses import dataclass as dataclass
from dataclasses import replace as replace

from flagmega.abi.formats.iq4_xs_q8_1.contract import supports_projection_shape as supports_projection_shape
from flagmega.abi.formats.iq4_xs_q8_1.warp_row import (
    FAMILIES as FAMILIES,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_row import (
    MULTIROW_PREPARE_CONFIGS as MULTIROW_PREPARE_CONFIGS,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_row import (
    MULTIROW_PROJECTION_CONFIGS as MULTIROW_PROJECTION_CONFIGS,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_row import (
    MULTIROW_REGISTER_BUDGETS as MULTIROW_REGISTER_BUDGETS,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_row import (
    MULTIROW_VARIANT as MULTIROW_VARIANT,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_row import (
    PREPARE_WARPS as PREPARE_WARPS,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_row import (
    PROJECTION_CONFIGS as PROJECTION_CONFIGS,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_row import (
    PTX_OPTIONS as PTX_OPTIONS,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_row import (
    REGISTER_BUDGETS as REGISTER_BUDGETS,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_row import (
    VARIANT as VARIANT,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_row import (
    VARIANTS as VARIANTS,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_row import (
    WARP_COUNTS as WARP_COUNTS,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_row import (
    MultirowConfig as MultirowConfig,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_row import (
    _config as _config,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_row import (
    _register_budgets as _register_budgets,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_row import (
    _shape as _shape,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_row import (
    _warp_counts as _warp_counts,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_row import (
    parameters as parameters,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_row import (
    supports_shape as supports_shape,
)
from flagmega.abi.formats.iq4_xs_q8_1.warp_row import (
    variant_for as variant_for,
)
from flagmega.dialects.quantized.iq4_xs_q8_1.ops.common import OPS
from flagmega.errors import CodegenError
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe as TaskLaunchRecipe


def propose(node, context):
    """Select a direct implementation for the opt-in shared-preparation path."""
    from flagmega.codegen.triton.candidates.core import TritonCandidateProposal

    family = OPS.get(node.op)
    if (family not in FAMILIES or node.metadata.get("iq4_q8_sharing") != "same-source"
            or context.codegen_backend not in (None, "triton") or context.target.codegen_architecture != "sm120"):
        return None
    from flagmega.ir.types.distributed_inference import tensor_of

    rows = tensor_of(context.module.node_map[node.inputs[0]].type).shape[0].fixed_value
    variant = variant_for(family, rows)
    if variant is None:
        return None
    implementation = context.implementation_model.implementation(f"tir.{family}.{variant}")
    if implementation is None:
        raise CodegenError(f"SM120 {variant} was not installed for this compilation.")
    params = parameters(family, node.attrs, rows=rows, variant=variant)
    candidate = context.configure_implementation(implementation, semantic_parameters=params)
    return TritonCandidateProposal((candidate,), candidate.id)


def implementations():
    from flagmega.codegen.triton.implementation import TritonImplementation

    return tuple(TritonImplementation(
        f"tir.{family}.{variant}", family, variant,
        requires=("ptx",), facts={"internal_grid_barriers": 0, "required_codegen_backend": "triton"},
    ) for family in FAMILIES for variant in VARIANTS)


def launch_geometries(candidate):
    from flagmega.ir import LaunchGeometry

    p = candidate.parameters
    if p.get("variant") not in VARIANTS:
        return ()
    variant = p["variant"]
    warps = _warp_counts(MultirowConfig(
        p.get("algorithm", "prepare" if p["family"] == "q8_1_prepare" else "dp4a"),
        p["num_warps"], p["maxnreg"], p["cache_mode"],
        rows_per_warp=p["rows_per_warp"], k_split=p.get("k_split", 1),
    ), variant)
    budgets = _register_budgets(p["family"], variant)
    return (
        *(LaunchGeometry(num_warps=w, base_candidate=candidate.id) for w in warps if w != p["num_warps"]),
        *(LaunchGeometry(maxnreg=r, base_candidate=candidate.id) for r in budgets if r != p["maxnreg"]),
    )
