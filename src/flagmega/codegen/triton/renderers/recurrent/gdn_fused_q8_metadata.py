# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Catalog entry for the two-launch SM120 GDN and Q8_1 region."""

from dataclasses import replace

from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.ir import DType

from flagmega.ir.ops.nn.recurrent.gdn_fused_q8 import GdnGeometry, geometry_from_types, native_geometry_supported


def workspaces_for(rows, conv_channels=10240, num_value_heads=48, value_dim=128):
    workspaces = {
        "normalized_qkv": (DType.FLOAT32, (conv_channels,)),
        "beta": (DType.FLOAT32, (num_value_heads,)),
        "gate": (DType.FLOAT32, (num_value_heads,)),
        "done": (DType.INT32, (num_value_heads,)),
        "core_scratch": (DType.FLOAT32, (num_value_heads, value_dim)),
    }
    return {name: (dtype, shape if rows == 1 or name == "done" else (rows, *shape))
            for name, (dtype, shape) in workspaces.items()}


WORKSPACES = workspaces_for(1)


def geometry_for_node(node, module):
    return geometry_from_types(*(module.node_map[node.inputs[i]].type for i in (0, 1, 3, 4)))


def conv_heads_per_cta(geometry):
    return 4 if geometry.rows > 1 and geometry == GdnGeometry(
        geometry.rows, 10240, 4, 16, 48, 128, 128, 5120,
    ) else 1


def convolution_tasks(geometry):
    return -(-geometry.conv_channels // (geometry.key_dim * conv_heads_per_cta(geometry)))


SM120_GDN_FUSED_Q8_IMPLEMENTATION = TritonImplementation(
    "tir.gdn_fused_q8.sm120_2launch_q8",
    "gdn_fused_q8",
    "sm120_2launch_q8",
    {"tile_state": (128, 8), "num_warps": 4, "maxnreg": 64},
    {"architecture": "sm120"},
    requires=("ptx",),
    facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0,
           "launch_geometry": {"num_warps": (2, 4), "maxnreg": (64, 80)}},
)


# The RTX 5060 Ti sweeps qualified the prep and core geometries at every row count.
SM120_GDN_FUSED_Q8_MULTIROW_IMPLEMENTATION = replace(
    SM120_GDN_FUSED_Q8_IMPLEMENTATION,
    id="tir.gdn_fused_q8.sm120_2launch_q8_m6",
    parameters={"tile_state": (128, 16), "num_warps": 4, "maxnreg": 128,
                "prep_grid": 68, "prep_num_warps": 4, "prep_maxnreg": 96,
                "unroll_m": True, "head_contiguous": False},
    facts={**SM120_GDN_FUSED_Q8_IMPLEMENTATION.facts,
           "launch_geometry": {"num_warps": (2, 4), "maxnreg": (64, 80, 96, 128)}},
)

def _generalized(implementation):
    return replace(
        implementation, id=f"{implementation.id}_general",
        parameters={key: value for key, value in implementation.parameters.items()
                    if key not in ("tile_state", "prep_grid")},
    )


_GENERAL_SINGLE = _generalized(SM120_GDN_FUSED_Q8_IMPLEMENTATION)
_GENERAL_MULTI = _generalized(SM120_GDN_FUSED_Q8_MULTIROW_IMPLEMENTATION)
IMPLEMENTATIONS = (
    SM120_GDN_FUSED_Q8_IMPLEMENTATION, SM120_GDN_FUSED_Q8_MULTIROW_IMPLEMENTATION,
    _GENERAL_SINGLE, _GENERAL_MULTI,
)


class GdnFusedQ8CandidateProvider:
    op_names = frozenset({"nn.gdn_fused_q8"})

    def propose(self, node, context):
        from flagmega.codegen.triton.candidates.core import TritonCandidateProposal

        geometry = geometry_for_node(node, context.module)
        rows = geometry.rows
        if not native_geometry_supported(geometry):
            return None
        spec = SM120_GDN_FUSED_Q8_IMPLEMENTATION if rows == 1 else SM120_GDN_FUSED_Q8_MULTIROW_IMPLEMENTATION
        tuned = geometry == GdnGeometry(rows, 10240, 4, 16, 48, 128, 128, 5120)
        if not tuned:
            spec = _GENERAL_SINGLE if rows == 1 else _GENERAL_MULTI
        implementation = context.implementation_model.implementation(spec.id)
        if implementation is None or context.codegen_backend not in (None, "triton"):
            return None
        tile_v = 8 if rows == 1 else 16
        parameters = {"tile_state": (geometry.key_dim, tile_v)}
        if rows > 1:
            parameters["prep_grid"] = geometry.num_value_heads + convolution_tasks(geometry)
        candidate = context.configure_implementation(implementation, semantic_parameters=parameters)
        return TritonCandidateProposal((candidate,), candidate.id)


def distributed_provider():
    from flagmega.passes.auto_distributed.providers import BroadcastCandidateProvider

    return BroadcastCandidateProvider(GdnFusedQ8CandidateProvider.op_names)
