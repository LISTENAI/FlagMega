# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM90 direct-bank gate/up task coverage."""

from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.ir.distributed_inference import tensor_of
from flagmega.ir.execution_mesh import ExecutionMeshKind, effective_execution_mesh
from flagmega.ir.launch_recipe import TaskLaunchRecipe

from flagmega.codegen.triton.candidates.core import TritonCandidateProposal


FAMILY = "routed_bank_gate_up"


def _implementation(tile, warps, pair_unroll, prefetch):
    if (tile, warps) == (8, 8) and pair_unroll == 2 and not prefetch:
        variant = "dp4a_iq4_xs"
    else:
        variant = f"dp4a_iq4_xs_t{tile}w{warps}"
        if pair_unroll != 2:
            variant += f"_u{pair_unroll}"
        if prefetch:
            variant += "_prefetch"
    return TritonImplementation(
        f"tir.{FAMILY}.{variant}",
        FAMILY,
        "dp4a_iq4_xs",
        {"tile_n": tile, "compute_num_warps": warps, "pair_unroll": pair_unroll,
         "prefetch": prefetch},
        {"architecture": "sm90"},
        requires=("ptx",),
        facts={"required_codegen_backend": "triton", "portable_triton": False,
               "source_memory_scope": "chip", "result_memory_scope": "chip",
               "default_maxnreg": 64, "launch_geometry": {"maxnreg": (40, 48, 56, 64)}},
    )


def _v3_implementation(tile, warps):
    return TritonImplementation(
        f"tir.{FAMILY}.dp4a_iq4_xs_v3_t{tile}w{warps}",
        FAMILY,
        "dp4a_iq4_xs",
        {"tile_n": tile, "compute_num_warps": warps, "v3": True,
         "cache": ".cs", "pre_load": True, "pipeline": True},
        {"architecture": "sm90"},
        requires=("ptx",),
        facts={"required_codegen_backend": "triton", "portable_triton": False,
               "source_memory_scope": "chip", "result_memory_scope": "chip",
               "default_maxnreg": 64, "launch_geometry": {"maxnreg": (40, 48, 56, 64)}},
    )


def _v4_implementation(tile, warps, fp32_simt, cache=".cs", no_smem=False):
    arithmetic = "simt" if fp32_simt else "dp4a"
    variant = f"{arithmetic}_iq4_xs_v4_t{tile}w{warps}"
    if cache != ".cs":
        variant += "_" + (cache[1:] or "default")
    if no_smem:
        variant += "_no_smem"
    return TritonImplementation(
        f"tir.{FAMILY}.{variant}",
        FAMILY,
        "dp4a_iq4_xs",
        {"tile_n": tile, "compute_num_warps": warps, "v4": True, "fp32_simt": fp32_simt,
         "cache": cache, "pre_load": not no_smem, "pipeline": not fp32_simt},
        {"architecture": "sm90"},
        requires=("ptx",),
        facts={"required_codegen_backend": "triton", "portable_triton": False,
               "source_memory_scope": "chip", "result_memory_scope": "chip",
               "default_maxnreg": 64, "launch_geometry": {"maxnreg": (40, 48, 56, 64)}},
    )


PIPELINE_GEOMETRIES = ((4, 4), (8, 4), (8, 8), (16, 4), (16, 8), (16, 16), (32, 8))


SM90_IMPLEMENTATIONS = tuple(
    _implementation(tile, warps, pair_unroll, prefetch)
    for tile, warps in ((8, 8), (4, 4), (8, 4), (16, 4), (16, 8))
    for pair_unroll in (2, 4)
    for prefetch in (False, True)
) + tuple(
    _v3_implementation(tile, warps)
    for tile, warps in ((8, 8), (8, 4), (16, 4), (16, 8), (32, 8), (32, 16))
) + tuple(
    _v4_implementation(tile, warps, fp32_simt)
    for tile, warps in ((8, 8), (8, 4), (16, 4), (16, 8), (16, 16), (32, 8), (32, 16))
    for fp32_simt in (False, True)
) + tuple(
    _v4_implementation(tile, warps, False, cache, no_smem)
    for tile, warps in PIPELINE_GEOMETRIES
    for cache in (".cs", ".cg", "")
    for no_smem in ((False, True) if tile == warps else (False,))
    if (tile, warps) == (4, 4) or cache != ".cs" or no_smem
)


class RoutedBankGateUpCandidateProvider:
    op_names = frozenset({"nn.routed_bank_gate_up"})

    def propose(self, node, context):
        mesh = effective_execution_mesh(context.module, node)
        if mesh is None or mesh.kind is not ExecutionMeshKind.DYNAMIC:
            return None
        if context.target.codegen_architecture != "sm90" or "ptx" not in context.target.capability.features:
            return None
        routes, rows = (dim.fixed_value for dim in tensor_of(node.type).shape)
        candidates = tuple(
            context.configure_implementation(implementation, semantic_parameters={
                "task_mapping": TaskLaunchRecipe(routes * rows, implementation.parameters["tile_n"],
                                                "ordinary").to_data(),
            })
            for implementation in context.implementations(FAMILY, architecture="sm90")
            if rows % implementation.parameters["tile_n"] == 0
        )
        if not candidates:
            return None
        default = context.choose_default(FAMILY, candidates, node=node, portable_fallback=candidates[0].id)
        return TritonCandidateProposal(candidates, default)
