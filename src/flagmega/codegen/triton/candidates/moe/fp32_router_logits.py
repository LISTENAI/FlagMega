# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 candidates for ordered decode and batched router projections."""

from flagmega.codegen.triton.candidates.core import TritonCandidateProposal
from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.errors import CodegenError
from flagmega.ir.ops.nn.moe.fp32_router_logits import Fp32RouterLogits
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.schemas.shape_bucket import BINDING_KEY, SPECULATIVE_VERIFY_ROLE
from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T
from flagmega.ir.types.data_type import DType
from flagmega.ir.types.dim_expr import DimCompareOp, ceil_div, dim_select, is_bounded_rows
from flagmega.ir.types.distributed_inference import tensor_of

FAMILY = "fp32_router_logits"
SM120_IMPLEMENTATION = TritonImplementation(
    "tir.fp32_router_logits.row_k256_v1",
    FAMILY,
    "row_k256_v1",
    {"tile_n": 1, "num_warps": 4, "enable_fp_fusion": False},
    {"architecture": "sm120"},
    requires=("ptx",),
    facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0},
)


SM120_MMA = TritonImplementation(
    "tir.fp32_router_logits.sm120_mma", FAMILY, "mma",
    {"tile_m": 16, "tile_n": 64, "tile_k": 64, "num_warps": 4},
    {"architecture": "sm120"},
    facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0},
)

SM120_WARP_FMA = TritonImplementation(
    "tir.fp32_router_logits.sm120_warp_fma", FAMILY, "warp_fma",
    {"tile_m": 4, "tile_n": 4, "tile_k": 512, "load_vector": 4, "num_warps": 4},
    {"architecture": "sm120"},
    facts={"required_codegen_backend": "triton", "internal_grid_barriers": 0},
)


class Fp32RouterLogitsCandidateProvider:
    op_names = frozenset({Fp32RouterLogits.op_name})

    def propose(self, node, context):
        matches = context.implementations(FAMILY, architecture="sm120")
        activation = tensor_of(context.module.node_map[node.inputs[0]].type)
        rows, hidden_axis = activation.shape
        width = tensor_of(node.type).shape[1].fixed_value
        verify = (context.module.metadata.get(BINDING_KEY, {}).get("role") == SPECULATIVE_VERIFY_ROLE
                  and is_bounded_rows(rows, max_rows=MAX_SMALL_T))
        if verify and not rows.is_fixed and 16 <= width <= 256:
            warp, = (implementation for implementation in matches if implementation.variant == "warp_fma")
            tokens_per_cta = warp.parameters["tile_m"]
            rows_per_cta = warp.parameters["tile_n"]
            tasks = ceil_div(rows, tokens_per_cta) * (-(-width // rows_per_cta))
            recipe = TaskLaunchRecipe(tasks, 1, "ordinary")
            candidate = context.configure_implementation(warp, semantic_parameters={"task_mapping": recipe.to_data()})
            return TritonCandidateProposal((candidate,), candidate.id)
        variant = "row_k256_v1" if rows.value == 1 else "mma"
        matches = tuple(implementation for implementation in matches if implementation.variant == variant)
        if len(matches) != 1:
            raise CodegenError("FP32 router logits require one SM120 native implementation.")
        if variant == "mma":
            implementation, = matches
            params = implementation.parameters
            verify_narrow = verify and width in (64, 256, 640) and hidden_axis.value == 2048
            wide_prefill = rows.maximum >= 256 and width >= 1024
            tile_m = 128 if wide_prefill else params["tile_m"]
            tile_n = 128 if wide_prefill else (32 if verify_narrow else params["tile_n"])
            tiles = {"mma_tile_m": tile_m, "mma_tile_n": tile_n} if wide_prefill else (
                {"mma_tile_n": tile_n, "mma_verify_pipeline": True} if verify_narrow else {}
            )
            if verify_narrow and width in (64, 256):
                tiles["mma_verify_unroll"] = 4
            row_tiles = ceil_div(rows, tile_m)
            if not verify and rows.maximum >= 2048 and (width, hidden_axis.value) == (256, 2048):
                threshold = 2048
                row_tiles = dim_select(rows, threshold, ceil_div(rows, 64), row_tiles, DimCompareOp.GREATER_OR_EQUAL)
                tiles["mma_large_rows"] = threshold
            tasks = rows * width if width < 16 else row_tiles * (-(-width // tile_n))
            if not verify and rows.maximum >= 256 and context.module.metadata.get("sm120_prefill_bf16_streams"):
                if width == 1 and activation.dtype == DType.BFLOAT16:
                    # The one-row scalar tile has the lowest measured graph time.
                    tasks = rows
                elif width >= 16:
                    tile_m = 64 if width == 256 else 128
                    tile_n = 32 if width <= 64 else 64
                    tiles.pop("mma_large_rows", None)
                    tiles.update(mma_tile_m=tile_m, mma_tile_n=tile_n, mma_prefill_stages=2 if width <= 64 else 3)
                    tasks = ceil_div(rows, tile_m) * (-(-width // tile_n))
            recipe = TaskLaunchRecipe(tasks, 1, "ordinary")
            candidate = context.configure_implementation(
                implementation, semantic_parameters={
                    "task_mapping": recipe.to_data(), **tiles, **({"mma_verify_fp32": True} if verify else {}),
                },
            )
            return TritonCandidateProposal((candidate,), candidate.id)
        hidden = hidden_axis.fixed_value
        if hidden < 2 or hidden % 2:
            return None
        tile = next((tile for tile in (256, 128, 64, 32) if hidden % tile == 0), 32)
        candidate = context.configure_implementation(matches[0], semantic_parameters={"tile_k": tile})
        return TritonCandidateProposal((candidate,), candidate.id)
