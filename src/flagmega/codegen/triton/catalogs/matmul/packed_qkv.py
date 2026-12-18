# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tiled-output variants of the owner-local PackedQKV transfer contract."""

from dataclasses import replace

from flagmega.dialects.hardware.nvidia.sm90.ops.shared_layout import align_shared_workspaces
from flagmega.ir import T, tensor_type


def packed_qkv_n_tiled_implementations(partial_mma):
    result = []
    contract = dict(partial_mma.contract)
    del contract["required_local_output_extent"]
    for kind in ("gemv", "mma"):
        for descriptor in ("single", "table"):
            block_n, block_k, stages = 64, 64, 2
            shape = ((1,) if descriptor == "single" else ()) + (block_n // 8, block_k // 16, 2, 64)
            workspaces = (T.shared_workspace_descriptor(
                "rhs_stage", tensor_type("bfloat16", (stages, *shape)), 128, matrix_compatible=True),
                partial_mma.shared_workspaces[1])
            parameters = {**partial_mma.parameters, "block_n": block_n, "block_k": block_k,
                          "num_stages": stages, "descriptor_kind": descriptor, "n_tiling": True}
            facts = dict(partial_mma.facts)
            if kind == "gemv":
                parameters["reduction_group"] = 32
                facts.pop("matrix_primitive")
            result.append(replace(
                partial_mma,
                id=f"tir.qkv_parallel_linear.packed_partial_{kind}_n_tiled_{descriptor}_pipeline",
                variant=f"packed_{kind}_smem_pipeline", parameters=parameters, contract=contract, facts=facts,
                requires=tuple(value for value in partial_mma.requires if kind == "mma" or value != "mma_v3"),
                shared_workspaces=align_shared_workspaces(workspaces),
                transfer_pipeline=replace(partial_mma.transfer_pipeline, capacity=stages),
            ))
            direct_contract = {key: value for key, value in contract.items() if key not in {
                "required_local_reduction_extent", "requires_uniform_full_input_reduction_tiles"}}
            direct_contract["requires_matching_packed_extents"] = True
            result.append(replace(
                result[-1],
                id=f"tir.qkv_parallel_linear.packed_partial_{kind}_n_tiled_{descriptor}_direct_pipeline",
                parameters={**parameters, "direct_lhs": True}, contract=direct_contract,
                shared_workspaces=align_shared_workspaces(workspaces[:1]),
                transfer_pipeline=replace(result[-1].transfer_pipeline, consumer_shared_workspace_indices=()),
            ))
    return tuple(result)


def packed_qkv_hopper_tma_implementations(base):
    """Use a four-slot ring of 16 KiB weight tiles."""
    stages, block_n, block_k = 4, 64, 128
    weight_stage = T.shared_workspace_descriptor(
        "rhs_stage", tensor_type("bfloat16", (stages, block_n // 8, block_k // 16, 2, 64)),
        128, matrix_compatible=True,
    )
    direct = replace(
        base, id="tir.qkv_parallel_linear.packed_partial_gemv_tma_bk128_c4",
        parameters={**base.parameters, "block_n": block_n, "block_k": block_k, "num_stages": stages},
        shared_workspaces=align_shared_workspaces((weight_stage,)),
        transfer_pipeline=replace(base.transfer_pipeline, capacity=stages),
    )

    # The consumer loads one complete local activation tile before entering
    # the N loop. The workspace and candidate's K contract share this extent.
    local_k = 2 * block_k
    activation_stage = T.shared_workspace_descriptor(
        "lhs_stage", tensor_type("bfloat16", (1, local_k)), 128, matrix_compatible=True,
    )
    rms = replace(
        direct, id="tir.qkv_parallel_linear.rms_packed_gemv_tma_bk128_c4",
        parameters={**direct.parameters, "direct_lhs": False, "stage_rms": True},
        contract={**direct.contract, "required_input_lanes": None, "required_local_reduction_extent": local_k},
        shared_workspaces=align_shared_workspaces((weight_stage, activation_stage)),
        transfer_pipeline=replace(direct.transfer_pipeline, consumer_shared_workspace_indices=(1,)),
    )
    return direct, rms


def packed_qkv_ordered_implementations(partial_mma):
    """Keep the fused transfer pipeline and one accumulator across all K."""
    variants = packed_qkv_n_tiled_implementations(partial_mma)
    base = next(value for value in variants if value.id == (
        "tir.qkv_parallel_linear.packed_partial_mma_n_tiled_table_direct_pipeline"))
    contract = {key: value for key, value in base.contract.items() if key not in {
        "required_output_partial_reduce_op", "requires_partial_axes_match_input_reduction_ownership"}}
    contract.update(reduction_order="mma_k16", required_output_dtype="bfloat16")
    facts = {key: value for key, value in base.facts.items() if key != "produces_sum_partials"}
    pipelined = replace(
        base, id="tir.qkv_parallel_linear.packed_ordered_mma_table_pipeline",
        contract=contract, facts={**facts, "ordered_mma_accumulation": True})
    from flagmega.codegen.triton.implementation import TritonImplementation
    tiled = TritonImplementation(
        "tir.qkv_parallel_linear.packed_ordered_mma", "qkv_parallel_linear", "packed_ordered_mma",
        {"block_k": 128, "tile_n": 16},
        {"input_kind": "fused_rhs", "rhs_layout": "k_major", "reduction_order": "mma_k16",
         "required_input_dtype": "bfloat16", "required_weight_dtype": "bfloat16"},
        requires=("mma_v3",), facts={"ordered_mma_accumulation": True})
    return pipelined, tiled
