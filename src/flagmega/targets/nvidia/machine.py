# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA SM90 physical target-machine profile.

This module contains machine choices only.  It does not register graph rewrite,
packing, vectorization, or distribution rules.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

from flagmega.ir import IRModule, tensor_type
from flagmega.errors import IRVerificationError
from flagmega.targets.ftt_options import FttTargetOptions
from flagmega.targets.nvidia.capability import Sm90Capability, Sm89Capability
from flagmega.targets.portable_triton_implementations import (
    portable_triton_implementation_model,
)
from flagmega.targets.nvidia.launch import sm90_launch_parameters
from flagmega.targets.nvidia.memory import sm90_bufferization_options
from flagmega.targets.nvidia.package import sm90_codegen_package_plan
from flagmega.targets.selection import CapabilitySelectionPolicy
from flagmega.targets.topology import (
    DeviceTopologyProfile,
    H800_SXM_132SM,
    RTX_4090_128SM,
    bound_transfer_pipeline_to_shared_memory,
    cost_model_from_topology,
    default_cooperative_placement,
    resolve_device_topology,
)
from flagmega.passes.auto_distributed.reshard_cost import (
    DistributedReshardCostModel,
)
from flagmega.targets.nvidia.verifier import verify_sm90_module
from flagmega.targets.nvidia.workspaces import attach_workspace_requirements
from flagmega.targets.nvidia.shared_layout import verify_shared_workspaces


class NvidiaSm90Machine:
    """Physical services for an SM90 device, independent of FTT graph rules."""

    name = "nvidia-sm90"
    policy_version = "nvidia-sm90-machine/v4"
    codegen_platform = "nvidia"
    codegen_architecture = "sm90"

    def __init__(
        self,
        capability: Sm90Capability | None = None,
        *,
        topology: DeviceTopologyProfile | str | None = None,
        implementation_model=None,
    ) -> None:
        self.capability = capability or Sm90Capability()
        self.topology = resolve_device_topology(topology, default=H800_SXM_132SM, expected_platform="nvidia")
        if implementation_model is not None:
            verify_shared_workspaces(implementation_model)
        self._implementation_model = implementation_model

    def default_ftt_options(self) -> FttTargetOptions:
        # These are an editable backend configuration selected for this
        # machine profile, not constants embedded in any rule implementation.
        return FttTargetOptions(
            placements=(default_cooperative_placement(self.topology),),
            vector_lane_bytes=16,
            vector_max_axes=1,
            packing_vector_bytes=16,
            packing_k_pack=2,
        )

    def triton_implementation_model(self, supplied=None):
        return supplied or self._implementation_model or _sm90_implementation_model(
            hopper_decode=self.codegen_architecture == "sm90"
        )

    def bufferization_options(self):
        return sm90_bufferization_options(self.capability)

    def memory_synchronization_protocol(self, module):
        from collections.abc import Mapping
        from flagmega.ir.bufferization.synchronization_protocol import MemorySynchronizationProtocol
        # Derived machines such as COREX own a different lowering protocol.
        if self.codegen_platform != "nvidia":
            return None
        package = module.metadata.get("codegen_package_plan")
        if not isinstance(package, Mapping) or not isinstance(package.get("launch"), Mapping):
            return None
        cooperative = bool(package["launch"].get("cooperative_grid", False))
        # Matches TLE lowerGridBarrier's CTA arrival/acquire pair; a local
        # entry uses _common.stage_barrier's one debug_barrier instead.
        return MemorySynchronizationProtocol(
            "nvidia-sm90/tle-cooperative-grid/v1" if cooperative else "nvidia-sm90/local-entry/v1",
            2 if cooperative else 1,
        )

    def distributed_reshard_cost_model(self):
        operation_cost = self.distributed_operation_cost_model()
        return DistributedReshardCostModel(
            grid_synchronization_cost=operation_cost.grid_synchronization_cycles,
            operation_cost_model=operation_cost,
        )

    def distributed_operation_cost_model(self):
        return cost_model_from_topology(self.topology)

    def selection_policy(self, options: FttTargetOptions):
        del options
        return CapabilitySelectionPolicy()

    def annotate_workspaces(self, node, candidates, module, *, mesh_hierarchy):
        return attach_workspace_requirements(
            node,
            candidates,
            module,
            mesh_hierarchy=mesh_hierarchy,
            topology=getattr(self, "topology", None),
        )

    def plan_launch(self, module, kernel_nodes) -> dict[str, object]:
        return sm90_launch_parameters(module, kernel_nodes)

    def plan_codegen_package(
        self,
        module,
        kernel_nodes,
        options: FttTargetOptions,
    ) -> dict[str, object]:
        return sm90_codegen_package_plan(
            module,
            kernel_nodes,
            self.capability,
            options,
        )

    def verify(
        self,
        module: IRModule,
        *,
        target_name: str,
        target_backend: str,
        policy_version: str,
        target_options: FttTargetOptions,
        implementation_model,
    ) -> None:
        if module.stage in {
            "selected_tir",
            "canonicalized_tir",
            "microkernel_candidates",
            "selected_microkernels",
            "packaged_tir",
            "memory_placed_tir",
            "allocated_tir",
            "scheduled_tir",
            "synchronized_tir",
            "bufferized_tir",
        }:
            expected = {
                "target_backend": target_backend,
                "target_machine": self.name,
                "target_machine_policy": self.policy_version,
            }
            mismatches = {
                name: (value, module.metadata.get(name))
                for name, value in expected.items()
                if module.metadata.get(name) != value
            }
            if mismatches:
                raise IRVerificationError(
                    f"SM90 backend/machine identity differs from the active target: {mismatches}.",
                    stage=module.stage,
                )
        verify_sm90_module(
            module,
            self.capability,
            target_name=target_name,
            policy_version=policy_version,
            target_options=target_options,
            implementation_model=implementation_model,
        )


def _ordinary_decode_implementations():
    from flagmega.codegen.triton.implementation import TritonImplementation
    from flagmega.targets.nvidia.ops.matmul.split_n_gemv import split_n_lowp_gemv_implementations

    return (
        *split_n_lowp_gemv_implementations(),
        TritonImplementation("tir.greedy_sample.local_argmax", "greedy_sample", "distributed_argmax",
                            {"vocab_tile": 1024, "single_owner": True},
                            {"tie_break": "lowest_index", "single_owner": True}),
        TritonImplementation("tir.dense_matmul.warp_gemv", "dense_matmul", "warp_gemv",
                            {"tile_n": 4, "compute_num_warps": 4},
                            facts={"internal_grid_barriers": 0, "required_codegen_backend": "triton"}),
        TritonImplementation("tir.update_paged_attention_kv_cache.decode_local",
                            "update_paged_attention_kv_cache", "decode_local", {"elements_per_program": 128},
                            {"mode": "decode", "single_owner_ordinary": True}, facts={"internal_grid_barriers": 0}),
        TritonImplementation("tir.update_paged_attention_kv_cache_pair.decode_local",
                            "update_paged_attention_kv_cache_pair", "decode_local", {"elements_per_program": 128},
                            {"mode": "decode", "single_owner_ordinary": True}, facts={"internal_grid_barriers": 0}),
        *(TritonImplementation(f"tir.{family}.decode_local", family, "decode_local",
                               {"elements_per_program": 128}, {"mode": "decode", "single_owner_ordinary": True},
                               facts={"internal_grid_barriers": 0})
          for family in ("qkv_rope_with_cache", "gather_reduce_qkv_rope_with_cache")),
        TritonImplementation("tir.qsa_indexer.decode_phased", "qsa_indexer", "decode_phased",
                            {"groups_per_tile": 2, "score_tasks": 64, "compute_num_warps": 8},
                            {"mode": "decode", "single_owner_ordinary": True},
                            requires=("ptx",), facts={"internal_grid_barriers": 0, "phased_qsa": True}),
    )


@lru_cache(maxsize=1)
def _ordinary_portable_model():
    base = portable_triton_implementation_model()
    return replace(base, implementations=(*base.implementations, *_ordinary_decode_implementations()),
                   use_cost_model=True)


@lru_cache(maxsize=2)
def _sm90_implementation_model(*, hopper_decode=True):
    from flagmega.codegen.triton.renderers.attention.sm90_pdl_frontend import (
        SM90_PDL_RMS_QKV_IMPLEMENTATION, SM90_PDL_ROPE_KV_GQA_IMPLEMENTATION,
    )
    from flagmega.codegen.triton.implementation import TritonImplementation
    from flagmega.codegen.triton.candidates.moe.routed_bank_gate_up import SM90_IMPLEMENTATIONS as ROUTED_GATE_UP
    from flagmega.targets.nvidia.ops.quantized.block_fp8 import (
        Q5_K_DP4A, Q5_K_DP4A_ROW4, Q5_K_DP4A_V3, Q5_K_DP4A_V4, Q5_K_DP4A_WARP,
        Q6_K_DP4A, Q6_K_DP4A_Q8, Q6_K_Q8_PREPARE, iq4_xs_dp4a_implementations,
        iq4_xs_row_task_implementations,
    )
    from flagmega.targets.nvidia.ops.moe.routed_bank_down import ROUTED_BANK_DOWN
    from flagmega.targets.nvidia.ops.residual.gated_residual_inject import INJECT_IMPLEMENTATIONS
    from flagmega.targets.nvidia.ops.quantized.swiglu_block_scaled_matmul import SWIGLU_IMPLEMENTATIONS
    from flagmega.targets.nvidia.ops.matmul.split_k_dense_glu import split_k_dense_glu_implementations
    from flagmega.targets.nvidia.ops.matmul.sm90_pdl_gemv import sm90_pdl_gemv_implementations
    from flagmega.targets.nvidia.ops.recurrent.delta_rule import resident_delta_rule_implementations
    from flagmega.targets.nvidia.ops.recurrent.gdn import SM90_WHOLE_HEAD_IMPLEMENTATIONS, SM90_PHASED_IMPLEMENTATIONS, SM90_DIRECT_IMPLEMENTATIONS
    from flagmega.targets.nvidia.ops.attention.dsa_paged_attention import SM90_DSA_GQA_SPLIT_KV, SM90_RMS_NORM_ROPE
    from flagmega.targets.nvidia.ops.moe.sparse_experts_ordered import ordered_sparse_experts_implementations
    from flagmega.targets.nvidia.ops.matmul.split_n_gemv import split_n_fp32_gemv_implementations, staged_routing_warp_implementations
    from flagmega.targets.nvidia.ops.matmul.dense_matmul import (
        packed_mma_accumulator_implementations, packed_mma_norm_stats_implementations, ordered_mma_glu_implementations,
        packed_projection_argmax_implementations,
    )
    base = _ordinary_portable_model()
    pdl_gemv = sm90_pdl_gemv_implementations() if hopper_decode else ()
    pdl_embedding = (replace(
        base.implementation("tir.embedding.decode"), id="tir.embedding.decode_sm90_pdl",
        parameters={"elements_per_program": 2048},
    ),) if hopper_decode else ()
    # These GEMV tiles fit an eight-warp consumer. Requiring sixteen warps
    # enlarges every consumer in a persistent pipeline, where fixed device
    # calls prevent register redistribution to its state-heavy stages.
    eight_warp_gemv = {
        "tir.dense_matmul.split_k_n_packed_k_major_gemv_tn64",
        "tir.qkv_parallel_linear.packed_fused_gemv_tn256",
    }
    implementations = tuple(
        replace(value, facts={**value.facts, "ordered_mma_accumulation": True})
        if value.id == "tir.dense_matmul.packed_k_major_mma" else
        replace(value, parameters={**value.parameters, "bounded_accurate_trig": True})
        if value.family == "rotary_embedding" else
        replace(value, parameters={**value.parameters, "compute_num_warps": 8,
                                   "block_k": 128, "preserve_packed_layout": True})
        if value.family == "qkv_parallel_linear" and value.id in eight_warp_gemv else
        replace(value, parameters={**value.parameters, "compute_num_warps": 8})
        if value.id in eight_warp_gemv else value
        for value in base.implementations
    )
    cache_front = tuple(
        TritonImplementation(
            f"tir.packed_qkv_cache_front.decode_s{slices}", "packed_qkv_cache_front", "decode",
            {"owner_slices": slices}, {"mode": "decode"},
            requires=("cooperative_grid", "grid_sync"),
            facts={"internal_grid_barriers": 1, "required_codegen_backend": "triton"},
        )
        for slices in (8, 4, 1)
    ) if hopper_decode else ()
    from flagmega.targets.nvidia.ops.matmul.packed_qkv import packed_qkv_hopper_tma_implementations
    qkv_pipeline = packed_qkv_hopper_tma_implementations(next(
        value for value in implementations
        if value.id == "tir.qkv_parallel_linear.packed_partial_gemv_n_tiled_table_direct_pipeline"
    )) if hopper_decode else ()
    norm_stats = base.implementation(
        "tir.dense_matmul.packed_tensor_descriptor_table_smem_pipeline_gemv_norm_stats"
    )
    weight_stage, = norm_stats.shared_workspaces
    norm_stats_three_stage = replace(
        norm_stats,
        id=norm_stats.id + "_three_stage",
        parameters={**norm_stats.parameters, "retain_activations": True, "reduction_group": 128},
        contract={**norm_stats.contract, "min_reduction_tiles": 8},
        shared_workspaces=(replace(weight_stage, type=tensor_type("bfloat16", (3, 64, 2, 2, 64))),),
        transfer_pipeline=replace(norm_stats.transfer_pipeline, capacity=3),
    )
    staged_norm_stats = base.implementation(norm_stats.id + "_lhs8192")
    norm_stats_async = replace(
        norm_stats_three_stage,
        id=norm_stats_three_stage.id + "_async",
        parameters={**norm_stats_three_stage.parameters, "block_k": 512, "num_stages": 4, "lhs_stage_extent": 8192,
                    "lhs_copy_tile": staged_norm_stats.parameters["lhs_stage_extent"], "lhs_copy_kind": "prefer_async"},
        contract={**norm_stats_three_stage.contract, "min_reduction_tiles": 16},
        requires=(*norm_stats_three_stage.requires, "async_copy"),
        shared_workspaces=(
            replace(weight_stage, type=tensor_type("bfloat16", (4, 32, 2, 2, 64))),
            staged_norm_stats.shared_workspaces[1],
        ),
        transfer_pipeline=replace(norm_stats_three_stage.transfer_pipeline, capacity=4, consumer_shared_workspace_indices=(1,)),
    )
    short_norm_stats = base.implementation(norm_stats.id + "_bk512_lhs2048")
    short_norm_stats_async = replace(
        short_norm_stats,
        id=short_norm_stats.id + "_async",
        parameters={**short_norm_stats.parameters,
                    "lhs_copy_tile": short_norm_stats.parameters["lhs_stage_extent"],
                    "lhs_copy_kind": "prefer_async"},
        requires=(*short_norm_stats.requires, "async_copy"),
    )
    ordered = (*packed_mma_accumulator_implementations(), *packed_mma_norm_stats_implementations())
    projection_argmax = packed_projection_argmax_implementations() if hopper_decode else ()
    norm_stats_variants = (short_norm_stats_async, norm_stats_async, norm_stats_three_stage) if hopper_decode else ()
    glu = ordered_mma_glu_implementations()
    recurrent = resident_delta_rule_implementations()
    experts = ordered_sparse_experts_implementations()
    split_glu = split_k_dense_glu_implementations()
    split_n = split_n_fp32_gemv_implementations()
    routing = staged_routing_warp_implementations()
    local_routing = base.preferences.get("staged_routing", tuple(
        value.id for value in base.find("staged_routing", indexing="local")))
    preferences = {
        **base.preferences,
        "rms_qkv_proj": (SM90_PDL_RMS_QKV_IMPLEMENTATION.id,),
        "rope_kv_cache_gqa_decode": (SM90_PDL_ROPE_KV_GQA_IMPLEMENTATION.id,),
        **({"sm90_pdl_gemv": tuple(value.id for value in pdl_gemv)} if pdl_gemv else {}),
        "dsa_paged_attention": (SM90_DSA_GQA_SPLIT_KV.id, *base.preferences["dsa_paged_attention"]),
        "rms_norm_rope": (SM90_RMS_NORM_ROPE.id,),
        "qkv_parallel_linear": (*(value.id for value in reversed(qkv_pipeline)),
                                *base.preferences["qkv_parallel_linear"]),
        **({"packed_qkv_cache_front": tuple(value.id for value in cache_front)} if cache_front else {}),
        "greedy_sample": ("tir.greedy_sample.local_argmax", *base.preferences["greedy_sample"]),
        "dense_matmul": (*(value.id for value in projection_argmax),
                         "tir.dense_matmul.split_n_gemv_tn1_bk1024_w4_ev",
                         "tir.dense_matmul.split_n_gemv_tn1_bk256_w4",
                         *((short_norm_stats_async.id, short_norm_stats.id) if hopper_decode else ()),
                         *(value.id for value in norm_stats_variants if value is not short_norm_stats_async),
                         *base.preferences["dense_matmul"],
                         "tir.dense_matmul.packed_k_major_mma", *(value.id for value in ordered)),
        "staged_routing": (*(value.id for value in routing), *local_routing),
        "dense_matmul_glu": (*base.preferences["dense_matmul_glu"], *(value.id for value in glu)),
        "gdn_recurrent": (*(impl.id for impl in reversed(SM90_PHASED_IMPLEMENTATIONS)),
                          *(impl.id for impl in SM90_DIRECT_IMPLEMENTATIONS), *base.preferences["gdn_recurrent"]),
        "block_fp8": ("tir.block_fp8.mma", Q6_K_DP4A_Q8.id, Q6_K_DP4A.id,
                      *(impl.id for impl in Q5_K_DP4A_V4),
                      *(impl.id for impl in iq4_xs_row_task_implementations() if impl.family == "block_fp8"),
                      "tir.block_fp8.gguf_simt", "tir.block_fp8.simt"),
        "gated_block_fp8": (*(impl.id for impl in iq4_xs_dp4a_implementations()
                              if impl.family == "gated_block_fp8" and impl.parameters.get("iq4_round_to_even")),
                            "tir.gated_block_fp8.simt"),
        "interleaved_projection": (*(impl.id for impl in iq4_xs_row_task_implementations()
                                     if impl.family == "interleaved_projection"), "tir.interleaved_projection.simt"),
        "routed_bank_gate_up": tuple(impl.id for impl in sorted(
            ROUTED_GATE_UP, key=lambda impl: (not impl.parameters.get("v4"), not impl.parameters.get("v3"),
                                             impl.parameters.get("fp32_simt", False)))),
        "routed_bank_down": tuple(impl.id for impl in sorted(
            ROUTED_BANK_DOWN, key=lambda impl: (impl.variant not in ("simt_iq4_xs_v4", "dp4a_q5_k_v4"),
                                               not impl.parameters.get("pre_load"),
                                               impl.parameters.get("weight_cache") != 1))),
        "swiglu_block_scaled_matmul": tuple(impl.id for impl in reversed(SWIGLU_IMPLEMENTATIONS)),
        "gated_residual_inject": tuple(impl.id for impl in reversed(INJECT_IMPLEMENTATIONS)),
        "kda_input_projection": ("tir.kda_input_projection.wgmma_local",
                                 *tuple(value for value in base.preferences.get("kda_input_projection", ())
                                        if value != "tir.kda_input_projection.wgmma_local")),
        "partitioned_linear": ("tir.partitioned_linear.wgmma_local",
                               *tuple(value for value in base.preferences.get("partitioned_linear", ())
                                      if value != "tir.partitioned_linear.wgmma_local")),
        "hc_pre_collapse": ("tir.hc_pre_collapse.local_t256", "tir.hc_pre_collapse.local",
                            "tir.hc_pre_collapse.local_t1024"),
        **{value.family: (value.id, *base.preferences[value.family]) for value in recurrent},
        **{value.family: (*base.preferences.get(value.family, tuple(
            item.id for item in base.implementations if item.family == value.family)), value.id)
           for value in experts},
        'split_k_dense_glu': tuple(value.id for value in split_glu),
    }
    row_tasks = (
        Q6_K_DP4A, Q6_K_DP4A_Q8, Q5_K_DP4A, Q5_K_DP4A_ROW4,
        *Q5_K_DP4A_WARP, *Q5_K_DP4A_V3, *Q5_K_DP4A_V4,
        *iq4_xs_dp4a_implementations(), *iq4_xs_row_task_implementations(),
    )
    row_tasks = tuple(replace(impl, facts={
        **impl.facts, "default_maxnreg": 48 if impl.parameters.get("prequantize_q8_1") else 64,
    }) for impl in row_tasks)
    implementations = tuple(
        replace(impl, facts={**impl.facts, "default_maxnreg": 64})
        if impl.family == "block_fp8" and impl.variant == "simt" else impl
        for impl in implementations
    )
    return replace(base, name="nvidia-sm90-ordered/v1", implementations=(
        *implementations, *pdl_gemv, *pdl_embedding, *cache_front, *qkv_pipeline, *norm_stats_variants,
        *ordered, *projection_argmax, *glu, *recurrent,
        *experts, *split_glu, *split_n, *routing,
        Q6_K_Q8_PREPARE, *row_tasks,
        *SM90_WHOLE_HEAD_IMPLEMENTATIONS, *ROUTED_GATE_UP, *ROUTED_BANK_DOWN,
        *SWIGLU_IMPLEMENTATIONS, *INJECT_IMPLEMENTATIONS,
        SM90_DSA_GQA_SPLIT_KV, SM90_RMS_NORM_ROPE,
        SM90_PDL_RMS_QKV_IMPLEMENTATION, SM90_PDL_ROPE_KV_GQA_IMPLEMENTATION,
    ), preferences=preferences, _cost_model_preferences=None)


class NvidiaSm89Machine(NvidiaSm90Machine):
    """Ada (sm_89) physical services -- reuses every SM90 graph service with an
    Ada capability (no TMA/wgmma), so selection picks portable GEMV kernels."""

    name = "nvidia-sm89"
    policy_version = "nvidia-sm89-machine/v4"
    codegen_platform = "nvidia"
    codegen_architecture = "sm89"

    def __init__(
        self, capability=None, *, topology: DeviceTopologyProfile | str | None = None, implementation_model=None,
    ) -> None:
        super().__init__(
            capability or Sm89Capability(),
            topology=resolve_device_topology(topology, default=RTX_4090_128SM, expected_platform="nvidia"),
            implementation_model=implementation_model,
        )

    def triton_implementation_model(self, supplied=None):
        model = supplied or self._implementation_model or _ordinary_portable_model()
        bounded = tuple(bound_transfer_pipeline_to_shared_memory(impl, self.capability)
                        for impl in model.implementations)
        return replace(model, implementations=bounded)


__all__ = ["NvidiaSm90Machine", "NvidiaSm89Machine"]
