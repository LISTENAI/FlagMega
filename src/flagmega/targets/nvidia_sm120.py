# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 profile for RTX 5060 Ti native quantized kernels."""

from copy import copy
from dataclasses import dataclass, replace
from typing import ClassVar

from flagmega.ir import Placement
from flagmega.targets.nvidia.capability import Sm90Capability
from flagmega.targets.nvidia.machine import NvidiaSm90Machine
from flagmega.targets.pyftt import PyFttTarget
from flagmega.targets.topology import (
    DeviceTopologyProfile,
    RTX_5060TI_36SM,
    _reconfigure_topology_target,
    bound_transfer_pipeline_to_shared_memory,
    resolve_device_topology,
)


# Entries are (BM, BN, BK, warps, pipeline stages, GROUP_M).
SM120_PROJECTION_TILES = {
    "nvfp4": (128, 128, 128, 4, 3, 1),
    "nvfp4_wide": (128, 256, 128, 8, 3, 8),
    "nvfp4_long_k": (128, 128, 128, 4, 3, 1),
    "nvfp4_small": (64, 64, 128, 4, 1, 1),
    "dense": (32, 64, 32, 4, 1, 1),
    "dense_small": (16, 64, 32, 4, 1, 1),
    "quantize": {"num_warps": 4, "groups_per_cta": 64, "max_ctas": 0},
    "swizzled_scales": frozenset({"nvfp4", "nvfp4_wide", "nvfp4_long_k", "nvfp4_small"}),
}


@dataclass(frozen=True)
class Sm120Capability(Sm90Capability):
    compute_major: ClassVar[int] = 12
    # The target declares its source-level option ABI for offline compilation.
    # Runtime preparation checks the installed NVIDIA compiler separately.
    supported_program_compile_options: ClassVar[frozenset[str]] = (
        Sm90Capability.supported_program_compile_options | {"enable_static_shared"}
    )
    schema: ClassVar[str] = "flagmega.nvidia-sm120-capability/v1"
    compute_capability: tuple[int, int] = (12, 0)
    max_threads_per_sm: int = 1536
    max_shared_memory_bytes: int = 101376
    supports_tma: bool = True
    supports_warp_specialize: bool = True
    # WGMMA is sm_90a-only; sm_120 has no Hopper MMA v3.
    supports_mma_v3: bool = False


class NvidiaSm120Machine(NvidiaSm90Machine):
    """Reuse portable NVIDIA services with SM120 resource limits."""

    name = "nvidia-sm120"
    policy_version = "nvidia-sm120-machine/v1"
    codegen_architecture = "sm120"

    def __init__(
        self, capability=None, *, topology: DeviceTopologyProfile | str | None = None,
        implementation_model=None,
    ):
        super().__init__(
            capability or Sm120Capability(),
            topology=resolve_device_topology(topology, default=RTX_5060TI_36SM, expected_platform="nvidia"),
            implementation_model=implementation_model,
        )

    def triton_implementation_model(self, supplied=None):
        if supplied is not None or self._implementation_model is not None:
            return super().triton_implementation_model(supplied)
        from flagmega.codegen.triton.renderers.moe.routed import implementations
        from flagmega.codegen.triton.candidates.moe.fp32_router_logits import SM120_IMPLEMENTATION
        from flagmega.codegen.triton.candidates.recurrent.gdn_head_cta import SM120_IMPLEMENTATION as GDN_HEAD_CTA

        from flagmega.codegen.triton.renderers.quantized.iq4_q8_sm120 import implementations as iq4_q8
        from flagmega.codegen.triton.renderers.recurrent.gdn_fused_q8_metadata import IMPLEMENTATIONS as GDN_FUSED_Q8
        from flagmega.codegen.triton.renderers.attention.gqa_decode_attn_metadata import (
            SM120_GQA_DECODE_IMPLEMENTATION, SM120_GQA_DECODE_MULTIROW_IMPLEMENTATION,
        )
        from flagmega.codegen.triton.renderers.norm.norm_q8_sm120_metadata import IMPLEMENTATIONS as NORM_Q8
        from flagmega.codegen.triton.renderers.sampling.greedy_sample_sm120 import IMPLEMENTATION as GREEDY_SAMPLE
        from flagmega.targets.nvidia.ops.recurrent.gdn import gdn_sm120_implementations

        from flagmega.codegen.triton.implementation import TritonImplementation
        from flagmega.codegen.triton.families.sm120_projection import implementations as projections

        from flagmega.codegen.triton.families.static_tensor import sm120_implementations

        image = sm120_implementations()
        base = super().triton_implementation_model()
        bounded = tuple(bound_transfer_pipeline_to_shared_memory(value, self.capability)
            for value in (*base.implementations, *implementations(), SM120_IMPLEMENTATION, GDN_HEAD_CTA))
        bounded = tuple(
            replace(value, parameters={**value.parameters, "elements_per_program": 1024})
            if value.id == "tir.embedding.decode" else
            replace(value, parameters={**value.parameters, "shared_memory_bytes": self.capability.max_shared_memory_bytes})
            if value.family == "dsa_paged_attention" and value.variant == "gqa_split_kv" else value
            for value in bounded
        )
        int8_projection = TritonImplementation(
            "tir.block_fp8.sm120_int8", "block_fp8", "simt",
            {"tile_n": 16, "int8_chunk_k": 512, "int8_shape_tuning": True, "hc_epilogue_fusion": True},
            {"weight_storage": "int8"}, facts={"required_codegen_backend": "triton"},
        )
        int8_reuse = replace(
            int8_projection, id="tir.block_fp8.sm120_int8_reuse",
            parameters={**int8_projection.parameters, "int8_reuse_rows": True},
        )
        nvfp4_projection = TritonImplementation(
            "tir.block_fp8.sm120_nvfp4", "block_fp8", "simt", {"tile_n": 4, "nvfp4_gemv": True},
            {"weight_storage": "nvfp4"}, facts={"required_codegen_backend": "triton"},
        )
        bounded += (int8_projection, int8_reuse, nvfp4_projection)
        flash_attention = TritonImplementation(
            "tir.sequence_attention.sm120_flash", "sequence_attention", "sm120_flash",
            {"num_warps": 4, "block_m": 64, "num_stages": 1,
             "mma_warps_m": 4, "mma_warps_n": 1, "flash_sm120": True},
            {"indexing": "local", "flash_sm120": True},
            facts={"compact_tensor_tasks": True, "flash_sm120": True, "use_default_ptxas_occupancy": True},
        )
        gdn = tuple(gdn_sm120_implementations())
        return replace(
            base, name="nvidia-sm120", _cost_model_preferences=None,
            preferences={
                **base.preferences,
                **{impl.family: (impl.id, f"tir.{impl.family}.local") for impl in image},
                "gdn_convolution": (gdn[0].id, *base.preferences["gdn_convolution"]),
                "gdn_recurrent": (*(impl.id for impl in gdn[1:]), *base.preferences["gdn_recurrent"]),
                "gdn_fused_q8": tuple(impl.id for impl in GDN_FUSED_Q8),
                "greedy_sample": (GREEDY_SAMPLE.id, *base.preferences["greedy_sample"]),
                "sequence_attention": (flash_attention.id, "tir.sequence_attention.sm120_chunked",
                                       "tir.sequence_attention.local"),
            },
            implementations=(*bounded, *projections(), *image,
                             *iq4_q8(), *gdn, SM120_GQA_DECODE_IMPLEMENTATION, SM120_GQA_DECODE_MULTIROW_IMPLEMENTATION,
                             *GDN_FUSED_Q8,
                             GREEDY_SAMPLE, *NORM_Q8, flash_attention),
        )


class NvidiaSm120Target(PyFttTarget):
    name = "nvidia-sm120"
    policy_version = "pyftt-nvidia-sm120/v1"
    codegen_platform = "nvidia"
    codegen_architecture = "sm120"

    def __init__(
        self, capability=None, *, topology: DeviceTopologyProfile | str | None = None, options=None, **policies,
    ):
        self._explicit_placement = options is not None
        super().__init__(
            NvidiaSm120Machine(capability, topology=topology),
            target_name=self.name,
            policy_version=self.policy_version,
            options=options,
            **policies,
        )

    ordinary_decode = False
    fp32_residual_fusions = False

    def for_module(self, module):
        from flagmega.codegen.triton.candidates import default_triton_candidate_registry
        from flagmega.codegen.triton.renderers.recurrent.gdn_fused_q8_metadata import GdnFusedQ8CandidateProvider
        from flagmega.codegen.triton.renderers.attention.gqa_decode_attn_metadata import GqaDecodeCandidateProvider
        from flagmega.codegen.triton.renderers.quantized.iq4_q8_sm120 import Sm120Iq4Q8CandidateProvider
        from flagmega.codegen.triton.renderers.norm.norm_q8_sm120_metadata import (
            FUSED_OPS, Sm120NormApplyCandidateProvider,
            Sm120NormQ8CandidateProvider,
            Sm120NormStatsCandidateProvider,
        )
        from flagmega.codegen.triton.selection import TritonTirSelectionPolicy
        from flagmega.ir.decode_contract import supports_sm120_ordinary_decode

        metadata = module.metadata
        share_preparation = metadata.get("iq4_q8_share_same_source") is True
        shared_insertion = metadata.get("iq4_q8_insertion", {}).get("sharing") == "same-source"
        ordinary = (not metadata.get("kernel_program_partition")
                    and supports_sm120_ordinary_decode(metadata))
        has_gdn_fused = any(node.op == "nn.gdn_fused_q8" for node in module.nodes)
        has_gqa = any(node.op == "nn.gqa_decode_attn" for node in module.nodes)
        has_fused_norm = any(node.op in FUSED_OPS for node in module.nodes)
        has_q8_prepare = any(node.op == "math.q8_1_prepare" for node in module.nodes)
        has_explicit_native = has_gdn_fused or has_gqa or has_fused_norm or (has_q8_prepare and not shared_insertion)
        if (getattr(self, "codegen_backend", None) not in (None, "triton")
                or self.options.placements != (Placement((1,), "x", "b"),)
                or not (ordinary or has_explicit_native or share_preparation)):
            return self
        target = copy(self)
        target.ordinary_decode = ordinary
        target.fp32_residual_fusions = ordinary and metadata.get("fp32_residual_fusions") is True
        target.enable_iq4_q8_preparation = (ordinary or share_preparation) and not (has_q8_prepare or has_gdn_fused)
        if ordinary or has_explicit_native:
            registry = default_triton_candidate_registry(
                add_norm_stats_provider=Sm120NormQ8CandidateProvider() if ordinary or has_fused_norm else None,
                norm_stats_provider=Sm120NormStatsCandidateProvider() if ordinary else None,
                norm_apply_provider=Sm120NormApplyCandidateProvider() if ordinary else None,
            )
            registry.add(Sm120Iq4Q8CandidateProvider())
            if ordinary or has_gqa:
                registry.add(GqaDecodeCandidateProvider())
            if ordinary or has_gdn_fused:
                registry.add(GdnFusedQ8CandidateProvider())
            target.tir_selection_policy = TritonTirSelectionPolicy(self.machine.annotate_workspaces, registry)
        return target

    def register_iq4_q8_preparation_passes(self, registry) -> None:
        super().register_iq4_q8_preparation_passes(registry)
        if getattr(self, "enable_iq4_q8_preparation", False):
            registry.add("InsertIQ4Q8Preparation", "insert-iq4-q8-preparation")
        if self.fp32_residual_fusions:
            registry.add("FormHyperInject", "form-hyper-inject")
            registry.add("FormDsaAttention", "form-dsa-attention")
            registry.add("FormHcPre", "form-hc-pre")
            registry.add("FuseSharedExpertAndInject", "fuse-shared-expert-and-inject")

    def form_dsa_attention(self, module):
        from flagmega.passes.graph.attention.form_dsa_attention import form_dsa_attention_blocks

        return form_dsa_attention_blocks(module) if self.fp32_residual_fusions else module

    def lower_to_tir(self, module):
        if module.metadata.get("sm120_bf16_residual_rounding"):
            from flagmega.ir import verify_module

            module = verify_module(replace(module, nodes=tuple(
                replace(node, attrs={**node.attrs, "round_output_bf16": True})
                if node.op in ("nn.hyper_inject", "nn.gated_residual_inject") else node
                for node in module.nodes)))
        if module.metadata.get("sm120_nvfp4_overlap_gather"):
            from flagmega.passes.graph.moe.schedule_expert_gather import schedule_expert_gather

            module = schedule_expert_gather(module)
        return super().lower_to_tir(module)

    def register_auto_distributed_candidate_providers(self, registry):
        from flagmega.codegen.triton.renderers.quantized.iq4_q8_warp_row_renderer import register_distribution
        from flagmega.ir.ops.math._iq4_q8 import OPS
        from flagmega.passes.auto_distributed.providers import BroadcastCandidateProvider

        super().register_auto_distributed_candidate_providers(registry)
        if self.options.placements != (Placement((1,), "x", "b"),):
            return
        if self.ordinary_decode or self.tir_selection_policy.registry.provider_for("nn.gdn_fused_q8") is not None:
            from flagmega.codegen.triton.renderers.recurrent.gdn_fused_q8_metadata import distributed_provider
            registry.add(distributed_provider())
        if self.tir_selection_policy.registry.provider_for("nn.gqa_decode_attn") is not None:
            from flagmega.codegen.triton.renderers.attention.gqa_decode_attn_metadata import distributed_provider

            registry.add(distributed_provider())
        from flagmega.codegen.triton.renderers.norm.norm_q8_sm120_metadata import FUSED_OPS

        fused_norms = frozenset(op for op in FUSED_OPS
                                if self.tir_selection_policy.registry.provider_for(op) is not None)
        if fused_norms:
            registry.add(BroadcastCandidateProvider(fused_norms))
        if self.ordinary_decode or any(self.tir_selection_policy.registry.provider_for(op) is not None for op in OPS):
            unregistered = frozenset(op for op in OPS if registry.try_get(op) is None)
            if unregistered:
                registry.add(BroadcastCandidateProvider(unregistered))
        else:
            register_distribution(registry)
            remaining = frozenset(op for op in OPS if registry.try_get(op) is None)
            if remaining:
                registry.add(BroadcastCandidateProvider(remaining))

    def launch_geometry_candidates(self, module, node, candidates, default_candidate):
        from flagmega.codegen.triton.renderers.quantized.iq4_q8_warp_row_renderer import launch_geometries

        return (*super().launch_geometry_candidates(module, node, candidates, default_candidate),
                *(geometry for candidate in candidates for geometry in launch_geometries(candidate)))

    def with_placement(self, placement: Placement) -> "NvidiaSm120Target":
        """Reconfigure distribution before proposal, retaining installed kernels."""
        if not isinstance(placement, Placement):
            raise TypeError("placement must be a Placement")
        return _reconfigure_topology_target(self, self.machine.topology, placement=placement)

    def with_topology(self, topology: DeviceTopologyProfile | str) -> "NvidiaSm120Target":
        return _reconfigure_topology_target(self, topology)
