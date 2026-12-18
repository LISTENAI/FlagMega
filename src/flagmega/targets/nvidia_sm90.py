# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility facade for PyFTT configured with an SM90 machine."""

from __future__ import annotations

from copy import copy
from dataclasses import replace

from flagmega.targets.pyftt import PyFttTarget
from flagmega.targets.ftt_options import FttTargetOptions
from flagmega.ir import DType, Placement, tensor_type
from flagmega.targets.nvidia import Sm90Capability
from flagmega.targets.nvidia.machine import NvidiaSm90Machine
from flagmega.targets.topology import (
    DeviceTopologyProfile,
    _rebind_tir_selection_policy,
    _reconfigure_topology_target,
)


class NvidiaSm90Target(PyFttTarget):
    """Legacy target spelling; graph policies are owned by :class:`PyFttTarget`."""

    name = "nvidia-sm90"
    policy_version = "pyftt-nvidia-sm90/v31"
    codegen_platform = "nvidia"
    codegen_architecture = "sm90"

    def __init__(
        self,
        capability: Sm90Capability | None = None,
        *,
        topology: DeviceTopologyProfile | str | None = None,
        options: FttTargetOptions | None = None,
        vectorization_policy=None,
        distribution_policy=None,
        selection_policy=None,
        bufferization_policy=None,
        packing_policy=None,
        tir_selection_policy=None,
        tir_lowering_policy=None,
        microkernel_selection_policy=None,
        triton_implementation_model=None,
    ) -> None:
        self._explicit_placement = options is not None
        machine = NvidiaSm90Machine(
            capability,
            topology=topology,
            implementation_model=triton_implementation_model,
        )
        active_options = options or machine.default_ftt_options()
        super().__init__(
            machine,
            target_name=self.name,
            policy_version=self.policy_version,
            options=active_options,
            vectorization_policy=vectorization_policy,
            distribution_policy=distribution_policy,
            selection_policy=selection_policy,
            bufferization_policy=bufferization_policy,
            packing_policy=packing_policy,
            tir_selection_policy=tir_selection_policy,
            tir_lowering_policy=tir_lowering_policy,
            microkernel_selection_policy=microkernel_selection_policy,
            triton_implementation_model=triton_implementation_model,
        )

    sm90_pdl_ordinary_decode = False

    def for_module(self, module):
        from flagmega.codegen.triton.candidates import default_triton_candidate_registry
        from flagmega.codegen.triton.renderers.attention.sm90_pdl_frontend import (
            RmsQkvProjCandidateProvider, RopeKvCacheGqaDecodeCandidateProvider,
        )
        from flagmega.codegen.triton.selection import TritonTirSelectionPolicy
        from flagmega.ir.decode_contract import supports_sm90_pdl_ordinary_decode

        if not supports_sm90_pdl_ordinary_decode(module, self):
            return self
        target = copy(self)
        target.sm90_pdl_ordinary_decode = True
        registry = default_triton_candidate_registry()
        registry.add(RmsQkvProjCandidateProvider())
        registry.add(RopeKvCacheGqaDecodeCandidateProvider())
        target.tir_selection_policy = TritonTirSelectionPolicy(target._annotate_pdl_workspaces, registry)
        return target

    def _annotate_pdl_workspaces(self, node, candidates, module, *, mesh_hierarchy):
        candidates = self.machine.annotate_workspaces(node, candidates, module, mesh_hierarchy=mesh_hierarchy)
        kinds = {node.op for node in module.nodes}
        if {"nn.rms_qkv_proj", "nn.matmul_residual", "nn.rms_dense_matmul_glu"} <= kinds:
            scratch = {"name": "norm_sum_sq_shards", "type": tensor_type(DType.FLOAT32, (64,)),
                       "memory_space": "workspace", "alignment": 128, "lifetime": "persistent_zeroed"}
            candidates = tuple(
                replace(candidate, parameters={**candidate.parameters, "workspaces": (
                    *candidate.parameters.get("workspaces", ()), scratch)})
                if (candidate.parameters.get("family"), candidate.parameters.get("variant")) ==
                ("sm90_pdl_gemv", "rms_lm_head_argmax") else candidate
                for candidate in candidates
            )
        counter = {"name": "gqa_arrival_counter", "type": tensor_type(DType.INT32, (1,)),
                   "memory_space": "workspace", "alignment": 128, "lifetime": "persistent_zeroed"}

        def annotate_gqa(candidate):
            parameters = candidate.parameters
            if (parameters.get("family"), parameters.get("variant")) != ("rope_kv_cache_gqa_decode", "sm90_pdl"):
                return candidate
            workspaces = (*parameters.get("workspaces", ()), counter)
            split_kv = parameters.get("split_kv", 1)
            if split_kv > 1:
                from flagmega.ir import logical_type

                _, heads, width = logical_type(module.node_map[node.inputs[0]].type).shape
                workspaces += (
                    {"name": "gqa_split_partials", "type": tensor_type(DType.FLOAT32, (heads, split_kv, width + 4)),
                     "memory_space": "workspace", "alignment": 128, "lifetime": "invocation"},
                    {"name": "gqa_split_arrival", "type": tensor_type(DType.INT32, (heads,)),
                     "memory_space": "workspace", "alignment": 128, "lifetime": "persistent_zeroed"},
                )
            if (parameters.get("fuse_output_projection", False) and not parameters.get("small_cache_fallback")
                    and "nn.matmul_residual" in kinds):
                workspaces += tuple(
                    {"name": name, "type": tensor_type(DType.INT64, (size,)),
                     "memory_space": "workspace", "alignment": 128, "lifetime": "persistent_zeroed"}
                    for name, size in (("pdl_layer_epoch", 1), ("gqa_oproj_ready", 4))
                )
            return replace(candidate, parameters={**parameters, "workspaces": workspaces})

        return tuple(annotate_gqa(candidate) for candidate in candidates)

    def register_auto_distributed_candidate_providers(self, registry):
        from flagmega.codegen.triton.renderers.attention.sm90_pdl_frontend import (
            RmsQkvProjDistribution, RopeKvCacheGqaDecodeDistribution,
        )
        from flagmega.passes.auto_distributed.providers import BroadcastCandidateProvider

        super().register_auto_distributed_candidate_providers(registry)
        registry.add(BroadcastCandidateProvider(frozenset({
            "nn.matmul_residual", "nn.rms_dense_matmul_glu", "nn.rms_lm_head_argmax",
        })))
        registry.add(RmsQkvProjDistribution(frozenset({"nn.rms_qkv_proj"})))
        registry.add(RopeKvCacheGqaDecodeDistribution(frozenset({"nn.rope_kv_cache_gqa_decode"})))

    def form_dsa_attention(self, module):
        from flagmega.passes.graph.attention.form_dsa_attention import form_dsa_attention_blocks

        if (getattr(self, "codegen_backend", None) in (None, "triton")
                and any(impl.variant == "gqa_split_kv"
                        for impl in self.triton_implementation_model.find("dsa_paged_attention", mode="decode"))
                and self.triton_implementation_model.find("rms_norm_rope", mode="decode")):
            return form_dsa_attention_blocks(module)
        return module

    def register_iq4_q8_preparation_passes(self, registry) -> None:
        super().register_iq4_q8_preparation_passes(registry)
        candidates = getattr(self.tir_selection_policy, "registry", None)
        if candidates is not None and candidates.provider_for("math.q8_1_prepare") is not None:
            registry.add("InsertIQ4Q8Preparation", "insert-iq4-q8-preparation")
        registry.add("FormHyperInject", "form-hyper-inject")
        registry.add("FormDsaAttention", "form-dsa-attention")
        registry.add("FormInterleavedProjection", "form-interleaved-projection")
        if getattr(self, "codegen_backend", None) in (None, "triton"):
            registry.add("FormDenseLinear", "form-dense-linear")
            registry.add("FuseRoutedExpertBanks", "fuse-routed-expert-banks")
            registry.add("FormHcPre", "form-hc-pre")
            registry.add("FuseSharedExpertAndInject", "fuse-shared-expert-and-inject")

    def with_placement(self, placement: Placement) -> "NvidiaSm90Target":
        """Return the same SM90 policy with one explicit physical placement.

        Placement is a target configuration, so it is applied before
        distribution proposal and participates in candidate identities.  The
        target is rebuilt instead of mutating its distribution policy after
        the pipeline has started.
        """
        if not isinstance(placement, Placement):
            raise TypeError("placement must be a Placement")
        options = replace(self.options, placements=(placement,))
        configured = type(self)(
            self.machine.capability,
            topology=self.machine.topology,
            options=options,
            triton_implementation_model=self.triton_implementation_model,
        )
        return _rebind_tir_selection_policy(self, configured)

    def with_topology(self, topology: DeviceTopologyProfile | str) -> "NvidiaSm90Target":
        return _reconfigure_topology_target(self, topology)
