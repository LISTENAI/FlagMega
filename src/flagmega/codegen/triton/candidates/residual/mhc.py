# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega.errors import CodegenError
from flagmega.codegen.triton.candidates.core import TritonCandidateProposal
from flagmega.codegen.triton.candidates.core import _NamedFamilyCandidateProvider


class MhcCandidateProvider(_NamedFamilyCandidateProvider):
    """The hyper-connection stages: one replicated kernel family each."""

    op_names = frozenset({"nn.mhc_pre", "nn.mhc_post"})

    def propose(self, node, context):
        family = node.op.removeprefix("nn.")
        reduction = node.attrs.get("projection_reduction", "parallel") if node.op == "nn.mhc_pre" else "parallel"
        if reduction == "contiguous_tf32" and (
                getattr(context.target, "codegen_platform", None) != "nvidia"
                or getattr(context.target, "codegen_architecture", None) != "sm90"):
            raise CodegenError("mHC contiguous_tf32 requires the implemented SM90 WGMMA numerical contract.")
        if reduction == "stream_fma_128":
            capability = getattr(getattr(context.target, "machine", None), "capability", None)
            if (getattr(context.target, "codegen_platform", None) != "nvidia"
                    or getattr(capability, "warp_size", None) != 32):
                raise CodegenError("mHC stream_fma_128 requires the implemented CUDA 32-lane numerical contract.")
        candidates = tuple(context.configure_implementation(implementation)
                           for implementation in context.implementations(family, indexing="local")
                           if implementation.contract.get("projection_reduction", "parallel") == reduction)
        if not candidates:
            return None
        variant = {"parallel": "local", "stream_fma_128": "stream_fma", "contiguous_tf32": "contiguous_tf32"}[reduction]
        fallback = f"tir.{family}.{variant}"
        return TritonCandidateProposal(candidates, context.choose_default(family, candidates, node=node, portable_fallback=fallback))
