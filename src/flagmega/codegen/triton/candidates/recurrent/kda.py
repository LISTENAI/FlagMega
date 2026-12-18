# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from typing import ClassVar

from flagmega.codegen.triton.candidates.core import _NamedFamilyCandidateProvider
from flagmega.errors import CodegenError


class KdaCandidateProvider(_NamedFamilyCandidateProvider):
    family_aliases: ClassVar[dict[str, str]] = {"nn.kda_gated_step": "kda_gated_recurrent_core"}
    op_names = frozenset({"nn.kda_convolution", "nn.kda_recurrent_core",
                          "nn.kda_gated_recurrent_core", "nn.kda_gated_step"})

    def propose(self, node, context):
        if ((node.op == "nn.kda_gated_step"
             or node.op == "nn.kda_gated_recurrent_core" and node.attrs.get("arithmetic") == "chunk_bf16")
                and getattr(context.target, "codegen_platform", None) != "nvidia"):
            raise CodegenError(
                "KDA chunk_bf16 requires the implemented CUDA PTX fast-math contract."
            )
        return super().propose(node, context)
