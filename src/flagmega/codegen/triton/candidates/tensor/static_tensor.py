# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton candidates for static tensor tasks."""

from math import prod

from flagmega.codegen.triton.families.static_tensor import FAMILIES, NVFP4_FAMILIES, _result_shapes, conv_tile
from flagmega.ir import TupleType
from flagmega.ir.types.distributed_inference import tensor_of


class StaticTensorCandidateProvider:
    op_names = frozenset("nn." + name for name in (*FAMILIES, *NVFP4_FAMILIES))

    def propose(self, node, context):
        from flagmega.codegen.triton.candidates.core import TritonCandidateProposal
        from flagmega.codegen.triton.families.platforms.nvidia.sm120.projection import candidate_parameters

        family = node.op.removeprefix("nn.")
        out = _result_shapes(node.type)[0]
        dynamic = any(
            not dim.is_fixed for field in (node.type, *(context.module.node_map[key].type for key in node.inputs))
            for shape in (field.fields if isinstance(field, TupleType) else (field,))
            for dim in tensor_of(shape).shape
        )
        implementations = context.implementations(family, indexing="local")
        use_flash = (not dynamic and family == "sequence_attention" and out[-1] in (64, 128)
                     and any(item.facts.get("flash_sm120") for item in implementations))
        options = []
        for item in implementations:
            if dynamic and item.variant != "local":
                continue
            if family == "sequence_attention" and bool(item.facts.get("flash_sm120")) != use_flash:
                continue
            parameters = {}
            if item.facts.get("flash_sm120"):
                key = tensor_of(context.module.node_map[node.inputs[1]].type)
                k = key.shape[0].fixed_value
                short = len(node.inputs) == 3 and k <= 128
                long_seq = out[0] >= 512
                grouped = out[1] != key.shape[1].fixed_value
                parameters = {
                    "block_n": (64 if grouped else 128) if short else 32,
                    "use_exp2": not short or grouped,
                }
                if long_seq and not short and out[-1] == 128 and not node.attrs.get("causal"):
                    parameters.update(block_n=64, hoist_acc_scale=True)
            elif item.facts.get("sm120_projection"):
                if context.codegen_backend not in (None, "triton"):
                    continue
                parameters = candidate_parameters(family, node, context.module)
                if parameters is None:
                    continue
            elif item.variant == "sm120_implicit_gemm":
                if node.attrs.get("weight_layout") != "hwio":
                    continue
                weights = context.module.node_map[node.inputs[1]]
                kh, kw, c, n = (d.fixed_value for d in tensor_of(weights.type).shape)
                if max(prod(out), out[0] * out[1] * c, kh * kw * c * n) >= 2**31:
                    continue
                parameters = conv_tile(c, n, kh, kw)
            elif item.variant == "sm120_multirow":
                width = out[-1]
                parameters = {"rows_per_cta": 8 if width <= 288 else 4 if width <= 576 else 2 if width <= 1152 else 1}
            elif item.variant == "sm120_chunked":
                key = tensor_of(context.module.node_map[node.inputs[1]].type)
                if (len(node.inputs) != 3 or out[0] <= 128 or out[-1] <= 256
                        or max(prod(out), prod(dim.fixed_value for dim in key.shape)) >= 2**31):
                    continue
            options.append(context.configure_implementation(item, semantic_parameters=parameters))
        if options:
            candidates = tuple(options)
            default = next((candidate.id for candidate in candidates if candidate.facts.get("sm120_projection")),
                           None)
            if default is None:
                default = context.choose_default(family, candidates, portable_fallback=f"tir.{family}.local")
            return TritonCandidateProposal(candidates, default)
