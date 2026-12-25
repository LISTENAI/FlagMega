# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton candidates for explicit additive normalization dataflow."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.abi.package.vectorization import configured_vector_schedule, vectorization_contract
from flagmega.codegen.triton.candidates.core import TritonCandidateContext, TritonCandidateProposal
from flagmega.ir import Node
from flagmega.ir.schemas.execution_mesh import ExecutionMeshKind, effective_execution_mesh
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.distributed_inference import tensor_of


def _row_task_mapping(node, context, dims, *, lanes=1, tile):
    """A dynamic (prefill) norm walks independent rows (stats) or scalars (apply) as linear tiles."""
    if getattr(context.target, "codegen_platform", None) != "amd":
        return {}
    mesh = effective_execution_mesh(context.module, node)
    if mesh is None or mesh.kind is not ExecutionMeshKind.DYNAMIC or any(not d.is_fixed for d in dims):
        return {}
    rows = prod(d.fixed_value for d in dims) * lanes
    return {"task_mapping": TaskLaunchRecipe(rows, tile, "ordinary").to_data()}


class NormStatsCandidateProvider:
    op_names = frozenset({"nn.norm_stats"})

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        value = tensor_of(context.module.node_map[node.inputs[0]].type)
        axis = _normalize_axis(int(node.attrs["axis"]), value.rank)
        use_mean = bool(node.attrs["use_mean"])
        mapping = _row_task_mapping(node, context, value.shape[:axis], tile=8)
        candidates = tuple(
            context.configure_implementation(
                implementation,
                semantic_parameters={"axis": axis, "use_mean": use_mean, **mapping},
                facts={
                    "additive_statistics": (
                        ("sum", "square_sum") if use_mean else ("square_sum",)
                    ),
                    "local_shard_reduction": True,
                },
            )
            for implementation in context.implementations(
                "norm_stats", supports_mean=True, axis_kind="suffix"
            )
            if context.cooperative_grid
            or "cooperative_grid" not in implementation.requires
        )
        if not candidates:
            return None
        return TritonCandidateProposal(
            candidates,
            context.choose_default("norm_stats", candidates, node=node),
        )


class NormApplyCandidateProvider:
    op_names = frozenset({"nn.norm_apply"})

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        value = tensor_of(context.module.node_map[node.inputs[0]].type)
        axis = _normalize_axis(int(node.attrs["axis"]), value.rank)
        use_mean = bool(node.attrs["use_mean"])
        contract = vectorization_contract(node)
        candidates = tuple(
            context.configure_implementation(
                implementation,
                semantic_parameters={
                    "axis": axis,
                    "use_mean": use_mean,
                    "bias_mode": "tensor",
                    "vector_schedule": _vector_schedule(
                        contract, implementation.parameters),
                    **_row_task_mapping(
                        node, context, value.shape, lanes=getattr(value.dtype, "lane_count", 1), tile=4096
                    ),
                },
                facts={
                    "external_materialized_stats": True,
                    "local_shard_apply": True,
                },
            )
            for implementation in context.implementations(
                "norm_apply", supports_mean=True, axis_kind="suffix",
                bias_mode="tensor",
            )
            if context.cooperative_grid
            or "cooperative_grid" not in implementation.requires
        )
        if not candidates:
            return None
        return TritonCandidateProposal(
            candidates,
            context.choose_default("norm_apply", candidates, node=node),
        )


class GatedNormApplyCandidateProvider:
    op_names = frozenset({"nn.gated_norm_apply"})

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        value = tensor_of(context.module.node_map[node.inputs[0]].type)
        axis = _normalize_axis(int(node.attrs["axis"]), value.rank)
        use_mean = bool(node.attrs["use_mean"])
        activation = str(node.attrs.get("activation", "sigmoid"))
        contract = vectorization_contract(node)
        candidates = tuple(
            context.configure_implementation(
                implementation,
                semantic_parameters={
                    "axis": axis,
                    "use_mean": use_mean,
                    "bias_mode": "tensor",
                    "activation": activation,
                    "vector_schedule": _vector_schedule(
                        contract, implementation.parameters),
                    **_row_task_mapping(
                        node, context, value.shape, lanes=getattr(value.dtype, "lane_count", 1), tile=4096
                    ),
                },
                facts={
                    "external_materialized_stats": True,
                    "local_shard_apply": True,
                },
            )
            for implementation in context.implementations(
                "gated_norm_apply", supports_mean=True, axis_kind="suffix",
                bias_mode="tensor",
            )
            if activation in tuple(implementation.contract.get("activations", ()))
            and (
                context.cooperative_grid
                or "cooperative_grid" not in implementation.requires
            )
        )
        if not candidates:
            return None
        return TritonCandidateProposal(
            candidates,
            context.choose_default("gated_norm_apply", candidates, node=node),
        )


def _vector_schedule(contract: Mapping[str, object], parameters: Mapping[str, object]):
    return configured_vector_schedule(
        contract,
        lowering="local_elementwise",
        block_size=int(parameters["block_size"]),
    )


def _normalize_axis(axis: int, rank: int) -> int:
    return axis + rank if axis < 0 else axis


__all__ = [
    "GatedNormApplyCandidateProvider",
    "NormApplyCandidateProvider",
    "NormStatsCandidateProvider",
]
