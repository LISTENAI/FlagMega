# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""nncase-shaped AutoDistributed search/extract/materialize pass."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from flagmega.errors import IRVerificationError
from flagmega.ir import IRModule, verify_module
from flagmega.ir.types.chip_sharding import ChipShardingSignature, chip_sharding_signature
from flagmega.passes.distributed.materialize.materializer import (
    DistributedMaterializer,
    distribution_selection_buckets,
    distribution_selection_state,
)
from flagmega.passes.distributed.search.candidates import DistributedCandidateProviderRegistry
from flagmega.passes.distributed.search.proposal_analysis import proposal_graph, remember_proposal
from flagmega.passes.distributed.search.search import build_search_graph, solve_search_graph


def extract_constant_chip_sbps(module: IRModule) -> dict[str, ChipShardingSignature]:
    """Read the chip ownership of each materialized constant asset."""
    return {
        node.id: chip_sharding_signature(node.type)
        for node in module.nodes
        if node.op == "builtin.const_asset" or node.metadata.get("bufferized_from") == "builtin.const_asset"
    }


class AutoDistributedPass:
    name = "AutoDistributed"
    preserves = frozenset()

    @classmethod
    def propose(
        cls, module: IRModule, target, *,
        locked_constant_chip_sbps: Mapping[str, ChipShardingSignature] | None = None,
    ) -> IRModule:
        """Solve defaults but keep the logical graph editable and unmaterialized."""

        graph = cls._build_graph(module, target, locked_constant_chip_sbps=locked_constant_chip_sbps)
        proposed = cls._propose_from_graph(module, target, graph)
        remember_proposal(proposed, graph, target, locked_constant_chip_sbps)
        return proposed

    @staticmethod
    def _propose_from_graph(module, target, graph):
        result = solve_search_graph(graph, dump_subdirectory="Proposal")
        points, records = distribution_selection_state(
            result,
            policy=target.distribution_policy.identity,
        )
        old_ids = {
            point.id for point in module.selection_points
            if point.kind == "distribution"
        }
        metadata = dict(module.metadata)
        metadata["auto_distribution_proposal"] = {
            "schema": "flagmega.auto-distributed-proposal/v1",
            "placement": graph.placement.to_data(),
            "policy": target.distribution_policy.identity,
            "operation_cost_model": graph.operation_cost_model.identity,
            "solver": "ortools-cp-sat",
            "status": result.status,
            "objective": result.objective,
        }
        proposed = replace(
            module,
            metadata=metadata,
            selection_points=tuple(
                point for point in module.selection_points
                if point.id not in old_ids
            ) + points,
            selections=tuple(
                record for record in module.selections
                if record.point_id not in old_ids
            ) + records,
        )
        return verify_module(proposed)

    @classmethod
    def apply(
        cls, module: IRModule, target, *,
        locked_constant_chip_sbps: Mapping[str, ChipShardingSignature] | None = None,
    ) -> IRModule:
        """Constrain CP-SAT from editable selections and materialize one graph."""

        graph = proposal_graph(module, target, locked_constant_chip_sbps)
        if graph is None:
            # A resumed/edited proposal already fixes executable choices.
            # Enumerate the full surface for validation, but do not prove
            # adapter relations for choices excluded by those hard constraints.
            fixed = {
                point.id.removeprefix("distribution."): module.selection_map[point.id].candidate_id
                for point in module.selection_points
                if point.kind == "distribution"
                and point.id.removeprefix("distribution.") in module.node_map
                and point.id in module.selection_map
            }
            graph = cls._build_graph(module, target, fixed_selections=fixed,
                                     locked_constant_chip_sbps=locked_constant_chip_sbps)
        return cls._apply_from_graph(module, target, graph)

    @staticmethod
    def _apply_from_graph(module, target, graph):
        proposal = module.metadata.get("auto_distribution_proposal", {})
        if not isinstance(proposal, Mapping):
            raise IRVerificationError("AutoDistributed proposal metadata must be a mapping.", stage=module.stage)
        for field, expected_identity in (
            ("policy", target.distribution_policy.identity),
            ("operation_cost_model", graph.operation_cost_model.identity),
        ):
            if field in proposal and proposal[field] != expected_identity:
                raise IRVerificationError(
                    f"AutoDistributed proposal {field} {proposal[field]!r} does not match {expected_identity!r}.",
                    stage=module.stage,
                )
        proposal_points = {
            point.id: point
            for point in module.selection_points
            if point.kind == "distribution"
        }
        proposal_records = {
            point_id: module.selection_map[point_id]
            for point_id in proposal_points
            if point_id in module.selection_map
        }
        expected = {
            f"distribution.{bucket.node_id}": bucket.node_id
            for bucket in distribution_selection_buckets(graph)
        }
        missing = sorted(set(expected) - set(proposal_points))
        missing_records = sorted(set(expected) - set(proposal_records))
        unexpected = sorted(set(proposal_points) - set(expected))
        if missing or missing_records or unexpected:
            raise IRVerificationError(
                "AutoDistributed apply requires the exact proposal selection "
                f"surface (missing_points={missing}, "
                f"missing_records={missing_records}, unexpected={unexpected}).",
                stage=module.stage,
            )
        fixed = {
            expected[point_id]: record.candidate_id
            for point_id, record in proposal_records.items()
        }
        result = solve_search_graph(
            graph,
            fixed_selections=fixed,
            dump_subdirectory="Applied",
        )
        materialized = DistributedMaterializer(
            result,
            policy=target.distribution_policy.identity,
            reshard_metadata=getattr(target.distribution_policy, "reshard_value_metadata", None),
            proposal_points=proposal_points,
            proposal_records=proposal_records,
        ).run()
        return verify_module(materialized)

    @classmethod
    def run(
        cls, module: IRModule, target, *,
        locked_constant_chip_sbps: Mapping[str, ChipShardingSignature] | None = None,
    ) -> IRModule:
        """Standalone default compilation: propose, then apply without a pause."""

        if any(point.kind == "distribution" for point in module.selection_points):
            return cls.apply(module, target, locked_constant_chip_sbps=locked_constant_chip_sbps)
        graph = cls._build_graph(module, target, locked_constant_chip_sbps=locked_constant_chip_sbps)
        proposed = cls._propose_from_graph(module, target, graph)
        rebound = replace(graph, module=proposed)
        rebound._realized_costs.update(graph._realized_costs)
        return cls._apply_from_graph(proposed, target, rebound)

    @staticmethod
    def _build_graph(module: IRModule, target, *, fixed_selections=None, locked_constant_chip_sbps=None):
        placements = tuple(target.distributed_placements(module))
        if not placements:
            raise ValueError(f"Target {target.name!r} did not provide an AutoDistributed placement.")
        if len(placements) != 1:
            raise ValueError(
                "AutoDistributed requires exactly one selected Placement per "
                f"search, but target {target.name!r} provided {len(placements)}. "
                "Topology alternatives must be selected before distribution "
                "search rather than being silently ordered."
            )
        registry = DistributedCandidateProviderRegistry()
        target.register_auto_distributed_candidate_providers(registry)
        realization_policy = target.distributed_reshard_realization_policy()
        return build_search_graph(
            module,
            placements[0],
            registry,
            realization_policy,
            target.distributed_reshard_cost_model(),
            target.distributed_operation_cost_model(),
            fixed_selections=fixed_selections,
            locked_constant_chip_sbps=locked_constant_chip_sbps,
        )


__all__ = ["AutoDistributedPass", "ChipShardingSignature", "extract_constant_chip_sbps"]
