# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit provider registry for semantic-op to Triton TIR candidates."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, Protocol

from flagmega.codegen.triton.implementation import (
    TritonImplementation,
    TritonImplementationModel,
)
from flagmega.errors import CodegenError
from flagmega.ir import Candidate, IRModule, Node
from flagmega.ir.fusion.norm_consumer import NormConsumerMatch
from flagmega.ir.fusion.projection_logits_argmax import ProjectionLogitsArgmaxMatch
from flagmega.ir.fusion.projection_residual_norm import ProjectionResidualNormMatch
from flagmega.ir.tir.pipeline.transfer_pipeline_validation import transfer_dtype_mismatch


@dataclass(frozen=True)
class TritonCandidateProposal:
    candidates: tuple[Candidate, ...]
    default_candidate: str
    selection_kind: str = "tir"

    def __post_init__(self) -> None:
        if not self.candidates:
            raise CodegenError("A Triton candidate proposal cannot be empty.")
        candidate_ids = tuple(candidate.id for candidate in self.candidates)
        if len(set(candidate_ids)) != len(candidate_ids):
            raise CodegenError(
                f"A Triton candidate proposal contains duplicate ids: {candidate_ids}."
            )
        if self.default_candidate not in candidate_ids:
            raise CodegenError(
                f"Triton default candidate {self.default_candidate!r} is not in "
                f"the proposal {candidate_ids}."
            )
        if self.selection_kind not in {"tir", "semantic_tir"}:
            raise CodegenError(
                f"Unknown Triton candidate selection kind {self.selection_kind!r}."
            )


@dataclass(frozen=True)
class TritonCandidateContext:
    module: IRModule
    target: object
    projection_norm_matches: Mapping[str, ProjectionResidualNormMatch]
    projection_logits_matches: Mapping[str, ProjectionLogitsArgmaxMatch]
    norm_consumer_matches: Mapping[str, NormConsumerMatch]
    reusable_node_ids: frozenset[str]
    cooperative_grid: bool
    implementation_model: TritonImplementationModel
    codegen_backend: str | None = None

    def is_reusable(self, node: Node) -> bool:
        return node.id in self.reusable_node_ids

    def implementations(
        self,
        family: str,
        *,
        node: Node | None = None,
        **contract: object,
    ) -> tuple[TritonImplementation, ...]:
        implementations = self.implementation_model.find(family, **contract)
        if node is None:
            return implementations
        argument_types = tuple(self.module.node_map[value].type for value in node.inputs)
        return tuple(impl for impl in implementations if transfer_dtype_mismatch(impl, argument_types) is None)

    def configure_implementation(
        self,
        implementation: TritonImplementation,
        *,
        semantic_parameters: Mapping[str, object] | None = None,
        facts: Mapping[str, object] | None = None,
    ) -> Candidate:
        semantic = dict(semantic_parameters or {})
        from flagmega.ir.schemas.states.speculative_verify import is_transactional_verify

        if is_transactional_verify(self.module.metadata) and implementation.family in (
            "gdn_convolution", "gdn_recurrent", "update_paged_attention_kv_cache",
            "update_paged_attention_kv_cache_pair", "ple_short_conv", "qsa_indexer",
        ):
            semantic["transactional_verify"] = True
            if (implementation.family == "gdn_recurrent"
                    and self.module.metadata.get("sm120_lazy_gdn_commit") is True):
                semantic["lazy_gdn_commit"] = True
        conflicts = {
            name: (value, semantic[name])
            for name, value in implementation.parameters.items()
            if name in semantic and semantic[name] != value
        }
        if conflicts:
            raise CodegenError(
                f"Semantic candidate {implementation.id!r} conflicts with target-owned "
                f"implementation parameters: {conflicts}."
            )
        semantic_facts = dict(facts or {})
        implementation_facts = dict(implementation.facts)
        fact_conflicts = {
            name: (value, semantic_facts[name])
            for name, value in implementation_facts.items()
            if name in semantic_facts and semantic_facts[name] != value
        }
        if fact_conflicts:
            raise CodegenError(
                f"Semantic candidate {implementation.id!r} conflicts with target-owned "
                f"implementation facts: {fact_conflicts}."
            )
        semantic_requires = tuple(semantic_facts.pop("requires", ()))
        requires = tuple(dict.fromkeys((*implementation.requires, *semantic_requires)))
        combined_facts = {
            **implementation_facts,
            **semantic_facts,
        }
        if requires:
            combined_facts["requires"] = list(requires)
        return Candidate(
            implementation.id,
            {
                "family": implementation.family,
                "variant": implementation.variant,
                **dict(implementation.parameters),
                **semantic,
            },
            combined_facts,
        )

    def choose_default(
        self,
        family: str,
        candidates: tuple[Candidate, ...],
        *,
        node: Node | None = None,
        portable_fallback: str | None = None,
    ) -> str:
        from flagmega.codegen.triton.cost_model import CostContext

        cost_context = (
            CostContext(self.module, self.target, node, candidates)
            if node is not None and self.target is not None
            else None
        )
        return self.implementation_model.choose_default(
            family,
            tuple(candidate.id for candidate in candidates),
            portable_fallback=portable_fallback,
            cost_context=cost_context,
        )


class TritonCandidateProvider(Protocol):
    op_names: frozenset[str]

    def propose(
        self,
        node: Node,
        context: TritonCandidateContext,
    ) -> TritonCandidateProposal | None: ...


class TritonCandidateProviderRegistry:
    """One reviewed provider per semantic op, with deterministic registration."""

    def __init__(self) -> None:
        self._providers: list[TritonCandidateProvider] = []
        self._by_op: dict[str, TritonCandidateProvider] = {}

    @property
    def op_names(self) -> frozenset[str]:
        return frozenset(self._by_op)

    @property
    def providers(self) -> tuple[TritonCandidateProvider, ...]:
        return tuple(self._providers)

    def add(self, provider: TritonCandidateProvider) -> None:
        if not provider.op_names:
            raise CodegenError(
                f"Triton candidate provider {type(provider).__name__} owns no ops."
            )
        duplicates = tuple(sorted(provider.op_names & self._by_op.keys()))
        if duplicates:
            owners = {
                op: type(self._by_op[op]).__name__
                for op in duplicates
            }
            raise CodegenError(
                f"Triton candidate provider {type(provider).__name__} duplicates "
                f"reviewed op ownership {owners}."
            )
        self._providers.append(provider)
        for op in provider.op_names:
            self._by_op[op] = provider

    def provider_for(self, op: str) -> TritonCandidateProvider | None:
        return self._by_op.get(op)


__all__ = [
    "TritonCandidateContext",
    "TritonCandidateProposal",
    "TritonCandidateProvider",
    "TritonCandidateProviderRegistry",
]


def _proposal(
    candidates: tuple[Candidate, ...],
    default: str | None = None,
) -> TritonCandidateProposal:
    return TritonCandidateProposal(candidates, default or candidates[0].id)



def propose_ragged(node, context, family, work, *, tile=1, implementations=None, semantic_parameters=None):
    if implementations is None:
        implementations = context.implementations(family, node=node)
    if context.codegen_backend not in (None, "triton") or not implementations:
        raise CodegenError(f"{node.op} requires a Triton implementation for ragged execution.", node_id=node.id)
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

    recipe = TaskLaunchRecipe(work, tile, "ordinary")
    params = {**(semantic_parameters or {}), "task_mapping": recipe.to_data()}
    return _proposal(tuple(
        context.configure_implementation(implementation, semantic_parameters=params)
        for implementation in implementations
    ))


def _default_proposal(context, node, family, candidates):
    if not candidates:
        return None
    default = context.choose_default(family, candidates, node=node, portable_fallback=candidates[0].id)
    return TritonCandidateProposal(candidates, default)


class _NamedFamilyCandidateProvider:
    """Offer every owner-local implementation of the family named by the op.

    Operations whose semantic name is already the kernel family need no routing
    decision: the target's implementation model decides which variants exist,
    and the portable ``tir.<family>.local`` is the default.
    """

    op_names = frozenset()
    family_aliases: ClassVar[dict[str, str]] = {}

    def propose(self, node, context):
        family = self.family_aliases.get(node.op, node.op.removeprefix("nn."))
        candidates = tuple(
            context.configure_implementation(implementation)
            for implementation in context.implementations(family, indexing="local"))
        if not candidates:
            return None
        return TritonCandidateProposal(
            candidates, context.choose_default(family, candidates, node=node, portable_fallback=f"tir.{family}.local"))
