# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Distributed providers for explicit paged-attention split states."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import product

from flagmega.errors import IRSchemaError
from flagmega.ir import (
    IRType,
    Node,
    get_definition,
)
from flagmega.ir.distributed_inference import tensor_of
from flagmega.passes.auto_distributed.candidates import (
    DistributedCandidate,
    DistributedCandidateContext,
    DistributedCandidateProviderBase,
)
from flagmega.passes.auto_distributed.candidate_identity import (
    distributed_candidate_id,
)
from flagmega.passes.auto_distributed.inference_providers import (
    TypeInferenceCandidateProvider,
    memory_cost_factors,
)


class PagedAttentionPartialCandidateProvider(TypeInferenceCandidateProvider):
    """Infer partial-state candidates from available query layouts."""

    def __init__(self) -> None:
        super().__init__(frozenset({"ftt.paged_attention_partial"}))


class PagedAttentionCombineCandidateProvider(DistributedCandidateProviderBase):
    """Enumerate legal materialization/reduce-scatter output contracts."""

    op_names = frozenset({"ftt.paged_attention_combine", "ftt.paged_attention_gated_combine"})
    allows_partial_inputs = True
    is_exhaustive = True

    def _enumerate_candidates(
        self,
        context: DistributedCandidateContext,
    ) -> tuple[DistributedCandidate, ...]:
        node = context.source_call
        gated = node.op == 'ftt.paged_attention_gated_combine'
        if len(context.available_input_types) != (4 if gated else 3):
            return ()
        expected = node.attrs.get("output_type")
        if not isinstance(expected, IRType):
            return ()
        expected_tensor = tensor_of(expected)
        definition = get_definition(node.op)
        outputs = () if gated else context.leaf_candidate_types(expected_tensor)
        candidates: list[DistributedCandidate] = []
        seen: set[tuple[IRType, tuple[IRType, ...]]] = set()
        for input_types in product(*context.available_input_types):
            typed_inputs = tuple(
                Node(
                    f"<{node.id}.input.{index}>",
                    "builtin.var",
                    (),
                    value_type,
                    attrs={"name": f"<{node.id}.input.{index}>"},
                )
                for index, value_type in enumerate(input_types)
            )
            # A materialized gate already fixes the output ownership. Do not
            # discard valid producer layouts absent from the leaf generator.
            for output_type in ((input_types[3],) if gated else outputs):
                normalized = definition.normalize_attrs({
                    **dict(node.attrs),
                    "output_type": output_type,
                })
                try:
                    inferred = definition.infer_type(typed_inputs, normalized)
                except (IRSchemaError, AssertionError, ValueError):
                    continue
                if inferred != output_type:
                    continue
                relation = (output_type, tuple(input_types))
                if relation in seen:
                    continue
                seen.add(relation)
                attrs = definition.ir_attrs(normalized)
                factors = definition.cost_factors(typed_inputs, attrs, output_type)
                model = context.operation_cost_model
                candidates.append(DistributedCandidate(
                    distributed_candidate_id(
                        node.id,
                        "paged_attention_combine",
                        output_type,
                        tuple(input_types),
                    ),
                    output_type,
                    tuple(input_types),
                    model.get_latency(factors if factors is not None else memory_cost_factors(output_type, input_types),
                                      output_type),
                    "paged-attention-combine-sbp",
                    target_op=node.op,
                    objective_kind="analytic" if factors is not None else "heuristic",
                    objective_model=model.identity,
                    objective_evidence=(
                        "matching-p-max-p-sum-p-sum-states",
                        "output-type-rebuild",
                    ),
                    target_attrs=attrs,
                ))
        return tuple(candidates)

    def create_candidate_attrs(
        self,
        context: DistributedCandidateContext,
        return_type: IRType,
    ) -> Mapping[str, object]:
        definition = get_definition(context.source_call.op)
        return definition.ir_attrs(definition.normalize_attrs({
            **dict(context.source_call.attrs),
            "output_type": return_type,
        }))


__all__ = [
    "PagedAttentionCombineCandidateProvider",
    "PagedAttentionPartialCandidateProvider",
]
