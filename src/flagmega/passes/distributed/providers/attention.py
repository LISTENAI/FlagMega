# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Distribution candidates for embedding and packed QKV operations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from itertools import product
from itertools import product as cartesian_product
from math import prod

from flagmega.errors import IRSchemaError
from flagmega.ir import (
    SBP,
    BlockCyclicSplit,
    ContiguousSplit,
    DistributedType,
    IRType,
    Node,
    NoneType,
    ParameterKind,
    Placement,
    RefType,
    SBPPartial,
    SBPSplit,
    TensorType,
    TupleType,
    VectorType,
    get_definition,
    is_distributable,
    local_tensor_type,
    scale_split_units,
)
from flagmega.ir.formats.quantized import matrix_width
from flagmega.ir.ops.nn.norm.norm_stats import NormStats
from flagmega.ir.schemas.partial_materialization import can_materialize_packed_qkv
from flagmega.ir.schemas.states.paged_attention import is_ragged_paged_type
from flagmega.ir.types.dim_cost import shape_cost_elements
from flagmega.ir.types.distributed_inference import all_broadcast, broadcast_ir_type, broadcast_type, tensor_of
from flagmega.passes.distributed.materialize.rotary_layouts import coupled_rotary_layouts, rotary_layouts
from flagmega.passes.distributed.providers.core import TypeInferenceCandidateProvider, memory_cost_factors
from flagmega.passes.distributed.providers.core import _candidate_id as _candidate_id
from flagmega.passes.distributed.providers.core import _cost_candidate as _cost_candidate
from flagmega.passes.distributed.providers.core import _matmul_work as _matmul_work
from flagmega.passes.distributed.providers.core import _mesh_axis_combinations as _mesh_axis_combinations
from flagmega.passes.distributed.providers.core import _replicated as _replicated
from flagmega.passes.distributed.providers.core import _shard_count as _shard_count
from flagmega.passes.distributed.providers.core import _tensor_bytes as _tensor_bytes
from flagmega.passes.distributed.search.candidate_identity import distributed_candidate_id
from flagmega.passes.distributed.search.candidates import (
    DistributedCandidate,
    DistributedCandidateContext,
    DistributedCandidateProviderBase,
    DistributedCandidateTuple,
)


class EmbeddingCandidateProvider(DistributedCandidateProviderBase):
    """Project a decode embedding's feature layout through the table lookup.

    This is the rank-general equivalent of nncase's ``GatherCandidateProvider``
    for ``gather(weight, indices, axis=0)``.  The vocabulary axis must remain
    broadcast because every owner may observe any token id.  Output axes that
    originate in ``indices`` also remain broadcast; the trailing embedding
    feature axis may be split and is projected exactly to weight axis 1.
    """

    op_names = frozenset({"nn.embedding"})
    allows_partial_inputs = False
    is_exhaustive = True

    def _enumerate_candidates(
        self,
        context: DistributedCandidateContext,
    ) -> tuple[DistributedCandidate, ...]:
        node = context.source_call
        if len(node.inputs) != 2:
            return ()
        module = context.module
        indices = tensor_of(module.node_map[node.inputs[0]].type)
        weight = tensor_of(module.node_map[node.inputs[1]].type)
        output = tensor_of(node.type)
        if (
            weight.rank != 2
            or output.rank != indices.rank + 1
            or output.shape[:-1] != indices.shape
            or output.shape[-1] * prod(node.attrs.get("output_lanes", ()))
            != matrix_width(weight, node.attrs.get("weight_encoding"))
        ):
            return ()

        replicated = _replicated(context, 0)
        values = [replace(replicated, reason="embedding-replicated")]
        if node.attrs.get("weight_encoding") is not None:
            # Packed rows have a different byte extent from decoded features.
            # Keep the immutable table canonical; consumers may shard activations.
            return tuple(_cost_candidate(context, candidate) for candidate in values)
        placement = context.placement
        for hierarchy_axes in _mesh_axis_combinations(placement):
            for output_index, feature_policy in enumerate(
                    context.split_candidates(
                        output,
                        output.rank - 1,
                        hierarchy_axes,
                        purpose="output",
                    )):
                weight_policies = [SBP.broadcast(), feature_policy]
                output_policies = [SBP.broadcast() for _ in range(output.rank - 1)]
                output_policies.append(feature_policy)
                weight_type = DistributedType(
                    weight,
                    tuple(weight_policies),
                    placement,
                )
                output_type = DistributedType(
                    output,
                    tuple(output_policies),
                    placement,
                )
                if not is_distributable(weight, tuple(weight_policies), placement):
                    continue
                values.append(
                    DistributedCandidate(
                        _candidate_id(
                            node.id,
                            f"variant_{output_index}.feature_split",
                            hierarchy_axes,
                            placement,
                        ),
                        output_type,
                        (
                            broadcast_type(indices, placement),
                            weight_type,
                        ),
                        0,
                        "embedding-exact-output-sbp",
                        objective_kind="analytic",
                        objective_model="flagmega.embedding-gather-bytes/v1",
                        objective_evidence=(
                            "nncase-gather-output-layout-projection",
                            "feature-local-bytes",
                            "vocabulary-axis-broadcast",
                        ),
                    ))
        return tuple(_cost_candidate(context, candidate) for candidate in values)


def _packed_qkv_local_shape_cost(
    input_type: IRType,
    output_type: TupleType,
    local_mac_work: int,
) -> int:
    """Rank equal-work packed QKV plans by their regular local K/N shape.

    A scalar-MAC count alone cannot distinguish split-N from orthogonal
    split-K/split-N plans: both divide the same global work by the same owner
    count.  Each of the three projections must nevertheless traverse its
    local K and N domains.  ``abs(K - N)`` is a target-independent lower-order
    imbalance term which prefers useful two-dimensional local work without
    encoding an accelerator tile, model shape, or calibrated latency.

    Partial materialization remains a separate analytic edge cost in the
    combine provider, so the global solver selects the hybrid only when this
    shape advantage pays for its actual collective boundary.
    """

    local_input = (
        local_tensor_type(input_type)
        if isinstance(input_type, DistributedType)
        else tensor_of(input_type)
    )
    local_outputs = tuple(
        local_tensor_type(field)
        if isinstance(field, DistributedType)
        else tensor_of(field)
        for field in output_type.fields
    )
    if (
        not local_input.shape
        or not local_input.shape[-1].is_fixed
        or any(not output.shape or not output.shape[-1].is_fixed for output in local_outputs)
    ):
        return min(local_mac_work, 2_000_000_000)
    local_k = (
        local_input.shape[-1].fixed_value
        * getattr(local_input.dtype, "lane_count", 1)
    )
    local_ns = tuple(
        output.shape[-1].fixed_value * getattr(output.dtype, "lane_count", 1)
        for output in local_outputs
    )
    imbalance = sum(abs(local_k - local_n) for local_n in local_ns)
    return min(local_mac_work + imbalance, 2_000_000_000)


_PACKED_QKV_OBJECTIVE = {
    "objective_kind":
    "heuristic",
    "objective_model":
    "flagmega.packed-qkv-local-shape-balance/v1",
    "objective_evidence": (
        "local-scalar-macs",
        "local-k-n-imbalance",
        "combine-communication-accounted-separately",
        "target-and-model-independent",
    ),
}


class PackedQKVParallelLinearCandidateProvider(DistributedCandidateProviderBase):
    """Couple Q/K/V K/N policies like nncase's packed-QKV provider."""

    op_names = frozenset({"ftt.packed_qkv_parallel_linear"})
    allows_partial_inputs = False
    is_exhaustive = True

    def _enumerate_candidates(
        self,
        context: DistributedCandidateContext,
    ) -> tuple[DistributedCandidate, ...]:
        node = context.source_call
        module = context.module
        if not isinstance(node.type, TupleType) or len(node.type.fields) != 3:
            return ()
        output_fields = tuple(tensor_of(field) for field in node.type.fields)
        if any(not isinstance(field.dtype, VectorType) for field in output_fields):
            return ()
        n_vectors = tuple(field.dtype.lanes[0] for field in output_fields)
        if len(set(n_vectors)) != 1:
            return ()
        n_vector = n_vectors[0]
        input_tensor = tensor_of(module.node_map[node.inputs[0]].type)
        weights = tuple(
            tensor_of(module.node_map[input_id].type)
            for input_id in node.inputs[1:4]
        )
        if any(
            not isinstance(weight.dtype, VectorType)
            or weight.dtype.lanes[0] != n_vector
            for weight in weights
        ):
            return ()
        k_lane_products = tuple(
            weight.dtype.lanes[1] * weight.dtype.lanes[2]
            for weight in weights
            if isinstance(weight.dtype, VectorType)
        )
        if len(k_lane_products) != 3:
            return ()
        tails = tuple(module.node_map[input_id].type for input_id in node.inputs[4:13])
        work = min(
            sum(_matmul_work(output, input_tensor) for output in output_fields),
            2_000_000_000,
        )
        placement = context.placement
        replicated = _replicated(context, work)
        candidates = [replace(
            replicated,
            operation_cost=_packed_qkv_local_shape_cost(
                replicated.input_types[0],
                replicated.return_type,
                work,
            ),
            **_PACKED_QKV_OBJECTIVE,
        )]

        output_splits: list[
            tuple[tuple[int, ...], tuple[SBPSplit, SBPSplit, SBPSplit]]
        ] = []
        for output_axes in _mesh_axis_combinations(placement):
            per_output_policies = tuple(
                context.split_candidates(
                    output, 1, output_axes, purpose="output"
                )
                for output in output_fields
            )
            for output_policies in cartesian_product(*per_output_policies):
                if (
                    not _have_coupled_qkv_output_policies(output_policies)
                    or not all(
                        is_distributable(
                            output,
                            (SBP.broadcast(), output_policy),
                            placement,
                        )
                        and is_distributable(
                            weight,
                            (SBP.broadcast(), output_policy),
                            placement,
                        )
                        for output, weight, output_policy in zip(
                            output_fields, weights, output_policies, strict=True
                        )
                    )
                ):
                    continue
                output_splits.append((output_axes, output_policies))

        for output_index, (output_axes, output_policies) in enumerate(output_splits):
            output_types = TupleType(tuple(
                DistributedType(
                    output,
                    (SBP.broadcast(), output_policy),
                    placement,
                )
                for output, output_policy in zip(output_fields, output_policies, strict=True)
            ))
            inputs = (
                broadcast_type(input_tensor, placement),
                *(
                    DistributedType(
                        weight,
                        (SBP.broadcast(), output_policy),
                        placement,
                    )
                    for weight, output_policy in zip(weights, output_policies, strict=True)
                ),
                *_qkv_tail_types(
                    tails,
                    placement,
                    output_policies=output_policies,
                    partial=False,
                ),
            )
            local_work = max(work // _shard_count(placement, output_axes), 1)
            candidates.append(DistributedCandidate(
                _candidate_id(
                    node.id,
                    f"variant_{output_index}.output_split",
                    output_axes,
                    placement,
                ),
                output_types,
                tuple(inputs),
                _packed_qkv_local_shape_cost(inputs[0], output_types, local_work),
                "packed-qkv-output-sbp",
                **_PACKED_QKV_OBJECTIVE,
            ))

        if (node.attrs.get("reduction_order", "relaxed") == "relaxed"
                and all(isinstance(value, NoneType) for value in tails[:3])):
            reduction_splits: list[
                tuple[tuple[int, ...], SBPSplit, tuple[SBPSplit, ...]]
            ] = []
            for reduction_axes in _mesh_axis_combinations(placement):
                for input_k_policy in context.split_candidates(
                    input_tensor, 1, reduction_axes, purpose="reduction"
                ):
                    weight_k_policies = tuple(
                        scale_split_units(input_k_policy, 1, lane_product)
                        for lane_product in k_lane_products
                    )
                    if any(policy is None for policy in weight_k_policies):
                        continue
                    typed_weight_k_policies = tuple(
                        policy
                        for policy in weight_k_policies
                        if isinstance(policy, SBPSplit)
                    )
                    if len(typed_weight_k_policies) != 3 or not all(
                        is_distributable(
                            weight,
                            (weight_k_policy, SBP.broadcast()),
                            placement,
                        )
                        for weight, weight_k_policy in zip(
                            weights, typed_weight_k_policies, strict=True
                        )
                    ):
                        continue
                    reduction_splits.append(
                        (reduction_axes, input_k_policy, typed_weight_k_policies)
                    )

            for reduction_index, (
                reduction_axes,
                input_k_policy,
                weight_k_policies,
            ) in enumerate(reduction_splits):
                output_types = TupleType(tuple(
                    DistributedType(
                        output,
                        (SBP.broadcast(), SBP.broadcast()),
                        placement,
                        partial=SBPPartial(reduction_axes),
                    )
                    for output in output_fields
                ))
                inputs = (
                    DistributedType(
                        input_tensor,
                        (SBP.broadcast(), input_k_policy),
                        placement,
                    ),
                    *(
                        DistributedType(
                            weight,
                            (weight_k_policy, SBP.broadcast()),
                            placement,
                        )
                        for weight, weight_k_policy in zip(
                            weights, weight_k_policies, strict=True
                        )
                    ),
                    *_qkv_tail_types(
                        tails,
                        placement,
                        output_policies=(
                            SBP.broadcast(),
                            SBP.broadcast(),
                            SBP.broadcast(),
                        ),
                        partial=True,
                    ),
                )
                local_work = max(
                    work // _shard_count(placement, reduction_axes), 1
                )
                candidates.append(DistributedCandidate(
                    _candidate_id(
                        node.id,
                        f"variant_{reduction_index}.reduction_split",
                        reduction_axes,
                        placement,
                    ),
                    output_types,
                    tuple(inputs),
                    _packed_qkv_local_shape_cost(
                        inputs[0], output_types, local_work
                    ),
                    "packed-qkv-K-sbp-partial",
                    **_PACKED_QKV_OBJECTIVE,
                ))

                for output_index, (output_axes, output_policies) in enumerate(
                    output_splits
                ):
                    if set(reduction_axes).intersection(output_axes):
                        continue
                    hybrid_outputs = TupleType(tuple(
                        DistributedType(
                            output,
                            (SBP.broadcast(), output_policy),
                            placement,
                            partial=SBPPartial(reduction_axes),
                        )
                        for output, output_policy in zip(
                            output_fields, output_policies, strict=True
                        )
                    ))
                    hybrid_inputs = (
                        DistributedType(
                            input_tensor,
                            (SBP.broadcast(), input_k_policy),
                            placement,
                        ),
                        *(
                            DistributedType(
                                weight,
                                (weight_k_policy, output_policy),
                                placement,
                            )
                            for weight, weight_k_policy, output_policy in zip(
                                weights, weight_k_policies, output_policies, strict=True
                            )
                        ),
                        *_qkv_tail_types(
                            tails,
                            placement,
                            output_policies=output_policies,
                            partial=True,
                        ),
                    )
                    local_work = max(
                        work // (
                            _shard_count(placement, reduction_axes)
                            * _shard_count(placement, output_axes)
                        ),
                        1,
                    )
                    candidates.append(DistributedCandidate(
                        _candidate_id(
                            node.id,
                            (
                                "output_"
                                + str(output_index)
                                + "_reduction_"
                                + str(reduction_index)
                            ),
                            tuple((*reduction_axes, *output_axes)),
                            placement,
                        ),
                        hybrid_outputs,
                        tuple(hybrid_inputs),
                        _packed_qkv_local_shape_cost(
                            hybrid_inputs[0], hybrid_outputs, local_work
                        ),
                        "packed-qkv-output-K-sbp-partial",
                        **_PACKED_QKV_OBJECTIVE,
                    ))
        return tuple(_target_qkv_cost(context, candidate) for candidate in candidates)


def _target_qkv_cost(context, candidate):
    return _cost_candidate(context, candidate, evidence=("coupled-qkv-work",))


class PackedQKVParallelLinearCombineCandidateProvider(
    DistributedCandidateProviderBase
):
    """Materialize all three Q/K/V partials through one collective boundary."""

    op_names = frozenset({"ftt.packed_qkv_parallel_linear_combine"})
    allows_partial_inputs = True
    is_exhaustive = True

    def get_return_candidate_types(self, context, default_return_types):
        values = dict.fromkeys(c.return_type for c in self.get_candidates(context))
        for output_type in default_return_types:
            if self._candidates_for_return(context, output_type):
                values[output_type] = None
        return tuple(values)

    def _candidates_for_return(self, context, output_type):
        key = (id(self), output_type)
        cached = context._candidate_snapshots.get(key)
        if cached is not None and cached[0] is self:
            return cached[1]
        if len(context.available_input_types) != 1:
            return ()
        candidates = tuple(candidate for source in dict.fromkeys(context.available_input_types[0])
                           if (candidate := self._candidate(context, source, output_type)) is not None)
        context._candidate_snapshots[key] = (self, candidates)
        return candidates

    def try_get_input_type_tuples(self, context, return_type):
        return tuple(DistributedCandidateTuple(c.input_types, c.reason)
                     for c in self._candidates_for_return(context, return_type))

    def create_candidate(self, context, return_type, inputs):
        return next(c for c in self._candidates_for_return(context, return_type)
                    if c.input_types == inputs.input_types and c.reason == inputs.reason)

    def _enumerate_candidates(
        self,
        context: DistributedCandidateContext,
    ) -> tuple[DistributedCandidate, ...]:
        if len(context.available_input_types) != 1:
            return ()
        return tuple(candidate for source in dict.fromkeys(context.available_input_types[0])
                     if (candidate := self._candidate(context, source, _packed_qkv_materialized_type(source)))
                     is not None)

    def _candidate(self, context, input_type, output_type):
        node = context.source_call
        expected = node.attrs.get("output_type")
        if (
            output_type is None
            or not _same_tuple_tensors(output_type, expected)
            or not can_materialize_packed_qkv(input_type, output_type)
        ):
            return None
        communication = _packed_qkv_combine_cost(
            input_type, output_type, context.reshard_cost_model.grid_synchronization_cost,
        )
        candidate = DistributedCandidate(
            distributed_candidate_id(node.id, "packed-qkv-combine-sbp", output_type, (input_type,)),
            output_type, (input_type,), min(communication, 2_000_000_000),
            "packed-qkv-combine-sbp", target_op=node.op,
            objective_kind="analytic", objective_model="flagmega.packed-qkv-combine-distribution/v2",
            objective_evidence=("coupled-three-field-sum-partial-materialization", "local-output-by-partial-fan-in"),
            target_attrs={"output_type": output_type},
        )
        return _target_qkv_cost(context, candidate)

    def create_candidate_attrs(
        self,
        context: DistributedCandidateContext,
        return_type: IRType,
    ) -> Mapping[str, object]:
        del context
        return {"output_type": return_type}


def _packed_qkv_materialized_type(value: IRType) -> TupleType | None:
    if not isinstance(value, TupleType) or len(value.fields) != 3:
        return None
    if all(not isinstance(field, DistributedType) for field in value.fields):
        return value
    if not all(isinstance(field, DistributedType) for field in value.fields):
        return None
    return TupleType(tuple(replace(field, partial=None) for field in value.fields))


def _packed_qkv_combine_cost(
    input_type: TupleType,
    output_type: TupleType,
    grid_synchronization_cost: int,
) -> int:
    """Port nncase's local-state read/write cost for QKV partial reduction."""

    if input_type == output_type:
        return 0
    total = 0
    for input_field, output_field in zip(input_type.fields, output_type.fields, strict=True):
        if (
            not isinstance(input_field, DistributedType)
            or not isinstance(output_field, DistributedType)
            or input_field.partial is None
        ):
            return 2_000_000_000
        local_bytes = _tensor_bytes(local_tensor_type(output_field))
        fan_in = _shard_count(input_field.placement, input_field.partial.axes)
        total = min(
            total + local_bytes * fan_in + local_bytes,
            2_000_000_000,
        )
    return min(total + grid_synchronization_cost, 2_000_000_000)


def _same_tuple_tensors(lhs: IRType, rhs: IRType) -> bool:
    if not isinstance(lhs, TupleType) or not isinstance(rhs, TupleType):
        return False
    if len(lhs.fields) != len(rhs.fields):
        return False
    return all(
        tensor_of(left) == tensor_of(right)
        for left, right in zip(lhs.fields, rhs.fields, strict=True)
    )


def _qkv_tail_types(
    tails: tuple[IRType, ...],
    placement: Placement,
    *,
    output_policies: tuple[SBP, SBP, SBP],
    partial: bool,
) -> tuple[IRType, ...]:
    values: list[IRType] = []
    for index, value in enumerate(tails):
        if isinstance(value, NoneType):
            values.append(value)
            continue
        tensor = tensor_of(value)
        if index < 3:
            if partial:
                raise ValueError("Partial packed-QKV candidates cannot carry biases.")
            values.append(DistributedType(
                tensor, (output_policies[index],), placement
            ))
        else:
            values.append(broadcast_type(tensor, placement))
    return tuple(values)


def _have_coupled_qkv_output_policies(
    policies: tuple[SBPSplit, SBPSplit, SBPSplit],
) -> bool:
    """Match nncase's coupling rule without forcing equal block sizes.

    Q, K, and V may have different logical extents.  Their block-cyclic
    policies are coupled when they traverse the same placement stages; each
    field may choose its own block size.  Contiguous policies have no such
    indirection and therefore must be identical.
    """

    reference = policies[0]
    return all(
        len(policy.stages) == len(reference.stages)
        and all(
            left.hierarchy_axes == right.hierarchy_axes
            and (
                isinstance(left.distribution, BlockCyclicSplit)
                and isinstance(right.distribution, BlockCyclicSplit)
                or isinstance(left.distribution, ContiguousSplit)
                and isinstance(right.distribution, ContiguousSplit)
                and left.distribution == right.distribution
            )
            for left, right in zip(policy.stages, reference.stages, strict=True)
        )
        for policy in policies[1:]
    )


class RaggedPagedAttentionCandidateProvider(TypeInferenceCandidateProvider):
    """Admit compact ragged batches directly to AutoDistributed."""

    def __init__(self) -> None:
        super().__init__(frozenset({"nn.paged_attention"}))

    def _enumerate_candidates(self, context: DistributedCandidateContext) -> tuple[DistributedCandidate, ...]:
        state = context.module.node_map[context.source_call.inputs[1]].type
        if not is_ragged_paged_type(state):
            return ()
        return super()._enumerate_candidates(context)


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
                model = context.operation_cost_model
                factors = model.cost_factors(definition, typed_inputs, attrs, output_type)
                candidates.append(DistributedCandidate(
                    distributed_candidate_id(
                        node.id,
                        "paged_attention_combine",
                        output_type,
                        tuple(input_types),
                    ),
                    output_type,
                    tuple(input_types),
                    model.get_latency(
                        factors if factors is not None else memory_cost_factors(
                            output_type, input_types, dim_bindings=model.dim_bindings),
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


class QKVRoPEWithCacheCandidateProvider(DistributedCandidateProviderBase):
    """Couple apply layouts with materialized external normalization statistics."""

    op_names = frozenset({"nn.qkv_rope_with_cache"})
    allows_partial_inputs = False
    is_exhaustive = True

    def _enumerate_candidates(
        self,
        context: DistributedCandidateContext,
    ) -> tuple[DistributedCandidate, ...]:
        node = context.source_call
        if node.op not in self.op_names or len(context.available_input_types) != 12:
            return ()
        definition = get_definition(node.op)
        try:
            head_axis = tuple(node.attrs["qkv_layout"]).index("head")
        except (KeyError, TypeError, ValueError):
            return ()
        results: list[DistributedCandidate] = []
        seen: set[tuple[IRType, tuple[IRType, ...]]] = set()
        choices = []
        for index, (values, input_id, parameter) in enumerate(zip(
            context.available_input_types[:10],
            node.inputs[:10],
            definition.input_parameters[:10], strict=True,
        )):
            logical = context.module.node_map[input_id].type
            if index == 0:
                choices.append(
                    _qkv_candidate_input_types(
                        values, logical, context, head_axis=head_axis
                    )
                )
            else:
                choices.append(_candidate_input_types(
                    values,
                    logical,
                    context,
                    distribute=parameter.parameter_kind == ParameterKind.INPUT,
                ))
        choices = tuple(choices)
        for input_types in _qkv_rope_input_types(choices, node):
            if not isinstance(input_types[0], TupleType) or len(input_types[0].fields) != 3:
                continue
            stats = tuple(NormStats.infer_type(
                (Node(f"<qkv.{role}>", "builtin.var", (), field),),
                {"axis": node.attrs[f"{role}_axis"], "use_mean": node.attrs[f"{role}_use_mean"]},
            ) for role, field in zip(("q", "k"), input_types[0].fields[:2], strict=True))
            input_types = (*input_types, *(replace(value, partial=None) for value in stats))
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
            try:
                return_type = definition.infer_type(typed_inputs, node.attrs)
            except (IRSchemaError, AssertionError, TypeError, ValueError):
                continue
            if not isinstance(return_type, TupleType) or len(return_type.fields) != 2:
                continue
            relation = (return_type, tuple(input_types))
            if relation in seen:
                continue
            seen.add(relation)
            model = context.operation_cost_model
            factors = model.cost_factors(definition, typed_inputs, node.attrs, return_type)
            results.append(
                DistributedCandidate(
                    distributed_candidate_id(
                        node.id,
                        "qkv_rope_cache",
                        return_type,
                        tuple(input_types),
                    ),
                    return_type,
                    tuple(input_types),
                    (context.operation_cost_model.get_latency(factors, return_type) if factors is not None else min(
                        sum(_local_bytes(value, model.dim_bindings) for value in input_types),
                        2_000_000_000,
                    )),
                    "qkv-rope-cache-output-sbp",
                    target_op=node.op,
                    objective_kind="analytic" if factors is not None else "heuristic",
                    objective_model=(context.operation_cost_model.identity if factors is not None
                                     else "flagmega.qkv-rope-local-bytes/v1"),
                    objective_evidence=(
                        "materialized-stats-apply-type-relation",
                        "op-definition-cost-factors",
                        "rope-type-relation",
                        "cache-update-type-relation",
                    ),
                )
            )
        return tuple(results)


def _qkv_rope_input_types(choices, node):
    # RoPE requires replicated tables. A nonreplicated normalization parameter
    # must have the same owner axes as its Q or K suffix.
    tables = tuple(tuple(value for value in values if all_broadcast(value)) for values in choices[5:7])
    for qkv in choices[0]:
        if not isinstance(qkv, TupleType) or len(qkv.fields) != 3:
            continue
        parameters = []
        for index, values in enumerate(choices[1:5]):
            head = qkv.fields[index % 2]
            role = ("q", "k")[index % 2]
            axis = node.attrs[f"{role}_axis"] % head.tensor.rank
            owners = tuple(getattr(policy, "hierarchy_axes", ()) for policy in head.axis_policies[axis:])
            parameters.append(tuple(value for value in values if all_broadcast(value) or owners == tuple(
                getattr(policy, "hierarchy_axes", ()) for policy in value.axis_policies
            )))
        yield from ((qkv, *values) for values in product(*parameters, *tables, *choices[7:]))


def _local_bytes(value: IRType, dim_bindings) -> int:
    if isinstance(value, RefType):
        return 0
    if isinstance(value, TupleType):
        return sum(_local_bytes(field, dim_bindings) for field in value.fields)
    tensor = local_tensor_type(value) if isinstance(value, DistributedType) else value
    if not isinstance(tensor, TensorType):
        return 0
    elements = shape_cost_elements(tensor.shape, dim_bindings)
    return 1 << 20 if elements is None else elements * tensor.dtype.itemsize


def _candidate_input_types(
    values: tuple[IRType, ...],
    logical: IRType,
    context: DistributedCandidateContext,
    *,
    distribute: bool,
) -> tuple[IRType, ...]:
    if not distribute:
        return (logical,)
    result: list[IRType] = []
    for value in values:
        candidate = _lift_logical_tensors(value, context)
        if candidate not in result:
            result.append(candidate)
    return tuple(result)


def _qkv_candidate_input_types(
    values: tuple[IRType, ...],
    logical: IRType,
    context: DistributedCandidateContext,
    *,
    head_axis: int,
) -> tuple[IRType, ...]:
    """Enumerate owner-local head and rotary-dimension layouts for Q/K/V.

    A reshape may be materialized from canonical storage and therefore expose
    only a broadcast inferred type.  nncase still offers downstream
    ``ShardedView`` candidates at the Q/K/V head boundary: query heads can use
    one placement axis while the usually smaller KV-head domain can use a
    different axis.  Enumerating those semantic layouts here lets the global
    AutoDistribution solve insert the views and account for the downstream
    local work; it does not prescribe which mesh axis a model must use.
    """

    if not isinstance(logical, TupleType) or len(logical.fields) != 3:
        return _candidate_input_types(
            values, logical, context, distribute=True
        )
    options: list[tuple[IRType, ...]] = []
    for field in logical.fields:
        tensor = field.tensor if isinstance(field, DistributedType) else field
        if not isinstance(tensor, TensorType) or not 0 <= head_axis < tensor.rank:
            return ()
        policies = [SBP.broadcast() for _ in tensor.shape]
        candidates: list[IRType] = [
            DistributedType(tensor, tuple(policies), context.placement)
        ]
        for placement_axis, owner_count in enumerate(
            context.placement.hierarchy
        ):
            if owner_count <= 1:
                continue
            for split in context.split_candidates(
                tensor,
                head_axis,
                (placement_axis,),
                purpose="output",
            ):
                split_policies = list(policies)
                split_policies[head_axis] = split
                candidate = DistributedType(
                    tensor, tuple(split_policies), context.placement
                )
                if candidate not in candidates:
                    candidates.append(candidate)
        options.append(tuple(candidates))

    result: list[IRType] = []
    for value in values:
        candidate = _lift_logical_tensors(value, context)
        if candidate not in result:
            result.append(candidate)
    for fields in product(*options):
        candidate = TupleType(tuple(fields), logical.is_variadic)
        if candidate not in result:
            result.append(candidate)
    tensors = tuple(field.tensor if isinstance(field, DistributedType) else field for field in logical.fields)
    for fields in coupled_rotary_layouts(
        context, tensors, head_axis, tuple(context.source_call.attrs["qkv_layout"]).index("dim"),
        context.source_call.attrs.get("rotary_dim"),
    ):
        candidate = TupleType(fields, logical.is_variadic)
        if candidate not in result:
            result.append(candidate)
    return tuple(result)


def _lift_logical_tensors(
    value: IRType,
    context: DistributedCandidateContext,
) -> IRType:
    if isinstance(value, DistributedType):
        return value
    if isinstance(value, TensorType):
        return broadcast_type(value, context.placement)
    if isinstance(value, TupleType):
        return TupleType(
            tuple(_lift_logical_tensors(field, context) for field in value.fields),
            value.is_variadic,
        )
    return value


__all__ = ["QKVRoPEWithCacheCandidateProvider"]


class RoPECandidateProvider(TypeInferenceCandidateProvider):
    def __init__(self):
        super().__init__(frozenset({"nn.rope", "ftt.vectorized_rope"}))

    def _enumerate_candidates(self, context):
        results = {candidate.id: candidate for candidate in super()._enumerate_candidates(context)}
        node = context.source_call
        tensors = tuple(tensor_of(context.module.node_map[value].type) for value in node.inputs)
        tables = tuple(broadcast_ir_type(tensor, context.placement) for tensor in tensors[1:])
        for layout in dict.fromkeys(rotary_layouts(context, tensors[0], 1, 2, node.attrs.get("rotary_dim"))):
            candidate = self._candidate(context, (layout, *tables))
            if candidate is not None:
                results[candidate.id] = candidate
        return tuple(results.values())
