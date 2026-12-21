# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared candidate construction, cost, and mesh helpers."""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations
from math import prod

from flagmega.ir import (
    DistributedType,
    IRType,
    Node,
    OpCostFactors,
    ParameterKind,
    Placement,
    RefType,
    TensorType,
    TupleType,
    get_definition,
    local_tensor_type,
)
from flagmega.ir.types.dim_cost import shape_cost_elements
from flagmega.ir.types.distributed_inference import broadcast_ir_type, tensor_of
from flagmega.ir.types.local_shard import max_chip_active_elements
from flagmega.passes.distributed.search.candidate_identity import distributed_candidate_id
from flagmega.passes.distributed.search.candidates import (
    DistributedCandidate,
    DistributedCandidateContext,
    DistributedCandidateProviderBase,
    DistributedCandidateTuple,
)
from flagmega.passes.distributed.search.type_analysis import infer_candidate


def _replicated(context: DistributedCandidateContext, cost: int) -> DistributedCandidate:
    node = context.source_call
    return DistributedCandidate(
        f"distribution.{node.id}.replicated",
        broadcast_ir_type(node.type, context.placement),
        tuple(
            broadcast_ir_type(context.module.node_map[value].type, context.placement)
            for value in node.inputs
        ),
        cost,
        "broadcast-replicated",
    )


def _tensor_bytes(value: IRType) -> int:
    tensor = tensor_of(value)
    if any(not dimension.is_fixed for dimension in tensor.shape):
        return 1 << 20
    return prod(dimension.fixed_value for dimension in tensor.shape) * tensor.dtype.itemsize


def _ir_type_bytes(value: IRType) -> int:
    if isinstance(value, RefType):
        return 0
    if isinstance(value, TupleType):
        return sum(_ir_type_bytes(field) for field in value.fields)
    return _tensor_bytes(value)


def _matmul_work(output: TensorType, value: TensorType) -> int:
    if any(not dimension.is_fixed for dimension in (*output.shape, *value.shape)):
        return 10_000_000
    output_lanes = getattr(output.dtype, "lane_count", 1)
    value_lanes = getattr(value.dtype, "lane_count", 1)
    elements = prod(dimension.fixed_value for dimension in output.shape) * output_lanes
    reduction = value.shape[-1].fixed_value * value_lanes
    return min(elements * reduction, 2_000_000_000)


def _mesh_axis_combinations(placement: Placement) -> tuple[tuple[int, ...], ...]:
    """Match nncase's non-empty placement-axis combination enumeration."""

    return tuple(
        axes
        for count in range(1, placement.rank + 1)
        for axes in combinations(range(placement.rank), count)
        if _shard_count(placement, axes) > 1
    )


def _shard_count(placement: Placement, hierarchy_axes: tuple[int, ...]) -> int:
    return prod(placement.hierarchy[axis] for axis in hierarchy_axes)


def _can_split(
    hierarchy_axes: tuple[int, ...],
    placement: Placement,
    *tensor_axes: tuple[TensorType, int],
) -> bool:
    divisor = _shard_count(placement, hierarchy_axes)
    return all(_axis_divides(tensor, tensor_axis, divisor) for tensor, tensor_axis in tensor_axes)


def _candidate_id(
    node_id: str,
    kind: str,
    hierarchy_axes: tuple[int, ...],
    placement: Placement,
) -> str:
    if placement.rank == 1:
        return f"distribution.{node_id}.{kind}"
    axes = "_".join(str(axis) for axis in hierarchy_axes)
    return f"distribution.{node_id}.axes_{axes}.{kind}"


def _cost_candidate(context, candidate, *, evidence=(), preserve_unit_heuristic=False):
    node = context.source_call
    definition = get_definition(node.op)
    inputs = tuple(Node(f"<cost-{index}>", "builtin.var", (), value, attrs={"name": f"arg{index}"})
                   for index, value in enumerate(candidate.input_types))
    attrs = node.attrs if candidate.target_attrs is None else candidate.target_attrs
    model = context.operation_cost_model
    factors = model.cost_factors(definition, inputs, attrs, candidate.return_type)
    reason = f"candidate-reason:{candidate.reason}"
    if factors is None:
        factors = memory_cost_factors(candidate.return_type, candidate.input_types, dim_bindings=model.dim_bindings)
        kind, identity = "heuristic", "flagmega.distributed-memory-estimate/v1"
        cost_evidence = ("local-input-output-traffic", "hierarchical-target-latency", reason)
    elif preserve_unit_heuristic and model.identity == "flagmega.target-op-cost.unit/v2":
        kind, identity = "heuristic", "flagmega.distributed-work/v1"
        cost_evidence = (reason,)
    else:
        kind, identity = "analytic", model.identity
        cost_evidence = ("op-definition-cost-factors", "hierarchical-target-latency", reason)
    return replace(
        candidate, operation_cost=model.get_latency(factors, candidate.return_type),
        objective_kind=kind, objective_model=identity, objective_evidence=(*cost_evidence, *evidence),
    )


def _axis_divides(tensor: TensorType, axis: int, divisor: int) -> bool:
    dimension = tensor.shape[axis]
    return not dimension.is_fixed or dimension.fixed_value % divisor == 0


class TypeInferenceCandidateProvider(DistributedCandidateProviderBase):
    """Combine forward inference with operation-owned inverse type relations.

    The provider owns no layout policy.  It feeds the producer layouts already
    available in the search graph into the operation's handwritten
    ``infer_type`` implementation. Ops with a declared inverse may also use
    target-owned output seeds and consumer demands, even when their requested
    input types need an explicit reshard. Every inverse relation is checked by
    forward inference; unknown inverse semantics are never invented here.
    """

    allows_partial_inputs = False
    is_exhaustive = True

    def __init__(self, op_names: frozenset[str]) -> None:
        if not op_names:
            raise ValueError(
                "TypeInferenceCandidateProvider requires at least one op name.")
        self.op_names = frozenset(op_names)

    def get_return_candidate_types(self, context, default_return_types):
        values = dict.fromkeys(c.return_type for c in self.get_candidates(context))
        for output_type in default_return_types:
            if self._inverse_candidates(context, output_type):
                values[output_type] = None
        return tuple(values)

    def _candidates_for_return(self, context, return_type):
        values = {c.id: c for c in self.get_candidates(context) if c.return_type == return_type}
        values.update((c.id, c) for c in self._inverse_candidates(context, return_type))
        return tuple(values.values())

    def try_get_input_type_tuples(self, context, return_type):
        return tuple(DistributedCandidateTuple(c.input_types, c.reason)
                     for c in self._candidates_for_return(context, return_type))

    def create_candidate(self, context, return_type, inputs):
        candidate = next(c for c in self._candidates_for_return(context, return_type)
                         if c.input_types == inputs.input_types and c.reason == inputs.reason)
        return replace(candidate, target_op=context.source_call.op)

    def _inverse_candidates(self, context, output_type):
        if context.source_call.op not in self.op_names:
            return ()
        if isinstance(output_type, DistributedType) and output_type.placement != context.placement:
            return ()
        definition = get_definition(context.source_call.op)
        logical_inputs = tuple(context.module.node_map[value].type for value in context.source_call.inputs)
        tuples = definition.infer_distributed_input_types(output_type, logical_inputs, context.source_call.attrs)
        return tuple(candidate for inputs in tuples or ()
                     if (candidate := self._candidate(context, tuple(inputs))) is not None
                     and candidate.return_type == output_type)

    def _enumerate_candidates(
        self,
        context: DistributedCandidateContext,
    ) -> tuple[DistributedCandidate, ...]:
        node = context.source_call
        if node.op not in self.op_names:
            return ()
        logical_inputs = tuple(
            context.module.node_map[input_id].type for input_id in node.inputs
        )
        if len(context.available_input_types) != len(logical_inputs):
            return ()
        definition = get_definition(node.op)
        # A variadic ParameterInfo describes every remaining operand, not
        # one tuple-valued edge. Preserve each actual edge in the candidate.
        parameters = tuple(
            parameter
            for parameter in definition.input_parameters
            for _ in (
                range(parameter.input_index, len(logical_inputs)) if parameter.variadic else (parameter.input_index,)
            )
        )
        choices = tuple(
            _candidate_input_types(
                available,
                logical,
                context,
                distribute=parameter.parameter_kind == ParameterKind.INPUT,
            )
            for available, logical, parameter in zip(
                context.available_input_types,
                logical_inputs,
                parameters,
                strict=True,
            )
        )
        if any(not values for values in choices):
            return ()

        results = {}
        for input_types in definition.distributed_input_type_tuples(choices, node.attrs):
            candidate = self._candidate(context, tuple(input_types))
            if candidate is not None:
                results[candidate.id] = candidate
        output_types = definition.distributed_output_type_candidates(choices, node.type, node.attrs)
        # Target-owned output seeds are useful only when the operation has an
        # inverse relation. A provider cannot synthesize one by copying SBPs.
        broad = broadcast_ir_type(node.type, context.placement)
        if definition.infer_distributed_input_types(broad, logical_inputs, node.attrs) is not None:
            output_types = (*output_types, *context.leaf_candidate_types(broad.tensor)) if isinstance(
                broad, DistributedType) else output_types
        for output_type in dict.fromkeys(output_types):
            for candidate in self._inverse_candidates(context, output_type):
                results[candidate.id] = candidate
        return tuple(results.values())

    def _candidate(self, context, input_types):
        if any(_has_partial(value) for value in input_types):
            return None
        node = context.source_call
        analysis = infer_candidate(context, get_definition(node.op), input_types)
        if analysis is None:
            return None
        return_type, factors = analysis
        return DistributedCandidate(
            distributed_candidate_id(node.id, "operation-type-inference-sbp", return_type, input_types),
            return_type,
            tuple(input_types),
            context.operation_cost_model.get_latency(
                factors if factors is not None else memory_cost_factors(
                    return_type, input_types, dim_bindings=context.operation_cost_model.dim_bindings),
                return_type),
            "operation-type-inference-sbp",
            objective_kind="heuristic" if factors is None else "analytic",
            objective_model=("flagmega.operation-type-inference-local-work/v1" if factors is None
                             else context.operation_cost_model.identity),
            objective_evidence=("producer-candidate-layout", "operation-owned-distributed-type-inference",
                                "op-definition-cost-factors", "hierarchical-target-latency"),
        )


def _has_partial(value):
    return (isinstance(value, DistributedType) and value.partial is not None
            or isinstance(value, TupleType) and any(_has_partial(field) for field in value.fields))


def _candidate_input_types(
    available: tuple[IRType, ...],
    logical: IRType,
    context: DistributedCandidateContext,
    *,
    distribute: bool,
) -> tuple[IRType, ...]:
    if not distribute:
        # nncase's VisitLeafArgument terminates ParameterKind.Attribute
        # operands.  The operand remains a graph value (and editable Python
        # expression), but it cannot acquire an SBP contract.
        return (logical,)
    values: list[IRType] = [broadcast_ir_type(logical, context.placement)]
    for value in available:
        # A logical tensor originates outside the distributed domain. Mirror
        # nncase TryAddOriginator: expose target-owned leaf layouts at this use
        # edge, not just B. Otherwise a Cast directly on a function parameter
        # can never be shard-local, even if its consumer and refined ABI are S.
        # Already-distributed producers retain only their available contracts;
        # arbitrary new distributions must still be explicit reshard edges.
        if isinstance(value, TensorType):
            candidates = context.leaf_candidate_types(value)
        else:
            candidates = (broadcast_ir_type(value, context.placement) if _is_logical_tensor(value) else value,)
        for candidate in candidates:
            if candidate not in values:
                values.append(candidate)
    return tuple(values)


def _is_logical_tensor(value: IRType) -> bool:
    if isinstance(value, TensorType):
        return True
    if isinstance(value, TupleType):
        return any(_is_logical_tensor(field) for field in value.fields)
    return False


def _work_traffic(value: IRType, dim_bindings) -> tuple[int, int]:
    """Return per-block bytes and bytes already aggregated across a chip."""
    if isinstance(value, RefType):
        return 0, 0
    if isinstance(value, TupleType):
        traffic = tuple(_work_traffic(field, dim_bindings) for field in value.fields)
        return (min(sum(local for local, _ in traffic), 2_000_000_000),
                min(sum(chip for _, chip in traffic), 2_000_000_000))
    if isinstance(value, DistributedType) and any(not axis.is_fixed for axis in value.tensor.shape):
        active = max_chip_active_elements(value, dim_bindings=dim_bindings)
        if active is not None:
            return 0, min(active * value.tensor.dtype.itemsize, 2_000_000_000)
    tensor = local_tensor_type(value) if isinstance(value, DistributedType) else value
    if not isinstance(tensor, TensorType):
        return 0, 0
    elements = shape_cost_elements(tensor.shape, dim_bindings)
    if elements is None:
        return 1 << 20, 0
    return min(elements * tensor.dtype.itemsize, 2_000_000_000), 0


def memory_cost_factors(return_type, input_types, *, dim_bindings=None):
    reads = tuple(_work_traffic(value, dim_bindings) for value in input_types)
    local_write, chip_write = _work_traffic(return_type, dim_bindings)
    return OpCostFactors(
        chip_global_memory_load_bytes=sum(local for local, _ in reads),
        chip_global_memory_store_bytes=local_write,
        chip_aggregate_memory_load_bytes=sum(chip for _, chip in reads),
        chip_aggregate_memory_store_bytes=chip_write,
    )


__all__ = ["TypeInferenceCandidateProvider"]
