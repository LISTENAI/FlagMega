# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Distribution candidates for convolution and recurrent state updates."""

from __future__ import annotations

from dataclasses import replace

from flagmega.ir import (
    SBP,
    DistributedType,
    IRType,
    TensorType,
    TupleType,
)
from flagmega.ir.schemas.states.gdn import is_ragged_gdn_type, is_singleton_ragged_gdn
from flagmega.ir.types.distributed_inference import broadcast_type, split_type, tensor_of
from flagmega.passes.distributed.providers.core import _can_split as _can_split
from flagmega.passes.distributed.providers.core import _candidate_id as _candidate_id
from flagmega.passes.distributed.providers.core import _cost_candidate as _cost_candidate
from flagmega.passes.distributed.providers.core import _replicated as _replicated
from flagmega.passes.distributed.search.candidates import (
    DistributedCandidate,
    DistributedCandidateContext,
    DistributedCandidateProviderBase,
)


def _passes_token_states(base_inputs: int):
    """Enumerate as without a verify step's refs, then pass those refs through every candidate."""
    def decorate(method):
        def enumerate_candidates(self, context):
            node = context.source_call
            if not any(map(node.attrs.get, ("token_states", "deferred_updates"))):
                return method(self, context)
            refs = tuple(context.module.node_map[value].type for value in node.inputs[base_inputs:])
            attrs = {key: value for key, value in node.attrs.items() if key not in ("token_states", "deferred_updates")}
            inner = replace(context, source_call=replace(node, inputs=node.inputs[:base_inputs], attrs=attrs),
                            available_input_types=context.available_input_types[:base_inputs])
            return tuple(replace(candidate, input_types=(*candidate.input_types, *refs))
                         for candidate in method(self, inner))
        return enumerate_candidates
    return decorate


class GdnConvolutionCandidateProvider(DistributedCandidateProviderBase):
    op_names = frozenset({"nn.gdn_convolution"})
    allows_partial_inputs = True
    is_exhaustive = True

    @_passes_token_states(3)
    def _enumerate_candidates(self, context: DistributedCandidateContext) -> tuple[DistributedCandidate, ...]:
        node = context.source_call
        module = context.module
        placement = context.placement
        logical_inputs = [module.node_map[value].type for value in node.inputs]
        replicated = _replicated(context, 0)
        if len(logical_inputs) == 4 or (is_ragged_gdn_type(logical_inputs[1]) and (
            module.metadata.get("pinned_readonly")
            or not is_singleton_ragged_gdn(logical_inputs[1], tensor_of(logical_inputs[0]).shape[0])
        )):
            return (_cost_candidate(context, replicated),)
        assert isinstance(node.type, TupleType) and len(node.type.fields) == 2
        qkv = tensor_of(logical_inputs[0])
        conv_weight = tensor_of(logical_inputs[2])
        output = tensor_of(node.type.fields[0])
        values = [replicated]
        hierarchy_axes = tuple(range(placement.rank))
        if _can_split(
                hierarchy_axes,
                placement,
            (qkv, 1),
            (conv_weight, 0),
            (output, 1),
        ):
            values.append(
                DistributedCandidate(
                    _candidate_id(node.id, "channel_split", hierarchy_axes, placement),
                    TupleType((
                        split_type(output, 1, placement, hierarchy_axes),
                        node.type.fields[1],
                    )),
                    (
                        split_type(qkv, 1, placement, hierarchy_axes),
                        logical_inputs[1],
                        split_type(conv_weight, 0, placement, hierarchy_axes),
                    ),
                    0,
                    "gdn-convolution-channel-sbp",
                ))
            values.extend(
                _gdn_direct_partial_candidates(
                    context,
                    tensor_axis=1,
                    materialized_return=TupleType((
                        split_type(output, 1, placement, hierarchy_axes),
                        node.type.fields[1],
                    )),
                    base_inputs=(
                        split_type(qkv, 1, placement, hierarchy_axes),
                        logical_inputs[1],
                        split_type(conv_weight, 0, placement, hierarchy_axes),
                    ),
                    source_input_index=0,
                    reason="gdn-convolution-direct-sum-partial",
                ))
        else:
            for qkv_type, weight_type, output_type in _gdn_ragged_split_types(context,
                                                                              ((qkv, 1), (conv_weight, 0), (output, 1)),
                                                                              hierarchy_axes):
                values.append(
                    DistributedCandidate(
                        _candidate_id(node.id, "channel_split", hierarchy_axes, placement),
                        TupleType((output_type, node.type.fields[1])),
                        (qkv_type, logical_inputs[1], weight_type),
                        0,
                        "gdn-convolution-channel-sbp",
                    ))
        return tuple(_cost_candidate(context, candidate) for candidate in values)


class GdnRecurrentCandidateProvider(DistributedCandidateProviderBase):
    op_names = frozenset({"nn.gdn_recurrent_core"})
    allows_partial_inputs = True
    is_exhaustive = True

    @_passes_token_states(9)
    def _enumerate_candidates(self, context: DistributedCandidateContext) -> tuple[DistributedCandidate, ...]:
        node = context.source_call
        module = context.module
        placement = context.placement
        logical_inputs = [module.node_map[value].type for value in node.inputs]
        replicated = _replicated(context, 0)
        if len(logical_inputs) == 10 or (is_ragged_gdn_type(logical_inputs[0]) and (
            module.metadata.get("pinned_readonly")
            or not is_singleton_ragged_gdn(logical_inputs[0], tensor_of(logical_inputs[1]).shape[0])
        )):
            return (_cost_candidate(context, replicated),)
        assert isinstance(node.type, TupleType) and isinstance(node.type.fields[0], TensorType)
        z = tensor_of(logical_inputs[2])
        output = tensor_of(node.type.fields[0])
        values = [replicated]
        hierarchy_axes = tuple(range(placement.rank))
        if _can_split(hierarchy_axes, placement, (z, 1), (output, 1)):
            inputs: list[IRType] = [logical_inputs[0]]
            for index, value in enumerate(logical_inputs[1:], start=1):
                tensor = tensor_of(value)
                inputs.append(
                    split_type(tensor, 1, placement, hierarchy_axes) if index ==
                    2 else broadcast_type(tensor, placement))
            return_type = TupleType((
                split_type(output, 1, placement, hierarchy_axes),
                node.type.fields[1],
            ))
            values.append(
                DistributedCandidate(
                    _candidate_id(node.id, "head_split", hierarchy_axes, placement),
                    return_type,
                    tuple(inputs),
                    0,
                    "gdn-recurrent-head-sbp",
                ))
            values.extend(
                _gdn_direct_partial_candidates(
                    context,
                    tensor_axis=1,
                    materialized_return=return_type,
                    base_inputs=tuple(inputs),
                    source_input_index=2,
                    reason="gdn-recurrent-direct-sum-partial",
                ))
        else:
            for z_type, output_type in _gdn_ragged_split_types(context, ((z, 1), (output, 1)), hierarchy_axes):
                inputs = tuple(
                    value if index == 0 else z_type if index == 2 else broadcast_type(tensor_of(value), placement)
                    for index, value in enumerate(logical_inputs))
                values.append(
                    DistributedCandidate(
                        _candidate_id(node.id, "head_split", hierarchy_axes, placement),
                        TupleType((output_type, node.type.fields[1])),
                        inputs,
                        0,
                        "gdn-recurrent-head-sbp",
                    ))
        return tuple(_cost_candidate(context, candidate) for candidate in values)


def _gdn_ragged_split_types(context, tensor_axes, hierarchy_axes):
    """Use only target-owned maps accepted by every channel-coupled tensor.

    Equal splits retain their existing relation. For a ragged extent, generic
    GDN must not suppress a legal physical policy before the target can offer
    it. The common map also gives each state channel exactly one owner.
    """
    alternatives = tuple(
        context.split_candidates(tensor, axis, hierarchy_axes, purpose="output") for tensor, axis in tensor_axes)
    result = []
    for policy in alternatives[0]:
        if not all(policy in values for values in alternatives[1:]):
            continue
        types = []
        for tensor, axis in tensor_axes:
            policies = [SBP.broadcast() for _ in tensor.shape]
            policies[axis] = policy
            types.append(DistributedType(tensor, tuple(policies), context.placement))
        result.append(tuple(types))
    return tuple(result)


def _gdn_direct_partial_candidates(
    context: DistributedCandidateContext,
    *,
    tensor_axis: int,
    materialized_return: IRType,
    base_inputs: tuple[IRType, ...],
    source_input_index: int,
    reason: str,
) -> tuple[DistributedCandidate, ...]:
    """Reuse legal upstream Sum-partial values, matching nncase's providers."""

    if len(context.available_input_types) != len(base_inputs):
        return ()
    result: list[DistributedCandidate] = []
    placement = context.placement
    all_axes = set(range(placement.rank))
    source_tensor = tensor_of(context.module.node_map[context.source_call.inputs[source_input_index]].type)
    for available in context.available_input_types[source_input_index]:
        if not isinstance(available, DistributedType):
            continue
        if available.tensor != source_tensor or available.placement != placement or available.partial is None:
            continue
        policy = available.axis_policies[tensor_axis]
        split_axes = set(policy.hierarchy_axes) if hasattr(policy, "hierarchy_axes") else set()
        partial_axes = set(available.partial.axes)
        if (
            any(
                not isinstance(item, type(SBP.broadcast()))
                for index, item in enumerate(available.axis_policies)
                if index != tensor_axis
            )
            or split_axes & partial_axes
            or split_axes | partial_axes != all_axes
        ):
            continue
        inputs = list(base_inputs)
        inputs[source_input_index] = available
        axes = "_".join(str(axis) for axis in available.partial.axes)
        result.append(DistributedCandidate(
            f"distribution.{context.source_call.id}.partial_{axes}.direct",
            materialized_return,
            tuple(inputs),
            0,
            reason,
        ))
    return tuple(result)
