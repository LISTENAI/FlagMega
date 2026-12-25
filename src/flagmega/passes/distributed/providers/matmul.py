# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Distribution candidates for matrix products and gated projections."""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations, product
from math import prod

from flagmega.errors import IRSchemaError
from flagmega.ir import (
    SBP,
    DistributedType,
    IRType,
    Node,
    NoneType,
    Placement,
    SBPPartial,
    SBPSplit,
    TensorType,
    VectorType,
    is_distributable,
    local_shape,
    scale_split_units,
)
from flagmega.ir.ops.core import get_definition
from flagmega.ir.ops.math.matmul import SPLIT_K4_REDUCTION_ORDER
from flagmega.ir.ops.tensors.k_major import parse_k_major_layout
from flagmega.ir.types.distributed_inference import broadcast_ir_type, broadcast_type, split_type, tensor_of
from flagmega.passes.distributed.providers.core import _candidate_id as _candidate_id
from flagmega.passes.distributed.providers.core import _cost_candidate as _cost_candidate
from flagmega.passes.distributed.providers.core import _mesh_axis_combinations as _mesh_axis_combinations
from flagmega.passes.distributed.providers.core import _replicated as _replicated
from flagmega.passes.distributed.providers.core import _shard_count as _shard_count
from flagmega.passes.distributed.providers.core import memory_cost_factors
from flagmega.passes.distributed.search.candidates import (
    DistributedCandidate,
    DistributedCandidateContext,
    DistributedCandidateProviderBase,
)


class MatMulCandidateProvider(DistributedCandidateProviderBase):
    op_names = frozenset({
        "math.block_scaled_matmul",
        "math.packed_block_scaled_matmul",
        "math.packed_dense_matmul",
        "math.matmul",
        "math.vectorized_matmul",
    })
    allows_partial_inputs = True
    is_exhaustive = True

    def _enumerate_candidates(self, context: DistributedCandidateContext) -> tuple[DistributedCandidate, ...]:
        node = context.source_call
        module = context.module
        value = tensor_of(module.node_map[node.inputs[0]].type)
        weight = tensor_of(module.node_map[node.inputs[1]].type)
        output = tensor_of(node.type)
        placement = context.placement
        original_inputs = tuple(module.node_map[value_id].type for value_id in node.inputs)

        logical = node.op in ("math.matmul", "math.vectorized_matmul")
        transpose_a = bool(node.attrs.get("transpose_a", False)) if logical else False
        transpose_b = bool(node.attrs.get("transpose_b", False)) if logical else True
        value_k_axis = 0 if transpose_a else 1
        scalar_packed = node.op == "math.packed_dense_matmul"
        packed_layout = (
            str(node.attrs.get("packed_layout"))
            if scalar_packed else None
        )
        packed_n_lane = 1
        packed_k_lane = 1
        mesh_interleaved = False
        if packed_layout is not None:
            packed_n_lane, packed_k_lane, mesh_interleaved = parse_k_major_layout(
                packed_layout
            )
        elif (
            node.op == "math.packed_block_scaled_matmul"
            and isinstance(weight.dtype, VectorType)
        ):
            packed_k_lane = weight.dtype.lane_count
        output_n_lane = (getattr(output.dtype, "lane_count", 1)
                         if node.op in {"math.block_scaled_matmul", "math.packed_block_scaled_matmul"} else 1)
        if scalar_packed:
            # [K/KLane,N/NLane,payload...]: only the physical N-group axis maps to an
            # independently materializable output split.
            weight_n_axis = 2 if mesh_interleaved else 1
            weight_k_axis = 0
        else:
            weight_n_axis = 0 if transpose_b else 1
            weight_k_axis = 1 if transpose_b else 0
        values = [_replicated(context, 0)]
        if node.attrs.get("paired_swiglu") or node.attrs.get("int8_plane_screen"):
            return tuple(_cost_candidate(context, candidate, preserve_unit_heuristic=True) for candidate in values)

        if node.op == "math.vectorized_matmul":
            m = value.shape[1 if transpose_a else 0]
            if (not m.is_fixed or m.fixed_value <= 1
                    or tuple(node.attrs["rhs_axes"]) not in ((), (weight_n_axis,))
                    or tuple(node.attrs["output_axes"]) not in ((), (1,))
                    or getattr(weight.dtype, "lane_count", 1) != getattr(output.dtype, "lane_count", 1)
                    or weight.shape[weight_n_axis] != output.shape[-1]):
                return tuple(_cost_candidate(context, candidate, preserve_unit_heuristic=True) for candidate in values)

        output_splits: list[tuple[tuple[int, ...], SBPSplit, SBPSplit]] = []
        _enumerate_local_matmul_candidates(
            mesh_interleaved,
            placement,
            context,
            output,
            output_n_lane,
            packed_n_lane,
            scalar_packed,
            weight,
            weight_n_axis,
            output_splits,
            original_inputs,
            value,
            values,
            node,
        )

        if node.op == "math.vectorized_matmul":
            # Logical vectorized GEMM only exposes materialized output-N
            # splits. Its operands keep the complete reduction axis.
            return tuple(_cost_candidate(context, candidate, preserve_unit_heuristic=True) for candidate in values)

        if mesh_interleaved:
            for hierarchy_axes in _mesh_axis_combinations(placement):
                if (
                    not weight.shape[weight_n_axis].is_fixed
                    or weight.shape[weight_n_axis].fixed_value
                    != _shard_count(placement, hierarchy_axes)
                ):
                    continue
                output_inputs = list(original_inputs)
                output_inputs[0] = broadcast_type(value, placement)
                output_inputs[1] = split_type(
                    weight, weight_n_axis, placement, hierarchy_axes)
                output_type = split_type(
                    output,
                    output.rank - 1,
                    placement,
                    hierarchy_axes,
                    block_size=packed_n_lane,
                )
                values.append(DistributedCandidate(
                    _candidate_id(
                        node.id,
                        f"mesh_interleaved_n{packed_n_lane}_output_split",
                        hierarchy_axes,
                        placement,
                    ),
                    output_type,
                    tuple(output_inputs),
                    0,
                    "matmul-mesh-interleaved-output-sbp",
                ))

        _enumerate_split_matmul_candidates(
            node,
            mesh_interleaved,
            value,
            output,
            placement,
            context,
            value_k_axis,
            packed_k_lane,
            output_splits,
            original_inputs,
            weight,
            weight_k_axis,
            weight_n_axis,
            values,
        )
        _enumerate_partial_matmul_candidates(
            mesh_interleaved,
            value,
            weight,
            scalar_packed,
            placement,
            context,
            value_k_axis,
            node,
            packed_k_lane,
            weight_k_axis,
            original_inputs,
            output,
            values,
        )
        if node.attrs.get("reduction_order", "relaxed") in ("mma_k16", SPLIT_K4_REDUCTION_ORDER):
            # Independent M/N work preserves an ordered K accumulator;
            # independently completed K sums change its rounding order.
            values = [candidate for candidate in values
                      if candidate.input_types[0].axis_policies[value_k_axis] == SBP.broadcast()]
        return tuple(_cost_candidate(context, candidate, preserve_unit_heuristic=True) for candidate in values)


def _enumerate_local_matmul_candidates(
    mesh_interleaved,
    placement,
    context,
    output,
    output_n_lane,
    packed_n_lane,
    scalar_packed,
    weight,
    weight_n_axis,
    output_splits,
    original_inputs,
    value,
    values,
    node,
):
    if not mesh_interleaved:
        for hierarchy_axes in _mesh_axis_combinations(placement):
            for output_policy in context.split_candidates(
                output,
                output.rank - 1,
                hierarchy_axes,
                purpose="output",
            ):
                weight_n_policy = (
                    scale_split_units(output_policy, output_n_lane, packed_n_lane)
                    if scalar_packed or output_n_lane != 1
                    else output_policy
                )
                if weight_n_policy is None:
                    continue
                weight_policies = [SBP.broadcast() for _ in weight.shape]
                weight_policies[weight_n_axis] = weight_n_policy
                if not is_distributable(
                    weight, tuple(weight_policies), placement
                ):
                    continue
                output_splits.append(
                    (hierarchy_axes, output_policy, weight_n_policy)
                )

        for output_index, (
            hierarchy_axes,
            output_policy,
            weight_n_policy,
        ) in enumerate(output_splits):
            output_inputs = list(original_inputs)
            output_inputs[0] = broadcast_type(value, placement)
            weight_policies = [SBP.broadcast() for _ in weight.shape]
            weight_policies[weight_n_axis] = weight_n_policy
            output_inputs[1] = DistributedType(
                weight, tuple(weight_policies), placement
            )
            for index in range(2, len(output_inputs)):
                output_inputs[index] = broadcast_ir_type(
                    output_inputs[index], placement
                )
            output_type = DistributedType(
                output,
                tuple(
                    output_policy if axis == output.rank - 1 else SBP.broadcast()
                    for axis in range(output.rank)
                ),
                placement,
            )
            values.append(DistributedCandidate(
                _candidate_id(
                    node.id,
                    f"variant_{output_index}.output_split",
                    hierarchy_axes,
                    placement,
                ),
                output_type,
                tuple(output_inputs),
                0,
                "matmul-output-sbp",
            ))


def _enumerate_split_matmul_candidates(
    node,
    mesh_interleaved,
    value,
    output,
    placement,
    context,
    value_k_axis,
    packed_k_lane,
    output_splits,
    original_inputs,
    weight,
    weight_k_axis,
    weight_n_axis,
    values,
):
    if (
        node.op in {"math.matmul", "math.packed_dense_matmul"}
        and not mesh_interleaved
        and value.rank == 2
        and output.rank == 2
    ):
        # nncase permits a packed/logical MatMul to consume disjoint mesh
        # axes for output-N and reduction-K at the same time.  This is the
        # regular 2-D tensor-parallel form: the output remains split on one
        # hierarchy subset and partial-Sum on another.
        reduction_splits: list[tuple[tuple[int, ...], SBPSplit, SBPSplit]] = []
        for reduction_axes in _mesh_axis_combinations(placement):
            for input_k_policy in context.split_candidates(
                value,
                value_k_axis,
                reduction_axes,
                purpose="reduction",
            ):
                weight_k_policy = (
                    scale_split_units(input_k_policy, 1, packed_k_lane)
                    if node.op == "math.packed_dense_matmul"
                    else input_k_policy
                )
                if weight_k_policy is None:
                    continue
                reduction_splits.append(
                    (reduction_axes, input_k_policy, weight_k_policy)
                )
        for reduction_index, (
            reduction_axes,
            input_k_policy,
            weight_k_policy,
        ) in enumerate(reduction_splits):
            for output_index, (
                output_axes,
                output_policy,
                weight_n_policy,
            ) in enumerate(output_splits):
                if set(reduction_axes) & set(output_axes):
                    continue
                hybrid_inputs = list(original_inputs)
                input_policies = [SBP.broadcast() for _ in value.shape]
                input_policies[value_k_axis] = input_k_policy
                hybrid_inputs[0] = DistributedType(
                    value, tuple(input_policies), placement
                )
                weight_policies = [SBP.broadcast() for _ in weight.shape]
                weight_policies[weight_k_axis] = weight_k_policy
                weight_policies[weight_n_axis] = weight_n_policy
                hybrid_inputs[1] = DistributedType(
                    weight, tuple(weight_policies), placement)
                for index in range(2, len(hybrid_inputs)):
                    hybrid_inputs[index] = broadcast_ir_type(
                        hybrid_inputs[index], placement)
                output_policies = [SBP.broadcast() for _ in output.shape]
                output_policies[output.rank - 1] = output_policy
                hybrid_output = DistributedType(
                    output,
                    tuple(output_policies),
                    placement,
                    partial=SBPPartial(reduction_axes),
                )
                values.append(DistributedCandidate(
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
                    hybrid_output,
                    tuple(hybrid_inputs),
                    0,
                    "matmul-output-K-sbp-partial",
                ))


def _enumerate_partial_matmul_candidates(
    mesh_interleaved,
    value,
    weight,
    scalar_packed,
    placement,
    context,
    value_k_axis,
    node,
    packed_k_lane,
    weight_k_axis,
    original_inputs,
    output,
    values,
):
    if not mesh_interleaved and value.rank == 2 and (weight.rank == 2 or scalar_packed):
        reduction_splits = []
        for hierarchy_axes in _mesh_axis_combinations(placement):
            for input_k_policy in context.split_candidates(
                value,
                value_k_axis,
                hierarchy_axes,
                purpose="reduction",
            ):
                if (
                    node.op in {
                        "math.block_scaled_matmul",
                        "math.packed_block_scaled_matmul",
                    }
                    and not _is_scale_group_aligned_reduction(
                        node,
                        value,
                        value_k_axis,
                        input_k_policy,
                        placement,
                    )
                ):
                    continue
                weight_k_policy = scale_split_units(
                    input_k_policy, 1, packed_k_lane
                )
                if weight_k_policy is None:
                    continue
                weight_policies = [SBP.broadcast() for _ in weight.shape]
                weight_policies[weight_k_axis] = weight_k_policy
                if not is_distributable(
                    weight, tuple(weight_policies), placement
                ):
                    continue
                reduction_splits.append(
                    (hierarchy_axes, input_k_policy, weight_k_policy)
                )
        for reduction_index, (
            hierarchy_axes,
            input_k_policy,
            weight_k_policy,
        ) in enumerate(reduction_splits):
            reduction_inputs = list(original_inputs)
            input_policies = [SBP.broadcast() for _ in value.shape]
            input_policies[value_k_axis] = input_k_policy
            reduction_inputs[0] = DistributedType(
                value, tuple(input_policies), placement
            )
            weight_policies = [SBP.broadcast() for _ in weight.shape]
            weight_policies[weight_k_axis] = weight_k_policy
            reduction_inputs[1] = DistributedType(
                weight, tuple(weight_policies), placement
            )
            for index in range(2, len(reduction_inputs)):
                reduction_inputs[index] = broadcast_ir_type(
                    reduction_inputs[index], placement)
            partial = DistributedType(
                output,
                tuple(SBP.broadcast() for _ in output.shape),
                placement,
                partial=SBPPartial(hierarchy_axes),
            )
            values.append(DistributedCandidate(
                _candidate_id(
                    node.id,
                    f"variant_{reduction_index}.reduction_split",
                    hierarchy_axes,
                    placement,
                ),
                partial,
                tuple(reduction_inputs),
                0,
                "matmul-K-sbp-partial",
            ))


def _is_scale_group_aligned_reduction(
    node,
    value: TensorType,
    value_k_axis: int,
    split: SBPSplit,
    placement: Placement,
) -> bool:
    """Apply nncase's legality rule for dynamic block-FP8 K sharding."""

    if not split.is_contiguous:
        return False
    policies = [SBP.broadcast() for _ in value.shape]
    policies[value_k_axis] = split
    distributed = DistributedType(value, tuple(policies), placement)
    local_k = local_shape(distributed)[value_k_axis]
    if not local_k.is_fixed:
        return False
    scalar_k = local_k.fixed_value * getattr(value.dtype, "lane_count", 1)
    block_k = int(node.attrs.get("weight_block_k", 0))
    return block_k > 0 and scalar_k % block_k == 0


class MatMulGluCandidateProvider(DistributedCandidateProviderBase):
    op_names = frozenset({
        "nn.dense_matmul_glu",
        "nn.packed_dense_matmul_glu",
        "nn.matmul_glu",
        "nn.packed_matmul_glu",
        "nn.swiglu_block_scaled_matmul",
    })
    allows_partial_inputs = False
    is_exhaustive = True

    def _enumerate_candidates(self, context: DistributedCandidateContext) -> tuple[DistributedCandidate, ...]:
        node = context.source_call
        replicated = _replicated(context, 0)
        if node.op == "nn.swiglu_block_scaled_matmul":
            # The Triton renderer requires a dense output row of logical width.
            return (_cost_candidate(context, replicated),)
        module = context.module
        value = tensor_of(module.node_map[node.inputs[0]].type)
        output = tensor_of(node.type)
        placement = context.placement
        original_inputs = [module.node_map[value_id].type for value_id in node.inputs]
        gate = tensor_of(original_inputs[1])
        up = tensor_of(original_inputs[2])
        weight_n_axis = 1 if node.op == "nn.packed_dense_matmul_glu" else 0
        n_lane = (
            parse_k_major_layout(str(node.attrs["packed_layout"]))[0]
            if node.op == "nn.packed_dense_matmul_glu"
            else 1
        )
        values = [replicated]
        split_index = 0
        for hierarchy_axes in _mesh_axis_combinations(placement):
            for output_policy in context.split_candidates(
                output,
                output.rank - 1,
                hierarchy_axes,
                purpose="output",
            ):
                weight_n_policy = scale_split_units(output_policy, 1, n_lane)
                if weight_n_policy is None:
                    continue
                weight_policies = [SBP.broadcast() for _ in gate.shape]
                weight_policies[weight_n_axis] = weight_n_policy
                if not is_distributable(gate, tuple(weight_policies), placement):
                    continue
                inputs = list(original_inputs)
                inputs[0] = broadcast_type(value, placement)
                inputs[1] = DistributedType(
                    gate, tuple(weight_policies), placement
                )
                inputs[2] = DistributedType(
                    up, tuple(weight_policies), placement
                )
                for index in range(3, len(inputs)):
                    inputs[index] = broadcast_type(
                        tensor_of(inputs[index]), placement
                    )
                output_policies = [SBP.broadcast() for _ in output.shape]
                output_policies[output.rank - 1] = output_policy
                values.append(DistributedCandidate(
                    _candidate_id(
                        node.id,
                        f"variant_{split_index}.output_split",
                        hierarchy_axes,
                        placement,
                    ),
                    DistributedType(
                        output, tuple(output_policies), placement
                    ),
                    tuple(inputs),
                    0,
                    "matmul-glu-output-sbp",
                ))
                split_index += 1
        return tuple(_cost_candidate(context, candidate) for candidate in values)


PackedMatMul = get_definition("ftt.packed_matmul")


class PackedMatMulCandidateProvider(DistributedCandidateProviderBase):
    """nncase PackedMatMulDistributedCandidates: align K, preserve M and N.

    The Python search keeps logical originators and creates requested layouts
    on edges. Include those target leaf requests here as well as the layouts
    propagated from producers; reshard planning proves each selected edge.
    """

    op_names = frozenset({PackedMatMul.op_name})
    allows_partial_inputs = False
    is_exhaustive = True

    def _enumerate_candidates(
        self, context: DistributedCandidateContext,
    ) -> tuple[DistributedCandidate, ...]:
        node = context.source_call
        if len(context.available_input_types) != len(PackedMatMul.input_parameters):
            return ()
        lhs_types = _operand_layouts(context, PackedMatMul.lhs.index)
        rhs_types = _operand_layouts(context, PackedMatMul.rhs.index)
        scales = tuple(dict.fromkeys(
            broadcast_ir_type(value, context.placement)
            for value in context.available_input_types[PackedMatMul.scale.index]
        ))
        has_addend = any(
            not isinstance(value, NoneType)
            for value in context.available_input_types[PackedMatMul.addend.index]
        )
        results: list[DistributedCandidate] = []
        seen: set[tuple[IRType, ...]] = set()
        for lhs, rhs, scale in product(lhs_types, rhs_types, scales):
            aligned_rhs = align_rhs_reduction_policy(lhs, rhs)
            if aligned_rhs is None:
                continue
            inputs = (lhs, aligned_rhs, scale, NoneType())
            try:
                output = PackedMatMul.infer_type(_typed_inputs(inputs), node.attrs)
                if has_addend:
                    inputs = (lhs, aligned_rhs, scale, output)
                    output = PackedMatMul.infer_type(_typed_inputs(inputs), node.attrs)
            except IRSchemaError:
                continue
            if inputs in seen:
                continue
            seen.add(inputs)
            factors = context.operation_cost_model.cost_factors(PackedMatMul, _typed_inputs(inputs), node.attrs, output)
            results.append(DistributedCandidate(
                f"distribution.{node.id}.packed_matmul",
                output, inputs,
                context.operation_cost_model.get_latency(
                    factors if factors is not None else memory_cost_factors(
                        output, inputs, dim_bindings=context.operation_cost_model.dim_bindings), output),
                "packed-matmul-operand-sbp",
                objective_kind="analytic" if factors is not None else "heuristic",
                objective_model=(
                    context.operation_cost_model.identity if factors is not None
                    else "flagmega.packed-matmul-output-bytes/v1"
                ),
                objective_evidence=(
                    "producer-candidate-layout", "packed-rhs-n-policy",
                    "lhs-aligned-reduction-policy",
                    "operation-owned-distributed-type-inference",
                    "op-definition-cost-factors",
                ),
            ))
        return tuple(results)


def align_rhs_reduction_policy(
    lhs: DistributedType, rhs: DistributedType,
) -> DistributedType | None:
    """Pack the LHS logical K policy into RHS units without changing RHS N."""

    vector = rhs.tensor.dtype
    if (
        lhs.placement != rhs.placement
        or lhs.partial is not None or rhs.partial is not None
        or lhs.tensor.rank != 2 or rhs.tensor.rank != 2
        or not isinstance(vector, VectorType) or len(vector.lanes) != 3
    ):
        return None
    logical_k = lhs.axis_policies[1]
    k_policy = (
        scale_split_units(logical_k, 1, prod(vector.lanes[1:]))
        if isinstance(logical_k, SBPSplit) else logical_k
    )
    if k_policy is None:
        return None
    policies = (k_policy, rhs.axis_policies[1])
    if rhs.exclusive is not None and any(policy != SBP.broadcast() for policy in policies):
        return None
    if not is_distributable(rhs.tensor, policies, rhs.placement):
        return None
    return replace(rhs, axis_policies=policies)


def _operand_layouts(
    context: DistributedCandidateContext, input_index: int,
) -> tuple[DistributedType, ...]:
    tensor = tensor_of(
        context.module.node_map[context.source_call.inputs[input_index]].type
    )
    values = [
        value for value in context.available_input_types[input_index]
        if isinstance(value, DistributedType) and value.tensor == tensor
        and value.placement == context.placement and value.partial is None
    ]
    by_axis = []
    for axis, dimension in enumerate(tensor.shape):
        policies = [SBP.broadcast()]
        for count in range(1, context.placement.rank + 1):
            for axes in combinations(range(context.placement.rank), count):
                owners = prod(context.placement.hierarchy[a] for a in axes)
                if dimension.is_fixed and dimension.fixed_value < owners:
                    continue
                policies.extend(
                    context.split_candidates(
                        tensor, axis, axes, is_weight=(input_index > 0),
                    )
                )
        by_axis.append(tuple(dict.fromkeys(policies)))
    for policies in product(*by_axis):
        if is_distributable(tensor, policies, context.placement):
            values.append(DistributedType(tensor, policies, context.placement))
    return tuple(dict.fromkeys(values))


def _typed_inputs(types: tuple[IRType, ...]) -> tuple[Node, ...]:
    return tuple(
        Node(f"<packed_input_{i}>", "builtin.var", (), value)
        for i, value in enumerate(types)
    )
