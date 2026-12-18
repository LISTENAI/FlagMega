# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Legality analysis for projection/cast/argmax epilogue fusion."""

from __future__ import annotations

from dataclasses import dataclass

from flagmega.ir import DType, IRModule, Node, TensorType, VectorType, logical_type


@dataclass(frozen=True)
class ProjectionLogitsArgmaxMatch:
    producer: str
    adapters: tuple[str, ...]
    logits: str
    sampler: str
    cast: str | None = None
    public_logits: str | None = None


_PROJECTIONS = {"math.matmul", "math.packed_dense_matmul", "ftt.packed_matmul"}


def scalar_row(value):
    """Describe a scalar or trailing-vector tensor without changing element order."""
    value = logical_type(value)
    if not isinstance(value, TensorType) or not all(dim.is_fixed for dim in value.shape):
        return None
    shape = tuple(dim.fixed_value for dim in value.shape)
    if isinstance(value.dtype, VectorType):
        if not shape:
            return None
        return value.dtype.elem_type, (*shape[:-1], shape[-1] * value.dtype.lane_count)
    return value.dtype, shape


def is_projection_view(source: Node, view: Node) -> bool:
    if view.inputs != (source.id,):
        return False
    if view.op in {"distributed.boxing", "distributed.sharded_view"}:
        return logical_type(source.type) == logical_type(view.type)
    if view.op == "tensors.bitcast":
        row = scalar_row(source.type)
        return row is not None and row == scalar_row(view.type)
    return False


def find_projection_logits_argmax_matches(
    module: IRModule,
) -> dict[str, ProjectionLogitsArgmaxMatch]:
    """Find closed paths from a projection to a public FP32 result and argmax."""
    users: dict[str, list[Node]] = {node.id: [] for node in module.nodes}
    for node in module.nodes:
        for input_id in node.inputs:
            users[input_id].append(node)
    public_outputs = {value for function in module.functions for value in function.outputs}
    matches = {}
    for producer in module.nodes:
        if producer.op not in _PROJECTIONS:
            continue
        row = scalar_row(producer.type)
        if row is None or row[0] not in {DType.BFLOAT16, DType.FLOAT32}:
            continue
        current = producer
        adapters = []
        cast = None
        while True:
            consumers = users[current.id]
            sampler = next((user for user in consumers if user.op == "nn.greedy_sample"), None)
            if sampler is not None:
                exposed = current
                remaining = [user for user in consumers if user is not sampler]
                while len(remaining) == 1 and is_projection_view(exposed, remaining[0]):
                    exposed = remaining[0]
                    remaining = users[exposed.id]
                if (not remaining and exposed.id in public_outputs
                        and sampler.inputs == (current.id,)
                        and scalar_row(current.type) == (DType.FLOAT32, row[1])):
                    matches[producer.id] = ProjectionLogitsArgmaxMatch(
                        producer.id, tuple(adapters), current.id, sampler.id, cast, exposed.id,
                    )
                break
            if current.id in public_outputs or len(consumers) != 1:
                break
            candidate = consumers[0]
            if is_projection_view(current, candidate):
                adapters.append(candidate.id)
            elif (cast is None and row[0] == DType.BFLOAT16 and candidate.op == "tensors.cast"
                    and candidate.inputs == (current.id,)
                    and scalar_row(candidate.type) == (DType.FLOAT32, row[1])):
                cast = candidate.id
            else:
                break
            current = candidate
    return matches


__all__ = [
    "ProjectionLogitsArgmaxMatch",
    "find_projection_logits_argmax_matches",
]
