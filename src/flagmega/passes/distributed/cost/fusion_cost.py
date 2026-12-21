# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Joint costs for private candidate regions realized by ordinary graph rules."""

from dataclasses import dataclass, replace

from flagmega.contracts.ftt_rules import builtin_ftt_rules
from flagmega.ir import Node, get_definition


@dataclass(frozen=True)
class CandidateFusion:
    members: tuple[tuple[str, int], ...]
    operation: str
    operation_cost: int
    standalone_cost: int
    invocation_count: int


def candidate_fusions(graph):
    """Use the same typed rewrite legality as post-distribution lowering.

    Costed regions are direct private projection/epilogue pairs. No cost is
    attached to a merely possible fusion across a reshard, an escaping value,
    or a shared producer. Non-analytic candidate prices remain authoritative.
    """
    model = graph.operation_cost_model
    nodes = graph.module.node_map
    users = {}
    for node in graph.module.nodes:
        for value in set(node.inputs):
            users.setdefault(value, []).append(node.id)
    exported = {value for function in graph.module.functions for value in function.outputs}
    rule = builtin_ftt_rules().lower_add_norm_stats_rule()
    result = []
    for consumer in graph.module.nodes:
        if consumer.op != 'ftt.add_norm_stats':
            continue
        producer = nodes[consumer.inputs[0]]
        if (producer.op != 'ftt.packed_matmul' or producer.id in exported
                or producer.id in graph.constant_ids or consumer.id in graph.constant_ids
                or users.get(producer.id) != [consumer.id]):
            continue
        invocations = graph.invocation_counts.get(consumer.id, 1)
        if graph.invocation_counts.get(producer.id, 1) != invocations:
            continue
        for pi, pc in enumerate(graph.bucket_map[producer.id].candidates):
            for ci, cc in enumerate(graph.bucket_map[consumer.id].candidates):
                if pc.return_type != cc.input_types[0]:
                    continue
                candidates = ((producer, pc), (consumer, cc))
                if any(c.objective_kind != "analytic" or c.objective_model != model.identity
                       or c.target_op not in (None, node.op) for node, c in candidates):
                    continue
                # Each use gets its own typed operand: one logical argument
                # can be Broadcast for lhs and Split for the residual.
                operands = tuple(Node(f"<fusion:{i}>", "builtin.var", (), value_type)
                                 for i, value_type in enumerate((*pc.input_types, cc.input_types[1])))
                typed_producer = replace(producer, inputs=tuple(n.id for n in operands[:-1]),
                                         type=pc.return_type, attrs=pc.target_attrs or producer.attrs)
                typed_consumer = replace(consumer, inputs=(producer.id, operands[-1].id),
                                         type=cc.return_type, attrs=cc.target_attrs or consumer.attrs)
                region = replace(graph.module, nodes=(*operands, typed_producer, typed_consumer))
                fused = rule.apply(typed_consumer, region)
                if not isinstance(fused, Node) or fused.op != 'ftt.matmul_norm_stats':
                    continue
                definition = get_definition(fused.op)
                factors = model.cost_factors(
                    definition, tuple(region.node_map[n] for n in fused.inputs), fused.attrs, fused.type,
                )
                if factors is None:
                    continue
                # An edited/measured standalone price must not be silently
                # replaced with the target's default analytic model.
                canonical = True
                for typed, candidate in ((typed_producer, pc), (typed_consumer, cc)):
                    own = model.cost_factors(
                        get_definition(typed.op),
                        tuple(region.node_map[n] for n in typed.inputs), typed.attrs, typed.type
                    )
                    if (
                        own is None
                        or model.get_latency(own, typed.type) != candidate.operation_cost
                    ):
                        canonical = False
                        break
                if canonical:
                    result.append(CandidateFusion(
                        ((producer.id, pi), (consumer.id, ci)), fused.op,
                        model.get_latency(factors, fused.type),
                        pc.operation_cost + cc.operation_cost, invocations,
                    ))
    return (*result, *_expert_candidate_fusions(graph, users, exported))


def _expert_candidate_fusions(graph, users, exported):
    from flagmega.errors import IRSchemaError
    from flagmega.ir import DistributedType
    from flagmega.ir.fusion.op_fusion import has_ops
    from flagmega.ir.ops.core import get_definition

    dispatched_gate_up = get_definition("ftt.dispatched_experts_gate_up")
    down_combine = get_definition("ftt.sparse_experts_down_combine")
    from flagmega.ir.ops.nn.moe.sparse_experts_combine import SparseExpertsWeightedSum

    model = graph.operation_cost_model
    nodes = graph.module.node_map
    pairs = {"nn.sparse_experts_gate_up": "nn.sparse_experts_dispatch",
             "nn.sparse_experts_combine": "nn.sparse_experts_down"}
    for consumer in graph.module.nodes:
        if consumer.op not in pairs or has_ops(consumer.attrs):
            continue
        producer = nodes[consumer.inputs[0]]
        if (producer.op != pairs[consumer.op] or producer.id in exported or has_ops(producer.attrs)
                or producer.id in graph.constant_ids or consumer.id in graph.constant_ids
                or users.get(producer.id) != [consumer.id]):
            continue
        invocations = graph.invocation_counts.get(consumer.id, 1)
        if graph.invocation_counts.get(producer.id, 1) != invocations:
            continue
        for pi, pc in enumerate(graph.bucket_map[producer.id].candidates):
            for ci, cc in enumerate(graph.bucket_map[consumer.id].candidates):
                if pc.return_type != cc.input_types[0]:
                    continue
                if any(c.objective_kind != "analytic" or c.objective_model != model.identity
                       or c.target_op not in (None, n.op) for n, c in ((producer, pc), (consumer, cc))):
                    continue
                pinputs = tuple(Node(f"p{i}", "builtin.var", (), t) for i, t in enumerate(pc.input_types))
                typed = replace(producer, type=pc.return_type, inputs=tuple(n.id for n in pinputs))
                cinputs = (typed, *(Node(f"c{i}", "builtin.var", (), t) for i, t in enumerate(cc.input_types[1:])))
                pf = model.cost_factors(get_definition(producer.op), pinputs, producer.attrs, pc.return_type)
                cf = model.cost_factors(get_definition(consumer.op), cinputs, consumer.attrs, cc.return_type)
                if pf is None or cf is None or any(model.get_latency(f, t) != c.operation_cost
                                                   for f, t, c in ((pf, pc.return_type, pc), (cf, cc.return_type, cc))):
                    continue
                try:
                    if consumer.op == "nn.sparse_experts_gate_up":
                        if producer.inputs[1] != consumer.inputs[1] or pc.input_types[1] != cc.input_types[1]:
                            continue
                        definition = dispatched_gate_up
                        arguments, attrs = (pinputs[0], *cinputs[1:]), consumer.attrs
                        prepared = definition.prepare(arguments, attrs)
                        if prepared.result_type != cc.return_type:
                            continue
                        factors = model.cost_factors(definition, arguments, prepared.attrs, prepared.result_type)
                    else:
                        definition = down_combine
                        arguments = (*pinputs, cinputs[1])
                        attrs = {**producer.attrs, **consumer.attrs}
                        prepared = definition.prepare(arguments, attrs)
                        materialized = (
                            not isinstance(prepared.result_type, DistributedType)
                            or prepared.result_type.partial is None
                        )
                        if materialized:
                            prepared = definition.prepare(arguments, {**attrs, "cast_output": True})
                        fused = model.cost_factors(definition, arguments, prepared.attrs, prepared.result_type)
                        local = model.cost_factors(
                            SparseExpertsWeightedSum, cinputs, consumer.attrs, prepared.result_type,
                        )
                        if fused is None or local is None:
                            continue
                        # Preserve the independently priced owner sum and final cast.
                        factors = fused if materialized else replace(fused, **{
                            name: getattr(fused, name) + getattr(cf, name) - getattr(local, name)
                            for name in fused.__dataclass_fields__})
                except IRSchemaError:
                    continue
                if factors is not None:
                    yield CandidateFusion(((producer.id, pi), (consumer.id, ci)), definition.op_name,
                                          model.get_latency(factors, cc.return_type),
                                          pc.operation_cost + cc.operation_cost, invocations)


__all__ = ["CandidateFusion", "candidate_fusions"]
