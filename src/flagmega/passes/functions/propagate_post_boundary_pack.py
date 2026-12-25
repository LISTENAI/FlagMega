# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Post-function-boundary equality propagation for vector layouts."""

from flagmega.contracts.ftt_rules import builtin_ftt_rules
from flagmega.diagnostics import DumpScope
from flagmega.errors import IRVerificationError
from flagmega.ir import DistributedType, IRModule, Node, TensorType, TupleType
from flagmega.ir.types import VectorType
from flagmega.passes.core.manager import FunctionalPass, PassManager
from flagmega.passes.core.rewriter import DataflowPass, EGraphRulesPass
from flagmega.passes.functions.canonicalize_rotary_output_cast import absorb_rotary_output_casts
from flagmega.passes.functions.propagate_function_boundary_layout import propagate_function_boundary_layouts
from flagmega.rules.neutral import post_boundary_auto_packing_neutral_rules
from flagmega.rules.neutral.fusion.fuse_norm_stats_input_cast import fuse_norm_stats_input_cast_rule
from flagmega.rules.vectorize import VectorizeRuleRegistry


def post_function_boundary_pack_propagation(module: IRModule, target) -> IRModule:
    """Saturate target pack propagation rules after function ABI rewriting.

    The categorical extraction objective is deliberately not a hardware cost
    model: it prefers fewer representation boundaries and typed-vector compute
    while keeping every equality alternative in the EGraph dump.  An agent can
    inspect/modify the extracted Python checkpoint; standalone compilation has
    this deterministic default.
    """

    registry = VectorizeRuleRegistry()
    target.register_pack_propagation_rules(registry)
    rules = (
        *registry.propagation_rules,
        *post_boundary_auto_packing_neutral_rules(
            pack_to_bitcast=bool(getattr(target, "post_boundary_pack_to_bitcast", False))),
    )
    current = DataflowPass("FusePackedNormStatsInputCast", (fuse_norm_stats_input_cast_rule(),)).run(module)
    for iteration in range(16):
        dumper = DumpScope.current()
        if iteration:
            dumper = dumper.create_sub_dumper(f"Iterations/{iteration:02d}")
        result = _propagation_round(current, rules, target.pre_post_ops_rules(), dumper)
        if result.semantic_hash == current.semantic_hash:
            return result
        current = result
    raise IRVerificationError("Post-boundary pack/layout propagation did not reach a fixed point.", stage=module.stage)


def _propagation_round(module, rules, boundary_rules, dumper):
    # Equality saturation stores a class for every graph node. Once a full
    # model has crossed the function boundary, the selected representation is
    # already materialized and the remaining propagation rules are local
    # dataflow rewrites. Avoid rebuilding a quadratic-size e-graph while
    # retaining saturation for ordinary kernels.
    if len(module.nodes) > EGraphRulesPass("budget", ()).class_limit / 2:
        current = DataflowPass(
            "PostFunctionBoundaryPackPropagationLargeModel",
            tuple(rules),
            max_iterations=16,
        ).run(module)
        current = propagate_function_boundary_layouts(current)
        current = absorb_rotary_output_casts(current)
        current = DataflowPass("AbsorbSupportedNumericBoundaries", tuple(boundary_rules),
                               rewrite_constants=False).run(current)
        current = DataflowPass(
            "PackResultProducers",
            (
            builtin_ftt_rules().embedding_producer_rule(),
            builtin_ftt_rules().interleaved_projection_producer_rule(),
            builtin_ftt_rules().rotary_embedding_producer_rule(),
            builtin_ftt_rules().mhc_pre_producer_rule(),
            builtin_ftt_rules().block_scaled_matmul_producer_rule(),
            builtin_ftt_rules().kda_recurrent_producer_rule(),
            builtin_ftt_rules().reduce_sum_producer_rule(),
            builtin_ftt_rules().kda_input_projection_input_rule(),
            builtin_ftt_rules().kda_input_projection_producer_rule()
            ),
        ).run(current)
        return DataflowPass(
            "FoldProducerPackingLargeModel",
            tuple(rules),
            max_iterations=16,
        ).run(current)
    return PassManager("PostFunctionBoundaryPackPropagation", dumper=dumper).add(
        EGraphRulesPass(
            "PostFunctionBoundaryPackPropagation",
            rules,
            cost=_representation_cost,
            cost_model="representation-boundary-preference/v3",
            max_iterations=128,
        )
    ).add(
        # Local rules may expose a new parameter Pack (e.g. a RoPE table).
        # Reconcile the reusable ABI before pushing caller demands further.
        FunctionalPass("PropagateExposedFunctionLayouts", propagate_function_boundary_layouts)
    ).add(
        FunctionalPass("AbsorbRotaryOutputCasts", absorb_rotary_output_casts)
    ).add(
        # Preserve each conversion inside a backend-supported Fusion; this
        # includes BF16 narrowing followed by FP32 widening of a residual.
        DataflowPass("AbsorbSupportedNumericBoundaries", tuple(boundary_rules), rewrite_constants=False)
    ).add(
        # Rebuild shared/stateful producers once, at their original position.
        # This is a dataflow transformation: an effectful cos/sin generator
        # must not become a duplicated helper in an egraph alternative.
        DataflowPass(
            "PackResultProducers",
            (
            builtin_ftt_rules().embedding_producer_rule(),
            builtin_ftt_rules().interleaved_projection_producer_rule(),
            builtin_ftt_rules().rotary_embedding_producer_rule(),
            builtin_ftt_rules().mhc_pre_producer_rule(),
            builtin_ftt_rules().block_scaled_matmul_producer_rule(),
            builtin_ftt_rules().kda_recurrent_producer_rule(),
            builtin_ftt_rules().reduce_sum_producer_rule(),
            builtin_ftt_rules().kda_input_projection_input_rule(),
            builtin_ftt_rules().kda_input_projection_producer_rule()
            ),
        )
    ).add(
        EGraphRulesPass("FoldProducerPacking", rules, cost=_representation_cost,
                        cost_model="representation-boundary-preference/v3", max_iterations=128)
    ).run(module).module


def _representation_cost(node: Node, _module: IRModule) -> float:
    if node.op in {"builtin.tuple", "builtin.get_item"}:
        # A direct SSA edge is the canonical representative of
        # GetItem(Tuple(...)); make the neutral equality deterministic.
        base = 1.0
    elif node.op.startswith("builtin.") or node.op == "tensors.bitcast":
        # A Bitcast is a zero-copy storage view.  In particular, nncase's
        # UnpackToBitcast equality must win over a typed-vector boundary when
        # both represent the same final-axis bytes.
        # This is a representation preference, not a traffic estimate. A
        # small positive base also gives zero-copy and structural values a
        # strict packed/scalar ordering, without charging them copy cost.
        base = 0.125
    elif node.op in {
        "tensors.pack",
        "tensors.unpack",
        "tensors.permute",
        "tensors.reshape",
    }:
        base = 4.0
    else:
        base = 2.0
    # Apply the representation factor after every operation category. In
    # particular a packed Reshape/Permute must be cheaper than its scalar
    # counterpart, so existing Pack propagation wins during extraction.
    weights = _representation_weights(node.type)
    return base * (sum(weights) / len(weights) if weights else 1.0)


def _representation_weights(value_type):
    if isinstance(value_type, DistributedType):
        value_type = value_type.tensor
    if isinstance(value_type, TensorType):
        return (0.5 if isinstance(value_type.dtype, VectorType) else 1.0,)
    if isinstance(value_type, TupleType):
        return tuple(weight for field in value_type.fields for weight in _representation_weights(field))
    # References are state handles; their persistent storage representation
    # does not describe the representation of an operation's tensor result.
    return ()


__all__ = ["post_function_boundary_pack_propagation"]
