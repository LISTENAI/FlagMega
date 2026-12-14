# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Packed RHS layout propagation, independently of a model/compiler pipeline."""

from dataclasses import replace

import pytest

from flagmega import ir as fm
from flagmega.ir.ops.distributed.boxing import chip_local_bytes
from flagmega.ir.ops.ftt.packed_matmul import PackedMatMul
from flagmega.passes.auto_distributed import DistributedCandidateContext, DistributedCandidateProviderRegistry
from flagmega.passes.auto_distributed.policy import FttDistributionPolicy
from flagmega.targets.pyftt_split import PyFttDistributedSplitCandidateProvider


def _context(*, fused_reduce=False, addend=False, rows=16):

    class Module(fm.Module):

        def forward(self):
            lhs = self.input("lhs", fm.tensor_type("bfloat16", (rows, 6144)), id="lhs")
            rhs = self.input("rhs", fm.tensor_type(fm.vector_type("bfloat16", (8, 2, 8)), (384, 256)), id="rhs")
            none = fm.F.builtin.none(name="none")
            residual = self.input("residual", fm.tensor_type(fm.vector_type("bfloat16", (8, )), (rows, 256)),
                                  id="residual")
            result = fm.F.ftt.packed_matmul(lhs, rhs, none, residual if addend else none,
                                            output_data_type=fm.DType.BFLOAT16, fused_reduce=fused_reduce,
                                            name="result")
            self.function("main", (lhs, rhs, residual), (result, ))

    module = Module(dialect="ftt", stage="packed", entry="main").build()
    node = module.node_map["result"]
    return DistributedCandidateContext(module, node, fm.Placement((8, 16), "yx", "bb"),
                                       tuple((module.node_map[i].type, ) for i in node.inputs),
                                       PyFttDistributedSplitCandidateProvider(128))


def _candidates(context):
    registry = DistributedCandidateProviderRegistry()
    FttDistributionPolicy((context.placement, ),
                          context.split_candidate_provider).register_candidate_providers(registry)
    return registry.try_get("ftt.packed_matmul").get_candidates(context)


def test_packed_rhs_n_policy_uses_rhs_vector_bytes_not_result_vector_bytes():
    context = _context()
    policy = fm.SBP.split_block_cyclic((0, 1), 1)
    assert any(c.input_types[1].axis_policies == (fm.SBP.broadcast(), policy) and c.return_type.axis_policies == (
        fm.SBP.broadcast(), policy) and c.return_type.partial is None for c in _candidates(context))


def test_available_rhs_n_policy_is_preserved_while_only_k_is_aligned():
    context = _context()
    lhs = fm.DistributedType(context.module.node_map["lhs"].type,
                             (fm.SBP.broadcast(), fm.SBP.split_contiguous((0, ), 768)), context.placement)
    n_policy = fm.SBP.split_block_cyclic((1, ), 3)
    rhs = fm.DistributedType(context.module.node_map["rhs"].type, (fm.SBP.broadcast(), n_policy), context.placement)
    context = replace(context, available_input_types=((lhs, ), (rhs, ), (fm.NoneType(), ), (fm.NoneType(), )))
    candidates = _candidates(context)
    assert any(c.input_types[0] == lhs and c.input_types[1].axis_policies == (
        fm.SBP.split_contiguous((0, ), 48), n_policy) and c.return_type.partial == fm.SBP.partial((0, ))
               for c in candidates)


@pytest.mark.parametrize("fused_reduce,addend", [(False, False), (False, True), (True, False), (True, True)])
def test_every_relation_agrees_with_op_inference_including_fused_reduce_and_addend(fused_reduce, addend):
    context = _context(fused_reduce=fused_reduce, addend=addend)
    candidates = _candidates(context)
    assert candidates
    for candidate in candidates:
        inputs = tuple(fm.Node(f"arg{i}", "builtin.var", (), t) for i, t in enumerate(candidate.input_types))
        assert fm.get_definition("ftt.packed_matmul").infer_type(inputs,
                                                                 context.source_call.attrs) == candidate.return_type
        if fused_reduce or addend:
            assert candidate.return_type.partial is None


def test_fused_inter_chip_reduce_with_symbolic_rows_uses_heuristic_cost():
    context = _context(fused_reduce=True, rows=fm.dim("rows", minimum=1, maximum=16))
    placement = fm.Placement((2, 2), "cx", "cb")
    row_policy = fm.SBP.split_contiguous((1,), 8)
    lhs = fm.DistributedType(context.module.node_map["lhs"].type, (
        row_policy, fm.SBP.split_contiguous((0,), 3072),
    ), placement)
    rhs = fm.DistributedType(context.module.node_map["rhs"].type, (
        fm.SBP.split_contiguous((0,), 192), fm.SBP.broadcast(),
    ), placement)
    input_types = (lhs, rhs, fm.NoneType(), fm.NoneType())
    context = replace(context, placement=placement, available_input_types=tuple((t,) for t in input_types))
    inputs = tuple(fm.Node(f"arg{i}", "builtin.var", (), t) for i, t in enumerate(input_types))
    attrs = context.source_call.attrs
    output = PackedMatMul.infer_type(inputs, attrs)

    assert output.partial is None
    assert fm.local_tensor_type(output).shape[0].fixed_value == 8
    assert chip_local_bytes(output) is None
    assert PackedMatMul.cost_factors(inputs, attrs, output) is None
    candidate, = (candidate for candidate in _candidates(context) if candidate.input_types == input_types)
    assert candidate.return_type == output
    assert candidate.objective_kind == "heuristic"
    assert candidate.objective_model == "flagmega.packed-matmul-output-bytes/v1"


def test_available_lhs_row_policy_survives_rhs_reduction_alignment():
    context = _context()
    lhs = fm.DistributedType(context.module.node_map["lhs"].type, (fm.SBP.split_contiguous(
        (0, ), 2), fm.SBP.broadcast()), context.placement)
    context = replace(context, available_input_types=((lhs, ), *context.available_input_types[1:]))
    assert any(c.input_types[0] == lhs and c.return_type.axis_policies[0] == lhs.axis_policies[0]
               for c in _candidates(context))


def test_exclusive_lhs_never_publishes_split_or_broadcast_results_without_boxing():
    context = _context()
    lhs = fm.DistributedType(context.module.node_map["lhs"].type, (fm.SBP.broadcast(), fm.SBP.broadcast()),
                             context.placement, exclusive=fm.SBP.exclusive((0, 1)))
    context = replace(context, available_input_types=((lhs, ), *context.available_input_types[1:]))
    candidates = [c for c in _candidates(context) if c.input_types[0] == lhs]
    assert candidates, "Owner-local matmul must remain a legal implementation"
    assert all(c.return_type.exclusive == lhs.exclusive for c in candidates)
    assert all(c.return_type.partial is None for c in candidates)


def test_rhs_alignment_does_not_erase_exclusive_ownership():
    from flagmega.passes.auto_distributed.packed_matmul_provider import align_rhs_reduction_policy
    context = _context()
    lhs = fm.DistributedType(context.module.node_map["lhs"].type, (fm.SBP.broadcast(), fm.SBP.broadcast()),
                             context.placement)
    rhs = fm.DistributedType(context.module.node_map["rhs"].type, (fm.SBP.broadcast(), fm.SBP.broadcast()),
                             context.placement, exclusive=fm.SBP.exclusive((0, 1)))
    assert align_rhs_reduction_policy(lhs, rhs) == rhs
    split_lhs = replace(lhs, axis_policies=(fm.SBP.broadcast(), fm.SBP.split_contiguous((0, ), 768)))
    assert align_rhs_reduction_policy(split_lhs, rhs) is None
