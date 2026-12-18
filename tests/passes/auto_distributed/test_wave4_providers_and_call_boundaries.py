# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from flagmega import ir as fm
from flagmega.contracts.target import ModuleProfile
from flagmega.errors import IRVerificationError
from flagmega.passes.distributed import (
    AutoDistributedPass,
    DistributedCandidateContext,
    DistributedCandidateProviderRegistry,
    build_search_graph,
    solve_search_graph,
)
from flagmega.passes.distributed.materialize.call_boundaries import call_output_boundary_id
from flagmega.passes.distributed.providers.core import TypeInferenceCandidateProvider
from flagmega.passes.distributed.materialize.materializer import DistributedMaterializer
from flagmega.rules.neutral.helpers.utility import make_node
from flagmega.targets import NvidiaSm90Target, NvidiaSm120Target


_Q8_PREPARE_ATTRS = {
    "logical_k": 2048, "padded_k": 2048, "group_count": 64,
    "source_dtype": "float32", "source_version_key": "x",
}
_PREPARE_OPS = frozenset({"math.q8_1_prepare", "math.q6_k_q8_1_prepare"})


def _tensor(shape, dtype="float32"):
    return fm.tensor_type(dtype, shape)


def _context(op, types, attrs, mesh, *, target=None):
    parameters = tuple(fm.Node(f"x{i}", "builtin.var", (), value, attrs={"name": f"x{i}"})
                       for i, value in enumerate(types))
    node = make_node(op, "compute", parameters, attrs, {})
    module = fm.IRModule("high_level", "packed", (*parameters, node),
                         (fm.Function("main", node.inputs, (node.id,)),), "main")
    target = (target or NvidiaSm90Target()).with_placement(mesh)
    configure = getattr(target, "for_profile", None)
    if configure is not None:
        target = configure(ModuleProfile.from_module(module))
    registry = DistributedCandidateProviderRegistry()
    target.register_auto_distributed_candidate_providers(registry)
    available = tuple((p.type,) for p in parameters)
    context = DistributedCandidateContext(
        module, node, mesh, available, registry.split_candidate_provider,
        operation_cost_model=target.distributed_operation_cost_model(),
    )
    return registry.try_get(op), context


def _assert_calibrated(context, candidate):
    call = context.source_call
    definition = fm.get_definition(candidate.target_op or call.op)
    attrs = definition.normalize_attrs(candidate.target_attrs or call.attrs)
    typed = tuple(fm.Node(f"x{i}", "builtin.var", (), value) for i, value in enumerate(candidate.input_types))
    assert definition.infer_call_type(typed, attrs) == candidate.return_type
    factors = definition.cost_factors(typed, attrs, candidate.return_type)
    assert factors is not None
    assert candidate.operation_cost == context.operation_cost_model.get_latency(factors, candidate.return_type) > 0
    assert candidate.objective_model == context.operation_cost_model.identity
    return factors


@pytest.mark.parametrize("op,types,attrs,input_axis,output_axis", [
    ("tensors.cast", (_tensor((8, 64)),), {"dtype": "bfloat16"}, 1, 1),
    ("tensors.permute", (_tensor((8, 64)),), {"axes": (1, 0)}, 1, 0),
    ("tensors.pad", (_tensor((8, 64)),), {"pad_end": (0, 32)}, 0, 0),
    ("tensors.slice_to_shape", (_tensor((8, 64)),), {"shape": (8, 32)}, 0, 0),
    ("nn.vectorized_rms_norm", (_tensor((8, 16), fm.vector_type("bfloat16", (4,))),
                               _tensor((16,), fm.vector_type("bfloat16", (4,)))),
     {"value_axes": (1,), "weight_axes": (0,), "logical_extent": 64, "epsilon": 1e-5}, 0, 0),
    ("math.q8_1_prepare", (_tensor((8, 2048)),), _Q8_PREPARE_ATTRS, 0, 0),
    ("math.q8_1_prepare", (_tensor((8, 2048)),), _Q8_PREPARE_ATTRS, 1, 1),
    ("math.q6_k_q8_1_prepare", (_tensor((8, 2048)),), {"k": 2048}, 0, 0),
    ("math.q6_k_q8_1_prepare", (_tensor((8, 2048)),), {"k": 2048}, 1, 1),
])
def test_shape_conversion_and_prepare_propagate_exact_shards(op, types, attrs, input_axis, output_axis):
    mesh = fm.Placement((4,), "c", "c")
    provider, context = _context(op, types, attrs, mesh)
    if op in _PREPARE_OPS:
        provider = TypeInferenceCandidateProvider(_PREPARE_OPS)
    tensor = types[0]
    policies = [fm.SBP.broadcast()] * tensor.rank
    policies[input_axis] = fm.SBP.split_contiguous((0,), tensor.shape[input_axis].fixed_value // 4)
    source = fm.DistributedType(tensor, tuple(policies), mesh)
    context = replace(context, available_input_types=((source,), *context.available_input_types[1:]))
    assert provider is not None
    candidates = provider.get_candidates(context)
    selected = next(c for c in candidates if c.input_types[0] == source)
    split = selected.return_type.axis_policies[output_axis]
    assert isinstance(split, fm.SBPSplit)
    assert split.hierarchy_axes == (0,)
    assert fm.local_tensor_type(selected.return_type).shape[output_axis].fixed_value == (
        selected.return_type.tensor.shape[output_axis].fixed_value // 4
    )
    assert selected in provider.get_candidates(replace(context, available_input_types=(
        (tensor,), *context.available_input_types[1:],
    )))
    _assert_calibrated(context, selected)


@pytest.mark.parametrize("target,mesh,op,attrs", [
    (NvidiaSm120Target, fm.Placement((2, 1), "cx", "cb"), "math.q8_1_prepare", _Q8_PREPARE_ATTRS),
    (NvidiaSm120Target, fm.Placement((1,), "x", "b"), "math.q6_k_q8_1_prepare", {"k": 2048}),
    (NvidiaSm90Target, fm.Placement((1,), "x", "b"), "math.q8_1_prepare", _Q8_PREPARE_ATTRS),
])
def test_targets_without_prepare_tir_support_reject_distribution_proposals(target, mesh, op, attrs):
    target = target().with_placement(mesh)
    provider, context = _context(op, (_tensor((8, 2048)),), attrs, mesh, target=target)
    with pytest.raises(IRVerificationError, match=f"no reviewed candidate provider for compute op '{op}'"):
        AutoDistributedPass.propose(context.module, target)
    assert provider is None


def test_sm120_single_owner_q8_prepare_distribution_candidate_is_calibrated():
    mesh = fm.Placement((1,), "x", "b")
    provider, context = _context(
        "math.q8_1_prepare", (_tensor((8, 2048)),), _Q8_PREPARE_ATTRS, mesh, target=NvidiaSm120Target(),
    )
    candidate, = provider.get_candidates(context)
    assert all(policy == fm.SBP.broadcast() for policy in candidate.return_type.axis_policies)
    _assert_calibrated(context, candidate)


def _native_iq4_cases():
    activation = _tensor((1, 1024))
    weights = _tensor((1024, 544), "uint8")
    scale = _tensor((1024, 4))
    ids = _tensor((1, 8), "int32")
    bank = _tensor((16, 1024, 544), "uint8")
    return {
        "nn.swiglu_block_scaled_matmul": (activation, weights, scale, weights, scale),
        "nn.gated_block_scaled_matmul": (_tensor((8, 1024)), weights, scale, _tensor((8, 4))),
        "nn.routed_bank_gate_up": (activation, ids, bank, bank),
        "nn.routed_bank_down": (_tensor((8, 1024)), ids, bank, _tensor((1, 8))),
    }


@pytest.mark.parametrize("op,types", _native_iq4_cases().items())
def test_native_iq4_providers_only_offer_calibrated_replication(op, types):
    mesh = fm.Placement((2, 1), "cx", "cb")
    provider, context = _context(op, types, {}, mesh)
    candidate, = provider.get_candidates(context)
    for value in (*candidate.input_types, candidate.return_type):
        assert value.axis_policies == (fm.SBP.broadcast(),) * value.tensor.rank
        assert value.partial is None and value.exclusive is None
    assert _assert_calibrated(context, candidate).dp4a_mac_operations > 0


def test_native_iq4_explicit_shards_keep_inference_and_cost_factors():
    mesh = fm.Placement((2, 2), "cx", "cb")
    broad = fm.SBP.broadcast()
    feature = fm.SBP.split_contiguous((1,), 512)
    rows = fm.SBP.split_contiguous((0,), 4)
    cases = (
        ("nn.swiglu_block_scaled_matmul",
         ((broad, broad), (feature, broad), (broad, broad), (feature, broad), (broad, broad)),
         (broad, feature), None, 2 * 512 * 1024),
        ("nn.gated_block_scaled_matmul",
         ((rows, feature), (broad, fm.SBP.split_contiguous((1,), 272)), (broad, broad), (rows, broad)),
         (rows, broad), fm.SBP.partial((1,)), 4 * 1024 * 512),
        ("nn.routed_bank_gate_up",
         ((broad, broad), (broad, rows), (broad, feature, broad), (broad, feature, broad)),
         (rows, feature), None, 2 * 4 * 512 * 1024),
    )
    types = _native_iq4_cases()
    for op, inputs, output_policies, partial, dp4a in cases:
        definition = fm.get_definition(op)
        attrs = definition.normalize_attrs({})
        operands = tuple(fm.Node(f"x{i}", "builtin.var", (), fm.DistributedType(tensor, policies, mesh))
                         for i, (tensor, policies) in enumerate(zip(types[op], inputs, strict=True)))
        output = definition.infer_type(operands, attrs)
        assert output.axis_policies == output_policies
        assert output.partial == partial
        assert definition.cost_factors(operands, attrs, output).dp4a_mac_operations == dp4a


@pytest.mark.parametrize("op,types,attrs", [
    ("math.matmul", (_tensor((16, 256), "bfloat16"), _tensor((256, 256), "bfloat16")), {}),
    ("nn.dense_matmul_glu", (_tensor((16, 256), "bfloat16"), *(_tensor((256, 256), "bfloat16"),) * 2), {}),
    ("nn.embedding", (_tensor((1,), "int32"), _tensor((1024, 256), "bfloat16")), {}),
    ("ftt.packed_matmul", (_tensor((16, 256), "bfloat16"),
                          _tensor((16, 32), fm.vector_type("bfloat16", (8, 2, 8))),
                          fm.NoneType(), fm.NoneType()), {"output_data_type": "bfloat16"}),
    ("nn.fp32_router_logits", (_tensor((1, 2048)), _tensor((256, 2048))), {}),
])
def test_projection_embedding_and_broadcast_providers_use_target_cycles(op, types, attrs):
    mesh = fm.Placement((1 if op == "nn.fp32_router_logits" else 4,), "x", "b")
    provider, context = _context(op, types, attrs, mesh)
    candidates = provider.get_candidates(context)
    assert candidates
    if mesh.size > 1:
        assert any(any(isinstance(policy, fm.SBPSplit) for policy in c.return_type.axis_policies)
                   for c in candidates)
    for candidate in candidates:
        _assert_calibrated(context, candidate)


@pytest.mark.parametrize("op", ["ftt.paged_attention_combine", "ftt.paged_attention_gated_combine"])
@pytest.mark.parametrize("level", ["b", "c", "d"])
def test_attention_combine_provider_prices_owner_reduction(op, level):
    mesh = fm.Placement((4,), "x", level)
    stats = _tensor((1, 16, 1))
    acc = _tensor((1, 16, 8))
    output = _tensor((1, 16, 8), "bfloat16")
    types = (stats, stats, acc, output) if op == "ftt.paged_attention_gated_combine" else (stats, stats, acc)
    attrs = {"layout": ("seq", "head", "dim"), "hidden_size": 128,
             "output_type": output, "output_data_type": "bfloat16",
             "split_hierarchy_axis": 0, "split_count": 4}
    provider, context = _context(op, types, attrs, mesh)
    broad = (fm.SBP.broadcast(),) * 3
    available = tuple(
        (fm.DistributedType(tensor, broad, mesh, partial=fm.SBP.partial((0,), reduction)),)
        for tensor, reduction in zip(types[:3], (fm.ReduceOp.MAX, fm.ReduceOp.SUM, fm.ReduceOp.SUM))
    )
    if len(types) == 4:
        available += ((fm.DistributedType(output, broad, mesh),),)
    context = replace(context, available_input_types=available)
    candidates = provider.get_candidates(context)
    assert candidates
    for candidate in candidates:
        factors = _assert_calibrated(context, candidate)
        assert factors.grid_synchronizations == 1
        assert factors.inter_chip_synchronizations == (level != "b")


@pytest.mark.parametrize("op", ["nn.gdn_convolution", "nn.gdn_recurrent_core"])
def test_gdn_stage_provider_prices_replicated_grid_barrier(op):
    mesh = fm.Placement((4,), "x", "b")
    bf16 = "bfloat16"
    if op == "nn.gdn_convolution":
        state = fm.RefType("state", (("convolution", _tensor((1, 10240, 3), bf16)),))
        types = (_tensor((1, 10240), bf16), state, _tensor((10240, 1, 4), bf16))
        attrs = {"conv_kernel_size": 4}
    else:
        state = fm.RefType("state", (("recurrent", _tensor((1, 48, 128, 128))),))
        types = (state, _tensor((1, 10240), bf16), _tensor((1, 6144), bf16), _tensor((1, 5120), bf16),
                 _tensor((48, 5120), bf16), _tensor((48, 5120), bf16), _tensor((48,)), _tensor((48,)),
                 _tensor((128,), bf16))
        attrs = {"num_value_heads": 48, "num_key_heads": 16,
                 "key_head_dim": 128, "value_head_dim": 128, "epsilon": 1e-6}
    provider, context = _context(op, types, attrs, mesh)
    barriers = {}
    for candidate in provider.get_candidates(context):
        factors = _assert_calibrated(context, candidate)
        output = candidate.return_type.fields[0]
        sharded = isinstance(output.axis_policies[-1], fm.SBPSplit)
        barriers.setdefault(sharded, set()).add(factors.grid_synchronizations)
    assert barriers == {False: {1}, True: {0}}


def _graph(module, mesh):
    target = NvidiaSm90Target().with_placement(mesh)
    registry = DistributedCandidateProviderRegistry()
    target.register_auto_distributed_candidate_providers(registry)
    return build_search_graph(
        module, mesh, registry, target.distributed_reshard_realization_policy(),
        target.distributed_reshard_cost_model(), target.distributed_operation_cost_model(),
    )


def _call(builder, op, name, *inputs, **attrs):
    node = make_node(op, name, inputs, attrs, {})
    return builder.call(op, inputs, node.type, id=name, attrs=node.attrs, effect=node.effect)


def _layer_calls(mesh, count, *, tuple_result=False):
    builder = fm.IRBuilder(dialect="high_level", stage="packed")
    # Feature-major activations let both projections preserve the token shard.
    tensor = _tensor((4096, 128))
    param = builder.var("activation", tensor, id="activation")
    up = builder.weight("up", _tensor((8192, 4096)), source="memory", key="up", id="up")
    down = builder.weight("down", _tensor((4096, 8192)), source="memory", key="down", id="down")
    expanded = _call(builder, "math.matmul", "expanded", up, param)
    hidden = _call(builder, "math.silu", "hidden", expanded)
    result = _call(builder, "math.matmul", "projected", down, hidden)
    outputs = (result, param) if tuple_result else (result,)
    builder.function("layer", (param,), outputs)
    x = builder.var("input", tensor, id="input")
    y = x
    for index in range(count):
        output = fm.TupleType((tensor, tensor)) if tuple_result else tensor
        y = builder.call("builtin.call", (y,), output, id=f"call{index}", attrs={"callee": "layer"})
        if tuple_result:
            y = _call(builder, "builtin.get_item", f"get{index}", y, index=0)
    builder.function("main", (x,), (y,))
    return _graph(fm.verify_module(builder.build(entry="main")), mesh)


@pytest.mark.parametrize("mesh", [fm.Placement((4,), "x", "b"), fm.Placement((4,), "c", "c")])
@pytest.mark.parametrize("tuple_result", [False, True])
def test_repeated_calls_share_a_sharded_carry_abi(mesh, tuple_result):
    graph = _layer_calls(mesh, 2, tuple_result=tuple_result)
    choices = [graph.bucket_map[f"call{i}"].candidates for i in range(2)]
    assert 1 < len(choices[0]) == len(choices[1]) <= 64
    assert [[(c.input_types, c.return_type) for c in candidates] for candidates in choices][0] == [
        (c.input_types, c.return_type) for c in choices[1]
    ]
    solved = solve_search_graph(graph)
    first, second = (solved.selected[f"call{i}"] for i in range(2))
    output = first.return_type.fields[0] if tuple_result else first.return_type
    assert isinstance(output.axis_policies[-1], fm.SBPSplit)
    assert output == second.input_types[0]
    if tuple_result:
        assert first.return_type.fields[1] == first.input_types[0]
    assert isinstance(solved.selected["activation"].return_type, fm.DistributedType)
    carry = "get0" if tuple_result else "call0"
    assert (carry, "call1", 0) not in solved.selected_reshards
    assert all(site.consumer_id != "@function:layer" for site in graph.reshard_sites)
    materialized = fm.verify_module(DistributedMaterializer(solved, policy="test").run())
    assert materialized.node_map["call1"].inputs[0] == carry


def test_single_unannotated_call_keeps_single_chip_broadcast():
    graph = _layer_calls(fm.Placement((4,), "x", "b"), 1)
    candidates = graph.bucket_map["call0"].candidates
    assert len(candidates) == 1
    assert all(policy == fm.SBP.broadcast() for policy in candidates[0].return_type.axis_policies)
    assert candidates[0].input_types == (candidates[0].return_type,)
    assert not any(site.edge_kind == "call_output" for site in graph.reshard_sites)


def test_repeated_calls_with_one_tuple_valued_output_have_bounded_abis():
    builder = fm.IRBuilder(dialect="high_level", stage="packed")
    tensor = _tensor((128,))
    parameters = tuple(builder.var(f"parameter{i}", tensor) for i in range(7))
    pair = _call(builder, "builtin.tuple", "pair", *parameters[:2])
    builder.function("layer", parameters, (pair,))
    inputs = tuple(builder.var(f"input{i}", tensor) for i in range(7))
    first = builder.call("builtin.call", inputs, pair.type, id="call0", attrs={"callee": "layer"})
    field = _call(builder, "builtin.get_item", "field", first, index=1)
    second = builder.call("builtin.call", (field, *inputs[1:]), pair.type, id="call1",
                          attrs={"callee": "layer"})
    builder.function("main", inputs, (second,))

    mesh = fm.Placement((2,), "c", "c")
    graph = _graph(fm.verify_module(builder.build(entry="main")), mesh)
    assert len(graph.bucket_map[first.id].candidates) == 64
    solved = solve_search_graph(graph)
    distributed = fm.verify_module(DistributedMaterializer(solved, policy="test").run())
    assert len(distributed.function_map["layer"].outputs) == 1
    assert isinstance(distributed.node_map[second.id].type, fm.TupleType)


def test_repeated_call_reshards_a_captured_weight_as_argument_and_return():
    builder = fm.IRBuilder(dialect="high_level", stage="packed")
    tensor = _tensor((128,))
    captured = builder.weight("captured", tensor, source="memory", key="captured", id="captured")
    parameter = builder.var("parameter", tensor)
    builder.function("layer", (parameter,), (captured,))
    first = builder.call("builtin.call", (captured,), tensor, id="call0", attrs={"callee": "layer"})
    second = builder.call("builtin.call", (captured,), tensor, id="call1", attrs={"callee": "layer"})
    builder.function("main", (), (first, second))

    mesh = fm.Placement((2,), "c", "c")
    graph = _graph(fm.verify_module(builder.build(entry="main")), mesh)
    broadcast = fm.DistributedType(tensor, (fm.SBP.broadcast(),), mesh)
    split = fm.DistributedType(tensor, (fm.SBP.split_contiguous((0,), 64),), mesh)
    abi = next(candidate for candidate in graph.bucket_map[first.id].candidates
               if candidate.input_types == (broadcast,) and candidate.return_type == split)
    solved = solve_search_graph(graph, fixed_selections={first.id: abi.id})
    assert solved.selected_reshards[captured.id, first.id, 0].step_types[-1] == broadcast
    assert solved.selected_reshards[captured.id, call_output_boundary_id(first.id), 0].step_types[-1] == split
    distributed = fm.verify_module(DistributedMaterializer(solved, policy="test").run())
    call = distributed.node_map[first.id]
    returned, = distributed.function_map["layer"].outputs
    assert distributed.node_map[call.inputs[0]].type == broadcast
    assert distributed.node_map[returned].type == call.type == split
