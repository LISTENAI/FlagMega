# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega import ir
from flagmega.ir.core.model import Function
from flagmega.codegen.triton.programs.q8_epilogue import fuse_q8_epilogues
from flagmega.rules.neutral.helpers.utility import make_node


def _kernel(name, op, inputs, type_, params, attrs=None):
    return ir.Node(
        id=name, op="tir.kernel", inputs=inputs, type=type_,
        attrs={"semantic_op": op, "semantic_attrs": attrs or {}, "parameters": params},
    )


def test_collapse_q8_keeps_the_float_result_and_shares_packed_preparations():
    mixed = _kernel("mixed", "nn.hc_pre_collapse", (), ir.tensor_type("float32", (1, 2048)),
                    {"elements_per_program": 256, "task_mapping": {}})
    packed = ir.tensor_type("uint8", (1, 2304))
    first = _kernel("first", "math.q6_k_q8_1_prepare", (mixed.id,), packed, {})
    second = _kernel("second", "math.q6_k_q8_1_prepare", (mixed.id,), packed, {})
    (fused, float_field, first_field, second_field), _ = fuse_q8_epilogues(
        (mixed, first, second), (Function("main", (), (mixed.id, first.id, second.id)),), "main",
    )
    assert fused.type.fields == (mixed.type, packed)
    assert fused.attrs["parameters"]["q8_1_epilogue"]
    assert [(node.id, node.inputs, node.attrs["index"]) for node in (float_field, first_field, second_field)] == [
        (mixed.id, (fused.id,), 0), (first.id, (fused.id,), 1), (second.id, (fused.id,), 1),
    ]


def test_gdn_norm_replaces_a_dead_float_result_with_the_packed_row():
    state = ir.tensor_type("float32", (32, 128, 128))
    recurrent = _kernel("recurrent", "nn.gdn_recurrent_core", (),
                        ir.TupleType((ir.tensor_type("float32", (1, 4096)), state)),
                        {"variant": "whole_head_sm90_phased_v5"}, {"value_head_dim": 128})
    value = make_node("builtin.get_item", "value", (recurrent,), {"index": 0}, {})
    next_state = make_node("builtin.get_item", "next_state", (recurrent,), {"index": 1}, {})
    packed = _kernel("packed", "math.q6_k_q8_1_prepare", (value.id,), ir.tensor_type("uint8", (1, 4608)), {})
    nodes = (recurrent, value, next_state, packed)

    (fused, retained_state, result), _ = fuse_q8_epilogues(
        nodes, (Function("main", (), (packed.id, next_state.id)),), "main",
    )
    assert fused.type.fields == (packed.type, state)
    assert retained_state is next_state
    assert (result.id, result.inputs, result.attrs["index"]) == (packed.id, (recurrent.id,), 0)
    assert fuse_q8_epilogues(nodes, (Function("main", (), (packed.id, value.id)),), "main")[0] == nodes


def test_caller_preparations_receive_the_packed_decoder_output():
    mixed = _kernel("mixed", "nn.hc_pre_collapse", (), ir.tensor_type("float32", (1, 2048)),
                    {"elements_per_program": 256, "task_mapping": {}})
    packed = ir.tensor_type("uint8", (1, 2304))
    calls = tuple(ir.Node(id=name, op="tir.call", inputs=(), type=ir.TupleType((mixed.type, mixed.type)),
                          attrs={"callee": "decode"}) for name in ("first", "second"))
    items = tuple(make_node("builtin.get_item", call.id + ".mixed", (call,), {"index": 1}, {}) for call in calls)
    prepares = tuple(_kernel(item.id + ".packed", "math.q6_k_q8_1_prepare", (item.id,), packed, {})
                     for item in items)
    main = Function("main", (), tuple(item.id for item in prepares))
    decoder = Function("decode", (), (mixed.id, mixed.id))
    nodes, (decoder, result_entry) = fuse_q8_epilogues(
        (mixed, *calls, *items, *prepares), (decoder, main), "main",
    )
    by_id = {node.id: node for node in nodes}
    assert result_entry == main
    assert decoder.outputs == (mixed.id, mixed.id, mixed.id + ".q8_output")
    for call, item, prep in zip(calls, items, prepares, strict=True):
        assert by_id[call.id].type.fields == (*call.type.fields, packed)
        assert by_id[item.id] == item
        assert by_id[prep.id].op == "builtin.get_item"
        assert (by_id[prep.id].inputs, by_id[prep.id].attrs["index"]) == ((call.id,), 2)


def test_verify_collapse_exports_one_packed_field_for_every_caller():
    from flagmega.codegen.triton.programs.verify_projections import fuse_verify_projections

    value_type = ir.tensor_type("float32", (8, 2048))
    gates_type = ir.tensor_type("float32", (8, 4))
    hc = _kernel("hc", "nn.hc8_pre_mix", (), ir.TupleType((value_type, gates_type)),
                 {"hc8_pre_mix_rows": 260})
    mixed, gates = tuple(make_node("builtin.get_item", name, (hc,), {"index": index}, {})
                         for index, name in enumerate(("mixed", "gates")))
    callees = tuple(ir.Node(id=name, op="tir.call", inputs=(), type=hc.type, attrs={"callee": "layer"})
                    for name in ("first", "next"))
    inputs = tuple(make_node("builtin.get_item", call.id + ".mixed", (call,), {"index": 0}, {}) for call in callees)
    projections = tuple(_kernel(f"p{index}", "math.block_scaled_matmul", (value.id,), value_type,
                                {"variant": "prefill_mma", "verify_m8": True})
                        for index, value in enumerate(inputs))
    layer = Function("layer", (), (mixed.id, gates.id))
    main = Function("main", (), tuple(node.id for node in projections))
    nodes, (layer, result_entry) = fuse_verify_projections(
        (hc, mixed, gates, *callees, *inputs, *projections), (layer, main), "main",
    )
    by_id = {node.id: node for node in nodes}
    assert result_entry == main
    assert layer.outputs == (mixed.id, gates.id, "hc.verify_q8")
    assert by_id[hc.id].attrs["parameters"]["verify_hc8_tile_n"] == 32
    assert by_id[hc.id].attrs["parameters"]["verify_q8_output"] == 2
    assert by_id[hc.id].attrs["parameters"]["verify_hc8_up_tc"] is True
    assert by_id[hc.id].attrs["parameters"]["verify_hc8_token_tile"] == 8
    assert by_id[hc.id].attrs["parameters"]["verify_hc8_packed_schedule"] is True
    for call, value, projection in zip(callees, inputs, projections, strict=True):
        packed = by_id[value.id + ".verify_q8"]
        assert packed.type == ir.tensor_type("uint8", (8, 2304))
        assert (packed.inputs, packed.attrs["index"]) == ((call.id,), 2)
        assert by_id[projection.id].inputs == (packed.id,)
        assert by_id[projection.id].attrs["parameters"]["verify_q8_input_k"] == 2048


def test_non_q8_hc8_uses_tensor_cores_only_for_verify():
    from flagmega.codegen.triton.programs.verify_projections import fuse_projections, fuse_verify_projections

    value_type = ir.tensor_type("float32", (8, 2048))
    hc = _kernel("hc", "nn.hc_pre_collapse", (), value_type, {"hc8_verify_m8": True})
    functions = (Function("main", (), (hc.id,)),)

    (verify,), _ = fuse_verify_projections((hc,), functions, "main")
    (prefill,), _ = fuse_projections((hc,), functions, "main", verify=False)

    assert verify.attrs["parameters"]["verify_hc8_up_tc"] is True
    assert verify.attrs["parameters"]["verify_hc8_tile_n"] == 32
    assert "verify_q8_output" not in verify.attrs["parameters"]
    assert "verify_hc8_up_tc" not in prefill.attrs["parameters"]
    assert prefill.attrs["parameters"]["verify_hc8_tile_n"] == 8
