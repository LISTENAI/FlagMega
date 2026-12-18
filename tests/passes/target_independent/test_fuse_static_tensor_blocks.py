# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flagmega import ir
from flagmega.evaluator.backends.torch_backend import DictWeightResolver, TorchEvaluator
from flagmega.ir import F
from flagmega.ir.functional import construction_scope
from flagmega.passes.core import target_independent


def test_static_tensor_block_fusions_preserve_bf16_boundaries():
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    x = builder.var("x", ir.tensor_type("bfloat16", (3, 10)))
    update = builder.var("update", x.type)
    weight = builder.var("weight", ir.tensor_type("bfloat16", (1, 10)))
    packed = builder.var("packed", ir.tensor_type("bfloat16", (3, 20)))

    with construction_scope(builder):
        broadcast = F.tensors.broadcast_to(weight, shape=(3, 10))
        norm = F.nn.row_normalize(x, mode="layer", epsilon=1e-5)
        offset = F.builtin.splat_const(weight.type, 1.)
        affine = F.tensors.broadcast_to(F.math.add(weight, offset), shape=(3, 10))
        scaled = F.math.mul(affine, norm)
        residual = F.math.add(F.math.mul(broadcast, update), x)
        hidden = F.math.mul(F.nn.row_normalize(residual, mode="layer", epsilon=1e-5), affine)
        trailing = F.math.add(hidden, F.math.mul(residual, broadcast))
        gate = F.tensors.slice(packed, starts=(0,), ends=(10,), axes=(-1,))
        up = F.tensors.slice(packed, starts=(10,), ends=(20,), axes=(1,))
        swiglu = F.math.mul(up, F.math.silu(gate))
        separate = F.math.mul(F.math.silu(x), update)
        builder.function("main", [x, update, weight, packed], [scaled, residual, hidden, trailing, swiglu, separate])

    module = builder.build(entry="main")
    fused = target_independent.decompose_complex_ops(module)
    assert {node.op for node in fused.nodes if node.op.startswith("nn.")} == {
        "nn.row_norm_scale", "nn.gated_residual_norm_scale", "nn.gated_residual_add", "nn.strided_swiglu",
    }
    assert [len(node.inputs) for node in fused.nodes if node.op == "nn.strided_swiglu"] == [1, 2]
    assert not any(node.op.startswith(("math.", "tensors.")) for node in fused.nodes)
    generator = torch.Generator().manual_seed(22)
    inputs = {node.attrs["name"]: torch.randn(tuple(d.fixed_value for d in node.type.shape), generator=generator).bfloat16()
              for node in (x, update, weight, packed)}
    torch.testing.assert_close(TorchEvaluator(DictWeightResolver({})).run(fused, inputs), TorchEvaluator(DictWeightResolver({})).run(module, inputs), atol=0, rtol=0)


@pytest.mark.parametrize("interleaved", (True, False))
@pytest.mark.parametrize("fuse_prefix", (False, True))
def test_qk_fusion_orders_prefix_concat_after_late_query(interleaved, fuse_prefix):
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    key = builder.var("key", ir.tensor_type("bfloat16", (3, 1, 10)))
    prefix = builder.var("prefix", ir.tensor_type("bfloat16", (2, 1, 10)))
    value = builder.var("value", key.type if fuse_prefix else ir.tensor_type("bfloat16", (5, 1, 10)))
    prefix_value = builder.var("prefix_value", prefix.type) if fuse_prefix else None
    query = builder.var("query", ir.tensor_type("bfloat16", (3, 2, 10)))
    weight = builder.var("weight", ir.tensor_type("bfloat16", (10,)))
    table = builder.var("table", ir.tensor_type("float32", (3, 2, 5)))

    with construction_scope(builder):
        def normalize_rotate(source):
            norm = F.nn.row_normalize(source, weight, mode="rms", epsilon=1e-6, weight_offset=0.25,
                                      round_before_weight=interleaved)
            return F.nn.rotary_pairs(norm, table, interleaved=interleaved, round_products=not interleaved)

        rotated_key = normalize_rotate(key)
        keys = F.tensors.concat(prefix, rotated_key, axis=0)
        late_query = F.math.add(query, query)
        rotated_query = normalize_rotate(late_query)
        values = F.tensors.concat(prefix_value, value, axis=0) if fuse_prefix else value
        attention = F.nn.sequence_attention(rotated_query, keys, values)
        parameters = [key, prefix, value, query, weight, table]
        if fuse_prefix:
            parameters.append(prefix_value)
        builder.function("main", parameters, [attention, rotated_key, rotated_query])

    module = builder.build(entry="main")
    fused = target_independent.decompose_complex_ops(module)
    qk, = (node for node in fused.nodes if node.op == "nn.qk_rms_norm_rope")
    assert qk.type.fields == (query.type, key.type)
    positions = {node.id: i for i, node in enumerate(fused.nodes)}
    assert positions[late_query.id] < positions[qk.id] < positions[rotated_key.id]
    if fuse_prefix:
        fused_attention = fused.node_map[attention.id]
        assert fused_attention.inputs == (rotated_query.id, rotated_key.id, value.id, prefix.id, prefix_value.id)
        assert all(fused.node_map[item].inputs == (qk.id,) for item in fused_attention.inputs[:2])
        assert not any(node.op in {"tensors.concat", "tensors.slice"} for node in fused.nodes)
    else:
        assert positions[rotated_key.id] < positions[keys.id]
    generator = torch.Generator().manual_seed(35)
    inputs = {node.attrs["name"]: torch.randn(tuple(d.fixed_value for d in node.type.shape), generator=generator)
              .to(torch.float32 if node.id == table.id else torch.bfloat16) for node in parameters}
    torch.testing.assert_close(TorchEvaluator(DictWeightResolver({})).run(fused, inputs), TorchEvaluator(DictWeightResolver({})).run(module, inputs), atol=0, rtol=0)


def test_scaled_norm_with_silu_preserves_the_activation():
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    x = builder.var("x", ir.tensor_type("bfloat16", (3, 10)))
    scale = builder.var("scale", ir.tensor_type("bfloat16", (10,)))
    with construction_scope(builder):
        norm = F.nn.row_normalize(x, mode="layer", epsilon=1e-5, apply_silu=True)
        output = F.math.mul(norm, F.tensors.broadcast_to(scale, shape=(3, 10)))
        builder.function("main", [x, scale], [output])

    original = builder.build(entry="main")
    fused = target_independent.decompose_complex_ops(original)
    assert fused.node_map[norm.id].attrs["apply_silu"] is True


@pytest.mark.parametrize("shared", (False, True))
def test_dense_projection_silu_fuses_only_single_user(shared):
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    x = builder.var("x", ir.tensor_type("bfloat16", (1, 16)))
    weight = builder.var("weight", ir.tensor_type("bfloat16", (8, 16)))
    with construction_scope(builder):
        dense = F.nn.dense_projection(x, weight)
        silu = F.math.silu(dense)
        builder.function("main", [x, weight], [silu, dense] if shared else [silu])

    original = builder.build(entry="main")
    fused = target_independent.decompose_complex_ops(original)
    if shared:
        assert fused.node_map[silu.id].op == "math.silu"
    else:
        assert dense.id not in fused.node_map
        assert fused.node_map[silu.id].op == "nn.dense_projection"
        assert fused.node_map[silu.id].attrs["apply_silu"] is True
    generator = torch.Generator().manual_seed(11)
    inputs = {"x": torch.randn((1, 16), generator=generator).bfloat16(),
              "weight": torch.randn((8, 16), generator=generator).bfloat16()}
    evaluator = TorchEvaluator(DictWeightResolver({}))
    torch.testing.assert_close(evaluator.run(fused, inputs), evaluator.run(original, inputs), rtol=0, atol=0)
