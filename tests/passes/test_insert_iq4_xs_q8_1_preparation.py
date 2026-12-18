# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega import ir
from flagmega.ir.ops.core import construction_scope
from flagmega.passes.graph.quantized.insert_iq4_xs_q8_1_preparation import insert_iq4_q8_preparation


def test_existing_fp32_q8_iq4_boundary_is_preserved():
    builder = ir.IRBuilder(
        dialect="high_level",
        stage="decomposed",
        metadata={"tokens_per_call": 1},
    )
    value = builder.var("value", ir.tensor_type("float32", (1, 256)))
    weight = builder.var("weight", ir.tensor_type("uint8", (8, 136)))
    scale = builder.var("scale", ir.tensor_type("float32", (8, 1)))
    with construction_scope(builder):
        projection = ir.F.math.block_scaled_matmul(
            value,
            weight,
            scale,
            weight_encoding="IQ4_XS",
            weight_block_n=1,
            weight_block_k=256,
            activation_quantization="ggml_q8_1_fp32",
            output_data_type="float32",
            name="projection",
        )
    builder.function("main", (value, weight, scale), (projection,))
    module = builder.build(entry="main")

    prepared = insert_iq4_q8_preparation(module)

    assert prepared.node_map["projection"].op == "math.block_scaled_matmul"
    assert not any(node.op == "math.q8_1_prepare" for node in prepared.nodes)
    assert prepared is module
    ir.verify_module(prepared)
