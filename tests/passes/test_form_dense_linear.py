# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from tests.compiler_host import compiler_for_target

import pytest

from flagmega import ir
from flagmega.compiler import Compiler
from flagmega.targets import H800_SXM_132SM, RTX_5060TI_36SM, RTX_5090_170SM, NvidiaSm90Target


def dense_decode(rows=128, width=2048, *, consumer=None, weight_dtype="bfloat16", axis=-1):
    class Decode(ir.Module):
        def forward(self):
            x = self.input("x", ir.tensor_type("float32", (1, width)), id="x")
            weight = self.input("weight", ir.tensor_type(weight_dtype, (rows, width)), id="weight")
            w = ir.F.tensors.cast(weight, dtype="float32") if weight_dtype != "float32" else weight
            broadcast = ir.F.tensors.broadcast_to(x, shape=(rows, width))
            product = ir.F.math.mul(w, broadcast)
            sums = ir.F.math.reduce_sum(product, axes=(axis,), keep_dims=False)
            linear = ir.F.tensors.reshape(sums, shape=(1, rows), name="linear")
            if consumer:
                if consumer == "cast":
                    linear = ir.F.tensors.cast(linear, dtype="bfloat16")
                linear = ir.F.tensors.top_k(ir.F.nn.softmax(linear), k=2)
            self.function("main", (x, weight), (linear,))

    return Decode(dialect="high_level", stage="imported", entry="main").build()


@pytest.mark.parametrize("axis", [-1, 1])
@pytest.mark.parametrize("weight_dtype", ["float32", "bfloat16", "float16"])
def test_forms_non_routing_decode_linear_without_widening_weight(axis, weight_dtype):
    from dataclasses import replace
    from flagmega.passes.graph.matmul.form_dense_linear import form_dense_linear

    module = form_dense_linear(replace(dense_decode(width=20, axis=axis, weight_dtype=weight_dtype),
                                       stage="decomposed"))
    linear = module.node_map["linear"]
    assert linear.inputs == ("x", "weight")
    assert linear.metadata["formed_by"] == "FormDenseLinear"
    assert all(node.op not in {"tensors.broadcast_to", "math.mul", "math.reduce_sum"} for node in module.nodes)


@pytest.mark.parametrize("rows,width,consumer", [(1, 20, None), (32, 19, None),
                                                   (32, 20, "softmax"), (32, 20, "cast")])
def test_excludes_routing_and_unsupported_extents(rows, width, consumer):
    from dataclasses import replace
    from flagmega.passes.graph.matmul.form_dense_linear import form_dense_linear

    module = replace(dense_decode(rows, width, consumer=consumer), stage="decomposed")
    assert form_dense_linear(module) is module


@pytest.mark.parametrize("topology", [RTX_5060TI_36SM, H800_SXM_132SM, RTX_5090_170SM])
def test_dense_decode_compilation_across_topologies(tmp_path, topology):
    compiler = compiler_for_target(NvidiaSm90Target(topology=topology))
    selected = compiler.compile(dense_decode(), stop_after="propose-tir").module
    point = next(point for point in selected.selection_points if point.id == "tir.linear")
    assert point.default_candidate == "tir.dense_matmul.warp_gemv"
    checkpoint = tmp_path / "projection.py"
    ir.emit_module(selected, checkpoint)
    ir.verify_module(compiler.compile(ir.load_module(checkpoint)).module)
