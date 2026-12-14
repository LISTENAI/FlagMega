# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir
from flagmega.ir import F


def _routing_graph(projection, normalize, *, expose=None, largest=True):
    class Graph(ir.Module):
        def forward(self):
            act = self.input("act", ir.tensor_type("float32", (1, 259)))
            dtype = "float16" if projection == "cast" else "float32"
            weight = self.input("weight", ir.tensor_type(dtype, (23, 259)))
            if projection == "matmul":
                logits = F.math.matmul(act, weight, transpose_b=True, output_data_type="float32")
            else:
                rhs = F.tensors.cast(weight, "float32") if projection == "cast" else weight
                repeated = F.tensors.broadcast_to(act, shape=(23, 259))
                summed = F.math.reduce_sum(F.math.mul(repeated, rhs), axes=(1,), keep_dims=False)
                logits = F.tensors.reshape(summed, shape=(1, 23))
            softmax = F.nn.softmax(logits, axis=1)
            top = F.tensors.top_k(softmax, k=5, index_dtype="int32", largest=largest)
            scores, indices = F.tensors.get_item(top, 0), F.tensors.get_item(top, 1)
            total = F.math.reduce_sum(scores, axes=(-1,))
            values = F.math.div(scores, F.tensors.broadcast_to(total, shape=(1, 5))) if normalize else scores
            extras = {"logits": logits, "softmax": softmax, "scores": scores, "sum": total, "top": top}
            self.function("main", (act, weight), (values, indices, *((extras[expose],) if expose else ())))

    return Graph(dialect="high_level", stage="decomposed", entry="main").build()


@pytest.mark.parametrize("projection,expected", [("matmul", "math.matmul"), ("recover", "math.matmul"), ("cast", "tensors.reshape")])
@pytest.mark.parametrize("normalize", [False, True])
def test_forms_routing_from_matmul_or_decomposed_projection(projection, expected, normalize):
    from flagmega.passes.graph.moe.form_dense_routing import form_dense_routing

    module = form_dense_routing(_routing_graph(projection, normalize))
    router, = [node for node in module.nodes if node.op == "nn.staged_routing"]
    assert router.attrs["normalize"] is normalize
    assert router.attrs["index_dtype"] == "int32"
    assert module.node_map[router.inputs[0]].op == expected
    assert all(node.op not in {"nn.softmax", "tensors.top_k", "math.div"} for node in module.nodes)
    assert all(module.node_map[value].inputs == (router.id,) for value in module.functions[0].outputs)


@pytest.mark.parametrize("expose,largest", [("softmax", True), ("top", True), (None, False)])
def test_keeps_softmax_with_observable_intermediates_or_smallest_selection(expose, largest):
    from flagmega.passes.graph.moe.form_dense_routing import form_dense_routing

    module = _routing_graph("recover", True, expose=expose, largest=largest)
    assert form_dense_routing(module) == module


@pytest.mark.parametrize("expose,normalize,projection", [
    ("logits", True, "tensors.reshape"),
    ("scores", False, "math.matmul"),
    ("sum", False, "math.matmul"),
])
def test_preserves_observable_projection_or_normalization(expose, normalize, projection):
    from flagmega.passes.graph.moe.form_dense_routing import form_dense_routing

    module = form_dense_routing(_routing_graph("recover", True, expose=expose))
    router, = [node for node in module.nodes if node.op == "nn.staged_routing"]
    assert router.attrs["normalize"] is normalize
    assert module.node_map[router.inputs[0]].op == projection
    assert any(node.op == "math.div" for node in module.nodes) is (not normalize)
