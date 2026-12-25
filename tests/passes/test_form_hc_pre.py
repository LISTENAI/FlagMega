# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flagmega import ir
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, node_execution_mesh
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.stages import _prepare_distribution
from flagmega.targets import H800_SXM_132SM, NvidiaSm90Target
from tests.passes.test_execution_domain_generalization import TOPOLOGIES, _projection


def test_bf16_injection_and_fused_norm_preserve_rounding_boundary():
    f = ir.F

    class Residual(ir.Module):
        def forward(self):
            streams = self.input("streams", ir.tensor_type("bfloat16", (2, 8)))
            delta = self.input("delta", ir.tensor_type("float32", (2, 4)))
            gate = self.input("gate", ir.tensor_type("float32", (2, 2)))
            weight = self.input("weight", ir.tensor_type("bfloat16", (8,)))
            injected = f.nn.hyper_inject(streams, delta, gate)
            fused = f.nn.hc_pre_norm(streams, delta, weight, gate, hc_count=2, epsilon=1e-6)
            updated, norm = f.tensors.get_items(fused, 0, 1)
            reference = f.nn.hc_pre_norm(injected, None, weight, hc_count=2, epsilon=1e-6)
            self.function("main", (streams, delta, gate, weight), (injected, updated, norm, reference))

    module = Residual(dialect="high_level", stage="decomposed", entry="main").build()
    generator = torch.Generator().manual_seed(841)
    values = dict(
        streams=torch.randn((2, 8), generator=generator).bfloat16(),
        delta=torch.randn((2, 4), generator=generator),
        gate=torch.randn((2, 2), generator=generator),
        weight=torch.randn((8,), generator=generator).bfloat16(),
    )
    injected, updated, norm, reference = TorchEvaluator(DictWeightResolver({})).run(module, values)
    expected = (values["streams"].float() + (
        values["gate"][:, :, None] * values["delta"][:, None, :]
    ).reshape(2, 8)).bfloat16()
    torch.testing.assert_close(injected, expected, rtol=0, atol=0)
    torch.testing.assert_close(updated, expected, rtol=0, atol=0)
    torch.testing.assert_close(norm, reference, rtol=0, atol=0)


def test_hc_inverse_rms_reconstructs_bf16_norm_without_residual():
    f = ir.F

    class Residual(ir.Module):
        def forward(self):
            streams = self.input("streams", ir.tensor_type("bfloat16", (2, 2, 4)))
            affine = self.input("affine", ir.tensor_type("bfloat16", (8,)))
            head = self.input("head", ir.tensor_type("float32", (2, 32)))
            up = self.input("up", ir.tensor_type("uint8", (8, 32)))
            scale = self.input("scale", ir.tensor_type("float16", (8, 1)))
            norm_attrs = dict(hc_count=2, epsilon=1e-6, weight_bias=0.5, output_dtype="bfloat16")
            norm = f.nn.hc_pre_norm(streams, None, affine, **norm_attrs)
            inverse = f.nn.hc_pre_norm(streams, None, affine, emit_inv_rms=True, **norm_attrs)
            dense = f.nn.hc8_up_collapse(norm, head, up, scale, hc_count=2, stream_scale=0.5)
            rebuilt = f.nn.hc8_up_collapse(
                streams, head, up, scale, inverse, affine, hc_count=2, stream_scale=0.5, weight_bias=0.5,
            )
            self.function("main", (streams, affine, head, up, scale), (inverse, dense, rebuilt))

    module = Residual(dialect="high_level", stage="decomposed", entry="main").build()
    rng = torch.Generator().manual_seed(146)
    inverse, dense, rebuilt = TorchEvaluator(DictWeightResolver({})).run(module, {
        "streams": torch.randn(2, 2, 4, generator=rng).bfloat16(),
        "affine": torch.randn(8, generator=rng).bfloat16(),
        "head": torch.randn(2, 32, generator=rng),
        "up": torch.randint(0, 256, (8, 32), dtype=torch.uint8, generator=rng),
        "scale": torch.full((8, 1), 0.01, dtype=torch.float16),
    })
    assert inverse.shape == (2, 2) and inverse.dtype == torch.float32
    assert torch.equal(dense, rebuilt)


def hc_graph(count, width, rank, encoding, residual, dtype, bias, *, raw_inject=False, shared_gate=None):
    f = ir.F

    class HyperMix(ir.Module):
        def forward(self):
            inputs = []

            def arg(name, shape, dtype="float32"):
                x = self.input(name, ir.tensor_type(dtype, shape), id=name)
                inputs.append(x)
                return x

            def scaled(x, factor):
                return f.math.mul(x, f.builtin.splat_const(x.type, factor))

            def project(value, n, k, encoding, name):
                size, mode = {"IQ4_XS": (136, "ggml_q8_1_fp32"), "Q5_K": (176, "ggml_q8_1_ds4")}[encoding]
                return f.math.block_scaled_matmul(
                    value, arg(name + "_w", (n, k // 256 * size), "uint8"),
                    arg(name + "_s", (n, k // 256)), name=name, weight_encoding=encoding,
                    weight_block_n=1, weight_block_k=256, activation_quantization=mode,
                )

            streams = arg("streams", (1, count * width))
            if residual:
                streams = f.math.add(streams, arg("delta", (1, count * width)))
            grouped = f.tensors.reshape(streams, (1, count, width))
            weight = arg("weight", (count * width,), dtype)
            stats = f.nn.norm_stats(grouped, axis=-1, use_mean=False)
            suffix = ir.tensor_type("float32", (width,))
            norm = f.nn.norm_apply(grouped, stats, f.builtin.splat_const(suffix, 1.0),
                                   f.builtin.splat_const(suffix, 0.0), axis=-1, epsilon=1e-6,
                                   use_mean=False, output_dtype="float32")
            affine = f.tensors.cast(f.tensors.reshape(weight, (1, count, width)), "float32")
            if bias:
                affine = f.math.add(affine, f.builtin.splat_const(affine.type, bias))
            norm = f.math.mul(norm, affine)
            down = project(f.tensors.reshape(norm, (1, count * width)), rank, count * width, encoding, "p0")
            head = down if rank == 256 else f.tensors.slice(down, starts=(0,), ends=(256,), axes=(-1,))
            up = project(f.math.silu(scaled(head, 0.25)), count * width, 256, "IQ4_XS", "p1")
            gate = f.tensors.reshape(f.math.sigmoid(up), (1, count, width))
            mixed = scaled(f.math.reduce_sum(f.math.mul(norm, gate), axes=(1,), keep_dims=False), 1 / count)
            outputs = [mixed]
            if rank > 256:
                tail = f.tensors.slice(down, starts=(256,), ends=(rank,), axes=(-1,))
                injection = scaled(f.math.sigmoid(scaled(tail, 0.25)), 2.0)
                values = mixed
                if shared_gate is not None:
                    gate = project(mixed, 512, width, "IQ4_XS", "shared_gate")
                    up = project(mixed, 512, width, "IQ4_XS", "shared_up")
                    down = project(f.math.mul(f.math.silu(gate), up), width, 512, "IQ4_XS", "shared_down")
                    weight = arg("shared_gate_weight", (1, width))
                    if shared_gate == "matmul":
                        logit = f.math.matmul(mixed, weight, transpose_b=True)
                    else:
                        expanded = f.tensors.broadcast_to(mixed, shape=(1, width))
                        logit = f.math.reduce_sum(f.math.mul(expanded, weight), keep_dims=False)
                        logit = f.tensors.reshape(logit, (1, 1))
                    scale = f.tensors.broadcast_to(f.math.sigmoid(logit), shape=(1, width))
                    values = f.math.add(arg("routed", (1, width)), f.math.mul(down, scale))
                outputs.append(f.nn.hyper_inject(streams, values, injection))
                if raw_inject:
                    outputs.append(tail)
            elif residual:
                outputs.append(streams)
            self.function("main", tuple(inputs), tuple(outputs))

    return HyperMix(dialect="high_level", stage="decomposed", entry="main", metadata={}).build()


@pytest.mark.parametrize("shared_gate", ["matmul", "sum"])
def test_hc_pre_and_shared_expert_reuse_scaled_inject_gate(shared_gate):
    from flagmega.compiler import Compiler

    graph = hc_graph(4, 2048, 260, "IQ4_XS", False, "float32", 0, shared_gate=shared_gate)
    fused = Compiler().compile(graph, stop_after="fuse-shared-expert-and-inject").module
    output = fused.node_map[fused.function_map["main"].outputs[1]]
    assert output.op == "nn.gated_residual_inject"
    assert output.attrs["gate_reduction"] == shared_gate
    assert output.attrs["apply_inject_scale"] is False
    gate = fused.node_map[output.inputs[5]]
    assert gate.op == "builtin.get_item" and gate.attrs["index"] == 1
    assert gate.type == ir.tensor_type("float32", (1, 4))
    assert fused.node_map[gate.inputs[0]].op == "nn.hc_pre_down_gate"


@pytest.mark.parametrize("count,width,rank,encoding,residual,dtype,bias,raw", [
    (2, 512, 256, "IQ4_XS", False, "float32", 0, False),
    (4, 1536, 260, "Q5_K", True, "bfloat16", 1, False),
    (8, 2048, 264, "IQ4_XS", True, "float32", 1, True),
    (4, 2048, 256, "Q5_K", True, "bfloat16", 0, False),
])
def test_form_hc_pre_matches_and_preserves_evaluation(count, width, rank, encoding, residual, dtype, bias, raw):
    from flagmega.passes.graph.residual.form_hc_pre import form_hc_pre

    source = hc_graph(count, width, rank, encoding, residual, dtype, bias, raw_inject=raw)
    formed = form_hc_pre(source)
    assert formed.metadata == {}
    ops = {node.op: node for node in formed.nodes}
    assert {"nn.hc_pre_norm", "nn.hc_pre_down_gate", "nn.hc_pre_collapse"} <= ops.keys()
    assert isinstance(ops["nn.hc_pre_norm"].type, ir.TupleType) == residual
    if rank > 256 and not raw:
        assert isinstance(ops["nn.hc_pre_down_gate"].type, ir.TupleType)
    if raw:
        assert formed.node_map[formed.functions[0].outputs[-1]].op == "tensors.slice"
    rng = torch.Generator().manual_seed(428)
    values = {}
    for name in source.functions[0].parameters:
        t = source.node_map[name].type
        shape = tuple(d.fixed_value for d in t.shape)
        if t.dtype == ir.DType.UINT8:
            size = 176 if name == "p0_w" and encoding == "Q5_K" else 136
            packed = torch.randint(0, 256, (*shape[:-1], shape[-1] // size, size),
                                   dtype=torch.uint8, generator=rng)
            packed[..., :2] = torch.tensor([0, 12], dtype=torch.uint8)
            if size == 176:
                packed[..., 2:4] = torch.tensor([0, 12], dtype=torch.uint8)
            values[name] = packed.reshape(shape)
        else:
            values[name] = torch.randn(shape, generator=rng).to(getattr(torch, t.dtype.value))
    evaluator = TorchEvaluator(DictWeightResolver({}))
    for actual, reference in zip(evaluator.run(formed, values), evaluator.run(source, values), strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=1e-5)


@pytest.mark.parametrize("topology", TOPOLOGIES)
@pytest.mark.parametrize("rank,encoding", [(256, "IQ4_XS"), (260, "IQ4_XS"), (260, "Q5_K")])
def test_hc_chain_uses_independent_ctas(topology, rank, encoding):
    from flagmega.passes.graph.residual.form_hc_pre import form_hc_pre

    target = NvidiaSm90Target(topology=topology)
    formed = form_hc_pre(hc_graph(4, 2048, rank, encoding, True, "bfloat16", 1))
    prepared = _prepare_distribution(formed, target)
    nodes = [n for n in prepared.nodes if n.id in ("p0", "p1") or n.op.startswith("nn.hc_pre_")]
    assert len(nodes) == 5
    for node in nodes:
        mesh = (ExecutionMesh.dynamic() if node.op in {"nn.hc_pre_norm", "nn.hc_pre_collapse"}
                else ExecutionMesh.fixed((1,)))
        assert node_execution_mesh(node) == mesh
        assert node.metadata["kernel_program_kind"] == "ordinary"
    isolated = _prepare_distribution(_projection(640, 2304), NvidiaSm90Target(topology=H800_SXM_132SM))
    assert node_execution_mesh(isolated.node_map["projection"]) is None


@pytest.mark.parametrize("count", (2, 4, 8))
@pytest.mark.parametrize("width", (512, 1536, 2048))
def test_hc_pre_task_launch_recipes(count, width):
    from flagmega.compiler import Compiler

    graph = hc_graph(count, width, 256, "IQ4_XS", True, "bfloat16", 1)
    proposed = Compiler().compile(graph, stop_after="propose-tir").module
    points = {point.owner: point for point in proposed.selection_points if point.kind == "tir"}
    hc_ops = {"nn.hc_pre_norm", "nn.hc_pre_collapse", "nn.hc_pre_down_gate"}
    assert hc_ops <= {node.op for node in proposed.nodes}
    for node in proposed.nodes:
        if node.op == "nn.hc_pre_down_gate":
            assert all("task_mapping" not in c.parameters for c in points[node.id].candidates)
        if node.op not in {"nn.hc_pre_norm", "nn.hc_pre_collapse"}:
            continue
        assert node_execution_mesh(node) == ExecutionMesh.dynamic()
        tiles = set()
        for candidate in points[node.id].candidates:
            tile = candidate.parameters["elements_per_program"]
            tiles.add(tile)
            recipe = TaskLaunchRecipe.from_data(candidate.parameters["task_mapping"])
            tasks = count if node.op == "nn.hc_pre_norm" else (width + tile - 1) // tile
            assert recipe.program_kind == "ordinary"
            assert recipe.resolve(sm_count=132) == (tasks, 1, 1)
        assert tiles == ({512} if node.op == "nn.hc_pre_norm" else {256, 512, 1024})


def test_adjacency_does_not_select_unsupported_packed_projection():
    class PackedProjection(ir.Module):
        def forward(self):
            def arg(name, shape, dtype="float32"):
                return self.input(name, ir.tensor_type(dtype, shape), id=name)

            norm = arg("norm", (1, 8192))
            up = arg("up", (1, 8192))
            weight = arg("weight", (512, 8 * 176), "uint8")
            scales = arg("scales", (512, 8))
            value = ir.F.nn.hc_pre_collapse(norm, up, hc_count=4, stream_scale=0.25)
            packed = ir.F.math.block_scaled_matmul(
                value, weight, scales, weight_encoding="Q5_K", weight_block_n=1, weight_block_k=256,
                activation_quantization="ggml_q8_1_ds4", output_lanes=(2, 4), name="packed",
            )
            self.function("main", (norm, up, weight, scales), (packed,))

    graph = PackedProjection(dialect="high_level", stage="decomposed", entry="main").build()
    prepared = _prepare_distribution(graph, NvidiaSm90Target(topology=H800_SXM_132SM))
    assert node_execution_mesh(prepared.node_map["packed"]) is None
