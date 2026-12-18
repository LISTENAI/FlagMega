# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flagmega import ir
from flagmega.artifacts import write_artifact
from flagmega.codegen.triton import render_triton_package
from flagmega.compiler import Compiler
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, node_execution_mesh
from flagmega.passes.distributed.search.independent_task_domain import apply_independent_task_domains
from flagmega.passes.graph.residual.fuse_shared_expert_and_inject import fuse_shared_expert_and_inject
from flagmega.selection import apply_plan, override_plan
from flagmega.stages import _prepare_distribution
from flagmega.targets import NvidiaSm90Target
from tests.codegen.triton.kernels.block_fp8.test_dequantized_runtime import _require_sm90, _run


def _layer(encoding, *, scaled=False, matmul=False, expanded_silu=False, router=False):
    class Layer(ir.Module):
        def forward(self):
            inputs = []

            def arg(name, shape, dtype="float32"):
                node = self.input(name, ir.tensor_type(dtype, shape), id=name)
                inputs.append(node)
                return node

            def project(name, source, n, k, encoding="IQ4_XS"):
                block_bytes, quantization = {
                    "IQ4_XS": (136, "ggml_q8_1_fp32"), "Q5_K": (176, "ggml_q8_1_ds4"),
                }[encoding]
                weight = arg(name + "_w", (n, k // 256 * block_bytes), "uint8")
                scale = arg(name + "_s", (n, k // 256))
                return ir.F.math.block_scaled_matmul(
                    source, weight, scale, weight_encoding=encoding, weight_block_n=1, weight_block_k=256,
                    activation_quantization=quantization, name=name,
                )

            x = arg("x", (1, 2048))
            gate = project("gate", x, 512, 2048)
            up = project("up", x, 512, 2048)
            activated = (ir.F.math.mul(ir.F.math.sigmoid(gate), gate)
                         if expanded_silu else ir.F.math.silu(gate))
            intermediate = ir.F.math.mul(up, activated, name="swiglu")
            down = project("down", intermediate, 2048, 512, encoding)
            shared_weight = arg("shared_weight", (1, 2048), "bfloat16" if router else "float32")
            if router:
                logit = ir.F.nn.fp32_router_logits(x, shared_weight)
            elif matmul:
                logit = ir.F.math.matmul(x, shared_weight, transpose_b=True)
            else:
                expanded = ir.F.tensors.broadcast_to(x, shape=(1, 2048))
                logit = ir.F.math.reduce_sum(ir.F.math.mul(shared_weight, expanded), keep_dims=False)
                logit = ir.F.tensors.reshape(logit, (1, 1))
            if scaled:
                logit = ir.F.tensors.cast(logit, dtype="float32")
            shared = ir.F.tensors.broadcast_to(ir.F.math.sigmoid(logit), shape=(1, 2048))
            routed = arg("routed", (1, 2048))
            merged = ir.F.math.add(ir.F.math.mul(shared, down), routed)
            streams = arg("streams", (1, 8192))
            inject = arg("inject", (1, 19 if scaled else 4))
            if scaled:
                inject = ir.F.tensors.slice(inject, starts=(13,), ends=(17,), axes=(-1,))
                inject = ir.F.math.mul(ir.F.builtin.splat_const(inject.type, 0.25), inject)
                inject = ir.F.math.mul(ir.F.builtin.splat_const(inject.type, 2.0), ir.F.math.sigmoid(inject))
            output = ir.F.nn.hyper_inject(streams, merged, inject, name="output")
            self.function("main", tuple(inputs), (output,))

    return Layer(dialect="high_level", stage="decomposed", entry="main").build()


def test_bf16_router_weight_fuses_without_a_cast():
    graph = fuse_shared_expert_and_inject(_layer("IQ4_XS", router=True))
    output = graph.node_map["output"]
    assert output.op == "nn.gated_residual_inject"
    assert output.inputs[2] == "shared_weight"
    assert graph.node_map["shared_weight"].type.dtype == ir.DType.BFLOAT16


def _values(graph, encoding):
    rng = torch.Generator().manual_seed(33)
    values = {}
    for name in graph.functions[0].parameters:
        t = graph.node_map[name].type
        shape = tuple(dim.fixed_value for dim in t.shape)
        if t.dtype == ir.DType.UINT8:
            value = torch.randint(0, 256, shape, dtype=torch.uint8, generator=rng)
            block = 176 if name == "down_w" and encoding == "Q5_K" else 136
            header = [0, 18, 0, 16] if block == 176 else [0, 21]
            value.reshape(shape[0], -1, block)[..., :len(header)] = torch.tensor(header, dtype=torch.uint8)
        else:
            value = torch.randn(shape, generator=rng) * 0.05
        values[name] = value
    return values


@pytest.mark.parametrize(("scaled", "matmul", "expanded_silu"), [(False, True, False), (True, False, True)])
def test_fusion_matches_evaluator_exactly(scaled, matmul, expanded_silu):
    graph = _layer("IQ4_XS", scaled=scaled, matmul=matmul, expanded_silu=expanded_silu)
    fused = fuse_shared_expert_and_inject(graph)
    assert fused.node_map["swiglu"].op == "nn.swiglu_block_scaled_matmul"
    assert fused.node_map["swiglu"].inputs == ("x", "gate_w", "gate_s", "up_w", "up_s")
    assert fused.node_map["output"].op == "nn.gated_residual_inject"
    assert fused.node_map["output"].attrs["inject_offset"] == (13 if scaled else 0)
    assert fused.node_map["output"].attrs["apply_inject_scale"] is scaled
    assert "gate" not in fused.node_map and "up" not in fused.node_map

    values = _values(graph, "IQ4_XS")
    evaluator = TorchEvaluator(DictWeightResolver({}))
    expected, = evaluator.run(graph, values)
    actual, = evaluator.run(fused, values)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("encoding", ["IQ4_XS", "Q5_K"])
def test_short_projection_needs_ordinary_producer_and_consumer(encoding):
    from dataclasses import replace
    from flagmega.ir.schemas.execution_mesh import with_execution_mesh

    target = NvidiaSm90Target()
    graph = _layer(encoding)
    # The unfused inner consumer is still a multiply inside a persistent region.
    ordinary_ends = {"swiglu", "output"}
    unfused = replace(graph, nodes=tuple(
        with_execution_mesh(node, ExecutionMesh.fixed((1,))) if node.id in ordinary_ends else node
        for node in graph.nodes
    ))
    assert node_execution_mesh(apply_independent_task_domains(unfused, target).node_map["down"]) is None

    graph = fuse_shared_expert_and_inject(graph)
    for fixed in (set(), {"swiglu"}, {"output"}, ordinary_ends):
        module = replace(graph, nodes=tuple(
            with_execution_mesh(node, ExecutionMesh.fixed((1,))) if node.id in fixed else
            with_execution_mesh(node, ExecutionMesh.fixed((8, 16))) if node.id in ordinary_ends else node
            for node in graph.nodes
        ))
        prepared = apply_independent_task_domains(module, target)
        assert node_execution_mesh(prepared.node_map["down"]) == (
            ExecutionMesh.fixed((1,)) if len(fixed) == 2 else None
        )


@pytest.mark.parametrize("encoding", ["IQ4_XS", "Q5_K"])
def test_single_layer_lowers_to_three_ordinary_kernels(tmp_path, encoding):
    compiler = Compiler()
    fused = fuse_shared_expert_and_inject(_layer(encoding, scaled=True))
    prepared = _prepare_distribution(fused, compiler.target)
    assert node_execution_mesh(prepared.node_map["down"]) == ExecutionMesh.fixed((1,))
    package = render_triton_package(compiler.compile(fused).module, tmp_path)
    kernels = package["kernels"]
    assert len(kernels) == 3
    source = (tmp_path / package["source"]).read_text()
    assert "iq4_swiglu_rows(" in source
    assert "gated_residual_inject" in source
    assert all(kernel["program_kind"] == "ordinary" for kernel in kernels)
    assert all(not kernel["requires_grid_wide_sync"] for kernel in kernels)
    assert "tle.distributed_barrier" not in source


@pytest.mark.gpu
@pytest.mark.parametrize("encoding", ["IQ4_XS", "Q5_K"])
def test_generated_layer_matches_unfused_evaluator(tmp_path, encoding):
    _require_sm90()
    graph = _layer(encoding, scaled=encoding == "IQ4_XS", matmul=encoding == "Q5_K")
    values = _values(graph, encoding)
    expected, = TorchEvaluator(DictWeightResolver({})).run(graph, values)
    compiler = Compiler()
    proposed = compiler.compile(fuse_shared_expert_and_inject(graph), stop_after="propose-tir").module
    down = ("tir.block_fp8.iq4_xs_dp4a_pipelined_cs_t8w8" if encoding == "IQ4_XS"
            else "tir.block_fp8.q5_k_dp4a_v4_t8w4")
    selected = apply_plan(proposed, override_plan(proposed, (("tir.down", down),)))
    artifact = write_artifact(compiler.compile(selected).module, tmp_path / "layer",
                              target="nvidia-sm90", emit_executable=True)
    actual = _run(artifact, values, (1, 8192), "float32")
    simt = apply_plan(proposed, override_plan(proposed, (("tir.down", "tir.block_fp8.simt"),)))
    reference = write_artifact(compiler.compile(simt).module, tmp_path / "simt",
                               target="nvidia-sm90", emit_executable=True)
    baseline = _run(reference, values, (1, 8192), "float32")
    torch.testing.assert_close(actual, baseline, atol=1e-4, rtol=1e-5)
    # The Torch evaluator uses a different projection reduction order.
    relative_error = torch.linalg.vector_norm((actual - expected).double()) / expected.double().norm()
    assert relative_error < 1e-6
