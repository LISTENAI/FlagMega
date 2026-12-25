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


def _layer(encoding, *, scaled=False, matmul=False, expanded_silu=False, router=False, rows=1, verify=False, routes=None):
    class Layer(ir.Module):
        def forward(self):
            inputs = []

            def arg(name, shape, dtype="float32"):
                node = self.input(name, ir.tensor_type(dtype, shape), id=name)
                inputs.append(node)
                return node

            def project(name, source, n, k, format_name):
                block_bytes, quantization = {
                    "IQ4_XS": (136, "ggml_q8_1_fp32"), "Q5_K": (176, "ggml_q8_1_ds4"),
                    "Q6_K": (210, "ggml_q8_1"),
                }[format_name]
                weight = arg(name + "_w", (n, k // 256 * block_bytes), "uint8")
                scale = arg(name + "_s", (n, k // 256))
                return ir.F.math.block_scaled_matmul(
                    source, weight, scale, weight_encoding=format_name, weight_block_n=1, weight_block_k=256,
                    activation_quantization=quantization, name=name,
                )

            x = arg("x", (rows, 2048))
            gate_format = "Q6_K" if encoding == "Q6_K" else "IQ4_XS"
            gate = project("gate", x, 512, 2048, gate_format)
            up = project("up", x, 512, 2048, gate_format)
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
            shared = ir.F.tensors.broadcast_to(ir.F.math.sigmoid(logit), shape=(rows, 2048))
            if routes:
                parts = arg("parts", (rows, routes, 2048))
                scores = arg("scores", (rows, routes))
                routed = ir.F.nn.routed_experts_combine(parts, scores)
            else:
                routed = arg("routed", (rows, 2048))
            merged = ir.F.math.add(ir.F.math.mul(shared, down), routed)
            streams = arg("streams", (rows, 8192))
            inject = arg("inject", (rows, 19 if scaled else 4))
            if scaled:
                inject = ir.F.tensors.slice(inject, starts=(13,), ends=(17,), axes=(-1,))
                def factor(value):
                    scalar = ir.F.builtin.splat_const(ir.tensor_type("float32", (1, 4)), value)
                    return ir.F.tensors.broadcast_to(scalar, shape=inject.type.shape)

                inject = ir.F.math.mul(factor(0.25), inject)
                inject = ir.F.math.mul(factor(2.0), ir.F.math.sigmoid(inject))
            output = ir.F.nn.hyper_inject(streams, merged, inject, name="output")
            self.function("main", tuple(inputs), (output,))

    metadata = {"shape_bucket_binding": {"role": "speculative_verify"}, "speculative_state_abi": 1} if verify else {}
    return Layer(dialect="high_level", stage="decomposed", entry="main", metadata=metadata).build()


def test_verify_fuses_batched_residual_without_reassociating_gate_projection():
    graph = _layer("Q5_K", matmul=True, rows=8, verify=True)
    fused = fuse_shared_expert_and_inject(graph)
    output = fused.node_map["output"]
    assert output.op == "nn.gated_residual_inject"
    assert output.attrs["gate_reduction"] == "precomputed"
    assert fused.node_map[output.inputs[1]].op == "math.matmul"
    original_ops = {node.op for node in graph.nodes}
    fused_ops = {node.op for node in fused.nodes}
    assert {"math.sigmoid", "tensors.broadcast_to", "math.add", "nn.hyper_inject"} <= original_ops - fused_ops
    values = _values(graph, "Q5_K")
    evaluator = TorchEvaluator(DictWeightResolver({}))
    expected, = evaluator.run(graph, values)
    actual, = evaluator.run(fused, values)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(("rows", "active"), [
    (1, 1), (8, 8), (ir.DimVar("small_t", 1, 16), 5), (ir.DimVar("prefill", 2, 2048), 11),
])
def test_routed_epilogue_fuses_with_materialized_gate(rows, active):
    graph = _layer("IQ4_XS", scaled=True, matmul=True, rows=rows, routes=3)
    fused = fuse_shared_expert_and_inject(graph, keep_precomputed_gate=True)
    output = fused.node_map["output"]
    assert output.op == "nn.gated_residual_inject"
    assert output.attrs["gate_reduction"] == "precomputed"
    assert output.attrs["apply_inject_scale"]
    assert output.inputs[4:] == ("parts", "inject", "scores")
    assert node_execution_mesh(output) == (ExecutionMesh.fixed((1,)) if rows == 1 else ExecutionMesh.dynamic())
    values = _values(graph, "IQ4_XS", active=active)
    evaluator = TorchEvaluator(DictWeightResolver({}))
    if not isinstance(rows, int):
        # Evaluate concrete specializations of the same original and fused graphs.
        static = _layer("IQ4_XS", scaled=True, matmul=True, rows=active, routes=3)
        static_fused = fuse_shared_expert_and_inject(static)
        assert static_fused.node_map["output"].inputs == output.inputs
        graph, fused = static, static_fused
    expected, = evaluator.run(graph, values)
    actual, = evaluator.run(fused, values)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_verify_emits_one_gated_residual_launch(tmp_path):
    import json
    from dataclasses import replace

    from tests.runtime.test_dynamic_shape_triton_e2e import cli

    graph = _layer("Q6_K", router=True, rows=ir.DimVar("tokens", 2, 8))
    declaration = {"schema": "flagmega.shape-bucket/v2", "enable": True, "buckets": [
        {"id": "prefill_short", "ranges": {"tokens": [2, 8]}},
        {"id": "verify", "ranges": {"tokens": [8, 8]}, "role": "speculative_verify"},
    ]}
    emitted = []
    for fuse in (False, True):
        module = replace(graph, stage="imported", metadata={
            "shape_bucket": declaration, "speculative_state_abi": 1, "fp32_residual_fusions": fuse,
        })
        checkpoint = ir.emit_module(module, tmp_path / f"imported_{fuse}.py")
        artifact = tmp_path / f"artifact_{fuse}"
        cli("verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
        cli("compile", "--input", checkpoint, "--bucket", "verify", "--target", "nvidia-sm120",
            "--placement", "x=1/b", "--emit-executable", "--output", artifact)
        cli("artifact", "verify", artifact)
        if fuse:
            boundary = tmp_path / "fused_boundary"
            cli("compile", "--input", checkpoint, "--bucket", "verify", "--target", "nvidia-sm120",
                "--placement", "x=1/b", "--stop-after", "fuse-shared-expert-and-inject", "--output", boundary)
            cli("verify", boundary / "ir" / "final.py", "--expect-stage", "shared_expert_and_inject_fused",
                "--expect-dialect", "high_level")
        manifest = json.loads((artifact / "artifact.json").read_text())
        emitted.append(manifest["codegen"]["kernels"])
    baseline, optimized = emitted
    inject, = (kernel for kernel in optimized if "output" in kernel["calls"])
    assert inject["grid"] == [64, 1, 1]
    assert inject["num_warps"] == 4
    assert (len(baseline), len(optimized)) == (13, 9)


def test_bf16_router_weight_fuses_without_a_cast():
    graph = fuse_shared_expert_and_inject(_layer("IQ4_XS", router=True))
    output = graph.node_map["output"]
    assert output.op == "nn.gated_residual_inject"
    assert output.inputs[2] == "shared_weight"
    assert graph.node_map["shared_weight"].type.dtype == ir.DType.BFLOAT16


def _values(graph, encoding, *, active=None):
    rng = torch.Generator().manual_seed(33)
    values = {}
    for name in graph.functions[0].parameters:
        t = graph.node_map[name].type
        shape = tuple(dim.fixed_value if dim.is_fixed else active for dim in t.shape)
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


def _precomputed_graph(rows, *, flat=False, round_output=False, parts_dtype="float32", preweighted=False,
                       shared_dtype="float32"):
    class Graph(ir.Module):
        def forward(self):
            width, routes, gates = 319, 3, 5

            def arg(name, shape, dtype="float32"):
                return self.input(name, ir.tensor_type(dtype, shape), id=name)

            streams = arg("streams", (rows, width * gates))
            logit = arg("logit", (rows, 1))
            shared = arg("shared", (rows, width), shared_dtype)
            parts_shape = (rows * routes, width) if flat else (rows, routes, width)
            parts = arg("parts", parts_shape, parts_dtype)
            inject = arg("inject", (rows, gates + 2))
            scores = () if preweighted else (arg("scores", (rows, routes)),)
            result = ir.F.nn.gated_residual_inject(
                streams, logit, ir.F.builtin.none(), shared, parts, inject, *scores,
                gate_reduction="precomputed", inject_offset=2, apply_inject_scale=True,
                round_output_bf16=round_output, name="result",
                **({"preweighted_parts": True} if preweighted else {}),
            )
            self.function("main", (streams, logit, shared, parts, inject, *scores), (result,))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


def _precomputed_values(active, *, flat=False, parts_dtype="float32", shared_dtype="float32"):
    rng = torch.Generator().manual_seed(173)
    shapes = ((active, 1595), (active, 1), (active, 319),
              (active * 3, 319) if flat else (active, 3, 319), (active, 7), (active, 3))
    streams, logit, shared, parts, injection, scores = (torch.randn(shape, generator=rng) for shape in shapes)
    return streams, logit, shared.to(getattr(torch, shared_dtype)), parts.to(getattr(torch, parts_dtype)), injection, scores


def _precomputed_reference(values, *, round_output=False):
    streams, logit, shared, parts, injection, scores = values
    parts = parts.float().reshape(len(streams), 3, 319)
    routed = (parts[:, 0] * scores[:, 0:1] + parts[:, 1] * scores[:, 1:2]) + parts[:, 2] * scores[:, 2:3]
    merged = routed + logit.sigmoid() * shared
    gate = (injection[:, 2:] * 0.25).sigmoid() * 2.0
    result = streams + (merged[:, None, :] * gate[:, :, None]).reshape(streams.shape)
    return result.bfloat16().float() if round_output else result


@pytest.mark.parametrize("flat", [False, True])
def test_precomputed_epilogue_numpy(flat):
    from types import SimpleNamespace

    import numpy as np

    from flagmega.ir.ops.nn.residual.gated_residual_inject import GatedResidualInject

    graph = _precomputed_graph(ir.DimVar("small_t", 1, 16), flat=flat)
    values = _precomputed_values(7, flat=flat)
    node = graph.node_map["result"]
    streams, logit, shared, parts, injection, scores = (value.numpy() for value in values)
    context = SimpleNamespace(numpy=np, types={node.id: node.type for node in graph.nodes})
    actual = GatedResidualInject.materialize_numpy(node, (streams, logit, None, shared, parts, injection, scores), context)
    np.testing.assert_allclose(actual, _precomputed_reference(values).numpy(), atol=2e-6, rtol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize(("rows", "active", "flat", "round_output", "parts_dtype", "preweighted", "shared_dtype"), [
    (1, 1, True, False, "float32", False, "float32"),
    (8, 8, False, True, "float32", False, "float32"),
    (ir.DimVar("tokens", 2, 2048), 2048, True, False, "bfloat16", False, "float32"),
    pytest.param(ir.DimVar("tokens", 1, 16), 7, False, False, "float32", True, "float32", id="preweighted-small-t"),
    pytest.param(ir.DimVar("tokens", 2, 8192), 17, True, False, "bfloat16", False, "bfloat16", id="bf16-shared"),
])
def test_precomputed_epilogue_sm120(tmp_path, rows, active, flat, round_output, parts_dtype, preweighted, shared_dtype):
    from flagmega.runtime import load
    from tests.runtime.test_dynamic_shape_triton_e2e import cli

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Requires SM120 CUDA")
    graph = _precomputed_graph(rows, flat=flat, round_output=round_output,
                               parts_dtype=parts_dtype, preweighted=preweighted, shared_dtype=shared_dtype)
    checkpoint = ir.emit_module(graph, tmp_path / "imported.py")
    artifact = tmp_path / "artifact"
    cli("verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
    cli("compile", "--input", checkpoint, "--target", "nvidia-sm120", "--placement", "x=1/b",
        "--emit-executable", "--output", artifact)
    cli("artifact", "verify", artifact)
    values = _precomputed_values(active, flat=flat, parts_dtype=parts_dtype, shared_dtype=shared_dtype)
    runtime = load(artifact, device="cuda:0")
    try:
        arguments = values
        if preweighted:
            streams, logit, shared, parts, injection, scores = values
            arguments = (streams, logit, shared, parts * scores[:, :, None], injection)
        inputs = tuple(value.cuda() for value in arguments)
        runtime.prepare(*inputs)
        actual = runtime.run(*inputs)
        assert len(runtime.kernels) == 1
        assert runtime._prepared[0].compiled_kernel.n_spills == 0
        tolerance = 0.008 if round_output else 3e-6
        torch.testing.assert_close(actual.cpu(), _precomputed_reference(values, round_output=round_output),
                                   atol=tolerance, rtol=tolerance)
    finally:
        runtime.close()


def test_standalone_routed_combine_symbolic_launch(tmp_path):
    import json

    from tests.runtime.test_dynamic_shape_triton_e2e import cli

    class Graph(ir.Module):
        def forward(self):
            rows = ir.DimVar("small_t", 1, 16)
            parts = self.input("parts", ir.tensor_type("float32", (rows * 3, 319)))
            scores = self.input("scores", ir.tensor_type("float32", (rows, 3)))
            result = ir.F.nn.routed_experts_combine(parts, scores)
            self.function("main", (parts, scores), (result,))

    graph = Graph(dialect="high_level", stage="imported", entry="main").build()
    path = ir.emit_module(graph, tmp_path / "imported.py")
    artifact = tmp_path / "artifact"
    cli("verify", path, "--expect-stage", "imported", "--expect-dialect", "high_level")
    cli("compile", "--input", path, "--target", "nvidia-sm120", "--placement", "x=1/b",
        "--emit-executable", "--output", artifact)
    cli("artifact", "verify", artifact)
    manifest = json.loads((artifact / "artifact.json").read_text())
    kernel, = manifest["codegen"]["kernels"]
    assert kernel["grid"] == [48, 1, 1]
    assert kernel["dynamic_grid_expressions"]


def test_preweighted_residual_folds_parts_in_route_order():
    from types import SimpleNamespace

    import numpy as np

    from flagmega.ir.ops.nn.residual.gated_residual_inject import GatedResidualInject

    graph = _precomputed_graph(ir.DimVar("tokens", 1, 16), preweighted=True)
    streams, logit, shared, parts, injection, scores = _precomputed_values(7)
    parts *= scores[:, :, None]
    parts[0, :, 0] = torch.tensor([1e20, -1e20, 1.0])
    node = graph.node_map["result"]
    values = (streams, logit, shared, parts, injection, torch.ones_like(scores))
    context = SimpleNamespace(numpy=np, types={node.id: node.type for node in graph.nodes})
    actual = GatedResidualInject.materialize_numpy(
        node, (streams.numpy(), logit.numpy(), None, shared.numpy(), parts.numpy(), injection.numpy()), context,
    )
    torch.testing.assert_close(torch.from_numpy(actual), _precomputed_reference(values), atol=2e-6, rtol=1e-6)
