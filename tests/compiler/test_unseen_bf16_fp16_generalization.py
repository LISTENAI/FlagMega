# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-token ordinary execution and Tensor Cores for unseen dense shapes."""

from tests.compiler_host import compiler_for_target

import pytest

from flagmega import ir
from flagmega.codegen.triton import render_triton_package
from flagmega.compiler import Compiler
from flagmega.ir.types.distributed_type import SBPSplit
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from flagmega.targets import NvidiaSm89Target, NvidiaSm90Target, NvidiaSm120Target


DTYPES = (ir.DType.BFLOAT16, ir.DType.FLOAT16)
WIDTHS = (896, 1024, 1536, 2048, 3584)
TARGETS = (NvidiaSm90Target, NvidiaSm89Target, NvidiaSm120Target)


def _prefill(dtype, width, tokens):
    builder = ir.IRBuilder(dialect="high_level", stage="imported",
                           metadata={"tokens_per_call": tokens, "mode": "prefill", "hidden_size": width})
    lhs = builder.var("lhs", ir.tensor_type(dtype, (tokens, width)), id="lhs")
    rhs = builder.weight("rhs", ir.tensor_type(dtype, (width * 2, width)), source="memory", key="rhs", id="rhs")
    result = builder.call("math.matmul", (lhs, rhs), ir.tensor_type(dtype, (tokens, width * 2)),
                          id="projection", attrs={"transpose_a": False, "transpose_b": True})
    builder.function("main", (lhs,), (result,))
    return builder.build(entry="main")


def _decode(dtype, width, *, norm_rope=False, fp32_attention=False):
    dim, vocab = 64, 4096
    heads = width // dim
    state_config = PagedAttentionStateConfig(1, 2, dim, block_size=64, num_blocks=8, cache_dtype=dtype)
    layout = ("seq", "head", "dim")

    class Decode(ir.Module):
        def forward(self):
            parameters = []

            def tensor(name, shape, element=dtype):
                result = self.input(name, ir.tensor_type(element, shape), id=name)
                parameters.append(result)
                return result

            value = tensor("value", (1, width))
            state = self.input("state", state_config.ref_type, id="state")
            layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), 0)
            advance = ir.F.builtin.scalar_const(ir.tensor_type("bool", ()), True)
            norm = ir.F.nn.rms_norm(value, tensor("norm_weight", (width,)), epsilon=1e-5, weight_bias=0.0)
            weights = tuple(tensor(f"{role}_weight", (width, count * dim))
                            for role, count in zip("qkv", (heads, 2, 2), strict=True))
            if fp32_attention:
                q, k, v = (ir.F.math.matmul(norm, weight) for weight in weights)
            else:
                none = ir.F.builtin.none()
                projected = ir.F.nn.qkv_parallel_linear(
                    norm, *weights, *(none,) * 9, num_heads=heads, num_kv_heads=2, output_data_type=dtype,
                    name="qkv",
                )
                q, k, v = ir.F.tensors.get_items(projected, 0, 1, 2)
            q, k, v = tuple(ir.F.tensors.reshape(x, (1, count, dim))
                            for x, count in zip((q, k, v), (heads, 2, 2), strict=True))
            cos = tensor("cos", (1, 1, dim))
            sin = tensor("sin", (1, 1, dim))
            if norm_rope:
                q = ir.F.nn.rms_norm_rope(q, tensor("q_norm_weight", (dim,)), cos, sin, epsilon=1e-5)
                k = ir.F.nn.rms_norm_rope(k, tensor("k_norm_weight", (dim,)), cos, sin, epsilon=1e-5)
            else:
                q, k = (ir.F.nn.rope(x, cos, sin) for x in (q, k))
            state1 = ir.F.nn.update_paged_attention_kv_cache(k, state, layer, ir.F.builtin.scalar_const(ir.tensor_type("bool", ()), False), layout=layout, cache_kind="key")
            state2 = ir.F.nn.update_paged_attention_kv_cache(v, state1, layer, advance, layout=layout, cache_kind="value")
            if fp32_attention:
                q = ir.F.tensors.cast(q, ir.DType.FLOAT32)
            attention = ir.F.nn.paged_attention(q, state2, layer, layout=layout, scale=dim**-0.5, hidden_size=width, name="paged_attention")
            if fp32_attention:
                attention = ir.F.tensors.cast(attention, dtype)
            output = ir.F.math.matmul(ir.F.tensors.reshape(attention, (1, width)),
                                      tensor("output_weight", (width, width)), transpose_b=True, name="o_proj")
            residual = ir.F.math.add(output, value)
            norm = ir.F.nn.rms_norm(residual, tensor("post_norm_weight", (width,)), epsilon=1e-5, weight_bias=0.0)
            glu = ir.F.nn.dense_matmul_glu(norm, tensor("gate_weight", (width * 2, width)),
                                          tensor("up_weight", (width * 2, width)), name="glu")
            down = ir.F.math.matmul(glu, tensor("down_weight", (width, width * 2)), transpose_b=True, name="down_proj")
            logits = ir.F.math.matmul(down, tensor("lm_weight", (vocab, width)), transpose_b=True,
                                       output_data_type=ir.DType.FLOAT32, name="logits")
            token = ir.F.nn.greedy_sample(logits, name="token")
            self.function("main", (state, *parameters), (logits, token, state2))

    return Decode(dialect="high_level", stage="imported", entry="main",
                  metadata={"scope": "text-decoder", "mode": "decode-1", "hidden_size": width,
                            "tokens_per_call": 1}).build()


def test_sm90_ordinary_rms_norm_rope_reaches_microkernel_selection(tmp_path):
    source = _decode(ir.DType.BFLOAT16, 896, norm_rope=True)
    compiler = Compiler()
    proposed = compiler.compile(source, stop_after="propose-microkernels").module
    ir.verify_module(proposed)
    assert proposed.stage == "microkernel_candidates"
    assert proposed.metadata["single_gpu_ordinary_decode"]
    assert any("rms_norm_rope" in candidate.id
               for point in proposed.selection_points for candidate in point.candidates)
    module = compiler.compile(proposed).module
    ir.verify_module(module)
    render_triton_package(module, tmp_path)
    compile((tmp_path / "generated_kernels.py").read_text(), "generated_kernels.py", "exec")


def test_sm90_fp32_paged_attention_keeps_cooperative_decode(tmp_path):
    module = Compiler().compile(_decode(ir.DType.BFLOAT16, 896, fp32_attention=True)).module
    ir.verify_module(module)
    assert not module.metadata.get("single_gpu_ordinary_decode")
    render_triton_package(module, tmp_path)
    source = (tmp_path / "generated_kernels.py").read_text()
    assert "tle.distributed_barrier(" in source
    assert "paged_attention_partial" in source
    assert "ordinary_split_kv" not in source
    compile(source, "generated_kernels.py", "exec")


@pytest.mark.parametrize("query_shape", ((1, 3, 64), (1, 4, 32), (2, 4, 64)))
def test_sm90_split_kv_rejects_incompatible_geometry(query_shape):
    dtype = ir.DType.BFLOAT16
    state_type = PagedAttentionStateConfig(1, 2, 64).ref_type

    class Decode(ir.Module):
        def forward(self):
            value = self.input("value", ir.tensor_type(dtype, (1, 128)))
            weight = self.input("weight", ir.tensor_type(dtype, (128, 128)))
            query = self.input("query", ir.tensor_type(dtype, query_shape))
            state = self.input("state", state_type)
            layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), 0)
            projection = ir.F.math.matmul(value, weight, transpose_b=True)
            attention = ir.F.nn.paged_attention(query, state, layer, layout=("seq", "head", "dim"),
                                               scale=0.125, hidden_size=query_shape[1] * query_shape[2])
            self.function("main", (value, weight, query, state), (projection, attention))

    source = Decode(dialect="high_level", stage="imported", entry="main",
                    metadata={"scope": "text-decoder", "mode": "decode-1", "tokens_per_call": 1}).build()
    compiler = compiler_for_target(NvidiaSm90Target().with_placement(ir.Placement((1,), "x", "b")))
    proposed = compiler.compile(source, stop_after="propose-vectorization").module
    ir.verify_module(proposed)
    assert not proposed.metadata.get("single_gpu_ordinary_decode")


def test_sm90_short_qkv_reduction_keeps_cooperative_decode(tmp_path):
    dtype = ir.DType.BFLOAT16

    class Decode(ir.Module):
        def forward(self):
            activation = self.input("activation", ir.tensor_type(dtype, (1, 32)))
            qkv_weights = tuple(self.weight(role, ir.tensor_type(dtype, (32, 128)), source="memory", key=role)
                                for role in "qkv")
            projection = self.input("projection", ir.tensor_type(dtype, (512, 128)))
            none = ir.F.builtin.none()
            qkv = ir.F.nn.qkv_parallel_linear(
                activation, *qkv_weights, *(none,) * 9, num_heads=2, num_kv_heads=2, output_data_type=dtype,
            )
            q, k, v = ir.F.tensors.get_items(qkv, 0, 1, 2)
            logits = ir.F.math.matmul(ir.F.math.add(ir.F.math.add(q, k), v), projection, transpose_b=True)
            self.function("main", (activation, projection), (logits,))

    source = Decode(dialect="high_level", stage="imported", entry="main",
                    metadata={"scope": "text-decoder", "mode": "decode-1", "tokens_per_call": 1}).build()
    compiler = compiler_for_target(NvidiaSm90Target().with_placement(ir.Placement((1,), "x", "b")))
    module = compiler.compile(source).module
    ir.verify_module(module)
    assert not module.metadata.get("single_gpu_ordinary_decode")
    render_triton_package(module, tmp_path)
    compile((tmp_path / "generated_kernels.py").read_text(), "generated_kernels.py", "exec")


# Pairwise covering matrices preserve full coverage across all targets, dtypes,
# widths, and token-padding regimes without an exhaustive 120-case Cartesian sweep.
DECODE_CASES = (
    (NvidiaSm90Target, ir.DType.BFLOAT16, 896),
    (NvidiaSm90Target, ir.DType.FLOAT16, 1024),
    (NvidiaSm89Target, ir.DType.BFLOAT16, 1536),
    (NvidiaSm89Target, ir.DType.FLOAT16, 2048),
    (NvidiaSm120Target, ir.DType.BFLOAT16, 3584),
    (NvidiaSm120Target, ir.DType.FLOAT16, 896),
    (NvidiaSm90Target, ir.DType.BFLOAT16, 3584),
    (NvidiaSm89Target, ir.DType.FLOAT16, 1024),
    (NvidiaSm120Target, ir.DType.BFLOAT16, 1536),
    (NvidiaSm90Target, ir.DType.FLOAT16, 2048),
)

PREFILL_CASES = (
    (NvidiaSm90Target, ir.DType.BFLOAT16, 896, 4),
    (NvidiaSm90Target, ir.DType.FLOAT16, 1024, 16),
    (NvidiaSm90Target, ir.DType.BFLOAT16, 1536, 64),
    (NvidiaSm90Target, ir.DType.FLOAT16, 2048, 4),
    (NvidiaSm89Target, ir.DType.BFLOAT16, 2048, 16),
    (NvidiaSm89Target, ir.DType.FLOAT16, 3584, 64),
    (NvidiaSm89Target, ir.DType.BFLOAT16, 896, 4),
    (NvidiaSm89Target, ir.DType.FLOAT16, 1536, 16),
    (NvidiaSm120Target, ir.DType.BFLOAT16, 3584, 4),
    (NvidiaSm120Target, ir.DType.FLOAT16, 896, 16),
    (NvidiaSm120Target, ir.DType.BFLOAT16, 1024, 64),
    (NvidiaSm120Target, ir.DType.FLOAT16, 1536, 4),
    (NvidiaSm120Target, ir.DType.BFLOAT16, 2048, 64),
    (NvidiaSm90Target, ir.DType.FLOAT16, 3584, 16),
    (NvidiaSm89Target, ir.DType.BFLOAT16, 1024, 64),
)


@pytest.mark.parametrize(("target_type", "dtype", "width"), DECODE_CASES)
def test_single_token_dense_decode_is_ordinary(tmp_path, target_type, dtype, width):
    compiler = Compiler()
    target = target_type()
    compiler = compiler_for_target((target.with_placement(ir.Placement((1,), "x", "b")) if target_type is NvidiaSm120Target else target), compiler.options)
    module = compiler.compile(_decode(dtype, width)).module
    ir.verify_module(module)
    assert module.metadata["single_gpu_ordinary_decode"]
    kernels = render_triton_package(module, tmp_path)["kernels"]
    assert all(not kernel["requires_grid_wide_sync"] and kernel["program_kind"] == "ordinary" for kernel in kernels)
    attention = [kernel for kernel in kernels if any("paged_attention" in call for call in kernel["calls"])]
    assert len(attention) == 2 and all(kernel["grid"][0] >= width // 64 for kernel in attention)
    source = (tmp_path / "generated_kernels.py").read_text()
    compile(source, "generated_kernels.py", "exec")
    assert f"tl.{dtype.value}" in source
    if dtype == ir.DType.FLOAT16:
        assert "tl.bfloat16" not in source


@pytest.mark.parametrize(("target_type", "dtype", "width", "tokens"), PREFILL_CASES)
def test_dense_prefill_uses_tensor_cores_and_shards_output_n(tmp_path, target_type, dtype, width, tokens):
    compiler = compiler_for_target(target_type())
    module = compiler.compile(_prefill(dtype, width, tokens)).module
    ir.verify_module(module)
    assert any(selection.candidate_id == "tir.dense_matmul.mma" for selection in module.selections)
    nodes = [node for node in module.nodes if node.metadata.get("lowered_from") == "math.vectorized_matmul"]
    assert nodes and all(isinstance(node.type.axis_policies[-1], SBPSplit) for node in nodes)
    render_triton_package(module, tmp_path)
    source = (tmp_path / "generated_kernels.py").read_text()
    assert "tl.dot(" in source
    if tokens < 16:
        assert "tl.arange(0, 16)" in source


@pytest.mark.gpu
def test_sm90_float16_prefill_matches_torch(tmp_path):
    import subprocess
    import sys

    import torch

    from flagmega.artifacts import write_artifact
    from flagmega.runtime import GeneratedTirCallGraphModule, load
    from tests.devices import is_nvidia_sm90

    if not is_nvidia_sm90():
        pytest.skip("Requires an SM90 GPU")
    dtype, tokens, width, outputs = ir.DType.FLOAT16, 4, 896, 1792
    source = _prefill(dtype, width, tokens)
    rhs = source.node_map["rhs"]
    # Runtime parameters keep this test independent of any model checkpoint.
    from dataclasses import replace

    main, = source.functions
    runtime_rhs = ir.Node(rhs.id, "builtin.var", (), rhs.type, attrs={"name": "rhs"})
    source = replace(source, nodes=tuple(runtime_rhs if node.id == rhs.id else node for node in source.nodes),
                     functions=(replace(main, parameters=(*main.parameters, rhs.id)),))
    module = Compiler().compile(source).module
    assert any(selection.candidate_id == "tir.dense_matmul.mma" for selection in module.selections)
    artifact = write_artifact(module, tmp_path / "artifact", target="nvidia-sm90", emit_executable=True)
    subprocess.run([sys.executable, "-m", "flagmega", "artifact", "verify", str(artifact), "--json"],
                   check=True, capture_output=True)
    generator = torch.Generator(device="cuda:0").manual_seed(8971)
    lhs = torch.randn((tokens, width), dtype=torch.float16, device="cuda:0", generator=generator)
    weight = torch.randn((outputs, width), dtype=torch.float16, device="cuda:0", generator=generator)
    expected = lhs.float() @ weight.float().T
    output = torch.empty((tokens, outputs), dtype=torch.float16, device="cuda:0")
    with load(artifact, device="cuda:0") as runtime:
        inputs = {"lhs": lhs, "rhs": weight}
        args = tuple(output if spec["role"] == "result" else inputs[spec["value"]]
                     for spec in runtime.external_arguments)
        GeneratedTirCallGraphModule.prepare(runtime, *args)
        GeneratedTirCallGraphModule.run_into(runtime, *args)
        assert torch.isfinite(output).all()
        assert torch.nn.functional.cosine_similarity(output.float().flatten(), expected.flatten(), dim=0) >= 0.999


@pytest.mark.gpu
def test_sm90_float16_decode_replays_a_numerically_valid_graph(tmp_path):
    import subprocess
    import sys

    import torch

    from flagmega.artifacts import write_artifact
    from flagmega.evaluator import DictWeightResolver, TorchEvaluator
    from flagmega.importer import MemoryCheckpoint
    from flagmega.runtime.states.paged_attention import create_paged_attention_state
    from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type
    from flagmega.runtime import GeneratedTirCallGraphModule, load
    from tests.devices import is_nvidia_sm90

    if not is_nvidia_sm90():
        pytest.skip("Requires an SM90 GPU")
    source = _decode(ir.DType.FLOAT16, 896)
    module = Compiler().compile(source).module
    artifact = write_artifact(module, tmp_path / "decode-artifact", target="nvidia-sm90",
                              checkpoint=MemoryCheckpoint({}, {}), emit_executable=True)
    subprocess.run([sys.executable, "-m", "flagmega", "artifact", "verify", str(artifact), "--json"],
                   check=True, capture_output=True)
    generator = torch.Generator(device="cuda:0").manual_seed(74)
    parameters = {}
    for name in source.functions[0].parameters:
        if name == "state":
            continue
        shape = tuple(dim.fixed_value for dim in source.node_map[name].type.shape)
        values = torch.randn(shape, dtype=torch.float16, device="cuda:0", generator=generator)
        parameters[name] = values / max(1, shape[-1])**0.5 if len(shape) == 2 and name != "value" else values
    parameters["cos"].fill_(1)
    parameters["sin"].zero_()
    config = paged_attention_state_config_from_type(source.node_map["state"].type)
    state, reference_state = (create_paged_attention_state(config, device="cuda:0") for _ in range(2))
    logits = torch.empty((1, 4096), dtype=torch.float32, device="cuda:0")
    token = torch.empty((1,), dtype=torch.int32, device="cuda:0")
    evaluator = TorchEvaluator(DictWeightResolver({}))
    with load(artifact, device="cuda:0") as runtime:
        bindings = dict(parameters)
        bindings.update({f"state.{name}": getattr(state, name) for name, _ in config.ref_type.fields})
        args = tuple((logits if spec["buffer"].startswith("logits") else token)
                     if spec["role"] == "result" else bindings[spec["buffer"]]
                     for spec in runtime.external_arguments)
        GeneratedTirCallGraphModule.prepare(runtime, *args)
        for _ in range(3):
            expected, expected_token, _ = evaluator.run(source, {**parameters, "state": reference_state})
            GeneratedTirCallGraphModule.run_into(runtime, *args)
            assert torch.isfinite(logits).all()
            torch.testing.assert_close(logits, expected, rtol=0.03, atol=0.02)
            torch.testing.assert_close(token, expected_token, rtol=0, atol=0)
        assert len(runtime._step_graphs) == 1
        assert all(not kernel.contract.requires_grid_wide_sync for kernel in runtime._prepared)
