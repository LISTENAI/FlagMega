# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Editable decode boundaries and low-precision projection contracts on SM90."""

from dataclasses import replace

import pytest

from flagmega import ir
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from flagmega.runtime.states.paged_attention import create_paged_attention_state
from tests.compiler.test_ordinary_decode_regressions import _cli


TARGET = ("--target", "nvidia-sm90", "--placement", "x=1/b")
DECODE = {"scope": "text-decoder", "mode": "decode-1", "tokens_per_call": 1}
LOW_PRECISION = (ir.DType.BFLOAT16, ir.DType.FLOAT16)


def _attention(dtype):
    config = PagedAttentionStateConfig(1, 2, 64, block_size=64, num_blocks=8, cache_dtype=dtype)

    class Decode(ir.Module):
        def forward(self):
            query = self.input("query", ir.tensor_type(dtype, (1, 4, 64)), id="query")
            state = self.input("state", config.ref_type, id="state")
            layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), 0)
            attention = ir.F.nn.paged_attention(
                query, state, layer, layout=("seq", "head", "dim"), scale=0.125,
                hidden_size=256, name="attention",
            )
            value = self.input("value", ir.tensor_type(dtype, (1, 128)), id="value")
            weight = self.input("weight", ir.tensor_type(dtype, (128, 128)), id="weight")
            projection = ir.F.math.matmul(value, weight, transpose_b=True, name="projection")
            self.function("main", (query, state, value, weight), (attention, projection))

    return Decode(dialect="high_level", stage="imported", entry="main", metadata=DECODE).build(), config


def _propose_vectorization(source, tmp_path, target=TARGET):
    imported = ir.emit_module(source, tmp_path / "imported.py")
    proposed = tmp_path / "vectorization"
    _cli("compile", "--input", imported, *target, "--stop-after", "propose-vectorization", "--output", proposed)
    path = proposed / "ir" / "final.py"
    _cli("verify", path, "--expect-stage", "vectorization_candidates", "--expect-dialect", "high_level")
    return path


def _decompose(path, tmp_path, target=TARGET):
    threaded = tmp_path / "threaded"
    _cli("resume", "--input", path, *target, "--stop-after", "thread-norm-stats", "--output", threaded)
    stage_input = threaded / "ir" / "final.py"
    _cli("verify", stage_input, "--expect-stage", "stats_threaded", "--expect-dialect", "high_level")
    output = tmp_path / "decomposed.py"
    _cli("stage", "decompose-paged-attention", "--input", stage_input, *target, "--output", output)
    return output


def _resume(path, tmp_path, *options):
    artifact = tmp_path / "artifact"
    _cli("resume", "--input", path, *TARGET, *options, "--emit-executable", "--output", artifact)
    _cli("artifact", "verify", artifact)
    assert (artifact / "generated_kernels.py").is_file()
    return artifact


def test_ordinary_attention_boundary_round_trips_through_python_ir(tmp_path):
    from flagmega.pattern_match import F, try_match_root

    source, _ = _attention(ir.DType.BFLOAT16)
    proposed = _propose_vectorization(source, tmp_path)
    decomposed = _decompose(proposed, tmp_path)
    _cli("verify", decomposed, "--expect-stage", "attention_decomposed", "--expect-dialect", "high_level")
    module = ir.load_module(decomposed)
    attention = module.node_map["attention"]
    assert attention.op == "ftt.paged_attention_split"
    assert try_match_root(attention, F.ftt.is_paged_attention_split(probability_rounding="none"), module)
    artifact = _resume(decomposed, tmp_path)
    assert "ordinary_split_kv" in (artifact / "generated_kernels.py").read_text()


def test_editing_attention_rounding_after_vectorization_uses_partial_combine(tmp_path):
    source, _ = _attention(ir.DType.BFLOAT16)
    proposed = ir.load_module(_propose_vectorization(source, tmp_path))
    assert proposed.metadata["single_gpu_ordinary_decode"]
    attention = ir.get_definition("nn.paged_attention")
    edited = replace(proposed, nodes=tuple(
        replace(node, attrs=attention.ir_attrs(attention.normalize_attrs({
            **node.attrs, "probability_rounding": "online_bf16",
        })))
        if node.op == "nn.paged_attention" else node for node in proposed.nodes
    ))
    checkpoint = ir.emit_module(edited, tmp_path / "edited.py")
    _cli("verify", checkpoint, "--expect-stage", "vectorization_candidates", "--expect-dialect", "high_level")
    decomposed = _decompose(checkpoint, tmp_path)
    assert "F.ftt.paged_attention_partial(" in decomposed.read_text()
    _cli("verify", decomposed, "--expect-stage", "attention_decomposed", "--expect-dialect", "high_level")
    result = ir.load_module(decomposed)
    assert not result.metadata.get("single_gpu_ordinary_decode")
    partial = result.node_map["attention.partial"]
    assert partial.op == "ftt.paged_attention_partial"
    assert partial.attrs["probability_rounding"] == "online_bf16"
    assert result.node_map["attention"].op == "ftt.paged_attention_combine"
    artifact = _resume(decomposed, tmp_path)
    generated = (artifact / "generated_kernels.py").read_text()
    assert "paged_attention_partial" in generated
    assert "paged_attention_combine" in generated


@pytest.mark.parametrize("scope", ("node", "module"))
def test_decode_matmul_preserves_persistent_program_without_explicit_mesh(tmp_path, scope):
    from flagmega.ir.schemas.execution_mesh import node_execution_mesh

    source, _ = _attention(ir.DType.BFLOAT16)
    projection = source.node_map["projection"]
    source = replace(
        source, nodes=tuple(source.node_map[name] for name in (*projection.inputs, projection.id)),
        functions=(replace(source.functions[0], parameters=projection.inputs, outputs=(projection.id,)),),
    )
    policy = {"kernel_program_kind": "persistent"}
    if scope == "node":
        source = replace(source, nodes=tuple(
            replace(node, metadata={**node.metadata, **policy}) if node.id == "projection" else node
            for node in source.nodes
        ))
    else:
        source = replace(source, metadata={**source.metadata, **policy})
    proposed = _propose_vectorization(source, tmp_path)
    module = ir.load_module(proposed)
    projection = module.node_map["projection"]
    assert node_execution_mesh(projection) is None
    assert projection.metadata.get("kernel_program_kind", module.metadata.get("kernel_program_kind")) == "persistent"
    artifact = _resume(proposed, tmp_path)
    final = ir.load_module(artifact / "ir" / "final.py")
    assert final.node_map["projection"].metadata.get("kernel_program_kind", final.metadata.get("kernel_program_kind")) == "persistent"


def _qkv(dtype, rows, *, biases, output_dtype, decode=False):
    class QKV(ir.Module):
        def forward(self):
            value = self.input("value", ir.tensor_type(dtype, (rows, 128)), id="value")
            widths = (256, 128, 128)
            weights = [self.input(f"{role}_weight", ir.tensor_type(dtype, (128, width)), id=f"{role}_weight")
                       for role, width in zip("qkv", widths, strict=True)]
            none = ir.F.builtin.none()
            bias_inputs = [self.input(f"{role}_bias", ir.tensor_type(dtype, (width,)), id=f"{role}_bias")
                           for role, width in zip("qkv", widths, strict=True)] if biases else []
            qkv = ir.F.nn.qkv_parallel_linear(
                value, *weights, *(bias_inputs or [none] * 3), *([none] * 6),
                num_heads=4, num_kv_heads=2, output_data_type=output_dtype, name="qkv",
            )
            self.function("main", (value, *weights, *bias_inputs), ir.F.tensors.get_items(qkv, 0, 1, 2))

    return QKV(dialect="high_level", stage="imported", entry="main", metadata=DECODE if decode else {}).build()


def _qkv_inputs(module, dtype, rows, device):
    import torch

    generator = torch.Generator(device=device).manual_seed(781)
    params = module.function_map[module.entry].parameters
    return {
        name: (torch.randint(-17, 18, (rows, 128) if name == "value" else tuple(
            dim.fixed_value for dim in module.node_map[name].type.shape
        ), device=device, generator=generator).to(getattr(torch, dtype.value)) / 32)
        for name in params
    }


def _run_artifact(artifact, bindings, expected):
    import torch

    from flagmega.runtime import GeneratedTirCallGraphModule, load

    actual = tuple(torch.empty_like(value) for value in expected)
    results = iter(actual)
    with load(artifact, device="cuda:0") as runtime:
        args = tuple(next(results) if spec["role"] == "result" else bindings[spec["buffer"] if spec["buffer"] in bindings else spec["value"]]
                     for spec in runtime.external_arguments)
        GeneratedTirCallGraphModule.prepare(runtime, *args)
        GeneratedTirCallGraphModule.run_into(runtime, *args)
    return actual


def _require_sm90():
    from tests.devices import is_nvidia_sm90

    if not is_nvidia_sm90(0):
        pytest.skip("cuda:0 requires NVIDIA SM90")


@pytest.mark.parametrize("dtype", LOW_PRECISION)
@pytest.mark.parametrize("device", ("cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)))
def test_ordinary_qkv_rounds_before_widening(tmp_path, dtype, device):
    import torch

    if device == "cuda:0":
        _require_sm90()
    source = _qkv(dtype, 1, biases=False, output_dtype=ir.DType.FLOAT32, decode=True)
    proposal = _propose_vectorization(source, tmp_path)
    rewritten = ir.load_module(proposal)
    assert rewritten.metadata["single_gpu_ordinary_decode"]
    assert not any(node.op == "nn.qkv_parallel_linear" for node in rewritten.nodes)
    inputs = _qkv_inputs(source, dtype, 1, device)
    evaluator = TorchEvaluator(DictWeightResolver({}))
    expected = evaluator.run(source, inputs)
    for output, role in zip(expected, "qkv", strict=True):
        assert torch.any(output != inputs["value"].float() @ inputs[f"{role}_weight"].float())
    for actual, output in zip(evaluator.run(rewritten, inputs), expected, strict=True):
        torch.testing.assert_close(actual, output, rtol=0, atol=0)
    if device == "cuda:0":
        artifact = _resume(proposal, tmp_path)
        for actual, output in zip(_run_artifact(artifact, inputs, expected), expected, strict=True):
            torch.testing.assert_close(actual, output, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", LOW_PRECISION)
@pytest.mark.parametrize("device", ("cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)))
def test_symbolic_runtime_qkv_bias_reaches_triton_codegen(tmp_path, dtype, device):
    import torch

    if device == "cuda:0":
        _require_sm90()
    rows = ir.DimVar("M", 1, 8)
    source = _qkv(dtype, rows, biases=True, output_dtype=dtype)
    imported = ir.emit_module(source, tmp_path / "imported.py")
    proposed = tmp_path / "packing"
    _cli("compile", "--input", imported, *TARGET, "--stop-after", "propose-packing", "--output", proposed)
    proposal = proposed / "ir" / "final.py"
    _cli("verify", proposal, "--expect-stage", "packing_candidates", "--expect-dialect", "high_level")
    packed = tmp_path / "packed.py"
    _cli("stage", "apply-packing", "--input", proposal, *TARGET, "--output", packed)
    _cli("verify", packed, "--expect-stage", "packed", "--expect-dialect", "high_level")
    module = ir.load_module(packed)
    assert "packing.qkv" not in module.selection_map
    for role in "qkv":
        assert module.node_map[f"qkv.{role}.bias_broadcast"].type.shape[0] == rows
    evaluator = TorchEvaluator(DictWeightResolver({}))
    for count in (1, 3, 8):
        inputs = _qkv_inputs(source, dtype, count, device)
        expected = evaluator.run(source, inputs)
        for actual, output in zip(evaluator.run(module, inputs), expected, strict=True):
            torch.testing.assert_close(actual, output, rtol=0, atol=0)
    # Triton's projection kernels use a static local row count. Specialize
    # the same edited, symbolically packed graph using its declared bucket.
    declared = replace(module, metadata={**module.metadata, "shape_bucket": {"range_info": {"M": (1, 8)}}})
    checkpoint = ir.emit_module(declared, tmp_path / "bucket.py")
    _cli("verify", checkpoint, "--expect-stage", "packed", "--expect-dialect", "high_level")
    artifact = _resume(checkpoint, tmp_path, "--shape-bucket-segment", "1")
    if device == "cuda:0":
        for actual, result in zip(_run_artifact(artifact, inputs, expected), expected, strict=True):
            torch.testing.assert_close(actual, result, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", LOW_PRECISION)
def test_ordinary_split_attention_matches_fp32_probability_reference(tmp_path, dtype):
    import torch

    _require_sm90()
    source, config = _attention(dtype)
    imported = ir.emit_module(source, tmp_path / "imported.py")
    artifact = tmp_path / "artifact"
    _cli("compile", "--input", imported, *TARGET, "--emit-executable", "--output", artifact)
    _cli("artifact", "verify", artifact)
    assert "ordinary_split_kv" in (artifact / "generated_kernels.py").read_text()
    # Evaluate the split op directly so this numerical check is independent of
    # Python checkpoint serialization for the decomposed boundary.
    attention = source.node_map["attention"]
    split = ir.get_definition("ftt.paged_attention_split")
    prepared = split.prepare(tuple(source.node_map[name] for name in attention.inputs), attention.attrs)
    split_module = replace(source, nodes=tuple(
        replace(node, op="ftt.paged_attention_split", attrs=prepared.attrs) if node == attention else node
        for node in source.nodes
    ))
    generator = torch.Generator(device="cuda:0").manual_seed(702)
    query = torch.randn((1, 4, 64), device="cuda:0", dtype=getattr(torch, dtype.value), generator=generator)
    state = create_paged_attention_state(config, device="cuda:0")
    state.block_table[0] = state.block_table[0].flip(0)
    evaluator = TorchEvaluator(DictWeightResolver({}))
    parameters = {"query": query, "state": state, "value": torch.zeros((1, 128), device=query.device, dtype=query.dtype),
                  "weight": torch.zeros((128, 128), device=query.device, dtype=query.dtype)}
    for length in (3, 197):
        state.seq_lens.zero_()
        history = [torch.randn((length, 2, 64), device=query.device, dtype=query.dtype, generator=generator)
                   for _ in range(2)]
        for kind, values in zip(("key", "value"), history, strict=True):
            state.update(values, layer_id=0, cache_kind=kind, advance_sequence=kind == "value")
        state.slot_mapping.fill_(length - 1)
        expected = evaluator.run(split_module, parameters)
        bindings = {**parameters, **{f"state.{name}": getattr(state, name) for name, _ in config.ref_type.fields}}
        actual, projection = _run_artifact(artifact, bindings, expected)
        # This data exposes premature probability rounding. Allow only small
        # differences in the accumulation order of the FP32 computations.
        torch.testing.assert_close(actual, expected[0], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(projection, expected[1], rtol=0, atol=0)
