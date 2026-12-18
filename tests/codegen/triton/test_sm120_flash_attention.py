# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
import json
from math import ceil

import pytest
import torch

from flagmega import cli, ir
from flagmega.evaluator.backends.torch_backend import DictWeightResolver, TorchEvaluator


def _attention(length, heads, kv_heads, width, prefix, causal, *, export_key=False):
    builder = ir.IRBuilder(dialect="high_level", stage="imported")

    def var(name, tokens, count):
        return builder.var(name, ir.tensor_type("bfloat16", (tokens, count, width)), id=name)

    q = var("query", length, heads)
    k, v = (var(name, length, kv_heads) for name in ("key", "value"))
    inputs = (q, k, v)
    if prefix:
        pk, pv = (var(name, prefix, kv_heads) for name in ("prefix_key", "prefix_value"))
        inputs += (pk, pv)
        combined = ir.tensor_type("bfloat16", (prefix + length, kv_heads, width))
        k = builder.call("tensors.concat", (pk, k), combined, attrs={"axis": 0})
        v = builder.call("tensors.concat", (pv, v), combined, attrs={"axis": 0})
    out = builder.call("nn.sequence_attention", (q, k, v), q.type, attrs={"causal": causal},
                       metadata={"execution_mesh": 1, "kernel_program_kind": "ordinary"})
    builder.function("main", inputs, (out, k) if export_key else (out,))
    return builder.build(entry="main")


def _cli(capsys, *args):
    status = cli.main([*map(str, args), "--json"])
    result = capsys.readouterr()
    assert status == 0, result
    return json.loads(result.out)


@pytest.mark.parametrize(
    "target,length,heads,kv_heads,width,prefix,causal,variant",
    [
        ("nvidia-sm120", 4096, 32, 32, 128, 90, False, "sm120_flash"),
        ("nvidia-sm120", 37, 1, 1, 64, 5, False, "sm120_flash"),
        ("nvidia-sm120", 90, 32, 32, 128, 0, True, "sm120_flash"),
        ("nvidia-sm120", 104, 32, 8, 128, 0, True, "sm120_flash"),
        ("nvidia-sm120", 128, 2, 1, 64, 0, True, "sm120_flash"),
        ("nvidia-sm120", 128, 2, 1, 64, 0, False, "sm120_flash"),
        ("nvidia-sm120", 129, 2, 1, 64, 0, True, "sm120_flash"),
        ("nvidia-sm120", 192, 4, 2, 128, 0, True, "sm120_flash"),
        ("nvidia-sm120", 511, 1, 1, 128, 0, False, "sm120_flash"),
        ("nvidia-sm120", 512, 1, 1, 128, 0, False, "sm120_flash"),
        ("nvidia-sm120", 512, 1, 1, 128, 0, True, "sm120_flash"),
        ("nvidia-sm120", 4096, 1, 1, 1152, 0, False, "sm120_chunked"),
        ("nvidia-sm120", 3, 2, 1, 16, 5, False, "local"),
        ("nvidia-sm120", 3, 2, 1, 16, 0, True, "local"),
        ("nvidia-sm120", 3, 2, 1, 512, 5, False, "local"),
        ("nvidia-sm90", 3, 2, 1, 128, 5, False, "local"),
    ],
)
def test_sequence_attention_artifact(tmp_path, capsys, monkeypatch, target, length, heads, kv_heads,
                                     width, prefix, causal, variant):
    monkeypatch.delenv("FLAGMEGA_JOB_DIR", raising=False)
    module = _attention(length, heads, kv_heads, width, prefix, causal)
    source = ir.emit_module(module, tmp_path / "imported.py")
    _cli(capsys, "verify", source, "--expect-stage", "imported", "--expect-dialect", "high_level")
    artifact_path = tmp_path / "artifact"
    _cli(capsys, "compile", "--input", source, "--output", artifact_path, "--target", target,
         "--emit-executable", "--dump-stages", "none")
    final_path = artifact_path / "ir/final.py"
    _cli(capsys, "verify", final_path, "--expect-stage", "bufferized_tir",
         "--expect-dialect", "bufferized_tir")
    artifact = _cli(capsys, "artifact", "verify", artifact_path)["artifact"]
    final = ir.load_module(final_path)
    selection, = (definition.dispatch.microkernel for definition in final.kernel_definitions)
    assert selection.implementation == f"tir.sequence_attention.{variant}"
    kernel, = artifact["codegen"]["kernels"]
    if variant == "sm120_flash":
        tasks = ceil(length / selection.parameters["block_m"]) * heads
    elif variant == "sm120_chunked":
        tasks = ceil(length / selection.parameters["bm"]) * heads * ceil(width / selection.parameters["bd_out"])
    else:
        tasks = length * heads
    if tasks > 1:
        assert kernel["grid"] == [tasks, 1, 1]
        assert kernel["task_owner_partition"]["tasks_per_owner"] == tasks
    rendered = (artifact_path / artifact["codegen"]["source"]).read_text()
    if variant == "sm120_flash":
        params = selection.parameters
        short = not prefix and length <= 128
        tuned = length >= 512 and width == 128 and not causal
        block_n = (128 if heads == kv_heads else 64) if short else (64 if tuned else 32)
        assert params["block_n"] == block_n
        assert params["use_exp2"] is (not short or heads != kv_heads)
        assert params["mma_warps_n"] == 1
        assert params["mma_warps_m"] == params["num_warps"] == params["block_m"] // 16
        assert params["num_stages"] == 1
        assert params.get("hoist_acc_scale", False) is tuned
        assert params.get("double_buffer", False) is False
        assert kernel["num_warps"] == params["num_warps"]
        assert "tle.gpu.DotOperandEncoding(0, mma_layout, 2)" in rendered
        assert "tle.gpu.async_wait_group(1)" in rendered
        assert "tle.gpu.async_wait_group(0)" in rendered
        assert "p_smem.store(p.to(tl.bfloat16))" in rendered
        assert "tl.fma(scores," in rendered
        callee, = (node for node in ast.walk(ast.parse(rendered))
                   if isinstance(node, ast.FunctionDef) and node.name.startswith("_flagmega_main_call_"))
        flash_call, = (node for node in ast.walk(callee) if isinstance(node, ast.Call)
                       and isinstance(node.func, ast.Name) and node.func.id == "_sm120_flash" + callee.name)
        actual = tuple(ast.literal_eval(argument) for argument in flash_call.args[17:])
        if length == 4096:
            assert kernel["grid"] == [2048, 1, 1]
            assert actual == (4, 1, 1, "", True, True, False, False, True)
            assert rendered.index("acc = acc * alpha[:, None]") < rendered.index("acc = tl.dot(p_in")
            assert "tle.gpu.async_wait_group(2 if HAS_NEXT else 1)" in rendered
            assert "tle.gpu.async_wait_group(2 if HAS_NEXT else 0)" in rendered
            assert "k_smem = q_smem" not in rendered
        if length in (90, 104, 37):
            assert params["block_m"] == 64
            assert (tasks, block_n, *actual) == {
                90: (64, 128, 4, 1, 1, "", True, False, False, False, False),
                104: (64, 64, 4, 1, 1, "", True, True, True, False, False),
                37: (1, 32, 4, 1, 1, "", True, True, False, False, False),
            }[length]
            assert f"SINGLE_TILE={length == 90}" in rendered
        assignments = [target.id for stmt in callee.body if isinstance(stmt, ast.Assign)
                       for target in stmt.targets if isinstance(target, ast.Name)]
        if tasks > 1:
            assert assignments.index("_flagmega_task_index") < assignments.index("task")
        else:
            assert "task = tl.full((), 0, tl.int32)" in rendered
    elif variant == "local":
        assert "output * correction + tl.sum(p[:, None] * value_tile, 0)" in rendered
        assert "p.to(tl.bfloat16)" not in rendered
        if prefix:
            assert f"prefix_end = {prefix}" in rendered


def test_fused_prefix_attention_matches_torch_evaluator(tmp_path, capsys):
    source_module = _attention(9, 4, 2, 16, 5, False)
    source = ir.emit_module(source_module, tmp_path / "imported.py")
    output = tmp_path / "decomposed"
    _cli(capsys, "compile", "--input", source, "--output", output, "--target", "nvidia-sm120",
         "--stop-after", "decompose-gdn")
    final_path = output / "ir/final.py"
    _cli(capsys, "verify", final_path, "--expect-stage", "decomposed", "--expect-dialect", "high_level")
    fused = ir.load_module(final_path)
    assert not any(node.op == "tensors.concat" for node in fused.nodes)
    attention, = (node for node in fused.nodes if node.op == "nn.sequence_attention")
    assert attention.inputs == ("query", "key", "value", "prefix_key", "prefix_value")

    generator = torch.Generator().manual_seed(0)
    inputs = {name: torch.randn([dim.fixed_value for dim in source_module.node_map[name].type.shape],
                                generator=generator, dtype=torch.bfloat16)
              for name in attention.inputs}
    evaluator = TorchEvaluator(DictWeightResolver({}))
    torch.testing.assert_close(evaluator.run(fused, inputs), evaluator.run(source_module, inputs), rtol=0, atol=0)


def test_prefix_concat_can_remain_a_function_output(tmp_path, capsys):
    module = _attention(9, 4, 2, 16, 5, False, export_key=True)
    source = ir.emit_module(module, tmp_path / "imported.py")
    output = tmp_path / "decomposed"
    _cli(capsys, "compile", "--input", source, "--output", output, "--target", "nvidia-sm120",
         "--stop-after", "decompose-gdn")
    final_path = output / "ir/final.py"
    _cli(capsys, "verify", final_path, "--expect-stage", "decomposed", "--expect-dialect", "high_level")
    final = ir.load_module(final_path)
    assert final.node_map[final.functions[0].outputs[1]].op == "tensors.concat"


def test_sequence_attention_task_geometry_honors_warp_override():
    from flagmega.codegen.triton.families.static_tensor import plan_task_geometry

    output = ir.tensor_type("bfloat16", (4096, 32, 128))
    parameters = {"flash_sm120": True, "block_m": 128, "num_warps": 8}
    assert plan_task_geometry("sequence_attention", output, 4, parameters=parameters) == (1024, 8)
