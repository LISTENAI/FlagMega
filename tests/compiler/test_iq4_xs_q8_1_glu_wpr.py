# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors; SPDX-License-Identifier: Apache-2.0
import ast
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

from flagmega import ir
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import glu_wpr as wpr
from flagmega.codegen.triton.kernel_call_renderers import prepare_kernel_calls
from flagmega.codegen.triton.programs.kernel_programs import _q8_program_options
from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
from flagmega.errors import CodegenError
from flagmega.targets.nvidia.sm120.target import NvidiaSm120Machine

K, N = 5120, 17


def _binding(name, dtype, shape, *, alignment=16):
    size = {"uint8": 1, "bfloat16": 2, "float32": 4}[dtype]
    strides = (shape[1], 1) if len(shape) == 2 else (shape[1] * shape[2], shape[2], 1)
    abi = dict(scalar_dtype=dtype, scalar_itemsize=size, scalar_lane_count=1,
               logical_shape=shape, local_capacity_shape=shape, active_shape_expressions=shape,
               coordinate_space="local", storage="workspace", scalar_storage_strides=strides,
               alignment_bytes=alignment, pool_byte_offset=0, physical_buffer=name)
    return dict(formal=name, buffers=[dict(abi=abi, actual=name, runtime_argument=name)])


def _attrs():
    return dict(logical_k=K, padded_k=K, group_count=K // 32,
                source_dtype="bfloat16", source_version_key="x:ready")


def _glu_attrs(n=N, lanes=()):
    return dict(logical_n=n, weight_block_n=1, weight_block_k=256,
                output_data_type="bfloat16", output_lanes=lanes, activation="silu",
                gate_weight_encoding="IQ4_XS", up_weight_encoding="IQ4_XS")


def _raw(family, rows=1, lanes=()):
    n = 24 if lanes else N
    accepted = wpr.accepted
    attrs = dict(**_attrs(), graph_schema=accepted.GRAPH_SCHEMA, plan_hash=accepted.PLAN_SHA256,
                 numerical_profile="H003-N-v2", numerical_profile_hash=accepted.NUMERICAL_SUBJECT_SHA256,
                 native_interface=accepted.NATIVE_INTERFACE, q8_abi=accepted.Q8_ABI,
                 group_size=32, record_bytes=36)
    q = _binding("q8", "uint8", (rows, K // 32, 36), alignment=4)
    if family == "q8_1_prepare":
        inputs = [_binding("value", "bfloat16", (rows, K), alignment=2)]
        outputs = [{**q, "formal": "result"}]
    else:
        attrs.update(_glu_attrs(n, lanes))
        inputs = [q]
        for name in ("gate_weight", "up_weight"):
            inputs += [_binding(name, "uint8", (n, K // 256 * 136)),
                       dict(formal=name + "_scale", role="metadata", buffers=[],
                            actual_value=name + "_scale",
                            type=ir.tensor_type("float32", (n, K // 256)).to_data())]
        out = _binding("result", "bfloat16", (rows, n // (lanes[0] if lanes else 1)), alignment=2)
        if lanes:
            out["buffers"][0]["abi"].update(scalar_lane_shape=lanes, scalar_lane_count=8,
                                            scalar_storage_strides=(n, 8))
        outputs = [out]
    variant = wpr.VARIANTS[family] if rows == 1 or family == "q8_1_prepare" else wpr.MULTIROW_VARIANT
    params = wpr.parameters(family) if rows == 1 else wpr.parameters(family, variant, rows=rows)
    recipe = wpr.recipe(family, attrs) if rows == 1 else wpr.recipe(family, attrs, rows=rows)
    return dict(call="wpr", family=family, variant=variant, semantic_attrs=attrs,
                execution_kind="local_shard", inputs=inputs, outputs=outputs, shared_workspaces=[],
                facts=dict(internal_grid_barriers=0, required_codegen_backend="triton"),
                parameters={**params, "task_mapping": recipe.to_data()})


@pytest.mark.parametrize("family", ("q8_1_prepare", "iq4_q8_glu"))
def test_sm120_variant_registry_and_render(family):
    raw = _raw(family)
    implementation = next(i for i in wpr.implementations() if i.family == family)
    assert NvidiaSm120Machine().triton_implementation_model().implementation(implementation.id) == implementation
    call, = prepare_kernel_calls([raw], function_name="main")
    launch = dict(program_kind="ordinary", grid=call["grid"],
                  launch_recipe=raw["parameters"]["task_mapping"],
                  num_warps=raw["parameters"]["num_warps"], enable_static_shared=False)
    if raw["parameters"]["maxnreg"] is not None:
        launch["maxnreg"] = raw["parameters"]["maxnreg"]
    _q8_program_options([call], launch)
    assert launch["compile_options"] == call["compile_options"]
    assert call["logical_static_shared_bytes"] == call["dynamic_shared_bytes"] == 0
    assert call["grid"] == ([20, 1, 1] if family == "q8_1_prepare" else [3, 1, 1])
    source = TritonTemplateRegistry().render_kernel(
        KernelTemplateSpec(family, raw["variant"], "nvidia", "sm120"), {"render_calls": [call]}).source
    tree = ast.parse(source)
    invocation = next(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                      and isinstance(node.func, ast.Name) and node.func.id == "_" + call["jit_entry"])
    assert len(invocation.args) == (2 if family == "q8_1_prepare" else 4)
    assert {kw.arg: ast.literal_eval(kw.value) for kw in invocation.keywords} == call["constexprs"]
    with pytest.raises(CodegenError, match="mapping|recipe"):
        _q8_program_options([call], {**launch, "grid": [1, 1, 1]})


@pytest.mark.parametrize("rows", range(1, 7))
@pytest.mark.parametrize("lanes", [(), (8,)])
def test_multirow_variant_render(rows, lanes):
    for family in ("q8_1_prepare", "iq4_q8_glu"):
        raw = _raw(family, rows, lanes)
        variant = raw["variant"]
        model = NvidiaSm120Machine().triton_implementation_model()
        assert model.implementation(f"tir.{family}.{variant}") is not None
        call, = prepare_kernel_calls([raw], function_name="main")
        if family == "q8_1_prepare":
            assert call["grid"] == [20 * rows, 1, 1]
        source = TritonTemplateRegistry().render_kernel(
            KernelTemplateSpec(family, variant, "nvidia", "sm120"), {"render_calls": [call]}).source
        if family == "q8_1_prepare" or rows > 1:
            assert call["constexprs"]["ROWS"] == rows
            assert f"ROWS={rows}" in source
        else:
            assert "ROWS" not in call["constexprs"]


def test_wpr_rejects_misalignment_and_incorrect_recipe():
    raw = _raw("iq4_q8_glu")
    broken = deepcopy(raw)
    broken["inputs"][1]["buffers"][0]["abi"]["pool_byte_offset"] = 8
    with pytest.raises(CodegenError, match="misaligned"):
        wpr.validate_raw(broken)
    raw["parameters"]["task_mapping"]["tile_size"] += 1
    with pytest.raises(CodegenError, match="task mapping"):
        wpr.validate_raw(raw)


def _benchmark(multirow=False, monkeypatch=None):
    directory = (Path(__file__).resolve().parents[2] / "examples" / "03-qwen3.8-27b"
                 / "nvidia-rtx5060ti-iq4" / "benchmark" / "kernels")
    name = "bench_iq4_xs_q8_1_mlp_glu"
    if multirow:
        monkeypatch.syspath_prepend(str(directory))
        name += "_m6"
    spec = importlib.util.spec_from_file_location(name, directory / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def sm120():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Requires local SM120 GPU.")
    pytest.importorskip("triton.experimental.tle.language.gpu")
    return torch


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_gpu_n_tail_and_native_parity(sm120, dtype):
    torch, bench = sm120, _benchmark()
    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.common import dp4a_single_row, q8_prepare

    torch.manual_seed(7)
    x = torch.randn(K, device="cuda", dtype=getattr(torch, dtype))
    gate, up = (bench.packed_weight(N, K, seed) for seed in (7, 29))
    q0 = torch.empty(K // 32 * 36, device="cuda", dtype=torch.uint8)
    q1 = torch.empty_like(q0)
    out = x.new_empty(N)
    ref = torch.empty(N, device="cuda", dtype=torch.float32)
    config = bench.default_config()
    prepare = bench.launch_prepare(x, q1, config[-1])
    q8_prepare[(K // 128,)](x, q0, K)
    torch.testing.assert_close(q0, q1, rtol=0, atol=0)
    glu = bench.launch_glu(q1, gate, up, out, config)
    dp4a_single_row[(N,)](q0, gate, up, ref, ref, N, K, 1)
    eps = dict(min_cosine=0.99999, max_rel_err=1e-4) if dtype == "float32" else (
        dict(min_cosine=0.999, max_rel_err=0.01))
    assert bench.comparison(out[None], ref[None], **eps)["pass"]
    for kernel in (prepare, glu):
        assert bench.clean_stats(bench.kernel_stats(kernel))


def _synthetic(rows=1):
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    mesh = {"execution_mesh": ir.ExecutionMesh.dynamic().to_data()}
    x = builder.var("x", ir.tensor_type("bfloat16", (rows, K)), id="x")
    w = builder.var("gate", ir.tensor_type("uint8", (N, K // 256 * 136)), id="gate")
    u = builder.var("up", w.type, id="up")
    s = builder.var("scale", ir.tensor_type("float32", (N, K // 256)), id="scale")
    def call(op, inputs, attrs, node_id):
        definition = ir.get_definition(op)
        canonical = definition.normalize_attrs(attrs)
        return builder.call(op, inputs, definition.infer_type(inputs, canonical),
                            attrs=definition.ir_attrs(canonical),
                            effect=definition.infer_effect(inputs, canonical),
                            metadata=mesh, id=node_id)

    q = call("math.q8_1_prepare", [x], _attrs(), "prepare")
    y = call("nn.iq4_xs_q8_1_glu", [q, w, s, u, s], {**_attrs(), **_glu_attrs()}, "glu")
    builder.function("main", [x, w, u, s], [y])
    return builder.build(entry="main")


def _cli(*args):
    argv = [sys.executable, "-m", "flagmega", *map(str, args), "--json"]
    result = subprocess.run(argv, capture_output=True, text=True)
    print(shlex.join(argv), result.stdout, result.stderr, sep="\n")
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout)


@pytest.mark.gpu
@pytest.mark.parametrize("rows", [1, 6])
def test_cli_synthetic_glu_artifact(sm120, tmp_path, monkeypatch, rows):
    torch, bench = sm120, _benchmark(True, monkeypatch)
    source = ir.emit_module(_synthetic(rows), tmp_path / "imported.py")
    artifact = tmp_path / "artifact"
    _cli("verify", source, "--expect-stage", "imported", "--expect-dialect", "high_level")
    _cli("compile", "--input", source, "--target", "nvidia-sm120", "--placement", "x=1/b",
         "--emit-executable", "--output", artifact)
    _cli("artifact", "verify", artifact)
    x = torch.linspace(-0.5, 0.5, rows * K, dtype=torch.bfloat16, device="cuda").reshape(rows, K)
    gate, up = (bench.packed_weight(N, K, seed) for seed in (7, 29))
    scale = torch.zeros((N, K // 256), dtype=torch.float32)
    args = (x, gate, up, scale)
    for i, tensor in enumerate(args):
        torch.save(tensor.cpu(), tmp_path / f"input{i}.pt")
    q = torch.empty((rows, K // 32, 36), device="cuda", dtype=torch.uint8)
    expected = torch.empty((rows, N), device="cuda", dtype=torch.bfloat16)
    config = bench.default_config(rows)
    bench.launch_prepare(x, q)
    bench.launch_glu(q, gate, up, expected, config)
    output = tmp_path / "output.pt"
    ttgir = tmp_path / "ttgir"
    inputs = [arg for i in range(len(args)) for arg in ("--input", tmp_path / f"input{i}.pt")]
    # The CLI dump requires one fresh compilation per artifact entry.
    monkeypatch.setenv("TRITON_ALWAYS_COMPILE", "1")
    run = _cli("artifact", "run", artifact, *inputs, "--device", "cuda:0", "--output", output,
               "--dump-ttgir", ttgir)
    result = torch.load(output, map_location="cpu", weights_only=True)
    assert torch.isfinite(result).all() and result.ne(0).any()
    torch.testing.assert_close(result, expected.cpu(), rtol=0, atol=0)
    dumps = list((ttgir / "raw").rglob("*.ttgir"))
    assert len(dumps) == 2
    assert all("ttg.convert_layout" not in path.read_text() for path in dumps)
    assert len(run["resources"]) == 2
    assert all(resource["spill_bytes"] == resource["shared_memory_bytes"] == 0 for resource in run["resources"])



@pytest.mark.gpu
@pytest.mark.parametrize("rows", range(2, 7))
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_multirow_gpu_n_tail(sm120, monkeypatch, rows, dtype):
    torch, bench = sm120, _benchmark(True, monkeypatch)
    generator = torch.Generator(device="cuda").manual_seed(7)
    x = torch.rand((rows, K), device="cuda", generator=generator, dtype=getattr(torch, dtype)) - 0.5
    gate, up = (bench.packed_weight(N, K, seed) for seed in (7, 29))
    q = torch.empty((rows, K // 32, 36), device="cuda", dtype=torch.uint8)
    reference_q = torch.empty_like(q)
    out = x.new_empty((rows, N))
    reference_out = torch.empty_like(out, dtype=torch.float32)
    config = bench.default_config(rows)
    qp = bench.launch_prepare(x, q)
    glu = bench.launch_glu(q, gate, up, out, config)
    for m in range(rows):
        bench.q8_prepare[(K // 128,)](x[m], reference_q[m], K)
        dst = reference_out[m]
        bench.dp4a_single_row[(N,)](reference_q[m], gate, up, dst, dst, N, K, 1)
    torch.testing.assert_close(q, reference_q, rtol=0, atol=0)
    eps = (dict(min_cosine=0.99999, max_rel_err=1e-5) if dtype == "float32"
           else dict(min_cosine=0.999, max_rel_err=0.01))
    assert bench.comparison(out, reference_out, **eps)["pass"]
    assert bench.resources_pass({"prepare": bench.kernel_stats(qp), "glu": bench.kernel_stats(glu)}, config)
