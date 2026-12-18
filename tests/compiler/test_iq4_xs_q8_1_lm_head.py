# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
import importlib.util
import json
from math import prod
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

from flagmega.contracts.target import ModuleProfile
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import lm_head as lm_head
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import dispatch as iq4_q8_dispatch
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import projection as accepted
from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.codegen.triton.programs.kernel_programs import _q8_program_options
from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
from flagmega.errors import CodegenError
from flagmega import ir
from flagmega.ir import LaunchGeometry, tensor_type
from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_for_call
from flagmega.passes.tir.lowering.materialize_kernel_definitions import _native_formal_alignment
from flagmega.targets.nvidia.sm120.target import NvidiaSm120Target


def _binding(name, dtype, shape, *, alignment=4, storage="workspace"):
    abi = dict(
        scalar_dtype=dtype, scalar_itemsize={"uint8": 1, "float32": 4}[dtype],
        scalar_lane_count=1, logical_shape=shape, local_capacity_shape=shape,
        active_shape_expressions=shape, coordinate_space="local", storage=storage,
        scalar_storage_strides=tuple(prod(shape[i+1:]) for i in range(len(shape))),
        alignment_bytes=alignment, pool_byte_offset=0, physical_buffer=name,
    )
    return dict(formal=name, buffers=[dict(abi=abi, actual=name, runtime_argument=name)])


def _implementation(variant=lm_head.VARIANT):
    family = "iq4_q8_projection"
    return lm_head.implementation(TritonImplementation(
        f"tir.{family}.{accepted.VARIANT}", family, accepted.VARIANT,
        parameters=accepted.implementation_parameters(family),
    ), variant)


def _raw(rows=1, variant=lm_head.VARIANT, *, n=248320):
    impl = _implementation(variant)
    k = 5120
    attrs = dict(
        graph_schema=accepted.GRAPH_SCHEMA, plan_hash=accepted.PLAN_SHA256,
        numerical_profile="H003-N-v2", numerical_profile_hash=accepted.NUMERICAL_SUBJECT_SHA256,
        native_interface=accepted.NATIVE_INTERFACE, q8_abi=accepted.Q8_ABI,
        logical_k=k, logical_n=n, padded_k=k, group_size=32, group_count=k // 32,
        record_bytes=36, source_dtype="bfloat16", source_version_key="q8",
        weight_block_n=1, weight_block_k=256, weight_encoding="IQ4_XS",
        output_data_type="float32", output_lanes=(),
    )
    inputs = [
        _binding("q8", "uint8", (rows, k // 32, 36)),
        _binding("weight", "uint8", (n, 136 * (k // 256)), alignment=16, storage="rdata"),
        dict(formal="weight_scale", actual_value="weight_scale", role="metadata", buffers=[],
             type=tensor_type("float32", (n, k // 256)).to_data()),
    ]
    return dict(
        variant=impl.variant, family=impl.family, semantic_attrs=attrs, execution_kind="local_shard",
        facts=impl.facts, inputs=inputs, outputs=[_binding("result", "float32", (rows, n))],
        shared_workspaces=[], parameters={**impl.parameters, "task_mapping": lm_head.task_mapping(n, variant=variant)},
    )


def test_materialize_and_render():
    raw = _raw()
    iq4_q8_dispatch._dispatch_validate(raw)
    call = {**raw, **iq4_q8_dispatch._dispatch(raw)}
    warps, rows, batch, grid, registers, cache = lm_head.DEFAULT_CONFIG
    assert (warps, rows, batch, grid, registers, cache) == (4, 2, 1, 0, 128, "no_allocate")
    assert call["grid"] == [grid or (248320 + warps * rows - 1) // (warps * rows), 1, 1]
    assert call["constexprs"] == dict(N=248320, K=5120, ROWS=1, MODE=0, NUM_WARPS=warps,
                                      ROWS_PER_WARP=rows, LOAD_BATCH=batch, GRID_CTAS=grid,
                                      CACHE_MOD=cache, STREAM_STORE=0, LOOP_MODE=2)
    assert call["logical_static_shared_bytes"] == call["dynamic_shared_bytes"] == 0
    assert call["program_kind"] == "ordinary"
    assert call["compile_options"] == dict(num_warps=warps, num_ctas=1, num_stages=1,
                                           maxnreg=registers, enable_fp_fusion=False,
                                           enable_static_shared=False, ptx_options="--minnctapersm=1")
    launch = dict(grid=call["grid"], program_kind="ordinary", num_warps=warps,
                  maxnreg=registers, enable_static_shared=False)
    _q8_program_options([call], launch)
    assert launch["compile_options"] == call["compile_options"]
    with pytest.raises(CodegenError, match="launch/compile recipe"):
        _q8_program_options([call], {**launch, "grid": [1, 1, 1]})

    source = TritonTemplateRegistry().render_kernel(
        KernelTemplateSpec(raw["family"], raw["variant"]),
        {"render_calls": [dict(call, symbol="consume", signature="q8, weight, result")]},
    ).source
    assert "import iq4_q8_lm_head_warp_row" in source
    assert f'CACHE_MOD="{cache}"' in source
    assert "LOOP_MODE=2" in source
    compile(source, "<lm_head_warp_row_v1>", "exec")


@pytest.mark.parametrize("defect", ("weight", "q8", "result", "dtype", "k", "rows", "n", "mapping"))
def test_invalid_contract(defect):
    raw = _raw()
    if defect in ("weight", "q8", "result"):
        formal = raw["outputs"][0] if defect == "result" else raw["inputs"][defect == "weight"]
        formal["buffers"][0]["abi"]["pool_byte_offset"] = 8 if defect == "weight" else 2
    elif defect == "dtype":
        raw["semantic_attrs"]["output_data_type"] = "bfloat16"
    elif defect == "k":
        raw["semantic_attrs"]["logical_k"] = 4864
    elif defect == "n":
        raw["semantic_attrs"]["logical_n"] = 1024
    elif defect == "rows":
        raw["inputs"][0]["buffers"][0]["abi"]["logical_shape"] = (2, 160, 36)
    else:
        raw["parameters"]["task_mapping"]["tile_size"] = 1
    with pytest.raises(CodegenError):
        iq4_q8_dispatch._dispatch_validate(raw)


@pytest.mark.parametrize("override", ({"num_warps": 8}, {"maxnreg": 96}))
def test_selected_tir_variants_launch_geometry(tmp_path, override):

    class Graph(ir.Module):
        def forward(self):
            x = self.input("x", tensor_type("bfloat16", (1, 5120)))
            w = self.input("w", tensor_type("uint8", (248320, 2720)))
            scale = self.input("scale", tensor_type("float32", (248320, 20)))
            metadata = dict(iq4_q8_origin_id="logits", iq4_q8_ready_publication="x")
            q8_attrs = dict(logical_k=5120, padded_k=5120, group_count=160,
                            source_dtype="bfloat16", source_version_key="x:step")
            q8 = ir.F.math.q8_1_prepare(x, metadata=metadata, **q8_attrs)
            logits = ir.F.math.iq4_xs_q8_1_matmul(
                q8, w, scale, logical_n=248320, output_data_type="float32",
                weight_block_n=1, weight_block_k=256, metadata=metadata, **q8_attrs,
            )
            self.function("main", (x, w, scale), (logits,))

    impl = _implementation()
    graph = Graph(dialect="high_level", stage="unused_functions_removed", entry="main").build()
    target = NvidiaSm120Target().with_placement(ir.Placement((1,), "x", "b")).for_profile(ModuleProfile.from_module(graph))
    distributed = target.auto_distribute(graph)
    proposed = replace(target.propose_tir(distributed), stage="selected_tir_variants")
    node = next(n for n in proposed.nodes if n.op == "math.iq4_xs_q8_1_matmul")
    points = {point.id: point for point in proposed.selection_points}
    tir_point = points[f"tir.{node.id}"]
    assert impl.id in {candidate.id for candidate in tir_point.candidates}
    point = points[f"launch.{node.id}"]
    assert {item.id.rsplit(".", 1)[-1] for item in point.candidates} == {
        "default", "warps-4", "warps-8", "maxnreg-40", "maxnreg-48", "maxnreg-56", "maxnreg-64",
        "maxnreg-80", "maxnreg-96", "maxnreg-128",
    }
    geometry = LaunchGeometry(**override, base_candidate=impl.id)
    choices = {tir_point.id: impl.id, point.id: geometry.candidate_id(impl.id)}
    selected = replace(proposed, selections=tuple(
        replace(record, candidate_id=choices[record.point_id]) if record.point_id in choices else record
        for record in proposed.selections
    ))
    ir.verify_module(selected)
    ir.emit_module(selected, tmp_path / "selected.py")
    lowered = replace(target.lower_to_tir(selected), stage="selected_tir", dialect="semantic_tir")
    ir.verify_module(lowered)
    ir.emit_module(lowered, tmp_path / "lowered.py")
    node = lowered.node_map[node.id]
    warps, _, _, _, registers, _ = lm_head.DEFAULT_CONFIG
    assert node.metadata["kernel_num_warps"] == override.get("num_warps", warps)
    assert node.metadata["kernel_maxnreg"] == override.get("maxnreg", registers)
    assert node.metadata["kernel_enable_static_shared"] is False
    dispatch = kernel_dispatch_for_call(lowered, node)
    params = dispatch.resolved_parameters
    raw = _raw()
    raw["parameters"].update(params)
    call = iq4_q8_dispatch._dispatch(raw)
    assert call["constexprs"]["NUM_WARPS"] == call["compile_options"]["num_warps"] == node.metadata["kernel_num_warps"]
    assert call["compile_options"]["maxnreg"] == node.metadata["kernel_maxnreg"]
    attrs = dict(parameters=params, semantic_attrs=raw["semantic_attrs"],
                 semantic_op="math.iq4_xs_q8_1_matmul")
    assert _native_formal_alignment(replace(node, attrs=attrs), "weight") == 16


@pytest.mark.parametrize("rows", range(2, 7))
def test_multirow_materialize_and_render(rows):
    raw = _raw(rows, lm_head.MULTIROW_VARIANT)
    call = {**raw, **iq4_q8_dispatch._dispatch(raw)}
    config = lm_head.MULTIROW_CONFIG
    assert call["jit_entry"] == config.jit_entry
    assert call["constexprs"] == dict(N=248320, K=5120, MODE=0, ROWS=rows, **config.constexprs())
    launch = dict(grid=call["grid"], program_kind="ordinary", num_warps=config.warps,
                  maxnreg=config.registers, enable_static_shared=bool(config.shared_bytes),
                  launch_recipe=raw["parameters"]["task_mapping"])
    _q8_program_options([call], launch)
    assert launch["compile_options"] == config.options()
    with pytest.raises(CodegenError, match="launch/compile recipe"):
        _q8_program_options([call], {**launch, "grid": [1, 1, 1]})
    source = TritonTemplateRegistry().render_kernel(
        KernelTemplateSpec(raw["family"], raw["variant"]),
        {"render_calls": [dict(call, symbol="consume", signature="q8, weight, result")]},
    ).source
    assert f"import {config.jit_entry}" in source
    compile(source, "<lm_head_warp_row_m_v1>", "exec")


@pytest.mark.parametrize("rows", (1, 7))
def test_multirow_variant_rejects_out_of_range(rows):
    with pytest.raises(CodegenError, match="compatible token"):
        iq4_q8_dispatch._dispatch_validate(_raw(rows, lm_head.MULTIROW_VARIANT))


def _graph(rows=6, n=131072, *, stage="imported"):
    k = 5120
    metadata = dict(model_type="qwen3_5", hidden_size=k, scope="text-decoder",
                    mode="decode-1", tokens_per_call=rows)
    builder = ir.IRBuilder(dialect="high_level", stage=stage, metadata=metadata)
    mesh = {"execution_mesh": ir.ExecutionMesh.dynamic().to_data()}
    x = builder.var("x", tensor_type("bfloat16", (rows, k)), id="x")
    w = builder.var("weight", tensor_type("uint8", (n, 136 * (k // 256))), id="weight")
    scale = builder.var("scale", tensor_type("float32", (n, k // 256)), id="scale")
    q8_attrs = dict(logical_k=k, padded_k=k, group_count=k // 32,
                    source_dtype="bfloat16", source_version_key="x:step")

    def call(op, args, attrs, node_id):
        definition = ir.get_definition(op)
        attrs = definition.normalize_attrs(attrs)
        return builder.call(op, args, definition.infer_type(args, attrs),
                            attrs=definition.ir_attrs(attrs), effect=definition.infer_effect(args, attrs),
                            metadata=mesh, id=node_id)

    q8 = call("math.q8_1_prepare", (x,), q8_attrs, "prepare")
    logits = call("math.iq4_xs_q8_1_matmul", (q8, w, scale),
                  dict(**q8_attrs, logical_n=n, output_data_type="float32",
                       weight_block_n=1, weight_block_k=256), "logits")
    token = call("nn.greedy_sample", (logits,), {}, "next_token")
    builder.function("main", (x, w, scale), (logits, token))
    return builder.build(entry="main")


def _cli(*args, expect_exit=0):
    argv = [sys.executable, "-m", "flagmega", *map(str, args), "--json"]
    result = subprocess.run(argv, capture_output=True, text=True)
    print(shlex.join(argv), result.stdout, result.stderr, sep="\n")
    assert result.returncode == expect_exit, result.stdout + result.stderr
    return json.loads(result.stdout)


def test_multirow_cli_launch_override(tmp_path):
    from flagmega.selection import emit_plan, override_plan

    graph = _graph(stage="unused_functions_removed")
    target = NvidiaSm120Target().with_placement(ir.Placement((1,), "x", "b")).for_profile(ModuleProfile.from_module(graph))
    proposed = replace(target.propose_tir(target.auto_distribute(graph)), stage="selected_tir_variants")
    impl = _implementation(lm_head.MULTIROW_VARIANT)
    assert proposed.selection_map["tir.logits"].candidate_id == impl.id
    assert proposed.selection_map["tir.next_token"].candidate_id == "tir.greedy_sample.sm120_two_pass"
    alternate_warps = next(w for w in lm_head.MULTIROW_LAUNCH_GEOMETRY["num_warps"]
                           if w != lm_head.MULTIROW_CONFIG.warps)
    geometry = LaunchGeometry(num_warps=alternate_warps, base_candidate=impl.id)
    plan = override_plan(proposed, [("launch.logits", geometry.candidate_id(impl.id))])
    source = ir.emit_module(proposed, tmp_path / "selected.py")
    decisions = emit_plan(plan, tmp_path / "decisions.py")
    lowered = tmp_path / "lowered.py"
    options = ("--target", "nvidia-sm120", "--placement", "x=1/b")
    _cli("verify", source, "--expect-stage", "selected_tir_variants", "--expect-dialect", "high_level")
    _cli("stage", "lower-tir", "--input", source, "--decisions", decisions, "--output", lowered, *options)
    _cli("verify", lowered, "--expect-stage", "selected_tir", "--expect-dialect", "semantic_tir")
    module = ir.load_module(lowered)
    node = module.node_map["logits"]
    assert node.metadata["kernel_num_warps"] == alternate_warps
    dispatch = kernel_dispatch_for_call(module, node)
    raw = _raw(6, lm_head.MULTIROW_VARIANT, n=131072)
    raw["parameters"].update(dispatch.resolved_parameters)
    call = iq4_q8_dispatch._dispatch(raw)
    assert call["constexprs"]["NUM_WARPS"] == call["compile_options"]["num_warps"] == alternate_warps


@pytest.fixture
def sm120():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires an SM120 GPU")
    pytest.importorskip("triton.experimental.tle.language.gpu")
    return torch


def _greedy_jit(tmp_path, rows):
    path = tmp_path / "greedy_kernel.py"
    fields = dict(
        family="greedy_sample", variant="sm120_two_pass", signature="X, Y, V, I",
        logits="X", result="Y", partial_max="V", partial_index="I", vocab_size=248320,
        tile=1024, partials=243, finalize_tile=256, batch=rows,
    )
    source = TritonTemplateRegistry().render_kernel(
        KernelTemplateSpec("greedy_sample", "sm120_two_pass", "nvidia", "sm120"),
        {"render_calls": [dict(fields, native_phase=phase, symbol=phase)
                          for phase in ("partials", "finalize")]},
    ).source
    path.write_text("import triton\nimport triton.language as tl\n" + source)
    spec = importlib.util.spec_from_file_location("greedy_kernel", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.gpu
@pytest.mark.parametrize(("rows", "n", "grid", "loop_mode"), [
    (1, 128, 0, 0),
    (1, 129, 0, 1),
    (1, 129, 3, 2),
    (6, 128, 0, 0),
    (6, 129, 3, 0),
])
def test_no_allocate_matches_g002(sm120, rows, n, grid, loop_mode):
    import triton
    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.glu_wpr import q8_prepare_w8
    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.lm_head import iq4_q8_lm_head_warp_row, iq4_q8_lm_head_warp_row_m

    torch = sm120
    rng = torch.Generator(device="cuda").manual_seed(13)
    k = 2048
    x = torch.rand((rows, k), generator=rng, device="cuda") - 0.5
    w = torch.randint(256, (n, k // 256, 136), generator=rng, device="cuda", dtype=torch.uint8)
    w[..., 0], w[..., 1] = 0, 0x14
    q8 = torch.empty((rows, k // 32, 36), device="cuda", dtype=torch.uint8)
    q8_prepare_w8[(triton.cdiv(rows * (k // 32), 8),)](x, q8, k, ROWS=rows, num_warps=8)
    baseline = torch.empty((rows, n), device="cuda")
    logits = torch.full_like(baseline, float("nan"))
    options = lm_head.compile_options(4, 128)
    if rows == 1:
        baseline_options = lm_head.compile_options(4, 64)
        iq4_q8_lm_head_warp_row[(triton.cdiv(n, 4),)](
            q8, w, w, baseline, baseline, n, k, 0, ROWS_PER_WARP=1, **baseline_options,
        )
        kernel = iq4_q8_lm_head_warp_row[(grid or triton.cdiv(n, 8),)](
            q8, w, w, logits, logits, n, k, 0, ROWS_PER_WARP=2, LOAD_BATCH=2,
            CACHE_MOD="no_allocate", GRID_CTAS=grid, LOOP_MODE=loop_mode, STREAM_STORE=1, **options,
        )
    else:
        iq4_q8_lm_head_warp_row_m[(triton.cdiv(n, 8),)](
            q8, w, w, baseline, baseline, n, k, 0, ROWS=rows, ROWS_PER_WARP=2, **options,
        )
        kernel = iq4_q8_lm_head_warp_row_m[(grid or triton.cdiv(n, 8),)](
            q8, w, w, logits, logits, n, k, 0, ROWS=rows, ROWS_PER_WARP=2,
            CACHE_MODE=4, GRID_CTAS=grid, STREAM_STORE=True, **options,
        )
    assert torch.equal(logits, baseline)
    ptx = kernel.asm["ptx"]
    assert "ld.global.nc.L1::no_allocate.v2.u32" in ptx
    assert ".L2::256B" not in ptx
    assert "st.global.cs.f32" in ptx
    assert "bar.sync" not in ptx
    assert "ttg.convert_layout" not in kernel.asm["ttgir"]
    assert kernel.n_spills == 0
    assert kernel.metadata.ptxas_spill_store_bytes == kernel.metadata.ptxas_spill_load_bytes == 0
    assert kernel.metadata.shared + kernel.metadata.static_shared == 0


@pytest.mark.gpu
@pytest.mark.parametrize("rows", range(1, 7))
def test_greedy_two_pass_matches_argmax(tmp_path, monkeypatch, sm120, rows):
    example = Path(__file__).resolve().parents[2] / "examples/03-qwen3.8-27b/nvidia-rtx5060ti-iq4"
    monkeypatch.syspath_prepend(str(example / "benchmark/kernels"))
    from bench_iq4_xs_q8_1_lm_head_mtp_m6 import validate_sampler

    torch = sm120
    kernel = _greedy_jit(tmp_path, rows)
    validate_sampler(kernel, rows)
    logits = torch.empty((rows, 248320), device="cuda")
    args = (logits, torch.empty(rows, dtype=torch.int32, device="cuda"),
            torch.empty((rows, 243), device="cuda"),
            torch.empty((rows, 243), dtype=torch.int32, device="cuda"))
    for offset in range(6):
        logits.fill_(-float("inf"))
        for row in range(rows):
            case = (row + offset) % 6
            # Both candidates straddle partials; the second is in the tail.
            i, j = 1022 + row * 1024, 248319 - row
            if case == 0:
                logits[row, i] = logits[row, j] = 3
            elif case == 1:
                logits[row, i] = logits[row, j] = float("inf")
            elif case == 2:
                logits[row, i] = logits[row, j] = float("nan")
            elif case == 3:
                logits[row, i], logits[row, j] = float("inf"), float("nan")
            elif case == 4:
                logits[row, i], logits[row, j] = -2, -1
        partials = kernel.partials[(243, rows, 1)](*args, num_warps=4)
        finalize = kernel.finalize[(rows, 1, 1)](*args, num_warps=4)
        torch.testing.assert_close(args[1], logits.argmax(dim=1).int(), rtol=0, atol=0)
    for phase in (partials, finalize):
        assert phase.n_spills == 0
        assert phase.metadata.ptxas_spill_store_bytes == phase.metadata.ptxas_spill_load_bytes == 0
        assert "ttg.convert_layout" not in phase.asm["ttgir"]


@pytest.mark.gpu
@pytest.mark.parametrize("rows", (1, 6))
def test_cli_synthetic_lm_head_artifact(tmp_path, monkeypatch, sm120, rows):
    import triton
    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1 import lm_head as kernels
    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.glu_wpr import q8_prepare_w8

    torch = sm120
    n, k = 131072, 5120
    source = ir.emit_module(_graph(rows, n), tmp_path / "imported.py")
    artifact = tmp_path / "artifact"
    _cli("verify", source, "--expect-stage", "imported", "--expect-dialect", "high_level")
    _cli("compile", "--input", source, "--target", "nvidia-sm120", "--codegen-backend", "triton",
         "--placement", "x=1/b", "--emit-executable", "--output", artifact)
    _cli("artifact", "verify", artifact)

    rng = torch.Generator(device="cuda").manual_seed(7)
    x = torch.rand((rows, k), generator=rng, device="cuda", dtype=torch.bfloat16) - 0.5
    w = torch.randint(256, (n, k // 256, 136), generator=rng, device="cuda", dtype=torch.uint8)
    w[..., 0], w[..., 1] = 0, 0x14  # Fixed finite FP16 multiplier in each super-block.
    w = w.flatten(1)
    scale = torch.zeros((n, k // 256), dtype=torch.float32)
    inputs = []
    result_buffers = (torch.empty((rows, n)), torch.empty(rows, dtype=torch.int32))
    for i, tensor in enumerate((x, w, scale, *result_buffers)):
        path = tmp_path / f"input{i}.pt"
        torch.save(tensor.cpu(), path)
        inputs.extend(("--input", path))

    q8 = torch.empty((rows, k // 32, 36), device="cuda", dtype=torch.uint8)
    q8_prepare_w8[(triton.cdiv(rows * (k // 32), 8),)](x, q8, k, ROWS=rows, num_warps=8)
    expected = torch.empty((rows, n), device="cuda")
    if rows == 1:
        kernels.iq4_q8_lm_head_warp_row[(triton.cdiv(n, 4),)](
            q8, w, w, expected, expected, n, k, 0, ROWS_PER_WARP=1,
            **lm_head.compile_options(4, 64),
        )
    else:
        baseline = lm_head.MultirowConfig(warps=4, rows_per_warp=2, registers=128)
        kernels.iq4_q8_lm_head_warp_row_m[(triton.cdiv(n, baseline.tile),)](
            q8, w, w, expected, expected, n, k, 0, ROWS=rows,
            **baseline.constexprs(), **baseline.options(),
        )

    output, ttgir = tmp_path / "output.pt", tmp_path / "ttgir"
    bad = tmp_path / "short_token.pt"
    torch.save(torch.empty(rows - 1, dtype=torch.int32), bad)
    error = _cli("artifact", "run", artifact, *inputs[:-1], bad, "--device", "cuda:0",
                 "--output", output, expect_exit=60)
    assert "next_token" in error["error"]["message"]
    assert "invalid dtype or extent" in error["error"]["message"]

    with monkeypatch.context() as patch:
        patch.setenv("TRITON_ALWAYS_COMPILE", "1")
        run = _cli("artifact", "run", artifact, *inputs, "--device", "cuda:0", "--output", output,
                   "--dump-ttgir", ttgir)
    logits, token = torch.load(output, map_location="cpu", weights_only=True)
    reference = expected.cpu()
    assert torch.isfinite(logits).all() and logits.norm() > 0
    torch.testing.assert_close(logits, reference, rtol=0, atol=0)
    torch.testing.assert_close(token, reference.argmax(dim=1).int(), rtol=0, atol=0)
    dumps = list((ttgir / "raw").rglob("*.ttgir"))
    assert len(dumps) == len(run["resources"]) == 4
    assert all("ttg.convert_layout" not in path.read_text() for path in dumps)
    assert all(resource["spill_bytes"] == 0 for resource in run["resources"])
