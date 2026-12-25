# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import pytest

from flagmega import ir as fm
from flagmega.contracts.target import ModuleProfile
from flagmega.ir.types.distributed_inference import broadcast_type
from flagmega.ir.ops.core import get_definition
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
from flagmega.targets import NvidiaSm120Target


EXAMPLE = Path(__file__).resolve().parents[4] / "examples/03-qwen3.8-27b/nvidia-rtx5060ti-iq4"


def test_fuse_decode_linear_0():
    from flagmega.targets.nvidia.sm120.passes.fuse_gdn_q8 import fuse_sm120_gdn_q8
    from flagmega.targets.nvidia.sm120.passes.fuse_norm_q8 import fuse_sm120_norm_q8

    checkpoint = EXAMPLE / "artifacts/ir/unused_functions_removed/final.py"
    if not checkpoint.is_file():
        pytest.skip("requires the local RTX 5060 Ti decode checkpoint")
    original = fm.load_module(checkpoint)
    fused = fuse_sm120_gdn_q8(original)
    assert "decode_linear_0_convolution" not in fused.node_map
    assert "decode_linear_0_recurrent" not in fused.node_map
    region = fused.node_map["decode_linear_0_recurrent.fused_q8"]
    prepared = fused.node_map["decode_linear_0_out_proj.q8_prepare"]
    assert region.op == "nn.gdn_fused_q8"
    assert prepared.op == "builtin.get_item" and prepared.inputs == (region.id,)

    composed = fuse_sm120_norm_q8(fused)
    norm = composed.node_map["decode_linear_0_in_proj_qkv.q8_prepare.norm_q8"]
    assert norm.op == "nn.norm_apply_q8_prepare"
    assert norm.attrs["dual_output"] is True
    norm_view = composed.node_map["decode_linear_0_input_norm"]
    bf16 = composed.node_map[norm_view.inputs[0]]
    assert bf16.inputs == (norm.id,) and bf16.attrs["index"] == 0
    assert norm_view.id in composed.node_map[region.id].inputs


PLACEMENT = fm.Placement((1,), "x", "b")
FUSED = "tir.gdn_fused_q8.sm120_2launch_q8"


def _graph(*, rows=1, distributed=False, slice_state=False, intervening_write=False, out_of_place=False):
    builder = fm.IRBuilder(dialect="distributed" if distributed else "high_level",
                           stage="frozen_constants" if distributed else "unused_functions_removed")
    config = GatedDeltaNetStateConfig(1, 16, 48, 128, 128, 4, 5120)
    state = builder.var("state", config.ref_type, id="state")

    def var(name, dtype, shape):
        typ = fm.tensor_type(dtype, shape)
        return builder.var(name, broadcast_type(typ, PLACEMENT) if distributed else typ, id=name)

    qkv = var("qkv", "bfloat16", (rows, 10240))
    weight = var("weight", "float32", (10240, 1, 4))
    z = var("z", "bfloat16", (rows, 6144))
    x = var("x", "bfloat16", (rows, 5120))
    wa = var("wa", "uint8", (48, 2720))
    wb = var("wb", "uint8", (48, 2720))
    decay = var("decay", "float32", (48,))
    dt = var("dt", "float32", (48,))
    gamma = var("gamma", "float32", (128,))
    parameters = (state, qkv, weight, z, x, wa, wb, decay, dt, gamma)

    def call(op, args, id, attrs=None, typ=None):
        definition = get_definition(op)
        attrs = definition.normalize_attrs(attrs or {})
        if typ is None:
            typ = definition.infer_type(args, attrs)
        return builder.call(op, args, typ, id=id, attrs=attrs, effect=definition.infer_effect(args, attrs))

    if out_of_place:
        state_out = builder.var("state_out", config.ref_type, id="state_out")
        parameters += (state_out,)
    if slice_state:
        layer = var("layer_id", "int32", ())
        parameters += (layer,)
        state = call("nn.gdn_state_slice", (state, layer), "state_view")
        if out_of_place:
            state_out = call("nn.gdn_state_slice", (state_out, layer), "state_out_view")

    conv_args = (qkv, state, weight, *((state_out,) if out_of_place else ()))
    conv_attrs = {"conv_kernel_size": 4}
    conv_type = fm.TupleType((qkv.type, state.type))
    conv = call("nn.gdn_convolution", conv_args, "conv", conv_attrs, conv_type)
    mix = call("builtin.get_item", (conv,), "mix", {"index": 0})
    conv_state = state if out_of_place else call("builtin.get_item", (conv,), "conv_state", {"index": 1})
    if intervening_write:
        call("nn.gdn_convolution", conv_args, "intervening_write", conv_attrs, conv_type)
    if slice_state:
        z = call("math.silu", (z,), "in_proj_z")
    recur = call(
        "nn.gdn_recurrent_core",
        (conv_state, mix, z, x, wb, wa, decay, dt, gamma, *((state_out,) if out_of_place else ())),
        "recurrent",
        {"num_key_heads": 16, "num_value_heads": 48, "key_head_dim": 128, "value_head_dim": 128,
         "epsilon": 1e-6, "a_weight_encoding": "IQ4_XS", "b_weight_encoding": "IQ4_XS",
         "value_head_order": "tiled"}, fm.TupleType((z.type, state.type)),
    )
    gated = call("builtin.get_item", (recur,), "gated", {"index": 0})
    result_state = call("builtin.get_item", (recur,), "updated_state", {"index": 1})
    q8 = call("math.q8_1_prepare", (gated,), "q8",
              {"logical_k": 6144, "padded_k": 6144, "group_count": 192, "source_dtype": "bfloat16",
               "source_version_key": "gated:current-call-step"})
    builder.function("main", parameters, (q8, result_state))
    module = builder.build(entry="main")
    if distributed:
        module = replace(module, metadata={"auto_distribution": {"placement": PLACEMENT.to_data()}})
    return module


@pytest.mark.parametrize("rows", [1, 2, 6])
def test_fuse_gdn_region_checks_effects_and_proposes(rows):
    from flagmega.targets.nvidia.sm120.passes.fuse_gdn_q8 import fuse_sm120_gdn_q8

    original = _graph(rows=rows, slice_state=True)
    fused = fuse_sm120_gdn_q8(original)
    region = fused.node_map["recurrent.fused_q8"]
    assert region.inputs[:4] == ("state_view", "qkv", "weight", "in_proj_z")
    assert fused.node_map["updated_state"].inputs == (region.id,)
    assert fused.node_map["q8"].inputs == (region.id,)
    assert region.type.fields[0] == fm.tensor_type("uint8", (rows, 192, 36))
    effectful = _graph(rows=rows, slice_state=True, intervening_write=True)
    assert fuse_sm120_gdn_q8(effectful) is effectful

    distributed = fuse_sm120_gdn_q8(_graph(rows=rows, distributed=True))
    target = NvidiaSm120Target().with_placement(PLACEMENT).for_profile(ModuleProfile.from_module(distributed))
    proposed = target.propose_tir(distributed)
    points = {point.id: point for point in proposed.selection_points}
    assert points["tir.recurrent.fused_q8"].default_candidate == (FUSED if rows == 1 else FUSED + "_m6")


def test_gdn_multirow_prep_geometry():
    from flagmega.codegen.triton.candidates.recurrent.gdn_fused_q8 import SM120_GDN_FUSED_Q8_MULTIROW_IMPLEMENTATION

    params = SM120_GDN_FUSED_Q8_MULTIROW_IMPLEMENTATION.parameters
    assert (params.get("prep_grid"), params.get("prep_num_warps"), params["prep_maxnreg"]) == (68, 4, 96)


def test_gdn_fusion_retains_separate_state_bank():
    from flagmega.targets.nvidia.sm120.passes.fuse_gdn_q8 import fuse_sm120_gdn_q8
    from flagmega.ir.core.memory_effect import MemoryEffect

    original = _graph(rows=6, slice_state=True, out_of_place=True)
    fused = fm.verify_module(fuse_sm120_gdn_q8(original))
    region = fused.node_map["recurrent.fused_q8"]
    assert region.inputs[0] == "state_view"
    assert region.inputs[-1] == "state_out_view"
    assert fused.node_map["updated_state"].inputs == (region.id,)
    assert get_definition(region.op).state_out.memory_effect == MemoryEffect.for_fields(
        convolution=MemoryEffect.WRITE, recurrent=MemoryEffect.WRITE)


def test_gdn_fusion_bounds_static_rows():
    from flagmega.targets.nvidia.sm120.passes.fuse_gdn_q8 import fuse_sm120_gdn_q8

    assert "recurrent.fused_q8" in fuse_sm120_gdn_q8(_graph(rows=8)).node_map
    unsupported = _graph(rows=17)
    assert fuse_sm120_gdn_q8(unsupported) is unsupported


@pytest.mark.gpu
@pytest.mark.parametrize("count", range(1, 6))
def test_gdn_prefix_commit_history_stride_multilayer(count):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Requires SM120 CUDA")

    import triton.language as tl

    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.gdn_q8 import _gdn_commit_prefix_prep_kernel

    layers, rows = 4, 6
    channels, hidden = 10240, 5120
    generator = torch.Generator(device="cuda").manual_seed(42)
    history = torch.randn((layers, 1280, 3, 8), generator=generator, device="cuda").bfloat16()
    qkv = torch.randn((layers, rows, channels), generator=generator, device="cuda").bfloat16()
    projection = torch.zeros((layers, rows, hidden), device="cuda", dtype=torch.bfloat16)
    traces = torch.tensor([(q.data_ptr(), x.data_ptr()) for q, x in zip(qkv, projection, strict=True)],
                          device="cuda", dtype=torch.int64)
    # Zero-packed IQ4_XS gates and separate byte offsets for each weight section.
    weight_sizes = (channels * 4 * 4, 48 * 2720, 48 * 2720, 48 * 4, 48 * 4)
    offsets = torch.tensor([0, *weight_sizes[:-1]], device="cuda", dtype=torch.int64).cumsum(0)
    rdata = torch.zeros(sum(weight_sizes), device="cuda", dtype=torch.uint8)
    history_out = torch.full_like(history, float("nan"))
    normalized = torch.full((layers, rows, channels), float("nan"), device="cuda", dtype=torch.float32)
    beta = torch.empty((layers, rows, 48), device="cuda", dtype=torch.float32)
    gate = torch.empty_like(beta)
    _gdn_commit_prefix_prep_kernel[(128, layers)](
        history, history_out, traces, rdata, offsets.repeat(layers, 1), normalized, beta, gate,
        rows, count, tl.float32, tl.float32, tl.float32, True, True, True, False, 1e-12, True,
        num_warps=4, maxnreg=64, enable_fp_fusion=False,
    )

    tap_inputs = qkv[:, :count].reshape(layers, count, 1280, 8).transpose(1, 2)
    expected = torch.cat((history, tap_inputs), dim=2)[:, :, -3:]
    assert torch.equal(history_out.view(torch.uint8), expected.view(torch.uint8))
    assert normalized[:, :count, :2048].isnan().all().item()
    assert normalized[:, :count, 2048:].isfinite().all().item()
    assert normalized[:, count:].isnan().all().item()


@pytest.mark.gpu
@pytest.mark.parametrize("rows,out_of_place", [(1, False), (2, False), (6, False), (1, True), (6, True)])
def test_fused_gdn_cli_artifact(tmp_path, monkeypatch, rows, out_of_place):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Requires SM120 CUDA")
    from flagmega.targets.nvidia.sm120.passes.fuse_gdn_q8 import fuse_sm120_gdn_q8
    from flagmega.runtime import load

    def cli(*arguments):
        command = [sys.executable, "-m", "flagmega", *map(str, arguments), "--json"]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        with (tmp_path / "cli.log").open("a") as log:
            print(command, result.stdout, result.stderr, file=log, sep="\n")
        assert result.returncode == 0, result.stdout + result.stderr

    graph, proposed, lowered = (tmp_path / name for name in ("input.py", "proposed.py", "lowered.py"))
    artifact = tmp_path / "artifact"
    target = ("--target", "nvidia-sm120", "--placement", "x=1/b")
    fm.emit_module(fuse_sm120_gdn_q8(_graph(rows=rows, distributed=True, out_of_place=out_of_place)), graph)
    cli("verify", graph, "--expect-stage", "frozen_constants", "--expect-dialect", "distributed")
    cli("stage", "propose-tir", "--input", graph, "--output", proposed, *target)
    cli("verify", proposed, "--expect-stage", "selected_tir_variants", "--expect-dialect", "distributed")
    cli("stage", "lower-tir", "--input", proposed, "--output", lowered, *target)
    cli("verify", lowered, "--expect-stage", "selected_tir", "--expect-dialect", "semantic_tir")
    cli("resume", "--input", lowered, "--output", artifact, "--emit-executable", *target)
    cli("artifact", "verify", artifact)
    artifact = tmp_path / "compiled"
    cli("compile", "--input", graph, "--output", artifact, "--emit-executable", *target)
    cli("verify", artifact / "ir/final.py", "--expect-stage", "bufferized_tir",
        "--expect-dialect", "bufferized_tir")
    cli("artifact", "verify", artifact)

    monkeypatch.syspath_prepend(str(EXAMPLE / "benchmark/kernels"))
    import bench_gdn_fused_2launch_q8 as bench
    from flagmega.codegen.triton.candidates.recurrent.gdn_fused_q8 import SM120_GDN_FUSED_Q8_IMPLEMENTATION, SM120_GDN_FUSED_Q8_MULTIROW_IMPLEMENTATION

    if rows == 1:
        layer = bench.Layer(bench.SotaInputs())
        work = bench.Workload([layer])
        work.reset()
        work.launch(layer)
        expected, = work.snapshot()
        q8 = layer.q8
        implementation = SM120_GDN_FUSED_Q8_IMPLEMENTATION
    else:
        from bench_gdn_layer_core_m6 import Layer

        layer = Layer(bench.SotaInputs(), rows, quantized_output=True)
        expected = layer.unfused_reference(SM120_GDN_FUSED_Q8_MULTIROW_IMPLEMENTATION.parameters["num_warps"])
        q8 = layer.output
        implementation = SM120_GDN_FUSED_Q8_MULTIROW_IMPLEMENTATION
    work_ir = layer.ir_reference()
    layer.reset()
    external = {
        "state.convolution": layer.history[None], "state.recurrent": layer.state[None],
        "qkv": layer.qkv, "weight": layer.weight, "z": layer.z, "x": layer.x,
        "wa": layer.wa, "wb": layer.wb, "decay": layer.decay, "dt": layer.dt, "gamma": layer.gamma,
        "recurrent.fused_q8.0": q8,
    }
    actual = layer.outputs()
    if out_of_place:
        state_inputs = (external["state.convolution"], external["state.recurrent"])
        old = tuple(tensor.clone() for tensor in state_inputs)
        state_outputs = tuple(torch.empty_like(tensor) for tensor in state_inputs)
        external.update(zip(("state_out.convolution", "state_out.recurrent"), state_outputs, strict=True))
        actual = (*[tensor[0] for tensor in state_outputs], q8)
    parameters = implementation.parameters
    tile, warps, cap = parameters["tile_state"][1], parameters["num_warps"], parameters["maxnreg"]
    runtime = load(artifact, device="cuda:0")
    try:
        specs = runtime.codegen["kernels"]
        assert [k["entry_symbol"] for k in specs] == [
            "flagmega_main_program_6_prep_fused", "flagmega_main_program_6_core_fused"]
        assert [tuple(k["grid"]) for k in specs] == [(parameters.get("prep_grid", 128), 1, 1), (48, 128 // tile, 1)]
        assert [k["num_warps"] for k in specs] == [parameters.get("prep_num_warps", 4), warps]
        assert [k["maxnreg"] for k in specs] == [parameters.get("prep_maxnreg", 64), cap]
        assert all(not k["requires_grid_wide_sync"] for k in specs)
        arguments = tuple(external[spec["buffer"]] for spec in runtime.external_arguments)
        runtime.prepare(*arguments)
        audits = [bench.audit(kernel.compiled_kernel) for kernel in runtime._prepared]
        bench.check_audits(audits, (tile, warps, cap))
        done = runtime.diagnostic_workspace()["recurrent.fused_q8.workspace.done"]
        done.fill_(bench.DIRTY)
        runtime.run_into(*arguments)
        assert done.count_nonzero().item() == 0
        parity = bench.check_outputs([actual], [expected])
        ir_parity = bench.check_ir(actual, work_ir)
        first = tuple(value.clone() for value in actual)
        if out_of_place:
            assert all(torch.equal(a, b) for a, b in zip(state_inputs, old, strict=True))
        layer.reset()
        done.fill_(bench.DIRTY)
        runtime.run_into(*arguments)
        assert done.count_nonzero().item() == 0
        assert all(torch.equal(a, b) for a, b in zip(actual, first, strict=True))
        bench.write_json(tmp_path / "audit.json",
                         {"kernels": specs, "ptx": audits, "numerics": parity, "python_ir": ir_parity})
    finally:
        runtime.close()


@pytest.mark.gpu
@pytest.mark.parametrize("rows", range(1, 7))
@pytest.mark.parametrize("projection_dtype", ("bfloat16", "float32"))
def test_gdn_prep_vectorized_rows_match_original_reductions(monkeypatch, rows, projection_dtype):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Requires SM120 CUDA")

    monkeypatch.syspath_prepend(str(EXAMPLE / "benchmark/kernels"))
    import bench_gdn_fused_2launch_q8 as bench
    from bench_gdn_layer_core_m6 import Layer
    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.gdn_q8 import _gdn_prep_fused_kernel, _gdn_prep_fused_q8_kernel

    layer = Layer(bench.SotaInputs(), rows, quantized_output=True)
    projection = layer.x.to(getattr(torch, projection_dtype))
    if projection_dtype == "float32":
        projection += torch.arange(5120, device="cuda").remainder(11) * (2. ** -19)
    history = layer.initial_history.clone()
    history_out = torch.empty_like(history)
    conv = torch.empty((rows, 10240), device="cuda", dtype=torch.float32)
    beta = torch.empty((rows, 48), device="cuda", dtype=torch.float32)
    gate = torch.empty_like(beta)
    done = torch.full((48,), bench.DIRTY, device="cuda", dtype=torch.int32)
    args = (history, layer.qkv, layer.weight, conv, projection, layer.wa, layer.wb,
            layer.dt, layer.decay, beta, gate)
    options = (*bench.CONV_OPTIONS, True, *bench.GATE_OPTIONS)
    _gdn_prep_fused_kernel[(128,)](
        *args, *options, ROWS=rows, num_warps=4, maxnreg=96, enable_fp_fusion=False)
    expected = tuple(t.clone() for t in (history, conv, beta, gate))
    history.copy_(layer.initial_history)
    compiled = _gdn_prep_fused_q8_kernel[(68,)](
        *args, done, *options, ROWS=rows, history_out=history_out,
        PREP_NUM_WARPS=4, CONV_HEADS_PER_CTA=4,
        num_warps=4, maxnreg=96, enable_fp_fusion=False)
    assert torch.equal(history, layer.initial_history)
    assert all(torch.equal(actual.contiguous().view(torch.uint8), reference.contiguous().view(torch.uint8))
               for actual, reference in zip((history_out, conv, beta, gate), expected, strict=True))
    assert done.count_nonzero().item() == 0
    audit = bench.audit(compiled)
    assert audit["spills"] == audit["local_instructions"] == audit["ttg_convert_layout"] == 0
    assert compiled.asm["ptx"].count("bar.sync") == 1
