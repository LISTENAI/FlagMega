# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flagmega import ir as fm
from flagmega.ir.ops.nn.recurrent._gdn_state import GatedDeltaNetStateConfig, create_gdn_state
from flagmega.ir.ops.nn.recurrent.gdn_recurrent_core import gated_delta_net_recurrent_core
from tests.codegen.triton.ttgir_checks import assert_no_layout_changes
from tests.gdn.recurrent_helpers import recurrent_module

CONFIG = GatedDeltaNetStateConfig(1, 16, 32, 128, 128, 4, 2048, activation_dtype=fm.DType.FLOAT32)
ATTRS = dict(num_key_heads=16, num_value_heads=32, key_head_dim=128, value_head_dim=128,
             qk_norm_mode="add", qk_norm_epsilon=1e-6, epsilon=9.999999974752427e-7,
             round_beta=False, round_normalized_qk=False, round_core=False,
             gate_math_mode="accurate", norm_math_mode="accurate", value_head_order="tiled",
             output_gate="sigmoid", b_weight_encoding="IQ4_XS", a_weight_encoding="IQ4_XS",
             packed_projection_q8_1=True)
SPECS = {
    "qkv": ("float32", (1, 8192)), "z": ("float32", (1, 4096)),
    "projection_input": ("float32", (1, 2048)), "b_weight": ("uint8", (32, 1088)),
    "a_weight": ("uint8", (32, 1088)), "a_log": ("float32", (32,)),
    "dt_bias": ("float32", (32,)), "norm_weight": ("float32", (128,)),
}


def test_qwen4_one_owner_distribution():
    from dataclasses import replace

    from flagmega.ir.execution_mesh import node_execution_mesh
    from flagmega.stages import _prepare_distribution
    from flagmega.targets import NvidiaSm90Target

    types = {"state": CONFIG.ref_type, **{name: fm.tensor_type(*spec) for name, spec in SPECS.items()}}
    imported = recurrent_module(types, ATTRS)
    imported = replace(imported, metadata={**imported.metadata, "qwen4_decode_abi": 1, "tokens_per_call": 1})
    prepared = _prepare_distribution(imported, NvidiaSm90Target())
    mesh = node_execution_mesh(prepared.node_map["recurrent"])
    assert mesh is not None
    assert mesh.shape == (1,)
    assert mesh.axes == ("b",)


def packed_weight(generator, device):
    # Each block starts with one finite FP16 scale, followed by 134
    # arbitrary bytes that exercise both multiplier fields and all nibbles.
    blocks = torch.randint(256, (32, 8, 136), dtype=torch.uint8, device=device, generator=generator)
    scale = torch.rand((32, 8), device=device, generator=generator).mul(0.00005).half()
    blocks[:, :, :2] = scale.view(torch.uint8).reshape(32, 8, 2)
    return blocks.view(32, 1088)


def gpu_case(seed):
    device = "cuda"
    generator = torch.Generator(device=device).manual_seed(seed)
    inputs = {
        name: (packed_weight(generator, device) if dtype == "uint8" else
               torch.randn(shape, device=device, generator=generator))
        for name, (dtype, shape) in SPECS.items()
    }
    inputs["qkv"][:, :4096] *= [1.0, 0.001, 0.1][seed % 3]
    oracle = create_gdn_state(CONFIG, device=device, activation_dtype=torch.float32)
    oracle.recurrent.normal_(generator=generator).mul_(0.1)
    return inputs, oracle



@pytest.mark.gpu
@pytest.mark.parametrize(("tasks", "warps", "maxnreg"), [(32, 8, None), (128, 4, 64)])
def test_sm90_direct_recurrence(tasks, warps, maxnreg):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Requires an SM90 GPU")

    from flagmega.codegen.triton.kernels.recurrent.gdn_recurrent.whole_head_sm90_direct import (
        direct32, direct128,
    )

    split = tasks == 128
    recurrent = direct128 if split else direct32
    result = torch.empty((1, 4096), device="cuda")
    arrival = torch.zeros((32,), device="cuda", dtype=torch.int32)
    workspaces = (torch.empty_like(result), torch.empty((32, 4), device="cuda"), arrival) if split else ()
    options = dict(num_warps=warps, maxnreg=maxnreg, enable_fp_fusion=False)
    for seed in (41, 42, 43):
        inputs, oracle = gpu_case(seed)
        state = oracle.recurrent.clone()
        observations = []
        for _ in range(30):
            kernel = recurrent[(tasks,)](*inputs.values(), state, result, *workspaces,
                                         ATTRS["qk_norm_epsilon"], ATTRS["epsilon"], **options)
            expected, _ = gated_delta_net_recurrent_core(state=oracle, **inputs, attrs=ATTRS, torch=torch)
            observations.append((result.clone(), expected, state.clone(), oracle.recurrent.clone(), arrival.clone()))
        errors = [max((actual - expected).abs().max().item(), (updated - reference).abs().max().item())
                  for actual, expected, updated, reference, _ in observations]
        print(f"grid={tasks}, seed={seed}, max_abs_error={max(errors):.9g}")
        for actual, expected, updated, reference, counts in observations:
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
            torch.testing.assert_close(updated, reference, atol=1e-5, rtol=0)
            torch.testing.assert_close(counts, torch.zeros_like(counts))

    assert_ptx(kernel, split)


def assert_ptx(kernel, split):
    import re

    ptx = kernel.asm["ptx"]
    assert not re.search(r"mbarrier|setmaxnreg|cp\.async|(?:ld|st)\.local", ptx)
    assert len(re.findall(r"\bbar\.sync", ptx)) <= (6 if split else 4)
    assert not kernel.n_spills
    assert not kernel.metadata.ptxas_spill_load_bytes
    assert not kernel.metadata.ptxas_spill_store_bytes
    assert kernel.metadata.shared <= (256 if split else 128)
    if not split:
        assert not re.search(r"\batom\.", ptx)


@pytest.mark.gpu
@pytest.mark.parametrize(("tasks", "warps"), [(128, 4), (256, 2), (256, 4), (512, 1), (512, 2), (512, 4), (1024, 1)])
def test_sm90_direct_v3(tasks, warps):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Requires an SM90 GPU")

    from flagmega.codegen.triton.kernels.recurrent.gdn_recurrent.whole_head_sm90_direct import direct_v3
    result = torch.empty((1, 4096), device="cuda")
    arrival = torch.zeros((32,), device="cuda", dtype=torch.int32)
    workspaces = torch.empty_like(result), torch.empty((32, tasks // 32 * warps), device="cuda"), arrival
    for seed in (41, 42, 43):
        inputs, oracle = gpu_case(seed)
        state = oracle.recurrent.clone()
        for _ in range(30):
            kernel = direct_v3[(tasks,)](
                *inputs.values(), state, result, *workspaces,
                ATTRS["qk_norm_epsilon"], ATTRS["epsilon"], tasks, warps,
                num_warps=warps, enable_fp_fusion=False,
            )
            expected, _ = gated_delta_net_recurrent_core(state=oracle, **inputs, attrs=ATTRS, torch=torch)
            torch.testing.assert_close(result, expected, atol=1e-5, rtol=0)
            torch.testing.assert_close(state, oracle.recurrent, atol=1e-5, rtol=0)
            torch.testing.assert_close(arrival, torch.zeros_like(arrival))

    assert_ptx(kernel, True)
    ptx = kernel.asm["ptx"]
    assert ptx.count("fence.acq_rel.gpu") == 2
    assert ptx.count("bar.sync") == (1 if warps > 1 else 0)
    assert "st.global.v4.b32" in ptx
    assert kernel.metadata.shared == 0


@pytest.mark.parametrize("version,prep_grid,grid,warps,maxnreg", [(4, 96, 1024, 1, 40), (5, 96, 512, 4, 32)])
def test_sm90_phased_implementation(version, prep_grid, grid, warps, maxnreg):
    from dataclasses import replace

    from flagmega.codegen.triton.tir_package import describe_tir_package, prepare_tir_package, render_tir_package
    from flagmega.compiler import Compiler
    from flagmega.selection import override_plan
    from flagmega.options import CompileOptions
    from flagmega.targets.nvidia.ops.recurrent.gdn import SM90_PHASED_V4, SM90_PHASED_V5

    implementation = SM90_PHASED_V4 if version == 4 else SM90_PHASED_V5

    types = {"state": CONFIG.ref_type, **{name: fm.tensor_type(*spec) for name, spec in SPECS.items()}}
    imported = recurrent_module(types, ATTRS)
    imported = replace(imported, metadata={**imported.metadata, "qwen4_decode_abi": 1, "tokens_per_call": 1})
    compiler = Compiler(CompileOptions(
        target="nvidia-sm90", codegen_backend="triton", placement=fm.Placement((1,), "b", "b"),
    ))
    proposal = compiler.compile(imported, stop_after="propose-tir").module
    plan = override_plan(proposal, (
        ("tir.recurrent", implementation.id),
        ("launch.recurrent", f"{implementation.id}.maxnreg-{maxnreg}"),
    ))
    selected = compiler.run_stage(proposal, "lower-tir", plan=plan).module
    module = compiler.compile(selected).module
    descriptor = describe_tir_package(module)

    assert descriptor["kernel_program_schema"] == "flagmega.kernel-programs/v6-structured"
    program, = descriptor["program_execution"]["functions"][0]["steps"]
    symbol = program["symbol"]
    assert program["kind"] == "program"
    assert [k["entry_symbol"] for k in descriptor["kernels"]] == [f"{symbol}_prep", symbol, f"{symbol}_norm"]
    prep, core, norm = descriptor["kernels"]
    assert [k["grid"] for k in (prep, core, norm)] == [[prep_grid, 1, 1], [grid, 1, 1], [32, 1, 1]]
    assert [k["num_warps"] for k in (prep, core, norm)] == [4, warps, 1]
    assert [k.get("maxnreg") for k in (prep, core, norm)] == [None, maxnreg, None]
    assert all(not k["requires_grid_wide_sync"] for k in descriptor["kernels"])
    assert prep["argument_bindings"] == core["argument_bindings"] == norm["argument_bindings"]
    buffers = fm.verify_buffer_plan(module)
    for name, shape in (("core_scratch", (32, 128)), ("qk_norm_scratch", (32, 128)), ("gate_scratch", (2, 32))):
        binding = buffers.resolve_kernel_workspace("recurrent", name)
        assert tuple(binding.shape) == shape and binding.alignment >= 128 and binding.offset % 128 == 0
    if version == 5:
        from flagmega.codegen.triton.renderer import RENDERER_VERSION

        prepared = prepare_tir_package(descriptor, RENDERER_VERSION)
        prep_program, = [p for p in prepared["programs"] if p["symbol"] == f"{symbol}_prep"]
        core_program, = [p for p in prepared["programs"] if p["symbol"] == symbol]
        norm_program, = [p for p in prepared["programs"] if p["symbol"] == f"{symbol}_norm"]
        prep_source = render_tir_package({**prepared, "programs": [prep_program]}, RENDERER_VERSION)
        source = render_tir_package({**prepared, "programs": [core_program]}, RENDERER_VERSION)
        norm_source = render_tir_package({**prepared, "programs": [norm_program]}, RENDERER_VERSION)
        assert "whole_head_sm90_prep_v5(" in prep_source
        assert "whole_head_sm90_prep_v4(" not in prep_source
        assert "_fm_state_ptr, _fm_previous = whole_head_sm90_state_load_v5(" in source
        assert "whole_head_sm90_core_v5(" in source
        assert "whole_head_sm90_prep_v5(" not in source
        assert "'.L2::256B'" in source or '".L2::256B"' in source
        assert "'.cs'" in source or '".cs"' in source
        assert "whole_head_sm90_norm_v5(" in norm_source
        assert "whole_head_sm90_norm_v4(" not in norm_source
        assert '".cs", ".cs"' in norm_source


@pytest.mark.gpu
def test_sm90_phased_v4_recurrence():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Requires an SM90 GPU")

    from flagmega.codegen.triton.kernels.recurrent.gdn_recurrent.whole_head_sm90_phased import (
        core_v4, norm_v4, prep_v4,
    )
    import re

    options = dict(enable_fp_fusion=False)
    qk = torch.empty((32, 128), device="cuda")
    gates = torch.empty((2, 32), device="cuda")
    core = torch.empty_like(qk)
    result = torch.empty((1, 4096), device="cuda")
    for seed in (41, 42, 43):
        inputs, oracle = gpu_case(seed)
        state = oracle.recurrent.clone()
        qkv, z, projection, b, a, a_log, bias, norm = inputs.values()
        for _ in range(30):
            prep_v4[(96,)](qkv, projection, b, a, a_log, bias, qk, gates,
                           ATTRS["qk_norm_epsilon"], 96, 4, num_warps=4, **options)
            recur = core_v4[(1024,)](qkv, qk, gates, state, core, 1024, 1, "evict_last", num_warps=1, **options)
            epilogue = norm_v4[(32,)](core, z, norm, result, ATTRS["epsilon"], 32, 1,
                                      num_warps=1, **options)
            expected, _ = gated_delta_net_recurrent_core(state=oracle, **inputs, attrs=ATTRS, torch=torch)
            torch.testing.assert_close(result, expected, atol=1e-5, rtol=0)
            torch.testing.assert_close(state, oracle.recurrent, atol=1e-5, rtol=0)

    for kernel in (recur, epilogue):
        assert not kernel.n_spills
        assert not kernel.metadata.ptxas_spill_load_bytes
        assert not kernel.metadata.ptxas_spill_store_bytes
        assert not kernel.metadata.shared
        assert not re.search(r"\b(?:bar|atom|fence|membar|mbarrier)\.|(?:ld|st)\.local", kernel.asm["ptx"])
    assert "ld.global.v4.b32" in epilogue.asm["ptx"]
    assert "st.global.v4.b32" in epilogue.asm["ptx"]


@pytest.mark.gpu
def test_sm90_phased_v4_prep_matches_device_helpers(tmp_path):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Requires an SM90 GPU")

    import importlib.util
    from itertools import product

    from flagmega.codegen.triton.kernels.recurrent.gdn_recurrent.whole_head_sm90_phased import prep_v4
    from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry

    source = TritonTemplateRegistry().render_kernel(
        KernelTemplateSpec("gdn_recurrent", "persistent", "nvidia", "sm90"),
        {"recurrent_value_tile": 8, "head_block": 128, "query_scale_repr": "0.125"},
    ).source
    path = tmp_path / "phase_prep_reference.py"
    path.write_text(
        "import triton\nimport triton.language as tl\nfrom triton.language.extra.cuda import libdevice\n"
        + source
        + """
@triton.jit
def prep_reference(qkv, projection, b, a, a_log, bias, qk, gates, EPS: tl.constexpr):
    head = tl.program_id(0)
    idx = head * 128 + tl.arange(0, 128)
    raw = tl.load(qkv + idx)
    normalized = tl.div_rn(raw, tl.sqrt(tl.sum(raw * raw, 0) + EPS))
    tl.store(qk + idx, normalized * tl.where(head < 16, 128.0 ** -0.5, 1.0))
    bp = _flagmega_dense_rows(projection, b, head, True, 2048, 128, ENCODING="IQ4_XS", Q8_1=True)
    ap = _flagmega_dense_rows(projection, a, head, True, 2048, 128, ENCODING="IQ4_XS", Q8_1=True)
    beta, decay = _flagmega_gdn_head_gates(bp, ap, head, True, a_log, bias, False, GATE_MATH_MODE="accurate")
    tl.store(gates + head, beta)
    tl.store(gates + 32 + head, decay)
"""
    )
    spec = importlib.util.spec_from_file_location("phase_prep_reference", path)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    inputs, _ = gpu_case(42)
    qkv, _, projection, b, a, a_log, bias, _ = inputs.values()
    qk = torch.empty((32, 128), device="cuda")
    gates = torch.empty((2, 32), device="cuda")
    expected_qk, expected_gates = torch.empty_like(qk), torch.empty_like(gates)
    reference.prep_reference[(32,)](
        qkv, projection, b, a, a_log, bias, expected_qk, expected_gates,
        ATTRS["qk_norm_epsilon"], num_warps=4, enable_fp_fusion=False,
    )
    for grid, warps in product((32, 64, 96), (1, 2, 4)):
        qk.fill_(float("nan"))
        gates.fill_(float("nan"))
        prep_v4[(grid,)](qkv, projection, b, a, a_log, bias, qk, gates,
                         ATTRS["qk_norm_epsilon"], grid, warps, num_warps=warps, enable_fp_fusion=False)
        assert (qk - expected_qk).abs().max().item() < 1e-6
        assert (gates - expected_gates).abs().max().item() < 1e-6


@pytest.mark.gpu
@pytest.mark.parametrize(("grid", "warps"), [(32, 2), (32, 4), (64, 2), (64, 4), (64, 8), (96, 4)])
def test_sm90_phased_v5_prep(grid, warps):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Requires an SM90 GPU")

    from flagmega.codegen.triton.kernels.recurrent.gdn_recurrent.whole_head_sm90_phased import (
        core_v4, norm_v4, prep_v4, prep_v5,
    )

    qk, expected_qk = torch.empty((2, 32, 128), device="cuda").unbind()
    gates, expected_gates = torch.empty((2, 2, 32), device="cuda").unbind()
    core = torch.empty_like(qk)
    result = torch.empty((1, 4096), device="cuda")
    options = dict(enable_fp_fusion=False)

    for seed in (41, 42, 43):
        inputs, oracle = gpu_case(seed)
        # Exercise the packed weight ABI's minimum alignment and verify that
        # scalar-aligned activation views also retain their existing support.
        for name, offset in (("b_weight", 4 if seed == 43 else 0), ("a_weight", 4 if seed >= 42 else 0),
                             ("qkv", seed == 43), ("projection_input", seed == 43)):
            data = inputs[name]
            padded = torch.empty(data.numel() + offset, dtype=data.dtype, device=data.device)
            inputs[name] = padded[offset:].view_as(data).copy_(data)
        inputs["projection_input"].view(-1)[:32].zero_()
        qkv, z, projection, b, a, a_log, bias, norm = inputs.values()
        state = oracle.recurrent.clone()
        errors = torch.empty((30, 4), device="cuda")
        for step in range(30):
            args = (qkv, projection, b, a, a_log, bias)
            prep_v4[(96,)](*args, expected_qk, expected_gates,
                           ATTRS["qk_norm_epsilon"], 96, 4, num_warps=4, **options)
            compiled = prep_v5[(grid,)](*args, qk, gates, ATTRS["qk_norm_epsilon"],
                                       grid, warps, num_warps=warps, **options)
            core_v4[(1024,)](qkv, qk, gates, state, core, 1024, 1, num_warps=1, **options)
            norm_v4[(32,)](core, z, norm, result, ATTRS["epsilon"], 32, 1, num_warps=1, **options)
            expected, _ = gated_delta_net_recurrent_core(state=oracle, **inputs, attrs=ATTRS, torch=torch)
            for i, (actual, reference) in enumerate(
                    ((qk, expected_qk), (gates, expected_gates), (result, expected), (state, oracle.recurrent))):
                errors[step, i] = (actual - reference).abs().max()
        maxima = errors.amax(0).tolist()
        print(f"prep grid={grid}, warps={warps}, seed={seed}, max_abs_errors={maxima}")
        assert maxima[0] == 0.0
        assert all(error <= 1e-5 for error in maxima)
        assert compiled.n_regs <= 64
        assert not compiled.n_spills
        assert not compiled.metadata.ptxas_spill_load_bytes
        assert not compiled.metadata.ptxas_spill_store_bytes
        assert_no_layout_changes(compiled.asm["ttgir"])
        assert "dp4a.s32.s32" in compiled.asm["ptx"]
        assert "ld.global.nc.v2.u32" in compiled.asm["ptx"]
        assert "ld.shared.v4.u32" in compiled.asm["ptx"]
        assert "st.shared.v2.u32" in compiled.asm["ptx"]


@pytest.mark.gpu
@pytest.mark.parametrize(("grid", "warps"), [(512, 4), (1024, 2), (256, 8), (1024, 4), (512, 8), (256, 4)])
def test_sm90_phased_v5_core_vectors_through_indirect_workspace(grid, warps):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Requires an SM90 GPU")

    from flagmega.codegen.triton.kernels.recurrent.gdn_recurrent.whole_head_sm90_phased import (
        core_v4, core_v5, prep_v4,
    )

    inputs, oracle = gpu_case(41)
    qkv, _, projection, b, a, a_log, bias, _ = inputs.values()
    state, expected_state = oracle.recurrent.clone(), oracle.recurrent.clone()
    qk = torch.empty((32, 128), device="cuda")
    gates = torch.empty((2, 32), device="cuda")
    core = torch.empty_like(qk)
    expected_core = torch.empty_like(core)
    frame_offset = 128
    workspace = torch.empty(frame_offset + 8192 + 4096 + 64 + 4096, device="cuda")
    values, normalized, gate_values, output = workspace[frame_offset:].split((8192, 4096, 64, 4096))
    offsets = torch.tensor([0, frame_offset * 4], dtype=torch.int64, device="cuda")
    options = dict(enable_fp_fusion=False)
    for _ in range(30):
        prep_v4[(96,)](qkv, projection, b, a, a_log, bias, qk, gates,
                       ATTRS["qk_norm_epsilon"], 96, 4, num_warps=4, **options)
        values.copy_(qkv.view(-1))
        normalized.copy_(qk.view(-1))
        gate_values.copy_(gates.view(-1))
        core_v4[(1024,)](qkv, qk, gates, expected_state, expected_core, 1024, 1,
                        num_warps=1, **options)
        compiled = core_v5[(grid,)](state, 0, workspace, offsets, 1, grid, warps,
                                    ".L2::128B", "", num_warps=warps, maxnreg=48, **options)
        core.copy_(output.view_as(core))
        torch.testing.assert_close(state, expected_state, atol=0, rtol=0)
        torch.testing.assert_close(core, expected_core, atol=0, rtol=0)
    ptx = compiled.asm["ptx"]
    assert ptx.index("ld.global.L2::128B.v4.f32") < ptx.index("ld.global.b64")
    assert "st.global.v4.f32" in ptx
    assert ptx.count("ld.global.nc.v4.f32") == 2
    assert "ld.global.b32" not in ptx
    assert not compiled.n_spills
    assert not compiled.metadata.ptxas_spill_load_bytes
    assert not compiled.metadata.ptxas_spill_store_bytes
    assert_no_layout_changes(compiled.asm["ttgir"])


@pytest.mark.gpu
@pytest.mark.parametrize("core_modifier", [".nc", "", ".cs"])
@pytest.mark.parametrize("z_modifier", [".nc", "", ".cs"])
def test_sm90_phased_v5_norm(core_modifier, z_modifier):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Requires an SM90 GPU")

    from flagmega.codegen.triton.kernels.recurrent.gdn_recurrent.whole_head_sm90_phased import norm_v4, norm_v5

    generator = torch.Generator(device="cuda").manual_seed(41)
    core = torch.randn((32, 128), generator=generator, device="cuda")
    z = torch.randn(core.shape, generator=generator, device="cuda")
    z[0] = torch.linspace(-100, 100, 128, device="cuda")
    weight = torch.randn((128,), generator=generator, device="cuda")
    expected, result = torch.empty_like(core), torch.empty_like(core)
    args = (ATTRS["epsilon"], 32, 1)
    options = dict(num_warps=1, enable_fp_fusion=False)
    norm_v4[(32,)](core, z, weight, expected, *args, **options)
    compiled = norm_v5[(32,)](core, z, weight, result, *args, core_modifier, z_modifier, **options)
    torch.testing.assert_close(result, expected, atol=1e-6, rtol=0)
    ptx = compiled.asm["ptx"]
    assert "ld.global.nc.v4.f32" in ptx
    assert "st.global.v4.f32" in ptx
    assert "ex2.approx.ftz.f32" in ptx
    assert not compiled.n_spills
    assert not compiled.metadata.ptxas_spill_load_bytes
    assert not compiled.metadata.ptxas_spill_store_bytes
    assert_no_layout_changes(compiled.asm["ttgir"])
