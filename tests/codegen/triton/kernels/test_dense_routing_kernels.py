# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from contextlib import closing
from dataclasses import replace

import pytest

from flagmega import ir
from flagmega.artifacts import load_artifact, write_artifact
from flagmega.compiler import Compiler
from flagmega.runtime import load
from flagmega.selection import apply_plan, override_plan
from tests.codegen.triton.ttgir_checks import assert_no_layout_changes
from tests.devices import requires_nvidia_sm90
from tests.ir.ops.primitive_helpers import primitive_module


def _dispatch(module, family):
    kernel, = (dispatch for node in module.nodes
               if (dispatch := ir.kernel_dispatch_for_call(module, node)) is not None
               and dispatch.microkernel.family == family)
    return kernel


def _projection(rows, reduction):
    graph = primitive_module(
        ir.get_definition("math.matmul"),
        (ir.tensor_type("float32", (1, reduction)), ir.tensor_type("float32", (rows, reduction))),
        transpose_b=True,
        output_data_type="float32",
    )
    return replace(graph, stage="decomposed")


@pytest.mark.gpu
@pytest.mark.parametrize("outputs", [64, 256])
def test_sm120_warp_router_preserves_each_tokens_reduction_order(outputs):
    import torch
    import triton

    from flagmega.codegen.triton.microkernels.moe.platforms.nvidia.sm120.router_warp_fma import router_warp_fma

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    generator = torch.Generator(device="cuda").manual_seed(381)
    k = 2048
    x = torch.randn((16, k), device="cuda", generator=generator)
    weights = torch.randn((outputs, k), device="cuda", dtype=torch.bfloat16, generator=generator)
    out = torch.empty((16, outputs), device="cuda")
    split_width = outputs // 2
    parts = tuple(torch.empty((16, split_width), device="cuda") for _ in range(2))
    splits = ((0, split_width), (split_width, outputs))
    kernel = router_warp_fma[(outputs,)](
        x, weights, out, 16, outputs, k, 4, 512, 4, 4, False, num_warps=4,
    )
    assert not kernel.n_spills
    torch.testing.assert_close(out, (x.double() @ weights.double().T).float(), rtol=0, atol=5e-5)
    for tokens in (1, 2, 3, 4, 5, 6, 7, 8, 16):
        kernel = router_warp_fma[(outputs // 4 * triton.cdiv(tokens, 4),)](
            x, weights, None, tokens, outputs, k, 4, 512, 4, 4, True, parts, splits, num_warps=4, launch_pdl=True,
        )
        assert not kernel.n_spills
        actual = torch.cat(parts, dim=1)[:tokens]
        assert torch.equal(actual.view(torch.int32), out[:tokens].view(torch.int32))


def test_fp32_projection_selects_ordinary_split_n():
    module = Compiler().compile(_projection(23, 263)).module
    kernel = _dispatch(module, "dense_matmul")
    assert kernel.microkernel.variant == "split_n_gemv"
    assert kernel.parameters["vector_schedule"]["contract"]["kind"] == "scalar"
    program, = module.metadata["kernel_program_partition"]
    assert program["program_kind"] == "ordinary"
    assert program["launch_recipe"]["work_size"] == 23


@pytest.mark.parametrize("reduction,blocks", [(263, (256, 512)), (2048, (256, 512, 1024, 2048))])
def test_fp32_projection_offers_only_legal_split_n_tiles(reduction, blocks):
    module = Compiler().compile(_projection(256, reduction), stop_after="propose-tir").module
    candidates = [candidate for point in module.selection_points for candidate in point.candidates
                  if candidate.id.startswith("tir.dense_matmul.split_n_gemv_")]
    assert {candidate.parameters["block_k"] for candidate in candidates} == set(blocks)
    assert {candidate.parameters["compute_num_warps"] for candidate in candidates} == {1, 2, 4, 8}
    for candidate in candidates:
        warps = candidate.parameters["compute_num_warps"]
        if warps < 4:
            assert candidate.parameters["exact_num_warps"] == warps


def _routing(extent, *, bias=False, **attrs):
    class Graph(ir.Module):
        def forward(self):
            logits = self.input("logits", ir.tensor_type("float32", (1, extent)))
            correction = self.input("bias", ir.tensor_type("float32", (extent,))) if bias else ir.F.builtin.none()
            routing = ir.F.nn.staged_routing(logits, correction, **attrs)
            inputs = (logits, correction) if bias else (logits,)
            self.function("main", inputs, ir.F.tensors.get_items(routing, 0, 1))

    return Graph(dialect="high_level", stage="decomposed", entry="main").build()


@pytest.mark.parametrize("extent,tile", [(17, 128), (103, 128), (200, 256), (256, 256), (512, 512), (1024, 1024)])
def test_staged_routing_selects_complete_single_warp(extent, tile):
    module = Compiler().compile(_routing(extent, k=5)).module
    kernel = _dispatch(module, "staged_routing")
    assert kernel.microkernel.variant == "warp"
    assert kernel.parameters["elements_per_program"] == tile
    program, = module.metadata["kernel_program_partition"]
    assert program["num_warps"] == 1
    assert program["program_kind"] == "ordinary"


@pytest.mark.parametrize("platform,has_bias,reuse", (
    ("nvidia", False, True), ("nvidia", True, False), ("ascend", False, False),
))
def test_staged_routing_reuses_unbiased_score(platform, has_bias, reuse):
    from flagmega.codegen.triton.templates import TritonTemplateRegistry

    template = TritonTemplateRegistry().environment.get_template("kernels/moe/staged_routing/local.py.jinja")
    source = template.render(platform=platform, single_owner_cta_tasks=True, render_calls=[{
        "family": "staged_routing", "variant": "local", "symbol": "route", "signature": "source, bias, values, ids",
        "tile": 256, "capacity": 256, "rows": 8, "row_task": True,
        "k": 8, "selected_tile": 8, "scoring": "softmax", "arithmetic": "standard",
        "normalize": True, "scaling": "1.0", "has_bias": has_bias, "reuse_unbiased_score": True,
        "active": "True", "outer_active": "True", "source": "source", "source_offset": "_fm_offsets",
        "bias": "bias", "bias_offset": "_fm_offsets", "values_pointer": "values", "indices_pointer": "ids",
        "values_offset": "_fm_selected_offsets", "indices_offset": "_fm_selected_offsets",
        "values_active": "True", "indices_active": "True",
    }])
    assert ("_fm_score = tl.where(_fm_candidate_score" in source) is reuse
    assert ("_fm_score = tl.max" in source) is not reuse


def _runtime(tmp_path, graph, candidate=None):
    compiler = Compiler()
    if candidate:
        proposed = compiler.compile(graph, stop_after="propose-tir").module
        point, = (point for point in proposed.selection_points if any(c.id == candidate for c in point.candidates))
        graph = apply_plan(proposed, override_plan(proposed, [(point.id, candidate)]))
    module = compiler.compile(graph).module
    path = write_artifact(module, tmp_path / "artifact", target="nvidia-sm90", emit_executable=True)
    load_artifact(path)
    return load(path, device="cuda:0")


def _assert_single_warp_lowering(runtime):
    program, = runtime._prepared
    assert program.resource_report["num_warps"] == 1
    assert program.resource_report["shared_memory_bytes"] == 0
    assert program.resource_report["spill_bytes"] == 0
    assert_no_layout_changes(program.compiled_kernel.asm["ttgir"])
    assert "bar.sync" not in program.compiled_kernel.asm["ptx"]


@pytest.mark.gpu
@requires_nvidia_sm90
@pytest.mark.parametrize("rows,reduction,block", [(23, 263, 256), (256, 2048, 1024), (256, 2048, 2048)])
def test_fp32_projection_split_n_runtime(tmp_path, rows, reduction, block):
    torch = pytest.importorskip("torch")
    candidate = f"tir.dense_matmul.split_n_gemv_tn2_bk{block}_w1_ev"
    generator = torch.Generator(device="cuda").manual_seed(171)
    value = torch.randn((1, reduction), device="cuda", generator=generator)
    weight = torch.randn((rows, reduction), device="cuda", generator=generator) / reduction ** 0.5
    out = torch.empty((1, rows), device="cuda")
    with closing(_runtime(tmp_path, _projection(rows, reduction), candidate)) as runtime:
        runtime.prepare(value, weight, output=out)
        runtime.run_into(out, value, weight)
        _assert_single_warp_lowering(runtime)
        expected = (value.double() * weight.double()).sum(dim=-1)[None, :].float()
        torch.testing.assert_close(out, expected, rtol=0, atol=1e-5)


@pytest.mark.gpu
@requires_nvidia_sm90
@pytest.mark.parametrize("extent,k,scoring,bias,normalize,scaling,index_dtype", [
    (17, 5, "sigmoid", True, False, 2.5, "int32"),
    (128, 8, "softmax", False, True, 1.0, "int64"),
    (200, 8, "softmax", True, True, 2.5, "int32"),
    (256, 8, "softmax", False, False, 2.5, "int32"),
    (512, 7, "sigmoid", False, False, 1.0, "int64"),
    (1024, 32, "sigmoid", True, True, 1.0, "int64"),
    (1024, 32, "softmax", True, True, 2.5, "int32"),
    (128, 33, "sigmoid", False, True, 1.0, "int32"),
])
def test_staged_routing_warp_runtime(tmp_path, extent, k, scoring, bias, normalize, scaling, index_dtype):
    torch = pytest.importorskip("torch")
    graph = _routing(extent, bias=bias, k=k, scoring=scoring, normalize=normalize, scaling=scaling,
                     index_dtype=index_dtype)
    generator = torch.Generator(device="cuda").manual_seed(172)
    logits = torch.randn((1, extent), device="cuda", generator=generator)
    correction = torch.zeros(extent, device="cuda")
    inputs = (logits, correction) if bias else (logits,)
    values = torch.empty((1, k), device="cuda")
    indices = torch.empty((1, k), dtype=getattr(torch, index_dtype), device="cuda")
    with closing(_runtime(tmp_path, graph)) as runtime:
        arguments = (*inputs, values, indices)
        runtime.prepare(*arguments)
        if k <= 32:
            _assert_single_warp_lowering(runtime)
        # Ties cover both different lanes and different groups of the same lane.
        logits[:, 2::32] = 6.0
        logits[:, 3::32] = 6.0
        if bias:
            correction.fill_(-2.0)
            correction[-1] = 4.0
            correction[0] = -0.0
            correction[1] = 0.0
        for case in ("ties", "nan", "signed_zero"):
            if case == "nan":
                logits[0, 3] = float("nan")
                if bias:
                    correction[4] = float("nan")
            if case == "signed_zero":
                logits.fill_(-float("inf"))
                logits[0, :2] = torch.tensor([-0.0, 0.0], device="cuda")
                correction.zero_()
            runtime.run_into(*arguments)
            scores = torch.softmax(logits, dim=-1) if scoring == "softmax" else torch.sigmoid(logits)
            choice = scores + correction if bias else scores
            expected_indices = torch.argsort(choice, dim=-1, descending=True, stable=True)[:, :k]
            expected_values = scores.gather(-1, expected_indices)
            if normalize:
                expected_values = expected_values / expected_values.sum(dim=-1, keepdim=True)
            torch.testing.assert_close(indices, expected_indices.to(indices.dtype), rtol=0, atol=0)
            torch.testing.assert_close(values, expected_values * scaling, rtol=0, atol=1e-5, equal_nan=True)
