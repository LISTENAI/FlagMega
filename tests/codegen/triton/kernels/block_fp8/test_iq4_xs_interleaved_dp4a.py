# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace

import pytest
import torch
import triton
import triton.language as tl

from flagmega import ir as fm
from flagmega.artifacts import write_artifact
from flagmega.codegen.triton import render_triton_package
from flagmega.runtime.backends.triton.kernels.nvidia.common.iq4_xs_dp4a import iq4_xs_dp4a_rows
from flagmega.compiler import Compiler
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.runtime import load
from flagmega.runtime.core.module import GeneratedTirCallGraphModule
from flagmega.selection import apply_plan, override_plan
from tests.codegen.triton.kernels.block_fp8.test_dequantized_runtime import _require_sm90
from tests.data.iq4 import LUT
from tests.passes.test_interleaved_projection_q8 import projection_graph, projection_inputs


@triton.jit
def _project_rows(value, weight, output, k: tl.constexpr, tile: tl.constexpr, warps: tl.constexpr,
                  alignment: tl.constexpr, schedule: tl.constexpr):
    iq4_xs_dp4a_rows(value, weight, output, k, tile, warps, alignment, False,
                     SIMT_K128_ORDER=True, SCHEDULE=schedule)


@pytest.mark.gpu
@pytest.mark.parametrize("k,tile,warps,alignment,schedule", (
    (256, 16, 4, 8, "v3"), (2048, 16, 4, 8, "v3"),
    (2048, 16, 16, 16, "coalesced128"), (2048, 16, 8, 1, "coalesced128"),
    (2048, 16, 8, 8, "coalesced128"), (2048, 16, 8, 4, "coalesced128"),
    (2048, 16, 8, 16, "pipelined_cs"), (2048, 16, 8, 1, "pipelined_cs"),
))
@pytest.mark.parametrize("power_of_two", (False, True))
def test_iq4_xs_dp4a_reduces_k32_and_folds_k128_in_order(k, tile, warps, alignment, schedule, power_of_two):
    _require_sm90()
    inputs = projection_inputs(k, 16)
    values = inputs["value"]
    if power_of_two:
        activations = (values.reshape(-1, 32) * 32).clamp(-127, 127).to(torch.int32)
        activations[:, 0] = 127
        # Power-of-two scales isolate the reduction from quantization rounding.
        activation_scale = torch.exp2((torch.arange(k // 32) % 21 - 12).float())
        values = (activations * activation_scale[:, None]).reshape(1, k)
    else:
        values[0, :32] = 0
        groups = values.reshape(-1, 32)
        maximum = groups.abs().amax(dim=-1)
        safe_max = torch.where(maximum > 0, maximum, 1.0)
        inverse = torch.full_like(maximum, 127.0) / safe_max
        activation_scale = torch.where(maximum > 0, torch.ones_like(inverse) / inverse, 0.0)
        normalized = groups * inverse[:, None]
        # FP64 preserves the distinction between a half-integer and its FP32 predecessor.
        activations = (normalized.sign() * (normalized.abs().double() + 0.5).floor()).to(torch.int32)
    weights = inputs["weight"].reshape(16, -1, 136)
    delta = weights[..., :2].contiguous().view(torch.float16).float()
    scale_high = weights[..., 2:4].contiguous().view(torch.int16).to(torch.int32)
    scales_low = weights[..., 4:8].repeat_interleave(2, dim=-1).to(torch.int32)
    group = torch.arange(8)
    scales = (((scales_low >> (4 * (group % 2))) & 15) | (((scale_high >> (2 * group)) & 3) << 4)) - 32
    packed = weights[..., 8:].reshape(16, -1, 8, 16)
    codes = torch.cat((packed & 15, packed >> 4), dim=-1).long()
    weight_codes = torch.from_numpy(LUT).to(torch.int32)[codes].reshape(16, -1, 32)
    dot = (weight_codes * activations).sum(dim=-1, dtype=torch.int32)
    partials = (delta * scales).reshape(16, -1) * (dot.float() * activation_scale)
    groups = partials.reshape(16, -1, 4)
    k128 = (groups[..., 0] + groups[..., 2]) + (groups[..., 1] + groups[..., 3])
    expected = torch.zeros(16)
    for chunk in k128.unbind(dim=1):
        expected += chunk

    output = torch.empty(tile, device="cuda")
    weight = inputs["weight"].cuda()
    if alignment < 16:
        storage = torch.empty(weight.numel() + alignment, dtype=weight.dtype, device="cuda")
        storage[alignment:].copy_(weight.flatten())
        weight = storage[alignment:].view_as(weight)
    _project_rows[(1,)](values.cuda(), weight, output, k, tile, warps, alignment, schedule,
                        num_warps=warps, maxnreg=64, enable_fp_fusion=False)
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


def _projection(family, heads, width):
    module = projection_graph(k=2048, heads=heads, width=width)
    if family == "interleaved_projection":
        return module
    builder = fm.IRBuilder(dialect="high_level", stage="imported", metadata={"tokens_per_call": 1})
    inputs = [builder.var(name, module.node_map[name].type, id=name)
              for name in ("value", "weight", "scale")]
    projection = module.node_map["projection"]
    result = builder.call(projection.op, inputs, projection.type, attrs=projection.attrs,
                          metadata=projection.metadata, id="projection")
    builder.function("main", inputs, [result])
    return builder.build(entry="main")


def _select(module, candidate, cap=None):
    compiler = Compiler()
    proposed = compiler.compile(module, stop_after="propose-tir").module
    choices = [("tir.projection", candidate)]
    if cap is not None:
        choices.append(("launch.projection", f"{candidate}.maxnreg-{cap}"))
    return compiler.compile(apply_plan(proposed, override_plan(proposed, choices))).module


def _candidate(family, tile, warps=4, schedule="v3", exact_div=True):
    if (warps, schedule, exact_div) != (4, "v3", True):
        division = "" if exact_div else "_fast_div"
        return f"tir.{family}.iq4_xs_dp4a_{schedule}_t{tile}w{warps}{division}"
    suffix = "" if (family, tile) in (("block_fp8", 4), ("interleaved_projection", 8)) else f"_row{tile}"
    return f"tir.{family}.iq4_xs_dp4a{suffix}"


@pytest.mark.parametrize("family", ("interleaved_projection", "block_fp8"))
@pytest.mark.parametrize("tile,warps,cap,schedule,exact_div", (
    (4, 4, 40, "v3", True), (8, 4, 48, "v3", True), (16, 4, 56, "v3", True),
    (32, 16, 40, "coalesced128", True), (16, 8, 48, "pipelined_cs", False),
    (32, 16, 64, "pipelined_cs", True),
))
def test_iq4_xs_rows_get_disjoint_tasks(tmp_path, family, tile, warps, cap, schedule, exact_div):
    final = _select(_projection(family, 16, 256), _candidate(family, tile, warps, schedule, exact_div), cap)
    package = render_triton_package(final, tmp_path)
    kernel, = package["kernels"]
    assert kernel["grid"] == [8192 // tile, 1, 1]
    assert kernel["num_warps"] == warps
    assert kernel["maxnreg"] == cap
    assert not kernel["requires_grid_wide_sync"]
    source = (tmp_path / package["source"]).read_text()
    assert "_flagmega_iq4_xs_dp4a_rows(" in source
    assert f'SCHEDULE="{schedule}"' in source
    assert f"EXACT_DIV={exact_div}" in source
    assert "kernel_slice" not in source


@pytest.mark.gpu
@pytest.mark.parametrize("family", ("interleaved_projection", "block_fp8"))
@pytest.mark.parametrize("tile,warps,cap,schedule", (
    (4, 4, 40, "v3"), (8, 4, 48, "v3"), (16, 4, 64, "v3"),
    (32, 16, 64, "pipelined_cs"),
))
def test_iq4_xs_rows_match_simt_and_evaluator(tmp_path, family, tile, warps, cap, schedule):
    _require_sm90()
    module = _projection(family, 2, 64)
    values = projection_inputs(2048, 256)
    values["value"][0, :32] = 0
    expected = TorchEvaluator(DictWeightResolver({})).run(module, values)

    def run(candidate, cap=None, unaligned=False):
        final = _select(module, candidate, cap)
        # The synthetic graph triggers the Qwen4 rewrite but has no model state.
        final = replace(final, metadata={k: v for k, v in final.metadata.items() if k != "qwen4_decode_abi"})
        path = write_artifact(final, tmp_path / candidate, target="nvidia-sm90", emit_executable=True)
        manifest = json.loads((path / "artifact.json").read_text())
        abi = manifest["abi"]
        entry = next(f for f in abi["functions"] if f["name"] == abi["entry"])
        device = {}
        for binding, value in zip(entry["parameters"], values.values(), strict=True):
            tensor = binding["type"].get("tensor", binding["type"])
            lanes = tuple(tensor["dtype"].get("lanes", ())) if isinstance(tensor["dtype"], dict) else ()
            shape = tuple(dim["value"] for dim in tensor["shape"]) + lanes
            device[binding["node"]] = value.cuda().reshape(shape)
        if unaligned:
            weight = device[entry["parameters"][1]["node"]]
            storage = torch.empty(weight.numel() + 1, dtype=weight.dtype, device=weight.device)
            unaligned_weight = storage[1:].view_as(weight)
            unaligned_weight.copy_(weight)
            device[entry["parameters"][1]["node"]] = unaligned_weight

        outputs = [torch.empty_like(result, device="cuda") for result in expected]
        runtime = load(path, device="cuda:0")
        try:
            result_iter = iter(outputs)
            args = tuple(next(result_iter) if spec["role"] == "result" else device[spec["value"]]
                         for spec in runtime.external_arguments)
            GeneratedTirCallGraphModule.prepare(runtime, *args)
            GeneratedTirCallGraphModule.run_into(runtime, *args)
            torch.cuda.synchronize()
            assert runtime.resource_report["spill_bytes"] == 0
            return [result.cpu() for result in outputs]
        finally:
            runtime.close()

    baseline = run(f"tir.{family}.simt")
    actual = run(_candidate(family, tile, warps, schedule), cap, unaligned=(tile == 4))
    for dp4a, simt, reference in zip(actual, baseline, expected, strict=True):
        torch.testing.assert_close(dp4a, reference, rtol=0, atol=1e-5)
        torch.testing.assert_close(dp4a, simt, rtol=0, atol=1e-5)
