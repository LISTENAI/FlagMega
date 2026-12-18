# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ordinary launches and numerical eligibility under the built-in policy."""

from dataclasses import replace

import pytest

from flagmega import ir
from flagmega.codegen.triton import render_triton_package
from flagmega.compiler import Compiler
from flagmega.selection import apply_plan, override_plan
from flagmega.options import CompileOptions
from tests.codegen.triton.kernels.block_fp8.test_hc_epilogue_fusion import _hc_graph
from tests.codegen.triton.kernels.block_fp8.test_iq4_xs_dp4a import _projection as gated_projection
from tests.codegen.triton.kernels.gdn_recurrent.test_whole_head_sm90 import ATTRS, CONFIG, SPECS
from tests.codegen.triton.kernels.gdn_recurrent.recurrent_helpers import recurrent_module
from tests.codegen.triton.kernels.block_fp8.test_q6_k_dp4a_q8 import projection
from tests.compiler.test_routed_bank_down import _module as routed_down
from tests.passes.test_execution_domain_generalization import _projection as row_projection


def _with_argmax(module):
    result = module.node_map["projection"]
    definition = ir.get_definition("nn.greedy_sample")
    sample = definition.prepare((result,), {})
    token = ir.Node("next_token", "nn.greedy_sample", (result.id,),
                    sample.result_type, sample.effect, sample.attrs)
    function = replace(module.functions[0], outputs=(result.id, token.id))
    return replace(module, nodes=(*module.nodes, token), functions=(function,))


def test_sm90_out_of_the_box_selects_dp4a_whole_head_and_tuned_launch(tmp_path):
    compiler = Compiler()
    source = _with_argmax(projection(k=2048, n=248320))
    source = replace(source, nodes=tuple(
        replace(node, metadata={}) if node.id == "projection" else node for node in source.nodes
    ))
    result = compiler.compile(source).module
    assert result.selection_map["tir.projection"].candidate_id == "tir.block_fp8.q6_k_dp4a_q8"
    assert result.selection_map["launch.projection"].candidate_id == "tir.block_fp8.q6_k_dp4a_q8.warps-2-maxnreg-64"
    assert result.selection_map["tir.next_token"].candidate_id == "tir.greedy_sample.local_argmax"
    kernels = render_triton_package(result, tmp_path)["kernels"]
    assert all(kernel["program_kind"] == "ordinary" and not kernel["requires_grid_wide_sync"] for kernel in kernels)
    assert len([kernel for kernel in kernels if kernel["calls"] == ["next_token"]]) == 2

    qkvz = compiler.compile(row_projection(12288, 2048, encoding="Q5_K"), stop_after="propose-tir").module
    assert qkvz.selection_map["tir.projection"].candidate_id == "tir.block_fp8.q5_k_dp4a_v4_t32w16"
    assert qkvz.selection_map["launch.projection"].candidate_id.endswith(".maxnreg-40")


def test_sm90_whole_head_and_hc_epilogues_need_no_overrides(tmp_path):
    types = {"state": CONFIG.ref_type, **{name: ir.tensor_type(*spec) for name, spec in SPECS.items()}}
    source = replace(recurrent_module(types, ATTRS), metadata={"qwen4_decode_abi": 1, "tokens_per_call": 1})
    compiler = Compiler(CompileOptions(placement=ir.Placement((1,), "b", "b"), codegen_backend="triton"))
    recurrent = compiler.compile(source).module
    candidate = "tir.gdn_recurrent.head_cta_sm90_phased_v5"
    assert recurrent.selection_map["tir.recurrent"].candidate_id == candidate
    assert recurrent.selection_map["launch.recurrent"].candidate_id == f"{candidate}.maxnreg-32"
    kernels = render_triton_package(recurrent, tmp_path / "recurrent")["kernels"]
    assert len(kernels) == 3
    assert all(kernel["program_kind"] == "ordinary" and not kernel["requires_grid_wide_sync"] for kernel in kernels)

    compiler = Compiler()
    attention = compiler.compile(gated_projection(4096), stop_after="propose-tir").module
    assert (attention.selection_map["tir.projection"].candidate_id
            == "tir.gated_block_fp8.iq4_xs_int8_dp4a_t16w16_rni")
    hc = compiler.compile(_hc_graph("IQ4_XS", True)).module
    for name in ("reduce_streams", "expand_streams"):
        dispatch = ir.kernel_dispatch_for_call(hc, hc.node_map[name])
        assert dispatch.microkernel.parameters["iq4_schedule"] == "fp32_simt"
        assert dispatch.microkernel.parameters["hc_epilogue_fusion"]
    kernels = render_triton_package(hc, tmp_path / "hc")["kernels"]
    assert all(not kernel["requires_grid_wide_sync"] for kernel in kernels)
    assert sum(len(kernel["calls"]) > 1 for kernel in kernels) >= 2


@pytest.mark.parametrize("encoding,safe,explicit", [
    ("Q5_K", "dp4a_q5_k_v4", "dp4a_q5_k"),
    ("IQ4_XS", "simt_iq4_xs_v4", "dp4a_iq4_xs_v4.tile-n-4.warps-16.pre-load.cache-cs"),
])
def test_routed_bank_down_numerical_safety_guard(encoding, safe, explicit):
    compiler = Compiler()
    proposed = compiler.compile(routed_down(encoding, False), stop_after="propose-tir").module
    point = next(point for point in proposed.selection_points if point.id == "tir.acc7")
    assert point.default_candidate.startswith(f"tir.routed_bank_down.{safe}.")
    alternative = f"tir.routed_bank_down.{explicit}"
    assert alternative in {candidate.id for candidate in point.candidates}
    edited = apply_plan(proposed, override_plan(proposed, ((point.id, alternative),)))
    lowered = compiler.compile(edited, stop_after="lower-tir").module
    dispatch = ir.kernel_dispatch_for_call(lowered, lowered.node_map["acc7"])
    assert dispatch.microkernel.implementation == alternative


def test_launch_geometry_default_is_applied_during_lowering():
    result = Compiler().compile(projection(k=2048, n=248320), stop_after="lower-tir").module
    point = next(point for point in result.selection_points if point.id == "launch.projection")
    assert point.default_candidate != "default"
    assert result.selection_map[point.id].candidate_id == point.default_candidate
    assert result.node_map["projection"].metadata["kernel_num_warps"] == 2
    assert result.node_map["projection"].metadata["kernel_maxnreg"] == 64


@pytest.mark.parametrize("encoding", ["IQ4_XS", "Q5_K", "Q6_K"])
def test_scalar_projection_fallback_remains_an_explicit_override(tmp_path, encoding):
    compiler = Compiler()
    source = (projection(k=512, n=32) if encoding == "Q6_K" else
              row_projection(32, 512, encoding=encoding, metadata={"execution_mesh": (1,)}))
    proposed = compiler.compile(source,
                                stop_after="propose-tir").module
    edited = apply_plan(proposed, override_plan(proposed, (("tir.projection", "tir.block_fp8.simt"),)))
    final = compiler.compile(edited).module
    assert final.selection_map["tir.projection"].candidate_id == "tir.block_fp8.simt"
    kernel, = render_triton_package(final, tmp_path)["kernels"]
    assert kernel["grid"] == ([4, 1, 1] if encoding == "Q6_K" else [1, 1, 1])
    assert not kernel["requires_grid_wide_sync"]
