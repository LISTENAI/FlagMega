# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for CoreX BI-V150 decode HC_down TN=8/BK=256 selection."""

from __future__ import annotations

import ast
import re
from dataclasses import fields, replace

import pytest

from flagmega import ir as fm
from flagmega import targets
from flagmega.artifacts import verify_artifact, write_artifact
from flagmega.codegen.triton.candidates.matmul import dense_matmul as dense_matmul_candidates
from flagmega.codegen.triton.catalogs.core import portable_triton_implementation_model
from flagmega.codegen.triton.implementation import implementation_catalog_for
from flagmega.codegen.triton.tir_package import describe_tir_package
from flagmega.errors import CodegenError
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.tir.kernels.kernel_definition import replace_kernel_callables, replace_kernel_dispatch
from flagmega.ir.types.dim_expr import DimVar
from flagmega.targets import IluvatarBiV150Target
from flagmega.targets.iluvatar.machine import IluvatarTargetConfig
from tests.compiler_host import compiler_for_target

_TN8_ID = "tir.dense_matmul.packed_k_major_gemv_tn8_bk256"
_TN64_ID = "tir.dense_matmul.packed_k_major_gemv_tn64_bk256"


def _g32_metadata(**overrides):
    metadata = {
        "model_type": "qwen4_moe",
        "numerical_contract": "qwen4-gguf-w4a16-g32",
        "imported_layer_indices": tuple(range(40)),
    }
    metadata.update(overrides)
    return metadata


def _packed_projection_module(
    *,
    tokens=1,
    k=8192,
    n=264,
    output_dtype="bfloat16",
    metadata=None,
):
    builder = fm.IRBuilder(
        dialect="high_level",
        stage="imported",
        metadata=_g32_metadata() if metadata is None else metadata,
    )
    lhs_type = fm.tensor_type("bfloat16", (tokens, k))
    weight_type = fm.tensor_type("bfloat16", (n, k))
    result_type = fm.tensor_type(output_dtype, (tokens, n))
    value = builder.var("value", lhs_type, id="value")
    weight = builder.weight("weight", weight_type, source="memory", key="weight", id="weight")
    attrs = {"transpose_a": False, "transpose_b": True}
    if output_dtype != "bfloat16":
        attrs["output_data_type"] = output_dtype
    projection = builder.call(
        "math.matmul",
        (value, weight),
        result_type,
        id="projection",
        attrs=attrs,
    )
    builder.function("main", (value,), (projection,))
    return builder.build(entry="main")


def _packed_matmul_dispatches(compiled):
    return [
        definition.dispatch
        for definition in compiled.kernel_definitions
        if definition.dispatch.semantic_op == "ftt.packed_matmul"
    ]


def _packed_matmul_tir_point(proposed):
    points = [
        point
        for point in proposed.selection_points
        if point.kind == "tir"
        and point.owner is not None
        and proposed.node_map[point.owner].op == "ftt.packed_matmul"
    ]
    assert len(points) == 1
    return points[0]


def test_iluvatar_catalog_registers_tn8_bk256_without_mutating_portable_or_other_targets():
    model = IluvatarBiV150Target().triton_implementation_model
    tn8 = model.implementation(_TN8_ID)
    tn64 = model.implementation(_TN64_ID)
    assert tn8 is not None
    assert tn64 is not None
    assert (tn8.family, tn8.variant) == ("dense_matmul", "packed_k_major_gemv")
    assert dict(tn8.parameters) == {"block_k": 256, "tile_n": 8}
    assert dict(tn8.contract) == dict(tn64.contract)
    assert tn8.requires == ()
    assert dict(tn8.facts) == dict(tn64.facts)
    prefs = model.preferences["dense_matmul"]
    assert _TN64_ID in prefs
    assert _TN8_ID in prefs
    assert prefs.index(_TN64_ID) < prefs.index(_TN8_ID)

    portable = portable_triton_implementation_model()
    assert portable.implementation(_TN8_ID) is None
    assert _TN8_ID not in portable.preferences.get("dense_matmul", ())

    for target_name in ("nvidia-sm90", "nvidia-sm120", "amd-gfx1100", "amd-gfx1201", "ascend-910"):
        other_model = implementation_catalog_for(targets.get_target(target_name))
        assert other_model.implementation(_TN8_ID) is None

    assert tuple(field.name for field in fields(IluvatarTargetConfig)) == (
        "qkv_pipeline_stages",
        "qkv_block_n",
        "enable_qkv_pipeline",
    )


def test_corex_single_owner_hc_down_decode_selects_tn8_bk256_33_ctas(tmp_path):
    target = IluvatarBiV150Target().with_placement(fm.Placement((1,), "x", "b"))
    module = _packed_projection_module(tokens=1, k=8192, n=264)

    proposed = compiler_for_target(target).compile(module, stop_after="propose-tir").module
    point = _packed_matmul_tir_point(proposed)
    assert point.owner == "projection.vectorized.compute"
    assert point.default_candidate == _TN8_ID
    candidate_ids = {candidate.id for candidate in point.candidates}
    assert {_TN8_ID, _TN64_ID} <= candidate_ids
    tn8_candidate = next(candidate for candidate in point.candidates if candidate.id == _TN8_ID)
    assert tn8_candidate.parameters["tile_n"] == 8
    assert tn8_candidate.parameters["block_k"] == 256
    assert tn8_candidate.parameters["task_mapping"] == TaskLaunchRecipe(33, 1, "ordinary").to_data()

    compiled = compiler_for_target(target).compile(module).module
    target.verify(compiled)

    dispatches = _packed_matmul_dispatches(compiled)
    assert len(dispatches) == 1
    dispatch = dispatches[0]
    assert dispatch.microkernel is not None
    assert dispatch.microkernel.implementation == _TN8_ID
    assert (dispatch.microkernel.family, dispatch.microkernel.variant) == ("dense_matmul", "packed_k_major_gemv")
    assert dispatch.microkernel.parameters["block_k"] == 256
    assert dispatch.microkernel.parameters["tile_n"] == 8
    assert dispatch.microkernel.parameters["packed_layout"] == "k_major_n8_k16"
    assert dispatch.resolved_parameters["task_mapping"] == TaskLaunchRecipe(33, 1, "ordinary").to_data()

    launches = describe_tir_package(compiled)["kernels"]
    assert len(launches) == 1
    launch = launches[0]
    assert launch["calls"] == ["projection.vectorized.compute"]
    assert launch["grid"] == [33, 1, 1]
    assert launch["num_warps"] == 4
    assert launch["program_kind"] == "ordinary"
    assert launch["requires_grid_wide_sync"] is False
    assert launch["launch_recipe"] == TaskLaunchRecipe(33, 1, "ordinary").to_data()

    artifact = write_artifact(compiled, tmp_path / "artifact", target="iluvatar-bi-v150", emit_source=True)
    verify_artifact(artifact)

    source = (artifact / "generated_kernels.py").read_text(encoding="utf-8")
    ast.parse(source)
    assert "tle." not in source
    assert "dense_pid = tl.program_id(0)" in source
    assert "dense_local_n_start = (dense_pid % 33) * 8" in source
    assert "dense_local_n_offsets = dense_local_n_start + tl.arange(0, 8)" in source
    assert re.search(r"dense_accumulator = tl\.zeros\(\s*\(8, 256\),\s*tl\.float32\s*\)", source)
    assert re.search(r"for dense_local_k_start in tl\.range\(\s*0,\s*8192,\s*256\s*\):", source)
    assert re.search(
        r"dense_accumulator \+= \(\s*dense_weight_value\.to\(tl\.float32\)"
        r" \* dense_source_value\[None, :\]\.to\(tl\.float32\)\s*\)\.to\(tl\.float32\)",
        source,
    )
    assert "dense_result = tl.sum(dense_accumulator, axis=1)" in source
    assert "dense_result.to(tl.bfloat16)" in source


def test_corex_hc_down_tn8_preserves_final_hc_prefill_other_shapes_and_placements(monkeypatch):
    single_1d = IluvatarBiV150Target().with_placement(fm.Placement((1,), "x", "b"))

    # Final HC (K=8192, N=256) preserves tn64_bk256 (4 exact CTAs).
    final_hc = compiler_for_target(single_1d).compile(_packed_projection_module(tokens=1, k=8192, n=256)).module
    assert [d.microkernel.implementation for d in _packed_matmul_dispatches(final_hc)] == [_TN64_ID]
    final_hc_launches = describe_tir_package(final_hc)["kernels"]
    assert len(final_hc_launches) == 1
    assert final_hc_launches[0]["grid"] == [4, 1, 1]
    assert final_hc_launches[0]["num_warps"] == 4

    # Other decode shape preserves tn64_bk256.
    other_decode = compiler_for_target(single_1d).compile(_packed_projection_module(tokens=1, k=2048, n=512)).module
    assert [d.microkernel.implementation for d in _packed_matmul_dispatches(other_decode)] == [_TN64_ID]
    assert describe_tir_package(other_decode)["kernels"][0]["grid"] == [8, 1, 1]

    # Prefill symbolic tokens [2, 2048] preserves tn64_bk256.
    prefill = _packed_projection_module(tokens=DimVar("tokens", 2, 2048), k=8192, n=264)
    compiled_prefill = compiler_for_target(single_1d).compile(prefill).module
    assert [d.microkernel.implementation for d in _packed_matmul_dispatches(compiled_prefill)] == [_TN64_ID]

    # Fixed batch M=2 preserves tn64_bk256.
    batch2 = compiler_for_target(single_1d).compile(_packed_projection_module(tokens=2, k=8192, n=264)).module
    assert [d.microkernel.implementation for d in _packed_matmul_dispatches(batch2)] == [_TN64_ID]

    # Multi-CTA (4, 4) never selects tn8_bk256.
    multi_cta = IluvatarBiV150Target()
    compiled_multi = compiler_for_target(multi_cta).compile(
        _packed_projection_module(tokens=1, k=8192, n=264),
    ).module
    multi_impls = [d.microkernel.implementation for d in _packed_matmul_dispatches(compiled_multi)]
    assert multi_impls
    assert _TN8_ID not in multi_impls

    # 2D single-CTA (1, 1) preserves tn64_bk256.
    single_2d = IluvatarBiV150Target().with_placement(fm.Placement((1, 1), "yx", "bb"))
    compiled_2d = compiler_for_target(single_2d).compile(
        _packed_projection_module(tokens=1, k=8192, n=264),
    ).module
    assert [d.microkernel.implementation for d in _packed_matmul_dispatches(compiled_2d)] == [_TN64_ID]

    # Non-40-layer module preserves tn64_bk256.
    two_layer = compiler_for_target(single_1d).compile(
        _packed_projection_module(
            tokens=1,
            k=8192,
            n=264,
            metadata=_g32_metadata(imported_layer_indices=(0, 1)),
        ),
    ).module
    assert [d.microkernel.implementation for d in _packed_matmul_dispatches(two_layer)] == [_TN64_ID]

    # Non-G32 contract preserves tn64_bk256.
    non_g32 = compiler_for_target(single_1d).compile(
        _packed_projection_module(
            tokens=1,
            k=8192,
            n=264,
            metadata={"model_type": "qwen4_moe", "imported_layer_indices": tuple(range(40))},
        ),
    ).module
    assert [d.microkernel.implementation for d in _packed_matmul_dispatches(non_g32)] == [_TN64_ID]

    # FP32 output dtype preserves tn64_bk256.
    fp32_out = compiler_for_target(single_1d).compile(
        _packed_projection_module(tokens=1, k=8192, n=264, output_dtype="float32"),
    ).module
    assert [d.microkernel.implementation for d in _packed_matmul_dispatches(fp32_out)] == [_TN64_ID]

    # Persistent kernel program kind preserves tn64_bk256 at propose-tir.
    persistent_proposed = compiler_for_target(single_1d).compile(
        _packed_projection_module(
            tokens=1,
            k=8192,
            n=264,
            metadata=_g32_metadata(kernel_program_kind="persistent"),
        ),
        stop_after="propose-tir",
    ).module
    persistent_point = _packed_matmul_tir_point(persistent_proposed)
    assert persistent_point.owner == "projection.vectorized.compute"
    assert persistent_point.default_candidate == _TN64_ID

    # Guarded code toggle disables TN8 cleanly back to 5-CTA tn64_bk256.
    monkeypatch.setattr(dense_matmul_candidates, "_COREX_HC_DOWN_DECODE_TN8", False)
    reverted = compiler_for_target(single_1d).compile(_packed_projection_module(tokens=1, k=8192, n=264)).module
    assert [d.microkernel.implementation for d in _packed_matmul_dispatches(reverted)] == [_TN64_ID]
    assert describe_tir_package(reverted)["kernels"][0]["grid"] == [5, 1, 1]


def test_corex_hc_down_tn8_fails_closed_on_invalid_toggle_and_tampered_abi(monkeypatch):
    single_1d = IluvatarBiV150Target().with_placement(fm.Placement((1,), "x", "b"))
    module = _packed_projection_module(tokens=1, k=8192, n=264)

    with monkeypatch.context() as scoped:
        scoped.setattr(dense_matmul_candidates, "_COREX_HC_DOWN_DECODE_TN8", 1)
        with pytest.raises(CodegenError, match="must be a bool"):
            compiler_for_target(single_1d).compile(module, stop_after="propose-tir")

    base_model = single_1d.triton_implementation_model
    tampered_impls = tuple(
        replace(impl, parameters={**impl.parameters, "compute_num_warps": 8})
        if impl.id == _TN8_ID
        else impl
        for impl in base_model.implementations
    )
    tampered_model = replace(base_model, implementations=tampered_impls)
    tampered_target = IluvatarBiV150Target(
        triton_implementation_model=tampered_model,
    ).with_placement(fm.Placement((1,), "x", "b"))
    with pytest.raises(CodegenError, match="33-CTA ordinary recipe"):
        compiler_for_target(tampered_target).compile(module, stop_after="propose-tir")

    compiled = compiler_for_target(single_1d).compile(module).module
    bad_recipe = TaskLaunchRecipe(5, 1, "ordinary").to_data()
    updated_callables = []
    for callable_fn in compiled.kernel_callable_map.values():
        dispatch = fm.kernel_dispatch_of(callable_fn)
        if dispatch is not None and dispatch.semantic_op == "ftt.packed_matmul":
            assert dispatch.microkernel is not None
            bad_microkernel = replace(
                dispatch.microkernel,
                parameters={
                    **dispatch.microkernel.parameters,
                    "task_mapping": bad_recipe,
                },
            )
            bad_dispatch = replace(dispatch, microkernel=bad_microkernel)
            updated_callables.append(replace_kernel_dispatch(callable_fn, bad_dispatch))
        else:
            updated_callables.append(callable_fn)
    bad_partition = tuple(
        {**request, "grid": (5, 1, 1), "launch_recipe": bad_recipe}
        if "launch_recipe" in request
        else dict(request)
        for request in compiled.metadata["kernel_program_partition"]
    )
    bad_metadata = {**compiled.metadata, "kernel_program_partition": bad_partition}
    if "programs" in compiled.metadata.get("codegen_package_plan", {}):
        bad_metadata["codegen_package_plan"] = {
            **compiled.metadata["codegen_package_plan"],
            "programs": bad_partition,
        }
    tampered_module = replace(
        replace_kernel_callables(compiled, updated_callables),
        metadata=bad_metadata,
    )
    with pytest.raises(CodegenError, match="matching tile geometry"):
        describe_tir_package(tampered_module)

    tampered_partition_only = replace(compiled, metadata=bad_metadata)
    with pytest.raises(CodegenError, match="selected callee ABI"):
        describe_tir_package(tampered_partition_only)
