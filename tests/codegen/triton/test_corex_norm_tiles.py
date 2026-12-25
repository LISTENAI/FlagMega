# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Focused CPU tests for CoreX ordinary NormStats and NormApply tiles."""

from __future__ import annotations

import ast
import copy
import re
from textwrap import dedent

import pytest

from flagmega.abi.package.runtime_binding import describe_function_runtime_binding
from flagmega.codegen.triton.candidates.core import TritonCandidateContext
from flagmega.codegen.triton.candidates.norm.normalization import (
    GatedNormApplyCandidateProvider,
    NormApplyCandidateProvider,
    NormStatsCandidateProvider,
)
from flagmega.codegen.triton.layout.single_owner import (
    COREX_OWNER,
    corex_norm_apply_recipe,
    corex_norm_stats_recipe,
)
from flagmega.codegen.triton.lowering import _apply_corex_task_launch
from flagmega.codegen.triton.renderer import render_triton_package
from flagmega.codegen.triton.renderers.norm.norm import _gated_norm_apply_call, _norm_apply_call, _norm_stats_call
from flagmega.compiler import Compiler
from flagmega.errors import CodegenError, IRVerificationError
from flagmega.ir import (
    SBP,
    Dimension,
    DimVar,
    DistributedType,
    DType,
    ExecutionMesh,
    IRBuilder,
    Placement,
    TaskLaunchRecipe,
    VectorType,
    tensor_type,
    verify_buffer_plan,
)
from flagmega.options import CompileOptions
from flagmega.targets import IluvatarBiV150Target, NvidiaSm90Target

_G32_METADATA = {
    "numerical_contract": "qwen4-gguf-w4a16-g32",
    "imported_layer_indices": list(range(40)),
}


def _dist(tensor, placement=COREX_OWNER, *, policies=None, partial=None):
    return DistributedType(
        tensor,
        tuple(SBP.broadcast() for _ in range(tensor.rank)) if policies is None else policies,
        placement,
        partial,
    )


def _read_launches(output_dir):
    source = (output_dir / "generated_kernels.py").read_text()
    line = next(line for line in source.splitlines() if line.startswith("FLAGMEGA_KERNEL_PROGRAMS = "))
    return ast.literal_eval(line.split(" = ", 1)[1]), source


def _find_family_launch(launches, source, family):
    builds = re.split(r"^def _flagmega_build_(\w+)\(\):\n", source, flags=re.M)
    bodies = dict(zip(builds[1::2], builds[2::2], strict=True))
    pattern = re.compile(
        rf"^(?P<indent> +)# tir\.call (?P<node>\S+) -> {re.escape(family)}/local \([^\n]+\)\n"
        r"(?:(?P=indent)if (?P<guard>[^\n]+):\n(?P=indent)    |(?P=indent))(?P<callee>_flagmega_\w+)\(",
        flags=re.M,
    )
    for launch in launches:
        entry = launch["entry_symbol"]
        namespace = bodies[entry]
        entry_source = namespace.split(f"    def {entry}(", 1)[1]
        marker = pattern.search(entry_source)
        if marker is None:
            continue
        guard = marker.group("guard")
        assert guard in (None, "(shard_coord0 == 0)")
        node = marker.group("node")
        callee = marker.group("callee")
        body = re.split(
            r"\n    (?=@|def |#|return )",
            namespace.split(f"    def {callee}(", 1)[1],
            maxsplit=1,
        )[0]
        statements = ast.parse(dedent(f"    def {callee}({body}")).body[0].body
        return launch, node, body, statements
    raise AssertionError(f"No {family}/local call found in rendered launches.")


def _build_norm_module(
    rows,
    *,
    outer_dims=(4,),
    inner=2048,
    input_dtype=DType.BFLOAT16,
    output_dtype=None,
    use_mean=False,
    include_mul=False,
    gated=False,
    metadata=_G32_METADATA,
):
    builder = IRBuilder(dialect="core", stage="imported", metadata=dict(metadata))
    value_shape = (rows, *outer_dims, inner)
    value_type = tensor_type(input_dtype, value_shape)
    param_dtype = input_dtype.elem_type if isinstance(input_dtype, VectorType) else input_dtype
    param_type = tensor_type(input_dtype if isinstance(input_dtype, VectorType) else param_dtype, (inner,))
    bias_type = tensor_type(input_dtype if isinstance(input_dtype, VectorType) else param_dtype, (1,))
    axis = len(value_shape) - 1
    stats_shape = (2 if use_mean else 1, rows, *outer_dims, 1)
    stats_type = tensor_type(DType.FLOAT32, stats_shape)

    x = builder.var("x", value_type, id="x")
    params = [x]
    source = x
    if include_mul:
        y = builder.var("y", value_type, id="y")
        params.append(y)
        source = builder.call("math.mul", (x, y), value_type, id="pre_mul")
    scale = builder.var("scale", param_type, id="scale")
    bias = builder.var("bias", bias_type, id="bias")
    params.extend((scale, bias))
    stats = builder.call(
        "nn.norm_stats",
        (source,),
        stats_type,
        id="stats",
        attrs={"axis": axis, "use_mean": use_mean},
    )
    apply_out_dtype = input_dtype
    if output_dtype is not None:
        apply_out_dtype = (
            VectorType(output_dtype, input_dtype.lanes)
            if isinstance(input_dtype, VectorType)
            else output_dtype
        )
    apply_type = tensor_type(apply_out_dtype, value_shape)
    if gated:
        gate = builder.var("gate", value_type, id="gate")
        params.append(gate)
        out = builder.call(
            "nn.gated_norm_apply",
            (source, stats, scale, bias, gate),
            apply_type,
            id="apply",
            attrs={
                "axis": axis,
                "epsilon": 1e-6,
                "use_mean": use_mean,
                "activation": "sigmoid",
                "round_before_scale": False,
                **({"output_dtype": output_dtype.value} if output_dtype is not None else {}),
            },
        )
    else:
        out = builder.call(
            "nn.norm_apply",
            (source, stats, scale, bias),
            apply_type,
            id="apply",
            attrs={
                "axis": axis,
                "epsilon": 1e-6,
                "use_mean": use_mean,
                "round_before_scale": False,
                **({"output_dtype": output_dtype.value} if output_dtype is not None else {}),
            },
        )
    builder.function("main", params, (out,))
    return builder.build(entry="main")


def test_corex_norm_stats_recipe_positive_and_negative():
    tokens = DimVar("tokens", 2, 2048)

    # Prefill _grouped_norm (tokens, 4, 2048) -> work = tokens * 4.
    src = _dist(tensor_type(DType.BFLOAT16, (tokens, 4, 2048)))
    dst = _dist(tensor_type(DType.FLOAT32, (1, tokens, 4, 1)))
    assert corex_norm_stats_recipe(src, dst, 2) == TaskLaunchRecipe(tokens * 4, 1, "ordinary")

    # Decode _grouped_norm (1, 4, 2048) -> work = 4.
    src_dec = _dist(tensor_type(DType.BFLOAT16, (1, 4, 2048)))
    dst_dec = _dist(tensor_type(DType.FLOAT32, (1, 1, 4, 1)))
    assert corex_norm_stats_recipe(src_dec, dst_dec, 2) == TaskLaunchRecipe(4, 1, "ordinary")

    # LayerNorm use_mean=True + VectorType input (tokens, 16, 32) of BF16x8.
    vec_src = _dist(tensor_type(VectorType(DType.BFLOAT16, (8,)), (tokens, 16, 32)))
    vec_dst = _dist(tensor_type(DType.FLOAT32, (2, tokens, 16, 1)))
    assert corex_norm_stats_recipe(vec_src, vec_dst, 2) == TaskLaunchRecipe(tokens * 16, 1, "ordinary")

    # Negative: single decode row upper == 1.
    single_src = _dist(tensor_type(DType.BFLOAT16, (1, 2048)))
    single_dst = _dist(tensor_type(DType.FLOAT32, (1, 1, 1)))
    assert corex_norm_stats_recipe(single_src, single_dst, 1) is None

    # Negative: axis == 0, non-int axis, out-of-range axis.
    assert corex_norm_stats_recipe(src, dst, 0) is None
    assert corex_norm_stats_recipe(src, dst, True) is None
    assert corex_norm_stats_recipe(src, dst, 3) is None

    # Negative: non-single-owner placement, partial, plain TensorType, bad token bounds.
    two_cta = Placement((2,), "x", "b")
    assert corex_norm_stats_recipe(_dist(src.tensor, two_cta), _dist(dst.tensor, two_cta), 2) is None
    assert corex_norm_stats_recipe(src, _dist(dst.tensor, partial=SBP.partial((0,))), 2) is None
    assert corex_norm_stats_recipe(src.tensor, dst.tensor, 2) is None
    bad_tokens = DimVar("tokens", 1, 4096)
    assert corex_norm_stats_recipe(
        _dist(tensor_type(DType.BFLOAT16, (bad_tokens, 4, 2048))),
        _dist(tensor_type(DType.FLOAT32, (1, bad_tokens, 4, 1))),
        2,
    ) is None


def test_corex_norm_apply_recipe_positive_and_negative():
    tokens = DimVar("tokens", 2, 2048)

    # Prefill _grouped_norm BF16 -> FP32.
    inp = _dist(tensor_type(DType.BFLOAT16, (tokens, 4, 2048)))
    stats = _dist(tensor_type(DType.FLOAT32, (1, tokens, 4, 1)))
    scale = _dist(tensor_type(DType.BFLOAT16, (2048,)))
    bias = _dist(tensor_type(DType.BFLOAT16, (1,)))
    res = _dist(tensor_type(DType.FLOAT32, (tokens, 4, 2048)))
    assert corex_norm_apply_recipe(inp, stats, scale, bias, res, 1024) == TaskLaunchRecipe(
        tokens * 8192, 1024, "ordinary",
    )

    # Decode _grouped_norm BF16 -> FP32 (8192 > 1024 -> 8 CTAs).
    inp_dec = _dist(tensor_type(DType.BFLOAT16, (1, 4, 2048)))
    stats_dec = _dist(tensor_type(DType.FLOAT32, (1, 1, 4, 1)))
    res_dec = _dist(tensor_type(DType.FLOAT32, (1, 4, 2048)))
    assert corex_norm_apply_recipe(inp_dec, stats_dec, scale, bias, res_dec, 1024) == TaskLaunchRecipe(
        8192, 1024, "ordinary",
    )

    # VectorType q_norm (tokens, 16, 32) of BF16x8 -> work = tokens * 4096.
    vec_t = _dist(tensor_type(VectorType(DType.BFLOAT16, (8,)), (tokens, 16, 32)))
    vec_stats = _dist(tensor_type(DType.FLOAT32, (1, tokens, 16, 1)))
    vec_scale = _dist(tensor_type(VectorType(DType.BFLOAT16, (8,)), (32,)))
    vec_bias = _dist(tensor_type(VectorType(DType.BFLOAT16, (8,)), (1,)))
    assert corex_norm_apply_recipe(vec_t, vec_stats, vec_scale, vec_bias, vec_t, 1024) == TaskLaunchRecipe(
        tokens * 4096, 1024, "ordinary",
    )

    # Negative: small decode k_norm (1, 2, 256) -> 512 <= 1024 stays untiled.
    small_inp = _dist(tensor_type(DType.BFLOAT16, (1, 2, 256)))
    small_stats = _dist(tensor_type(DType.FLOAT32, (1, 1, 2, 1)))
    small_scale = _dist(tensor_type(DType.BFLOAT16, (256,)))
    assert corex_norm_apply_recipe(small_inp, small_stats, small_scale, bias, small_inp, 1024) is None

    # Negative: non-power-of-two / non-positive / bool tile.
    assert corex_norm_apply_recipe(inp, stats, scale, bias, res, 1000) is None
    assert corex_norm_apply_recipe(inp, stats, scale, bias, res, 0) is None
    assert corex_norm_apply_recipe(inp, stats, scale, bias, res, True) is None

    # Negative: any operand failing corex_complete_view.
    two_cta = Placement((2,), "x", "b")
    for idx in range(5):
        args = [inp, stats, scale, bias, res]
        args[idx] = _dist(args[idx].tensor, two_cta)
        assert corex_norm_apply_recipe(*args, 1024) is None

    # Negative: rank < 2.
    rank1 = _dist(tensor_type(DType.BFLOAT16, (1,)))
    assert corex_norm_apply_recipe(rank1, stats_dec, scale, bias, rank1, 1024) is None


def test_candidate_provider_gating_and_lowering_checks():
    tokens = DimVar("tokens", 2, 2048)
    target = IluvatarBiV150Target().with_placement(COREX_OWNER)
    nvidia = NvidiaSm90Target()

    def build_dist_module(metadata, *, mesh_meta=None, kind_meta=None, gated=False):
        meta = {}
        if mesh_meta is not None:
            meta["execution_mesh"] = mesh_meta
        if kind_meta is not None:
            meta["kernel_program_kind"] = kind_meta
        builder = IRBuilder(dialect="distributed", stage="auto_distributed", metadata=dict(metadata))
        v_t = _dist(tensor_type(DType.BFLOAT16, (tokens, 4, 2048)))
        s_t = _dist(tensor_type(DType.FLOAT32, (1, tokens, 4, 1)))
        sc_t = _dist(tensor_type(DType.BFLOAT16, (2048,)))
        b_t = _dist(tensor_type(DType.BFLOAT16, (1,)))
        r_t = _dist(tensor_type(DType.FLOAT32, (tokens, 4, 2048)))
        x = builder.var("x", v_t, id="x")
        sc = builder.var("sc", sc_t, id="sc")
        b = builder.var("b", b_t, id="b")
        st = builder.call("nn.norm_stats", (x,), s_t, id="st", attrs={"axis": 2, "use_mean": False}, metadata=meta)
        if gated:
            g = builder.var("g", v_t, id="g")
            out = builder.call(
                "nn.gated_norm_apply",
                (x, st, sc, b, g),
                r_t,
                id="ap",
                attrs={"axis": 2, "epsilon": 1e-6, "use_mean": False, "activation": "sigmoid",
                       "round_before_scale": False, "output_dtype": "float32"},
                metadata=meta,
            )
            builder.function("main", (x, sc, b, g), (out,))
        else:
            out = builder.call(
                "nn.norm_apply",
                (x, st, sc, b),
                r_t,
                id="ap",
                attrs={"axis": 2, "epsilon": 1e-6, "use_mean": False, "round_before_scale": False,
                       "output_dtype": "float32"},
                metadata=meta,
            )
            builder.function("main", (x, sc, b), (out,))
        return builder.build(entry="main")

    def make_ctx(module, active_target):
        return TritonCandidateContext(
            module=module,
            target=active_target,
            projection_norm_matches={},
            projection_logits_matches={},
            norm_consumer_matches={},
            reusable_node_ids=frozenset(),
            cooperative_grid=False,
            implementation_model=active_target.implementation_catalog(),
            codegen_backend="triton",
        )

    # Positive on CoreX G32 40-layer single-CTA diagnostic.
    mod = build_dist_module(_G32_METADATA)
    ctx = make_ctx(mod, target)
    stats_prop = NormStatsCandidateProvider().propose(mod.node_map["st"], ctx)
    apply_prop = NormApplyCandidateProvider().propose(mod.node_map["ap"], ctx)
    assert stats_prop is not None and apply_prop is not None
    assert stats_prop.candidates[0].parameters["corex_norm_stats_tiles"] is True
    assert TaskLaunchRecipe.from_data(
        stats_prop.candidates[0].parameters["task_mapping"]
    ) == TaskLaunchRecipe(tokens * 4, 1, "ordinary")
    assert apply_prop.candidates[0].parameters["corex_norm_apply_tiles"] is True
    assert "vector_schedule" in apply_prop.candidates[0].parameters
    assert TaskLaunchRecipe.from_data(
        apply_prop.candidates[0].parameters["task_mapping"]
    ) == TaskLaunchRecipe(tokens * 8192, 1024, "ordinary")

    # Negative: non-G32 contract, non-40 layers, nvidia target, persistent kind, dynamic mesh, gated_norm_apply.
    for bad_mod, active_target in (
        (build_dist_module({"numerical_contract": "other", "imported_layer_indices": list(range(40))}), target),
        (build_dist_module({"numerical_contract": "qwen4-gguf-w4a16-g32", "imported_layer_indices": [0, 1]}), target),
        (build_dist_module(_G32_METADATA), nvidia),
        (build_dist_module(_G32_METADATA, kind_meta="persistent"), target),
        (build_dist_module(_G32_METADATA, mesh_meta=ExecutionMesh.dynamic().to_data()), target),
    ):
        bad_ctx = make_ctx(bad_mod, active_target)
        s_p = NormStatsCandidateProvider().propose(bad_mod.node_map["st"], bad_ctx)
        a_p = NormApplyCandidateProvider().propose(bad_mod.node_map["ap"], bad_ctx)
        assert s_p is not None and "corex_norm_stats_tiles" not in s_p.candidates[0].parameters
        assert "task_mapping" not in s_p.candidates[0].parameters
        assert a_p is not None and "corex_norm_apply_tiles" not in a_p.candidates[0].parameters
        assert "task_mapping" not in a_p.candidates[0].parameters

    gated_mod = build_dist_module(_G32_METADATA, gated=True)
    gated_prop = GatedNormApplyCandidateProvider().propose(gated_mod.node_map["ap"], make_ctx(gated_mod, target))
    assert gated_prop is not None
    assert "corex_norm_apply_tiles" not in gated_prop.candidates[0].parameters
    assert "task_mapping" not in gated_prop.candidates[0].parameters

    # Lowering gate: positive and negative checks on _apply_corex_task_launch.
    placement_data = COREX_OWNER.to_data()
    for node_id, flag, recipe in (
        ("st", "corex_norm_stats_tiles", TaskLaunchRecipe(tokens * 4, 1, "ordinary").to_data()),
        ("ap", "corex_norm_apply_tiles", TaskLaunchRecipe(tokens * 8192, 1024, "ordinary").to_data()),
    ):
        launch_meta = {}
        _apply_corex_task_launch(
            mod, mod.node_map[node_id], target, placement_data, {flag: True, "task_mapping": recipe}, launch_meta,
        )
        assert launch_meta == {
            "execution_mesh": ExecutionMesh.dynamic().to_data(),
            "kernel_program_kind": "ordinary",
        }
        with pytest.raises(IRVerificationError, match="CoreX output tiles require an ordinary task launch"):
            _apply_corex_task_launch(mod, mod.node_map[node_id], target, placement_data, {flag: True}, {})
        with pytest.raises(IRVerificationError, match="CoreX output tiles require an ordinary task launch"):
            _apply_corex_task_launch(
                mod, mod.node_map[node_id], nvidia, placement_data, {flag: True, "task_mapping": recipe}, {},
            )


@pytest.mark.parametrize(
    ("rows", "outer_dims", "inner", "output_dtype", "use_mean", "expect_stats_tiled", "expect_apply_tiled"),
    [
        (DimVar("tokens", 2, 2048), (4,), 2048, DType.FLOAT32, False, True, True),
        (1, (4,), 2048, DType.FLOAT32, False, True, True),
        (DimVar("tokens", 2, 2048), (16,), 256, None, False, True, True),
        (1, (2,), 256, None, False, True, False),
        (DimVar("tokens", 2, 2048), (4,), 128, None, True, True, True),
    ],
)
def test_compile_and_render_corex_norm_tiles(
    rows, outer_dims, inner, output_dtype, use_mean, expect_stats_tiled, expect_apply_tiled, tmp_path,
):
    module = _build_norm_module(
        rows,
        outer_dims=outer_dims,
        inner=inner,
        output_dtype=output_dtype,
        use_mean=use_mean,
        include_mul=output_dtype is None,
    )
    compiled = Compiler(CompileOptions(target="iluvatar-bi-v150", placement=COREX_OWNER)).compile(module).module
    verify_buffer_plan(compiled)
    render_triton_package(compiled, tmp_path)
    launches, source = _read_launches(tmp_path)

    assert "tle.distributed_barrier" not in source
    assert all(launch["program_kind"] == "ordinary" and launch["requires_grid_wide_sync"] is False
               for launch in launches)

    stats_launch, _, stats_body, stats_stmts = _find_family_launch(launches, source, "norm_stats")
    apply_launch, _, apply_body, apply_stmts = _find_family_launch(launches, source, "norm_apply")

    outer_factor = 1
    for extent in outer_dims:
        outer_factor *= extent
    is_dynamic = isinstance(rows, Dimension) and not rows.is_fixed
    upper_rows = rows.maximum if is_dynamic else int(rows)

    if expect_stats_tiled:
        assert ast.unparse(stats_stmts[3]) == "norm_outer_index = tl.program_id(0)"
        assert "for norm_outer_index" not in stats_body
        assert stats_body.count("tl.range(") == 1
        assert stats_launch["grid"] == [upper_rows * outer_factor, 1, 1]
        recipe = TaskLaunchRecipe.from_data(stats_launch["launch_recipe"])
        assert recipe.tile_size == 1
        if is_dynamic:
            assert f"def _flagmega_grid_{stats_launch['symbol']}(" in source
            assert recipe.resolve(sm_count=1, runtime_dims={"tokens": 7}) == (7 * outer_factor, 1, 1)
    else:
        assert "for norm_outer_index in tl.range(" in stats_body
        assert "launch_recipe" not in stats_launch

    if expect_apply_tiled:
        assert ast.unparse(apply_stmts[3]) == "norm_apply_start = tl.program_id(0) * 1024"
        assert "tl.range(" not in apply_body
        width = outer_factor * inner
        expected_upper_ctas = (upper_rows * width + 1023) // 1024
        assert apply_launch["grid"] == [expected_upper_ctas, 1, 1]
        recipe = TaskLaunchRecipe.from_data(apply_launch["launch_recipe"])
        assert recipe.tile_size == 1024
        if is_dynamic:
            assert f"def _flagmega_grid_{apply_launch['symbol']}(" in source
            assert recipe.resolve(sm_count=1, runtime_dims={"tokens": 7}) == ((7 * width + 1023) // 1024, 1, 1)
    else:
        assert "for norm_apply_start in tl.range(" in apply_body
        assert "launch_recipe" not in apply_launch
        assert apply_launch["grid"] == [1, 1, 1]


def test_renderer_admission_and_aliasing_safety():
    tokens = DimVar("tokens", 2, 2048)
    module = _build_norm_module(tokens, outer_dims=(16,), inner=256, output_dtype=None, include_mul=True)
    compiled = Compiler(CompileOptions(target="iluvatar-bi-v150", placement=COREX_OWNER)).compile(module).module
    binding = describe_function_runtime_binding(compiled, function_name="main")
    calls = {call["family"]: call for call in binding["call_abi"]["kernel_calls"]}

    # NormStats admission parity and negative checks.
    stats_raw = {**calls["norm_stats"], "platform": "iluvatar"}
    stats_params = dict(stats_raw["parameters"])
    stats_recipe = stats_params.pop("task_mapping")
    stats_params.pop("corex_norm_stats_tiles")
    stats_tiled = _norm_stats_call(stats_raw)
    assert stats_tiled.pop("corex_norm_stats_tiles") is True
    assert stats_tiled.pop("requires_task_launch") is True
    assert stats_tiled.pop("task_launch_recipe") == stats_recipe
    assert _norm_stats_call({**stats_raw, "parameters": stats_params}) == stats_tiled

    for bad_stats in (
        {**stats_raw, "platform": "nvidia"},
        {**stats_raw, "parameters": {**stats_raw["parameters"], "reduction_layout": "contiguous_8"}},
        {**stats_raw, "parameters": {**stats_raw["parameters"], "reduction_algorithm": "fma_1024"}},
        {**stats_raw, "parameters": {**stats_params, "corex_norm_stats_tiles": True}},
        {**stats_raw, "parameters": {**stats_params, "task_mapping": stats_recipe}},
        {**stats_raw, "parameters": {
            **stats_raw["parameters"], "task_mapping": {**stats_recipe, "tile_size": 2},
        }},
        {**stats_raw, "parameters": {
            **stats_raw["parameters"], "task_mapping": {**stats_recipe, "program_kind": "persistent"},
        }},
    ):
        with pytest.raises(CodegenError, match="CoreX norm_stats tiles require a complete ordinary task mapping"):
            _norm_stats_call(bad_stats)

    bad_stats_pool = copy.deepcopy(stats_raw)
    bad_stats_pool["outputs"][0]["buffers"][0]["abi"]["pool_scope_stride_bytes"] = 256
    with pytest.raises(CodegenError, match="CoreX norm_stats tiles require a complete ordinary task mapping"):
        _norm_stats_call(bad_stats_pool)

    bad_stats_owner = copy.deepcopy(stats_raw)
    bad_stats_owner["inputs"][0]["buffers"][0]["abi"]["owner_count"] = 2
    with pytest.raises(CodegenError, match="CoreX norm_stats tiles require a complete ordinary task mapping"):
        _norm_stats_call(bad_stats_owner)

    bad_stats_alias = copy.deepcopy(stats_raw)
    bad_stats_alias["outputs"][0]["buffers"][0]["abi"]["physical_buffer"] = (
        bad_stats_alias["inputs"][0]["buffers"][0]["abi"]["physical_buffer"]
    )
    with pytest.raises(CodegenError, match="CoreX norm_stats tiles require a complete ordinary task mapping"):
        _norm_stats_call(bad_stats_alias)

    # NormApply admission parity, exact in-place alias admission, and negative checks.
    apply_raw = {**calls["norm_apply"], "platform": "iluvatar"}
    apply_params = dict(apply_raw["parameters"])
    apply_recipe = apply_params.pop("task_mapping")
    apply_params.pop("corex_norm_apply_tiles")
    apply_tiled = _norm_apply_call(apply_raw)
    assert apply_tiled.pop("corex_norm_apply_tiles") is True
    assert apply_tiled.pop("requires_task_launch") is True
    assert apply_tiled.pop("task_launch_recipe") == apply_recipe
    assert _norm_apply_call({**apply_raw, "parameters": apply_params}) == apply_tiled

    # Exact in-place alias (same physical_buffer, same pointer, same offset) must succeed.
    exact_inplace = copy.deepcopy(apply_raw)
    exact_inplace["outputs"][0]["buffers"][0] = copy.deepcopy(exact_inplace["inputs"][0]["buffers"][0])
    inplace_result = _norm_apply_call(exact_inplace)
    assert inplace_result["corex_norm_apply_tiles"] is True
    assert inplace_result["source_offset"] == inplace_result["result_offset"]

    # Shifted in-place alias (same physical_buffer, different pool_byte_offset or strides) must fail.
    shifted_ptr = copy.deepcopy(exact_inplace)
    shifted_ptr["outputs"][0]["buffers"][0]["abi"]["pool_byte_offset"] = (
        int(shifted_ptr["outputs"][0]["buffers"][0]["abi"]["pool_byte_offset"]) + 64
    )
    with pytest.raises(CodegenError, match="CoreX norm_apply tiles require a complete ordinary task mapping"):
        _norm_apply_call(shifted_ptr)

    shifted_strides = copy.deepcopy(exact_inplace)
    orig_strides = list(shifted_strides["inputs"][0]["buffers"][0]["abi"]["scalar_storage_strides"])
    orig_strides[0] = orig_strides[0] * 2
    shifted_strides["inputs"][0]["buffers"][0]["abi"]["scalar_storage_strides"] = orig_strides
    with pytest.raises(CodegenError, match="CoreX norm_apply tiles require a complete ordinary task mapping"):
        _norm_apply_call(shifted_strides)

    # Result aliasing stats, scale, or bias must fail.
    for input_idx in (1, 2, 3):
        aliased_readonly = copy.deepcopy(apply_raw)
        aliased_readonly["outputs"][0]["buffers"][0]["abi"]["physical_buffer"] = (
            aliased_readonly["inputs"][input_idx]["buffers"][0]["abi"]["physical_buffer"]
        )
        with pytest.raises(CodegenError, match="CoreX norm_apply tiles require a complete ordinary task mapping"):
            _norm_apply_call(aliased_readonly)

    # Other negative checks: platform, missing recipe/flag, recipe tamper, pool stride, owner_count.
    for bad_apply in (
        {**apply_raw, "platform": "nvidia"},
        {**apply_raw, "parameters": {**apply_params, "corex_norm_apply_tiles": True}},
        {**apply_raw, "parameters": {**apply_params, "task_mapping": apply_recipe}},
        {**apply_raw, "parameters": {
            **apply_raw["parameters"], "task_mapping": {**apply_recipe, "tile_size": 512},
        }},
        {**apply_raw, "parameters": {
            **apply_raw["parameters"], "task_mapping": {**apply_recipe, "program_kind": "persistent"},
        }},
    ):
        with pytest.raises(CodegenError, match="CoreX norm_apply tiles require a complete ordinary task mapping"):
            _norm_apply_call(bad_apply)

    for side, idx in (("inputs", 0), ("inputs", 1), ("inputs", 2), ("inputs", 3), ("outputs", 0)):
        bad_pool = copy.deepcopy(apply_raw)
        bad_pool[side][idx]["buffers"][0]["abi"]["pool_scope_stride_bytes"] = 256
        with pytest.raises(CodegenError, match="CoreX norm_apply tiles require a complete ordinary task mapping"):
            _norm_apply_call(bad_pool)
        bad_owner = copy.deepcopy(apply_raw)
        bad_owner[side][idx]["buffers"][0]["abi"]["owner_count"] = 2
        with pytest.raises(CodegenError, match="CoreX norm_apply tiles require a complete ordinary task mapping"):
            _norm_apply_call(bad_owner)

    # GatedNormApply must reject corex_norm_apply_tiles.
    gated_mod = _build_norm_module(tokens, outer_dims=(4,), inner=2048, gated=True)
    gated_compiled = Compiler(
        CompileOptions(target="iluvatar-bi-v150", placement=COREX_OWNER)
    ).compile(gated_mod).module
    gated_binding = describe_function_runtime_binding(gated_compiled, function_name="main")
    gated_call = next(c for c in gated_binding["call_abi"]["kernel_calls"] if c["family"] == "gated_norm_apply")
    assert "corex_norm_apply_tiles" not in gated_call["parameters"]
    tampered_gated = {
        **gated_call,
        "platform": "iluvatar",
        "parameters": {
            **gated_call["parameters"],
            "corex_norm_apply_tiles": True,
            "task_mapping": TaskLaunchRecipe(tokens * 8192, 1024, "ordinary").to_data(),
        },
    }
    with pytest.raises(CodegenError, match="CoreX norm_apply tiles require a complete ordinary task mapping"):
        _gated_norm_apply_call(tampered_gated)
