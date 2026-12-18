# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

import pytest

from flagmega import ir
from flagmega.contracts.target import ModuleProfile
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import dispatch as iq4_q8_dispatch
from flagmega.passes.graph.quantized.insert_iq4_xs_q8_1_preparation import InsertIQ4Q8Preparation
from flagmega.rules.neutral.helpers.utility import make_node


def projection_layer(*, second_function=False, smoke=False, rows=1, k=5120, n=1024,
                     interleaved=True, feature_shape=(24, 256)):
    builder = ir.IRBuilder(dialect="high_level", stage="decomposed",
                           metadata={"tokens_per_call": rows, **({"iq4_q8_share_same_source": True} if smoke else {})})
    x = builder.var("x", ir.tensor_type("bfloat16", (rows, k)), id="x")
    outputs = []
    params = [x]
    heads, head_dim = feature_shape
    field_size = heads * head_dim
    shapes = (("linear", n), ("qg", 2 * field_size)) if interleaved else (("linear", n),)
    for name, width in shapes:
        w = builder.var(f"{name}_weight", ir.tensor_type("uint8", (width, 136 * (k // 256))),
                        id=f"{name}_weight")
        s = builder.var(f"{name}_scale", ir.tensor_type("float32", (width, k // 256)), id=f"{name}_scale")
        attrs = dict(weight_encoding="IQ4_XS", weight_block_n=1, weight_block_k=256)
        if name == "linear":
            node = make_node("math.block_scaled_matmul", name, (x, w, s),
                             {**attrs, "output_data_type": "bfloat16"}, {})
        else:
            node = make_node("nn.interleaved_projection", name, (x, w, s),
                             {**attrs, "feature_shape": feature_shape}, {})
        metadata = {"execution_mesh": ir.ExecutionMesh.dynamic().to_data()} if smoke else {}
        outputs.append(builder.call(node.op, node.inputs, node.type, id=name, attrs=node.attrs, metadata=metadata))
        params.extend((w, s))
    if smoke:
        linear, qg = outputs
        fields = []
        for index in range(2):
            output = builder.call("builtin.get_item", (qg,), qg.type.fields[index],
                                  id=f"field{index}", attrs={"index": index})
            fields.append(builder.call("tensors.reshape", (output,), ir.tensor_type("bfloat16", (1, field_size)),
                                       id=f"flat{index}", attrs={"shape": (1, field_size)}))
        output = builder.call("tensors.concat", (linear, *fields), ir.tensor_type("bfloat16", (1, n + 2 * field_size)),
                              id="output", attrs={"axis": 1})
        outputs = [output]
    builder.function("main", params, outputs[:1] if second_function else outputs)
    if second_function:
        builder.function("second", params, outputs[1:])
    return builder.build(entry="main")


def test_share_only_inside_one_function():
    module = projection_layer()
    for share, expected in ((False, 2), (True, 1)):
        rewritten = InsertIQ4Q8Preparation(share_same_source=share)(module)
        prepares = [n for n in rewritten.nodes if n.op == "math.q8_1_prepare"]
        consumers = [rewritten.node_map[node] for node in ("linear", "qg.q8")]
        assert len(prepares) == expected
        assert len({node.inputs[0] for node in consumers}) == expected
        assert all(rewritten.node_map[node.inputs[0]].attrs["source_version_key"] ==
                   node.attrs["source_version_key"] for node in consumers)
    rewritten = InsertIQ4Q8Preparation(share_same_source=True)(projection_layer(second_function=True))
    assert sum(n.op == "math.q8_1_prepare" for n in rewritten.nodes) == 2


@pytest.mark.parametrize("target_kind, expected_prepares", [(None, 2), ("ordinary", 1), ("non-ordinary", 2)])
def test_iq4_q8_preparation_uses_the_target_policy(target_kind, expected_prepares):
    from flagmega.passes.graph.quantized.insert_iq4_xs_q8_1_preparation import insert_iq4_q8_preparation
    from flagmega.targets import get_target

    module = projection_layer()
    target = None
    if target_kind is not None:
        target = get_target("nvidia-sm120").with_placement(ir.Placement((1,), "x", "b"))
        if target_kind == "ordinary":
            module = replace(module, metadata={**module.metadata, "scope": "text-decoder",
                                               "mode": "decode-1", "hidden_size": 5120})
        target = target.for_profile(ModuleProfile.from_module(module))
        assert target.ordinary_decode == (target_kind == "ordinary")

    policy = insert_iq4_q8_preparation if target is None else target.iq4_q8_preparation_policy
    prepared = policy(module)
    assert sum(node.op == "math.q8_1_prepare" for node in prepared.nodes) == expected_prepares
    ir.verify_module(prepared)


def test_iq4_q8_preparation_shares_activation_for_supported_projections():
    from flagmega.abi.formats.iq4_xs_q8_1.contract import supports_projection_shape
    from flagmega.passes.graph.quantized.insert_iq4_xs_q8_1_preparation import insert_iq4_q8_preparation

    module = projection_layer(smoke=True)
    prepared = insert_iq4_q8_preparation(module, projection_shapes=supports_projection_shape)
    [activation] = [node for node in prepared.nodes if node.op == "math.q8_1_prepare"]
    assert prepared.node_map["linear"].inputs[0] == prepared.node_map["qg.q8"].inputs[0] == activation.id
    assert prepared.metadata["iq4_q8_insertion"]["launch_credit"] == 1
    ir.verify_module(prepared)


def test_iq4_q8_preparation_class_accepts_a_qualification_callback():
    from flagmega.codegen.triton.candidates.quantized.platforms.nvidia.sm120.iq4_xs_q8_1 import variant

    rewrite = InsertIQ4Q8Preparation(share_same_source=True, qualified_variant=variant)
    module = projection_layer()
    prepared = rewrite(module)
    assert sum(node.op == "math.q8_1_prepare" for node in prepared.nodes) == 1
    assert prepared.metadata["iq4_q8_insertion"]["launch_credit"] == 1
    ir.verify_module(prepared)

    unsupported = projection_layer(k=256, interleaved=False)
    assert rewrite(unsupported) is unsupported


def _binding(formal, dtype, shape, *, lanes=()):
    from math import prod

    itemsize = {"uint8": 1, "bfloat16": 2}[dtype]
    lane_count = prod(lanes)
    abi = dict(scalar_dtype=dtype, scalar_itemsize=itemsize, scalar_lane_shape=lanes,
               scalar_lane_count=lane_count, logical_shape=shape, local_capacity_shape=shape,
               active_shape_expressions=shape, coordinate_space="local", storage="workspace",
               scalar_storage_strides=tuple(lane_count * prod(shape[i + 1:]) for i in range(len(shape))),
               alignment_bytes=16, pool_byte_offset=0, physical_buffer=formal)
    return dict(formal=formal, buffers=[dict(abi=abi, actual=formal, runtime_argument=formal)])


def _raw(family, attrs, parameters, *, rows=1, variant=None):
    from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import warp_row as warp_row

    k = attrs["logical_k"]
    q = _binding("q8", "uint8", (rows, k // 32, 36))
    if family == "q8_1_prepare":
        inputs = [_binding("value", "bfloat16", (rows, k))]
        outputs = [{**q, "formal": "result"}]
    else:
        n = attrs["logical_n"]
        inputs = [q, _binding("weight", "uint8", (n, 136 * (k // 256))),
                  dict(formal="weight_scale", actual_value="scale", role="metadata", buffers=[],
                       type=ir.tensor_type("float32", (n, k // 256)).to_data())]
        if family == "iq4_q8_interleaved":
            heads, head_dim = attrs["feature_shape"]
            outputs = [_binding(f"result_{i}", "bfloat16", (rows, heads, head_dim // 8), lanes=(8,))
                       for i in range(2)]
        else:
            outputs = [_binding("result", "bfloat16", (rows, n))]
    return dict(variant=variant or warp_row.VARIANT, family=family, semantic_attrs=attrs, execution_kind="local_shard",
                facts=dict(internal_grid_barriers=0, required_codegen_backend="triton"),
                inputs=inputs, outputs=outputs, parameters=parameters)


@pytest.mark.parametrize("head_dim", [64, 256])
@pytest.mark.parametrize("legacy", ["baseline", "transport"])
def test_legacy_interleaved_kernels_require_fixed_head_dim(head_dim, legacy):
    from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import pipeline as pipeline
    from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import projection as accepted
    from flagmega.errors import CodegenError

    module = InsertIQ4Q8Preparation()(projection_layer(k=1024, feature_shape=(2, head_dim)))
    attrs = module.node_map["qg.q8"].attrs
    family = "iq4_q8_interleaved"
    if legacy == "baseline":
        raw = _raw(family, attrs, accepted.implementation_parameters(family), variant=accepted.VARIANT)
    else:
        raw = _raw(family, attrs, pipeline.parameters(family), variant=pipeline.VARIANT)
        raw["shared_workspaces"] = [
            dict(shape=(2, *pipeline.BLOCK_SHAPE), dtype="uint8", matrix_compatible=True),
        ]
        raw["transfer_pipeline"] = dict(
            capacity=2, producer_read_argument_indices=(), consumer_shared_workspace_indices=(),
            auxiliary_consumer=None, channels=[
                dict(name="weight", source_argument_indices=(1,), shared_workspace_indices=(0,),
                     source_alignment_bytes=16),
            ],
        )
    if head_dim == 256:
        iq4_q8_dispatch._dispatch_validate(raw)
    else:
        with pytest.raises(CodegenError, match="head_dim.*256"):
            iq4_q8_dispatch._dispatch_validate(raw)


@pytest.mark.parametrize("rows", [1, 2])
def test_sm120_selects_warp_row_for_generalized_interleaved_head_dim(rows):
    from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import warp_row as warp
    from flagmega.codegen.triton.candidates.core import TritonCandidateContext
    from flagmega.codegen.triton.candidates.quantized.platforms.nvidia.sm120.iq4_xs_q8_1 import Sm120Iq4Q8CandidateProvider
    from flagmega.targets.nvidia.sm120.target import NvidiaSm120Machine

    module = InsertIQ4Q8Preparation()(projection_layer(rows=rows, k=1024, feature_shape=(2, 64)))
    node = module.node_map["qg.q8"]
    model = NvidiaSm120Machine().triton_implementation_model()
    context = TritonCandidateContext(module, None, {}, {}, {}, frozenset(), False, model)
    proposal = Sm120Iq4Q8CandidateProvider().propose(node, context)
    candidate, = proposal.candidates
    family = "iq4_q8_interleaved"
    variant = warp.variant_for(family, rows)
    assert candidate.id == f"tir.{family}.{variant}"
    raw = _raw(family, node.attrs, candidate.parameters, rows=rows, variant=variant)
    iq4_q8_dispatch._dispatch_validate(raw)
    assert iq4_q8_dispatch._dispatch(raw)["constexprs"]["HEAD_DIM"] == 64


@pytest.mark.parametrize("rows", [1, 4])
def test_large_warp_row_weight_offsets(rows):
    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1 import warp_row as kernels
    from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import warp_row as warp
    from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry

    k, n = 1 << 20, 1 << 15
    assert (n - 1) * (k // 256 * 17) > (1 << 31) - 1
    module = InsertIQ4Q8Preparation()(projection_layer(rows=rows, k=k, n=n, interleaved=False))
    attrs = module.node_map["linear"].attrs
    family = "iq4_q8_projection"
    variant = warp.variant_for(family, rows)
    raw = _raw(family, attrs, warp.parameters(family, attrs, rows=rows), rows=rows, variant=variant)
    call = warp.materialize(raw)
    context = dict(call, family=family, variant=variant, symbol="kernel", signature="q8, weight, result")
    source = TritonTemplateRegistry().render_kernel(
        KernelTemplateSpec(family, variant), {"render_calls": [context]},
    ).source
    assert f"N={n}, K={k}" in source
    assert call["jit_entry"] in source
    assert "row.to(tl.int64) * STRIDE" in getattr(kernels, call["jit_entry"]).src


def test_warp_row_native_renderers_and_launch_geometry():
    from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import warp_row as warp_row
    from flagmega.codegen.triton.programs.kernel_programs import _q8_program_options
    from flagmega.codegen.triton.lowering import _apply_launch_geometry
    from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
    from flagmega.errors import CodegenError
    from flagmega.dialects.quantized.iq4_xs_q8_1.ops.common import OPS
    import pytest

    module = InsertIQ4Q8Preparation(share_same_source=True)(projection_layer())
    for node_id in ("linear.q8_prepare", "linear", "qg.q8"):
        node = module.node_map[node_id]
        family = OPS[node.op]
        parameters = dict(family=family, variant=warp_row.VARIANT, **warp_row.parameters(family, node.attrs))
        implementation = f"tir.{family}.{warp_row.VARIANT}"
        warps = 4 if parameters["num_warps"] == 2 else 8 if family == "q8_1_prepare" else 2
        geometry = ir.LaunchGeometry(num_warps=warps, maxnreg=56, base_candidate=implementation)
        candidate = ir.Candidate(geometry.candidate_id(implementation), {"geometry": geometry.to_data()})
        point = ir.SelectionPoint(f"launch.{node.id}", "launch", (ir.Candidate("default"), candidate),
                                  "default", owner=node.id)
        choice = ir.SelectionRecord(point.id, candidate.id, "user", "test override")
        update = _apply_launch_geometry(module, node, point, {point.id: choice}, implementation, parameters)
        assert update == {"kernel_num_warps": warps, "kernel_maxnreg": 56}
        raw = _raw(family, node.attrs, parameters)
        iq4_q8_dispatch._dispatch_validate(raw)
        call = dict(iq4_q8_dispatch._dispatch(raw), family=family, variant=warp_row.VARIANT,
                    symbol="kernel", signature="value, q8, weight, result, result_0, result_1")
        assert call["constexprs"]["NUM_WARPS"] == warps
        launch = dict(grid=call["grid"], program_kind="ordinary", launch_recipe=parameters["task_mapping"],
                      num_warps=warps, maxnreg=56, enable_static_shared=False)
        _q8_program_options([call], launch)
        assert launch["compile_options"] == call["compile_options"]
        source = TritonTemplateRegistry().render_kernel(
            KernelTemplateSpec(family, warp_row.VARIANT), {"render_calls": [call]}).source
        compile(source, f"<{family}>", "exec")
        with pytest.raises(CodegenError, match="ordinary launch recipe"):
            _q8_program_options([call], {**launch, "grid": [1, 1, 1]})


def test_multirow_projections_and_mtp_schedule(monkeypatch):
    from flagmega.codegen.triton.candidates.quantized.platforms.nvidia.sm120 import iq4_xs_q8_1 as sm120
    from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import warp_row as warp_row
    from flagmega.codegen.triton.programs.kernel_programs import _q8_program_options
    from flagmega.codegen.triton.lowering import _apply_launch_geometry
    from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry

    registry = TritonTemplateRegistry()
    for rows in range(1, 7):
        for family, n, k in (
            ("iq4_q8_projection", 5120, 10240),
            ("iq4_q8_interleaved", 12288, 5120),
            ("q8_1_prepare", None, 10240),
        ):
            variant = warp_row.variant_for(family, rows)
            if n is not None:
                assert sm120.variant(family, k, n, "bfloat16", rows=rows) == variant
            module = projection_layer(rows=rows, k=k, n=n or 5120, interleaved=k == 5120)
            module = InsertIQ4Q8Preparation(share_same_source=True)(module)
            node_id = {"q8_1_prepare": "linear.q8_prepare", "iq4_q8_projection": "linear",
                       "iq4_q8_interleaved": "qg.q8"}[family]
            attrs = module.node_map[node_id].attrs
            params = dict(family=family, variant=variant, **warp_row.parameters(family, attrs, rows=rows))
            raw = _raw(family, attrs, params, rows=rows, variant=variant)
            call = dict(raw, **{key: value for key, value in iq4_q8_dispatch._dispatch(raw).items() if key not in raw},
                        symbol="kernel", signature="value, q8, weight, result, result_0, result_1",
                        parameters=params, semantic_attrs=attrs)
            assert call["constexprs"].get("ROWS", 1) == rows
            launch = dict(grid=call["grid"], program_kind="ordinary", launch_recipe=params["task_mapping"],
                          **{key: params[key] for key in ("num_warps", "maxnreg", "enable_static_shared")})
            _q8_program_options([call], launch)
            assert launch["compile_options"] == call["compile_options"]
            source = registry.render_kernel(KernelTemplateSpec(family, variant),
                                            {"render_calls": [call]}).source
            compile(source, f"<{family}>", "exec")

    module = InsertIQ4Q8Preparation(share_same_source=True)(projection_layer(rows=6))
    node = module.node_map["qg.q8"]
    family = "iq4_q8_interleaved"
    variant = warp_row.MULTIROW_VARIANT
    monkeypatch.setitem(warp_row.MULTIROW_PROJECTION_CONFIGS, (12288, 5120, 2),
                        warp_row.MultirowConfig("dp4a", 4, 128, 4, rows_per_warp=2))
    params = dict(family=family, variant=variant, **warp_row.parameters(family, node.attrs, rows=6))
    implementation = f"tir.{family}.{variant}"
    geometry = ir.LaunchGeometry(num_warps=8, maxnreg=80, base_candidate=implementation)
    candidate = ir.Candidate(geometry.candidate_id(implementation), {"geometry": geometry.to_data()})
    point = ir.SelectionPoint(f"launch.{node.id}", "launch", (ir.Candidate("default"), candidate),
                              "default", owner=node.id)
    choice = ir.SelectionRecord(point.id, candidate.id, "user", "test override")
    assert _apply_launch_geometry(module, node, point, {point.id: choice}, implementation, params) == {
        "kernel_num_warps": 8, "kernel_maxnreg": 80,
    }
    assert params["task_mapping"] == warp_row.parameters(family, node.attrs, rows=6,
                                                       num_warps=8, maxnreg=80)["task_mapping"]


def test_multirow_recipe_carries_tuned_kernel_options(monkeypatch):
    from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import warp_row as warp_row
    from flagmega.codegen.triton.programs.kernel_programs import _q8_program_options
    from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
    from flagmega.errors import CodegenError
    import pytest

    rows = 6
    variant = warp_row.MULTIROW_VARIANT
    module = InsertIQ4Q8Preparation(share_same_source=True)(projection_layer(rows=rows))
    registry = TritonTemplateRegistry()

    def check(family, node, entry, options, constants):
        attrs = module.node_map[node].attrs
        params = dict(family=family, variant=variant, **warp_row.parameters(family, attrs, rows=rows))
        raw = _raw(family, attrs, params, rows=rows, variant=variant)
        call = {**raw, **warp_row.materialize(raw), "symbol": "kernel",
                "signature": "value, q8, weight, result, result_0, result_1"}
        assert call["jit_entry"] == entry
        assert call["compile_options"] == {
            **options, "num_ctas": 1, "num_stages": 1,
            "enable_fp_fusion": False, "enable_static_shared": False,
        }
        assert call["constexprs"] == constants
        launch = dict(grid=call["grid"], program_kind="ordinary", launch_recipe=params["task_mapping"],
                      **{key: params[key] for key in ("num_warps", "maxnreg", "enable_static_shared")})
        _q8_program_options([call], launch)
        assert launch["compile_options"] == call["compile_options"]
        source = registry.render_kernel(KernelTemplateSpec(family, variant),
                                        {"render_calls": [call]}).source
        assert f"import {entry} as _kernel_impl" in source
        with pytest.raises(CodegenError, match="ptx_options"):
            warp_row.materialize({**raw, "parameters": {**params, "ptx_options": warp_row.PTX_OPTIONS}})

    for unroll in (0, 1):
        monkeypatch.setitem(warp_row.MULTIROW_PROJECTION_CONFIGS, (12288, 5120, 2),
                            warp_row.MultirowConfig("dp4a", 4, 128, 4, rows_per_warp=4,
                                                    min_ctas=3, unroll=unroll,
                                                    stream_store=True, q_evict_last=False))
        check("iq4_q8_interleaved", "qg.q8", "iq4_q8_gemm_warp_row",
              dict(num_warps=4, maxnreg=128, ptx_options="--minnctapersm=3"),
              dict(N=12288, K=5120, MODE=2, OUT_FP32=False, ROWS=6, NUM_WARPS=4,
                   ROWS_PER_WARP=4, CACHE_MODE=4, PIPELINED=False, Q_EVICT_LAST=False,
                   UNROLL=unroll, STREAM_STORE=True))

    monkeypatch.setitem(warp_row.MULTIROW_PREPARE_CONFIGS, 5120,
                        warp_row.MultirowConfig("prepare", 2, 32, 0, min_ctas=4))
    check("q8_1_prepare", "linear.q8_prepare", "q8_prepare_warp_row_m",
          dict(num_warps=2, maxnreg=32, ptx_options="--minnctapersm=4"),
          dict(K=5120, ROWS=6, NUM_WARPS=2, PACKED_STORE=True))


def test_draft_projection_defaults_reach_the_launch_recipe():
    from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import warp_row as warp_row

    cases = (
        (1, 12288, 5120, True, (2, 1, 48, 1, False)),
        (1, 1024, 5120, False, (2, 2, 48, 0, True)),
        (1, 5120, 6144, False, (2, 1, 64, 4, False)),
    )
    for rows, n, k, interleaved, selected in cases:
        module = InsertIQ4Q8Preparation(share_same_source=True)(
            projection_layer(rows=rows, n=n, k=k, interleaved=interleaved))
        node = module.node_map["qg.q8" if interleaved else "linear"]
        family = "iq4_q8_interleaved" if interleaved else "iq4_q8_projection"
        params = warp_row.parameters(family, node.attrs)
        call = warp_row.materialize(_raw(family, node.attrs, params))
        warps, tiles, cap, cache, pipelined = selected
        assert call["grid"] == [n // (warps * tiles), 1, 1]
        assert call["compile_options"]["maxnreg"] == cap
        assert call["compile_options"]["num_warps"] == warps
        assert call["constexprs"]["ROWS_PER_WARP"] == tiles
        assert call["constexprs"]["CACHE_MODE"] == cache
        assert call["constexprs"]["PIPELINED"] is pipelined


def test_draft_eh_multirow_defaults_reach_the_launch_recipe():
    from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import warp_row as warp_row

    for rows in range(2, 7):
        module = InsertIQ4Q8Preparation(share_same_source=True)(
            projection_layer(rows=rows, n=5120, k=10240, interleaved=False))
        attrs = module.node_map["linear"].attrs
        family = "iq4_q8_projection"
        variant = warp_row.MULTIROW_VARIANT
        params = warp_row.parameters(family, attrs, rows=rows)
        call = warp_row.materialize(_raw(family, attrs, params, rows=rows, variant=variant))
        assert call["grid"] == [1280, 1, 1]
        assert call["compile_options"] == dict(
            num_warps=2, num_ctas=1, maxnreg=112, num_stages=1, enable_fp_fusion=False,
            enable_static_shared=False, ptx_options="--minnctapersm=2")
        assert call["constexprs"] == dict(
            N=5120, K=10240, ROWS=rows, MODE=0, OUT_FP32=False, NUM_WARPS=2, CACHE_MODE=1,
            ROWS_PER_WARP=2, PIPELINED=False, Q_EVICT_LAST=False, UNROLL=0, STREAM_STORE=False)
