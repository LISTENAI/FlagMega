# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 down-projection ABI, catalog, and ordinary program checks."""
import json
from math import prod
import shlex
import subprocess
import sys

import pytest

from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import mlp_down as down
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import dispatch as iq4_q8_dispatch
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import projection as accepted
from flagmega.codegen.triton.candidates.quantized.platforms.nvidia.sm120.iq4_xs_q8_1 import variant
from flagmega.codegen.triton.programs.kernel_programs import _q8_program_options
from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
from flagmega.errors import CodegenError
from flagmega import ir
from flagmega.ir import tensor_type
from flagmega.targets.nvidia.sm120.target import NvidiaSm120Machine


def binding(name, dtype, shape, storage="workspace"):
    abi = dict(scalar_dtype=dtype, scalar_itemsize={"uint8":1,"bfloat16":2,"float32":4}[dtype],
               scalar_lane_count=1, logical_shape=shape, local_capacity_shape=shape,
               active_shape_expressions=shape, coordinate_space="local", storage=storage,
               scalar_storage_strides=tuple(prod(shape[i+1:]) for i in range(len(shape))),
               alignment_bytes=16, pool_byte_offset=0, physical_buffer=name)
    return dict(formal=name,buffers=[dict(abi=abi,actual=name,runtime_argument=name)])


def raw_call(family, dtype="bfloat16", rows=1, *, k=down.K, n=down.N):
    variants = down.VARIANTS if rows == 1 else down.MULTIROW_VARIANTS
    impl = next(i for i in down.implementations() if i.variant == variants[family])
    attrs = dict(graph_schema=accepted.GRAPH_SCHEMA,plan_hash=accepted.PLAN_SHA256,
                 numerical_profile="H003-N-v2",numerical_profile_hash=accepted.NUMERICAL_SUBJECT_SHA256,
                 native_interface=accepted.NATIVE_INTERFACE,q8_abi=accepted.Q8_ABI,
                 logical_k=k,padded_k=k,group_size=32,group_count=k//32,record_bytes=36,
                 source_dtype=dtype,source_version_key="x")
    if family == "q8_1_prepare":
        inputs = [binding("value",dtype,(rows,k))]
        outputs = [binding("result","uint8",(rows,k//32,36))]
    else:
        attrs.update(logical_n=n,weight_block_n=1,weight_block_k=256,weight_encoding="IQ4_XS",
                     output_data_type=dtype,output_lanes=())
        inputs = [binding("q8","uint8",(rows,k//32,36)),
                  binding("weight","uint8",(n,k//256*136),"rdata"),
                  dict(formal="weight_scale",actual_value="weight_scale",role="metadata",buffers=[],
                       type=tensor_type("float32",(n,k//256)).to_data())]
        outputs = [binding("result",dtype,(rows,n))]
    return dict(family=family,variant=impl.variant,semantic_attrs=attrs,inputs=inputs,
                outputs=outputs,execution_kind="local_shard",facts=dict(impl.facts),
                parameters=down.parameters(family, rows=rows, k=k, n=n))


@pytest.mark.parametrize("rows", [1, 4])
def test_large_mlp_down_weight_offsets(rows):
    from flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1 import mlp_down as kernels

    k, n = 1 << 20, 1 << 15
    assert (n - 1) * (k // 256 * 17) > (1 << 31) - 1
    raw = raw_call("iq4_q8_projection", rows=rows, k=k, n=n)
    call = down.materialize(raw)
    context = dict(call, family=raw["family"], variant=raw["variant"], symbol="kernel",
                   signature="q8, weight, result")
    source = TritonTemplateRegistry().render_kernel(
        KernelTemplateSpec(raw["family"], raw["variant"], "nvidia", "sm120"), {"render_calls": [context]},
    ).source
    assert f"N={n}, K={k}" in source
    assert call["jit_entry"] in source
    kernel = getattr(kernels, call["jit_entry"])
    if rows == 1:
        assert "_group(W,Q,row," in kernel.src
        assert "row.to(tl.int64)" in kernels._group.src
    else:
        assert "row.to(tl.int64) * STRIDE" in kernel.src


@pytest.mark.parametrize("family", down.VARIANTS)
@pytest.mark.parametrize("dtype", ["float32","bfloat16"])
@pytest.mark.parametrize("rows", range(1, 7))
def test_catalog_and_renderer(family, dtype, rows):
    raw = raw_call(family, dtype, rows)
    catalog=NvidiaSm120Machine().triton_implementation_model()
    impl,=catalog.find(family,architecture="sm120",logical_k=down.K,rows=1)
    assert impl.variant == down.VARIANTS[family]
    iq4_q8_dispatch._dispatch_validate(raw)
    call=iq4_q8_dispatch._dispatch(raw)
    assert call["grid"] == list(down.recipe(family, rows).grid_upper_bound)
    assert call["logical_static_shared_bytes"] == down.static_shared_bytes(family, rows)
    assert call["jit_module"] == "flagmega.runtime.backends.triton.kernels.nvidia.sm120.iq4_xs_q8_1.mlp_down"
    if family == "iq4_q8_projection":
        assert call["constexprs"]["HAS_RESIDUAL"] is False
        assert len(call["pointers"]) == 4
    else:
        assert len(call["pointers"]) == 2
    params=raw["parameters"]
    launch=dict(grid=call["grid"],program_kind="ordinary",launch_recipe=params["task_mapping"],
                num_warps=params["num_warps"],maxnreg=params["maxnreg"],enable_static_shared=False)
    _q8_program_options([dict(call,family=family,variant=raw["variant"])],launch)
    assert launch["compile_options"] == call["compile_options"]
    context=dict(call,family=family,variant=raw["variant"],symbol="kernel",signature="q8, weight, value, result")
    if rows > 1:
        assert call["constexprs"]["ROWS"] == rows
        if family == "iq4_q8_projection":
            assert call["jit_entry"] == "iq4_xs_q8_mlp_down_wpr_dp4a"
            assert call["logical_static_shared_bytes"] == 0
        else:
            assert type(call["constexprs"]["PACKED_STORE"]) is bool
    source=TritonTemplateRegistry().render_kernel(
        KernelTemplateSpec(family,raw["variant"],"nvidia","sm120"),{"render_calls":[context]}).source
    assert call["jit_entry"] in source
    compile(source,"<sm120_mlp_down>","exec")


def test_reject_wrong_geometry_and_alignment():
    raw=raw_call("iq4_q8_projection")
    raw["parameters"]["tile_n"] += 1
    with pytest.raises(CodegenError,match="parameter mismatch"):
        iq4_q8_dispatch._dispatch_validate(raw)
    raw=raw_call("iq4_q8_projection")
    raw["inputs"][1]["buffers"][0]["abi"]["alignment_bytes"]=4
    with pytest.raises(CodegenError,match="misaligned"):
        iq4_q8_dispatch._dispatch_validate(raw)


def test_launch_geometry_register_budget():
    raw = raw_call("iq4_q8_projection")
    call = iq4_q8_dispatch._dispatch(raw)
    launch = dict(grid=call["grid"], program_kind="ordinary",
                  launch_recipe=raw["parameters"]["task_mapping"],
                  num_warps=raw["parameters"]["num_warps"], maxnreg=32,
                  enable_static_shared=False)
    selected = dict(call, family=raw["family"], variant=raw["variant"])
    _q8_program_options([selected], launch)
    assert launch["compile_options"]["maxnreg"] == 32
    with pytest.raises(CodegenError, match="maxnreg"):
        _q8_program_options([selected], {**launch, "maxnreg": 64})
    with pytest.raises(CodegenError, match="recipe mismatch"):
        _q8_program_options([selected], {**launch, "grid": [1, 1, 1]})


def test_multirow_register_budget_and_alignment():
    raw = raw_call("iq4_q8_projection", rows=6)
    call = iq4_q8_dispatch._dispatch(raw)
    launch = dict(grid=call["grid"], program_kind="ordinary",
                  launch_recipe=raw["parameters"]["task_mapping"],
                  num_warps=raw["parameters"]["num_warps"], maxnreg=128,
                  enable_static_shared=False)
    selected = dict(call, family=raw["family"], variant=raw["variant"])
    _q8_program_options([selected], launch)
    assert down.DOWN_MULTIROW_BUDGETS == (32, 40, 48, 56, 64, 80, 96, 128)
    assert launch["compile_options"]["maxnreg"] == 128
    with pytest.raises(CodegenError, match="maxnreg"):
        _q8_program_options([selected], {**launch, "maxnreg": 72})
    raw["inputs"][1]["buffers"][0]["abi"]["alignment_bytes"] = 4
    with pytest.raises(CodegenError, match="misaligned"):
        iq4_q8_dispatch._dispatch_validate(raw)


def test_multirow_occupancy_options(monkeypatch):
    monkeypatch.setitem(down.DOWN_MULTIROW_CONFIG, 6, ("wpr_dp4a", 4, 2, 4, 1, True, True, 2, 128))
    monkeypatch.setitem(down.PREP_MULTIROW_CONFIG, 6, (8, 2, False, 4, 48))
    for family, min_ctas, budget in (("iq4_q8_projection", 2, 128), ("q8_1_prepare", 4, 48)):
        call = down.materialize(raw_call(family, rows=6))
        assert call["compile_options"]["ptx_options"] == f"--minnctapersm={min_ctas}"
        assert call["compile_options"]["maxnreg"] == budget


def test_single_row_geometry():
    assert down.DOWN_CONFIG == (8, 1, 1, False, 56)
    assert down.DOWN_BUDGETS == (32, 40, 48, 56)
    assert down.prepare_geometry(1) == (4, 1)
    assert down.kernel_entry("q8_1_prepare", 1) == (
        "q8_prepare_mlp_down", dict(K=down.K, WARPS_PER_CTA=4, GROUPS_PER_WARP=1))
    for family in down.VARIANTS:
        assert down.parameters(family, 1)["ptx_options"] == ""


@pytest.mark.parametrize("family", down.VARIANTS)
def test_multirow_rejects_invalid_rows(family):
    raw = raw_call(family, rows=6)
    q = raw["outputs"][0] if family == "q8_1_prepare" else raw["inputs"][0]
    q["buffers"][0]["abi"]["logical_shape"] = (7, down.K // 32, 36)
    with pytest.raises(CodegenError, match="rows"):
        iq4_q8_dispatch._dispatch_validate(raw)


@pytest.mark.parametrize("rows", range(2, 7))
def test_qualified_projection_dispatch_keeps_other_families(rows):
    assert variant("iq4_q8_projection", down.K, down.N, "float32", rows=rows) == down.DOWN_MULTIROW
    assert variant("q8_1_prepare", down.K, rows=rows) == down.PREPARE_MULTIROW
    assert variant("iq4_q8_projection", 5120, 5120, "float32", rows=rows) is None
    assert variant("iq4_q8_glu", 5120, down.K, "bfloat16", rows=rows) == "iq4_q8_glu_wpr_m_v1"


@pytest.mark.gpu
def test_multirow_projection_artifact(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Requires SM120.")
    pytest.importorskip("triton.experimental.tle.language.gpu")
    rows, k, n = 6, down.K, down.N
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    x = builder.var("x", tensor_type("bfloat16", (rows, k)), id="x")
    w = builder.var("weight", tensor_type("uint8", (n, k // 256 * 136)), id="weight")
    s = builder.var("scale", tensor_type("float32", (n, k // 256)), id="scale")
    attrs = dict(logical_k=k, padded_k=k, group_count=k // 32,
                 source_dtype="bfloat16", source_version_key="x:ready")

    def call(op, inputs, attrs, node_id):
        definition = ir.get_definition(op)
        canonical = definition.normalize_attrs(attrs)
        return builder.call(op, inputs, definition.infer_type(inputs, canonical),
                            attrs=definition.ir_attrs(canonical),
                            effect=definition.infer_effect(inputs, canonical),
                            metadata={"execution_mesh": ir.ExecutionMesh.dynamic().to_data()},
                            id=node_id)

    q = call("math.q8_1_prepare", [x], attrs, "prepare")
    y = call("math.iq4_xs_q8_1_matmul", [q, w, s], {
        **attrs, "logical_n": n, "weight_block_n": 1, "weight_block_k": 256,
        "weight_encoding": "IQ4_XS", "output_data_type": "bfloat16", "output_lanes": (),
    }, "projection")
    builder.function("main", [x, w, s], [y])
    source = ir.emit_module(builder.build(entry="main"), tmp_path / "imported.py")

    def cli(*args):
        command = [sys.executable, "-m", "flagmega", *map(str, args), "--json"]
        result = subprocess.run(command, capture_output=True, text=True)
        print(shlex.join(command), result.stdout, result.stderr, sep="\n")
        assert result.returncode == 0, result.stdout + result.stderr
        return json.loads(result.stdout)

    artifact = tmp_path / "artifact"
    cli("verify", source, "--expect-stage", "imported", "--expect-dialect", "high_level")
    cli("compile", "--input", source, "--target", "nvidia-sm120", "--placement", "x=1/b",
        "--emit-executable", "--output", artifact)
    cli("artifact", "verify", artifact)
    rendered = (artifact / "generated_kernels.py").read_text()
    assert "iq4_xs_q8_mlp_down_wpr_dp4a" in rendered
    assert "q8_prepare_mlp_down" in rendered

    groups = (torch.arange(k // 32) % 7 + 1) * torch.arange(1, rows + 1)[:, None] / 64
    inputs = groups.repeat_interleave(32, dim=1).bfloat16()
    odd = torch.arange(n) % 2 == 1
    weights = torch.empty((n, k // 256, 136), dtype=torch.uint8)
    weights[..., 0] = 0
    weights[..., 1] = 0x0C  # FP16 2**-12
    weights[..., 2:4] = 0xAA
    weights[..., 4:8] = 0x11  # All eight signed group scales are +1.
    weights[..., 8:] = torch.where(odd, 0x99, 0x88)[:, None, None]
    argv = []
    for name, value in (("x", inputs), ("weight", weights.flatten(1)),
                        ("scale", torch.zeros(n, k // 256))):
        path = tmp_path / (name + ".pt")
        torch.save(value, path)
        argv.extend(("--input", path))

    output = tmp_path / "output.pt"
    run = cli("artifact", "run", artifact, *argv, "--device", "cuda:0", "--output", output)
    actual = torch.load(output, weights_only=True)
    q8_scale = (groups * (1.0 / 127.0)).half().float()
    even_result = q8_scale.sum(dim=1) * (32 * 127 * 2**-12)
    expected = (even_result[:, None] * torch.where(odd, 13, 1)).bfloat16()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(run["resources"]) == 2
    assert all(resource["spill_bytes"] == resource["shared_memory_bytes"] == 0
               for resource in run["resources"])
