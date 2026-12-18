# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend small-block projection package and task geometry."""

import json

import pytest

from flagmega import CompileOptions, Compiler, ir
from flagmega.artifacts import write_artifact
from flagmega.ir.formats.quantized import BLOCK_BYTES
from flagmega.targets import ASCEND_910B_20AIC, ASCEND_910C_24AIC


def projection(n, k, encoding="Q4_0"):
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    value = builder.var("value", ir.tensor_type("float32", (1, k)))
    weight = builder.var("weight", ir.tensor_type("uint8", (n, k // 32 * BLOCK_BYTES[encoding])))
    scale = builder.var("scale", ir.tensor_type("float32", (n, k // 32)))
    result = builder.call("math.block_scaled_matmul", [value, weight, scale], ir.tensor_type("float32", (1, n)), attrs={
        "weight_encoding": encoding, "weight_block_n": 1, "weight_block_k": 32,
        "output_data_type": "float32",
    })
    builder.function("main", [value, weight, scale], [result])
    return builder.build(entry="main")


def compile_projection(tmp_path, width, k, encoding, topology):
    options = CompileOptions(target="ascend-910", topology=topology.profile_id)
    compiled = Compiler(options).compile(projection(width, k, encoding)).module
    artifact = write_artifact(compiled, tmp_path / "artifact", target="ascend-910", emit_executable=True)
    kernels = json.loads((artifact / "artifact.json").read_text())["codegen"]["kernels"]
    kernel, = kernels
    return kernel, (artifact / "generated_kernels.py").read_text()


@pytest.mark.parametrize("width,k,encoding,tile,topology", [
    (12288, 2048, "Q4_0", 16, ASCEND_910C_24AIC),
    (260, 8192, "Q4_0", 4, ASCEND_910C_24AIC),
    (512, 2048, "Q8_0", 8, ASCEND_910C_24AIC),
    (7, 96, "Q4_0", 1, ASCEND_910C_24AIC),
    (650, 96, "Q8_0", 16, ASCEND_910B_20AIC),
])
def test_ascend_wide_projection_package(tmp_path, width, k, encoding, tile, topology):
    kernel, source = compile_projection(tmp_path, width, k, encoding, topology)
    cores = topology.sm_count * 2
    assert kernel["grid"] == [min(cores, -(-width // tile)), 1, 1]
    assert kernel["num_stages"] == 2
    assert "_flagmega_wide_proj_source(" in source
    assert f"local_n_offsets = local_n_start + tl.arange(0, {tile})" in source
    store, = (line for line in source.splitlines() if "tl.store(" in line and ", projected" in line)
    assert ("mask=n_mask" in store) == (width % tile != 0)


def test_ascend_projection_above_width_limit_excludes_wide_proj():
    compiler = Compiler(CompileOptions(target="ascend-910"))
    proposed = compiler.compile(projection(65536, 32), stop_after="propose-tir").module
    candidates = {candidate.id for point in proposed.selection_points for candidate in point.candidates}
    assert "tir.block_fp8.ascend_wide_proj" not in candidates


def test_planar_projection_traces_only_direct_readonly_arguments():
    from flagmega.passes.tir.lowering.canonicalize_planar_q4_weights import is_planar_q4_weight_candidate

    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    wide = ir.tensor_type("uint8", (16, 18))
    narrow = ir.tensor_type("uint8", (8, 18))
    parameter = builder.var("parameter", wide)
    sliced = builder.call("tensors.slice", [parameter], narrow, attrs={"axes": (0,), "starts": (0,), "ends": (8,)})
    builder.function("weight_view", (parameter,), (sliced,))
    weight = builder.weight("weight", wide, source="weight.gguf", key="weight")
    result = builder.call("builtin.call", [weight], narrow, attrs={"callee": "weight_view"})
    builder.function("main", (), (result,))
    module = builder.build(entry="main")

    assert is_planar_q4_weight_candidate(module, parameter.id)
    assert not is_planar_q4_weight_candidate(module, sliced.id)


def test_ascend_planar_q4_only_rewrites_the_selected_constant_consumer():
    torch = pytest.importorskip("torch")
    from flagmega.evaluator.backends.torch_backend import DictWeightResolver, materialize_constant_recipe

    n, k = 2048, 256
    groups = k // 32
    row_bytes = groups * BLOCK_BYTES["Q4_0"]
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    value = builder.var("value", ir.tensor_type("float32", (1, k)))
    weight_type = ir.tensor_type("uint8", (n, row_bytes))
    raw = builder.weight("weight", weight_type, source="weight.gguf", key="weight")
    factored_shape = (n, groups, BLOCK_BYTES["Q4_0"])
    factored = builder.call("tensors.reshape", [raw], ir.tensor_type("uint8", factored_shape),
                            attrs={"shape": factored_shape})
    weight = builder.call("tensors.reshape", [factored], weight_type, attrs={"shape": (n, row_bytes)})
    scale = builder.var("scale", ir.tensor_type("float32", (n, groups)))
    result = builder.call("math.block_scaled_matmul", [value, weight, scale],
                          ir.tensor_type("float32", (1, n)), attrs={
                              "weight_encoding": "Q4_0", "weight_block_n": 1, "weight_block_k": 32,
                              "output_data_type": "float32",
                          })
    builder.function("main", (value, scale), (result, weight))
    compiler = Compiler(CompileOptions(target="ascend-910"))
    selected = compiler.compile(builder.build(entry="main"), stop_after="lower-tir").module
    canonical = compiler.compile(selected, stop_after="canonicalize-packed-qkv-weights").module

    original_call, = (n for n in selected.nodes if n.op == "tir.call")
    call, = (n for n in canonical.nodes if n.op == "tir.call")
    original_weight, planar_weight = original_call.inputs[1], call.inputs[1]
    exported_weight = selected.function_map["main"].outputs[1]
    original = next(recipe for recipe in selected.constant_recipes if original_weight in recipe.outputs)
    updated = next(recipe for recipe in canonical.constant_recipes if planar_weight in recipe.outputs)
    assert original.fingerprint != updated.fingerprint
    assert canonical.function_map["main"].outputs[1] == exported_weight
    assert planar_weight != original_weight
    assert canonical.node_map[planar_weight].type == selected.node_map[original_weight].type

    parameters = ir.kernel_dispatch_of(canonical.kernel_callable_map[call.attrs["callee"]]).resolved_parameters
    assert parameters["planar_q4_0"] is True
    assert parameters["planar_q4_layout"] == "tiled_k_major"
    tile = parameters["planar_q4_tile_n"]
    blocks = torch.randint(0, 256, factored_shape, dtype=torch.uint8, generator=torch.Generator().manual_seed(42))
    native = blocks.reshape(n, row_bytes)
    stored_raw, stored_planar = materialize_constant_recipe(
        canonical, updated, DictWeightResolver({"weight": native}), outputs=(exported_weight, planar_weight),
    )
    codes = blocks[..., 2:].reshape(n // tile, tile, k // 2).transpose(1, 2)
    scales = blocks[..., :2].reshape(n // tile, tile, groups, 2).transpose(1, 2)
    expected = torch.cat((codes.flatten(), scales.flatten())).reshape(n, row_bytes)
    assert torch.equal(stored_raw, native)
    assert torch.equal(stored_planar, expected)


def test_ascend_program_options_admit_only_typed_backend_fields():
    from flagmega.codegen.triton.programs.kernel_programs import ascend_program_options
    from flagmega.errors import CodegenError

    call = {"parameters": {
        "ascend_num_stages": 2,
        "ascend_set_workspace_multibuffer": 4,
        "ascend_enable_hivm_auto_cv_balance": False,
        "ascend_unit_flag": True,
    }}
    assert ascend_program_options("ascend", [call]) == {
        "num_stages": 2,
        "set_workspace_multibuffer": 4,
        "enable_hivm_auto_cv_balance": False,
        "unit_flag": True,
    }
    assert ascend_program_options("nvidia", [call]) == {}
    with pytest.raises(CodegenError, match="Invalid Ascend launch option unit_flag"):
        ascend_program_options("ascend", [{"parameters": {"ascend_unit_flag": 1}}])
    with pytest.raises(CodegenError, match="conflicting num_stages"):
        ascend_program_options("ascend", [call, {"parameters": {"ascend_num_stages": 1}}])
