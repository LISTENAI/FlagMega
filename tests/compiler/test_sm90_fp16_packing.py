# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FP16 packed projection selection and execution on SM90."""

import pytest

from flagmega import ir
from tests.compiler.test_ordinary_decode_regressions import _cli


def _projections(tmp_path, *, rows, runtime_weights, ordinary, qkv=False):
    dtype = ir.DType.FLOAT16
    metadata = {"scope": "text-decoder", "mode": "decode-1", "tokens_per_call": 1} if ordinary and rows == 1 else {}
    domain = {"execution_mesh": ir.ExecutionMesh.fixed((1,)).to_data(),
              "kernel_program_kind": "ordinary"} if ordinary and rows > 1 else {}
    builder = ir.IRBuilder(dialect="high_level", stage="imported", metadata=metadata)
    lhs = builder.var("lhs", ir.tensor_type(dtype, (rows, 1024)), id="lhs")
    parameters = [lhs]

    def weight(name, shape):
        value_type = ir.tensor_type(dtype, shape)
        if runtime_weights:
            value = builder.var(name, value_type, id=name)
            parameters.append(value)
            return value
        return builder.weight(name, value_type, id=name, key=name, source="model.safetensors")

    if qkv:
        widths = (1024, 256, 256)
        rhs = tuple(weight(role, (1024, width)) for role, width in zip("qkv", widths, strict=True))
        none = builder.call("builtin.none", (), ir.NoneType(), id="none")
        result_types = tuple(ir.tensor_type(dtype, (rows, width)) for width in widths)
        result = builder.call("nn.qkv_parallel_linear", (lhs, *rhs, *(none,) * 9), ir.TupleType(result_types),
                              attrs={"num_heads": 16, "num_kv_heads": 4, "output_data_type": dtype.value},
                              id="qkv", metadata=domain)
        outputs = tuple(builder.call("builtin.get_item", (result,), value_type,
                                     attrs={"index": index}, id=f"qkv_{index}")
                        for index, value_type in enumerate(result_types))
        builder.function("main", parameters, outputs)
        return ir.emit_module(builder.build(entry="main"), tmp_path / "imported.py")

    gate, up = (weight(name, (4096, 1024)) for name in ("gate", "up"))
    result_type = ir.tensor_type(dtype, (rows, 4096))
    projection = builder.call("math.matmul", (lhs, gate), result_type,
                              attrs={"transpose_a": False, "transpose_b": True}, id="projection", metadata=domain)
    glu_def = ir.get_definition("nn.dense_matmul_glu")
    glu = builder.call("nn.dense_matmul_glu", (lhs, gate, up), result_type, id="glu",
                       attrs=glu_def.ir_attrs(glu_def.normalize_attrs({})), metadata=domain)
    builder.function("main", parameters, (projection, glu))
    return ir.emit_module(builder.build(entry="main"), tmp_path / "imported.py")


@pytest.mark.parametrize("runtime_weights", (False, True), ids=("checkpoint", "runtime"))
@pytest.mark.parametrize(("rows", "ordinary"), ((1, False), (4, False), (1, True), (4, True)))
@pytest.mark.parametrize("qkv", (False, True), ids=("dense-glu", "qkv"))
def test_sm90_fp16_packing_has_legal_lowering(tmp_path, rows, ordinary, runtime_weights, qkv):
    source = _projections(tmp_path, rows=rows, runtime_weights=runtime_weights, ordinary=ordinary, qkv=qkv)
    target = ("--target", "nvidia-sm90", "--placement", "x=1/b" if ordinary else "x=4/b")
    output = tmp_path / "compiled"
    _cli("compile", "--input", source, *target, "--output", output)
    _cli("artifact", "verify", output)
    result = ir.load_module(output / "ir" / "final.py")
    assert bool(result.metadata.get("single_gpu_ordinary_decode")) == (ordinary and rows == 1)
    if qkv:
        choice = result.selection_map.get("packing.qkv")
        assert (choice is not None) == (not runtime_weights and (not ordinary or rows > 1))
        if choice is not None:
            assert choice.candidate_id == "packing.k_major_n8_k16"
    elif ordinary and rows == 1 or runtime_weights:
        assert all(candidate.id == "packing.logical"
                   for point in result.selection_points if point.kind == "packing"
                   for candidate in point.candidates)
    for point in result.selection_points:
        if point.kind in {"tir", "tir_microkernel"}:
            assert all(not candidate.facts.get("transfer_pipeline") for candidate in point.candidates)


@pytest.mark.gpu
@pytest.mark.parametrize("packed", (True, False), ids=("packed", "logical"))
def test_sm90_fp16_glu_and_matmul_match_torch(tmp_path, packed):
    import torch
    from safetensors.torch import save_file

    from flagmega.runtime import load
    from tests.devices import is_nvidia_sm90

    if not is_nvidia_sm90(0):
        pytest.skip("cuda:0 requires an NVIDIA SM90 GPU")
    source = _projections(tmp_path, rows=1, runtime_weights=not packed, ordinary=not packed)
    target = ("--target", "nvidia-sm90", "--placement", "x=4/b" if packed else "x=1/b")
    # Binary fractions keep the dot products exact independent of reduction order.
    generator = torch.Generator().manual_seed(1729)
    gate, up = (torch.randint(-4, 5, (4096, 1024), generator=generator).half() / scale
                for scale in (64, 32))
    checkpoint_args = ()
    if packed:
        checkpoint = tmp_path / "checkpoint"
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text("{}")
        save_file({"gate": gate, "up": up}, checkpoint / "model.safetensors")
        checkpoint_args = ("--checkpoint", checkpoint)
    artifact = tmp_path / "artifact"
    _cli("compile", "--input", source, *target, *checkpoint_args, "--emit-executable", "--output", artifact)
    _cli("artifact", "verify", artifact)
    result = ir.load_module(artifact / "ir" / "final.py")
    selections = {choice.point_id: choice.candidate_id for choice in result.selections}
    assert selections.get("packing.glu") == ("packing.k_major_n8_k16" if packed else None)
    assert selections.get("packing.projection") == ("packing.k_major_n8_k16" if packed else None)
    lhs = (torch.randint(-4, 5, (1, 1024), generator=generator).half() / 16).to("cuda:0")
    gate, up = gate.to("cuda:0"), up.to("cuda:0")
    expected_matmul = lhs @ gate.T
    expected_glu = torch.nn.functional.silu(expected_matmul) * (lhs @ up.T)
    matmul, glu = (torch.empty_like(expected_matmul) for _ in range(2))
    buffers = {"lhs": lhs, "gate": gate, "up": up,
               **dict(zip(result.function_map[result.entry].outputs, (matmul, glu), strict=True))}
    with load(artifact, device="cuda:0") as runtime:
        args = tuple(buffers[spec["value"]] for spec in runtime.external_arguments)
        runtime.prepare(*args)
        runtime.run_into(*args)
    torch.testing.assert_close(glu, expected_glu, rtol=0, atol=0)
    torch.testing.assert_close(matmul, expected_matmul, rtol=0, atol=0)
