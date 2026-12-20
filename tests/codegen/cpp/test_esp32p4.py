# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
import re
import struct
import subprocess
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from flagmega import ir
from flagmega.cli import main
from flagmega.codegen.cpp.build import toolchain_available
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.targets import get_target

TARGET = "espressif-esp32p4"


def test_esp32p4_target_registry():
    target = get_target(TARGET)
    assert target.codegen_backend == "cpp"
    assert target.codegen_platform == "espressif"
    assert target.codegen_architecture == "esp32p4"
    assert target.capability.warp_size == target.capability.max_threads_per_block == 1
    assert not target.pre_post_ops_rules()


def test_elu_reference():
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    tensor = ir.tensor_type("float32", (1, 4))
    x = builder.var("x", tensor, id="x")
    y = builder.call("nn.elu", (x,), tensor, id="y")
    builder.function("main", (x,), (y,))
    module = ir.verify_module(builder.build(entry="main"))
    sample = torch.tensor([[-4.0, -0.25, 0.0, 2.0]])
    (result,) = TorchEvaluator(DictWeightResolver({})).run(module, {"x": sample})
    torch.testing.assert_close(result, torch.nn.functional.elu(sample))


@pytest.mark.parametrize(
    ("n", "k", "isa", "transpose_b"),
    [
        pytest.param(3, 3, None, True, id="default-fpu"),
        pytest.param(3, 3, "rv32imac_zicsr_zifencei", True, id="explicit-soft-float"),
        pytest.param(19, 225, None, True, id="odd-n-and-k"),
        pytest.param(19, 225, None, False, id="non-unit-weight-k-stride"),
    ],
)
def test_esp32p4_artifact_with_materialized_rdata(tmp_path, monkeypatch, n, k, isa, transpose_b):
    if not toolchain_available(TARGET):
        pytest.skip("ESP32-P4 C++ and bFLT toolchains are unavailable")
    if isa is None:
        monkeypatch.delenv("ESP32P4_ISA", raising=False)
    else:
        monkeypatch.setenv("ESP32P4_ISA", isa)
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    vector = ir.tensor_type("float32", (1, n))
    matrix = ir.tensor_type("float32", (n, k) if transpose_b else (k, n))
    x = builder.var("x", ir.tensor_type("float32", (1, k)), id="x")
    obs = builder.var("obs", vector, id="obs")
    w = builder.weight("w", matrix, source="safetensors", key="w", id="w")
    b = builder.weight("b", vector, source="safetensors", key="b", id="b")
    attrs = ir.get_definition("math.matmul").normalize_attrs({"transpose_b": transpose_b})
    mul = builder.call("math.matmul", (x, w), vector, id="mul", attrs=attrs)
    add = builder.call("math.add", (mul, b), vector, id="add")
    elu = builder.call("nn.elu", (add,), vector, id="elu")
    concat = builder.call("tensors.concat", (elu, obs), ir.tensor_type("float32", (1, 2 * n)),
                          id="concat", attrs={"axis": -1})
    builder.function("main", (x, obs), (concat,))
    imported = tmp_path / "imported.py"
    ir.emit_module(builder.build(entry="main"), imported)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    rows, columns = (n, k) if transpose_b else (k, n)
    bias = torch.ones(1, n)
    bias[0, :3] = torch.tensor([1.0, -2.0, 3.0])
    save_file({"w": torch.eye(rows, columns), "b": bias}, checkpoint / "model.safetensors")
    artifact = tmp_path / "artifact"
    assert main([
        "compile", "--input", str(imported), "--checkpoint", str(checkpoint), "--target", TARGET,
        "--emit-executable", "--output", str(artifact), "--json",
    ]) == 0
    assert main(["artifact", "verify", str(artifact), "--json"]) == 0
    manifest = json.loads((artifact / "artifact.json").read_text())
    codegen = manifest["codegen"]
    assert codegen["block_threads"] == 1
    assert codegen["native_runner"]["operators"] == ["mul", "add", "elu", "concat"]
    provenance = codegen["build_provenance"]
    assert provenance["isa"] == (isa or "rv32imafc_zicsr_zifencei")
    runner_command = next(row["argv"] for row in provenance["commands"] if any(
        Path(arg).name == "runner.c" for arg in row["argv"]
    ))
    assert ("-DFLAGMEGA_ENABLE_FPU" in runner_command) == (isa is None)
    assert (artifact / codegen["library"]).read_bytes().startswith(b"bFLT")
    source = (artifact / codegen["source"]).read_text()
    assert "dense_matmul/gemv platform=espressif/esp32p4" in source
    assert "elementwise/elu platform=espressif/esp32p4" in source
    assert "ftt::arch::elu_f32_contiguous" in source
    assert (f"ftt::arch::gemv_f32_nt<{n}, {k}>" in source) == transpose_b
    assert "flagmega_launch_profiled" in source
    kernel_command = next(row["argv"] for row in provenance["commands"] if "-std=c++20" in row["argv"])
    assert "-ffp-contract=off" in kernel_command
    assembly = tmp_path / "kernels.s"
    compile_flags = kernel_command[:-4]  # Drop the original -c source -o object arguments.
    subprocess.run([*compile_flags, "-S", str(artifact / codegen["source"]), "-o", str(assembly)], check=True)
    assembly_text = assembly.read_text()
    assert ("fmadd.s" in assembly_text) == (isa is None)
    assert ("expf" in assembly_text) == (isa is not None)
    assert "expf(lhs_value)" in source
    assert_elu_object(artifact / codegen["source"], kernel_command, tmp_path, fpu=isa is None)
    index = json.loads((artifact / "assets/rdata.index.json").read_text())
    image = (artifact / "assets/rdata.bin").read_bytes()
    assert index["digest_kind"] == "sha256"
    assert struct.pack("<3f", 1.0, -2.0, 3.0) in image

    # The launch attestation also binds the runner's allocation and operator table.
    codegen["native_runner"]["operators"].reverse()
    (artifact / "artifact.json").write_text(json.dumps(manifest))
    assert main(["artifact", "verify", str(artifact), "--json"]) == 50


def assert_elu_object(source, kernel_command, tmp_path, *, fpu):
    obj = tmp_path / "kernels.o"
    compiler = Path(kernel_command[0])
    objdump = compiler.with_name(compiler.name.replace("-g++", "-objdump"))
    subprocess.run([*kernel_command[:-4], "-c", str(source), "-o", str(obj)], check=True)
    disassembly = subprocess.check_output([objdump, "-dr", obj], text=True)
    symbols = subprocess.check_output([objdump, "-t", obj], text=True)
    assert ("fmadd.s" in disassembly) == fpu
    assert ("expf" in disassembly) == (not fpu)
    assert ("expf" in symbols) == (not fpu)


def test_esp32p4_strided_elu(tmp_path, monkeypatch):
    if not toolchain_available(TARGET):
        pytest.skip("ESP32-P4 C++ and bFLT toolchains are unavailable")
    monkeypatch.delenv("ESP32P4_ISA", raising=False)
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    strided = ir.tensor_type("float32", (2, 3), layout=ir.TensorLayout(strides=(1, 2)))
    x = builder.var("x", strided, id="x")
    y = builder.call("nn.elu", (x,), strided, id="y")
    builder.function("main", (x,), (y,))
    imported = tmp_path / "imported.py"
    ir.emit_module(builder.build(entry="main"), imported)
    artifact = tmp_path / "artifact"
    assert main([
        "compile", "--input", str(imported), "--target", TARGET,
        "--emit-executable", "--output", str(artifact), "--json",
    ]) == 0
    assert main(["artifact", "verify", str(artifact), "--json"]) == 0
    codegen = json.loads((artifact / "artifact.json").read_text())["codegen"]
    source = artifact / codegen["source"]
    assert "ftt::arch::elu_f32(lhs_value)" in source.read_text()
    assert "ftt::arch::elu_f32_contiguous" not in source.read_text()
    kernel_command = next(
        row["argv"] for row in codegen["build_provenance"]["commands"] if "-std=c++20" in row["argv"]
    )
    assert_elu_object(source, kernel_command, tmp_path, fpu=True)


def test_esp32p4_gemv_inner_loop(tmp_path, monkeypatch):
    if not toolchain_available(TARGET):
        pytest.skip("ESP32-P4 C++ and bFLT toolchains are unavailable")
    monkeypatch.delenv("ESP32P4_ISA", raising=False)
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    attrs = ir.get_definition("math.matmul").normalize_attrs({"transpose_b": True})
    inputs, outputs = [], []
    for tag, n, k in (("short", 19, 64), ("odd", 19, 225), ("tiny", 3, 3)):
        x = builder.var(f"x_{tag}", ir.tensor_type("float32", (1, k)), id=f"x_{tag}")
        w = builder.var(f"w_{tag}", ir.tensor_type("float32", (n, k)), id=f"w_{tag}")
        y = builder.call("math.matmul", (x, w), ir.tensor_type("float32", (1, n)), id=tag, attrs=attrs)
        inputs.extend((x, w))
        outputs.append(y)
    builder.function("main", tuple(inputs), tuple(outputs))
    imported = tmp_path / "imported.py"
    ir.emit_module(builder.build(entry="main"), imported)
    artifact = tmp_path / "artifact"
    assert main([
        "compile", "--input", str(imported), "--target", TARGET, "--codegen-backend", "cpp",
        "--emit-executable", "--output", str(artifact), "--json",
    ]) == 0
    assert main(["artifact", "verify", str(artifact), "--json"]) == 0
    codegen = json.loads((artifact / "artifact.json").read_text())["codegen"]
    source = artifact / codegen["source"]
    source_text = source.read_text()
    for n, k in ((19, 64), (19, 225), (3, 3)):
        assert f"ftt::arch::gemv_f32_nt<{n}, {k}>" in source_text

    kernel_command = next(
        row["argv"] for row in codegen["build_provenance"]["commands"] if "-std=c++20" in row["argv"]
    )
    assembly = tmp_path / "gemv.s"
    subprocess.run([*kernel_command[:-4], "-S", str(source), "-o", str(assembly)], check=True)
    text = assembly.read_text()
    for tag in ("short", "odd", "tiny"):
        symbol = rf"\w+_flagmega_main_call_\d+_{tag}\w*"
        if tag == "tiny":
            # GCC can inline the scalar remainder directly into the launcher.
            symbol = rf"(?:{symbol}|flagmega_launch)"
        function = re.search(
            rf"^({symbol}):\n(.*?)^\s*\.size\s+\1\b",
            text, re.MULTILINE | re.DOTALL,
        )
        assert function is not None, tag
        body = function[2]
        assert "fmadd.s" in body
        assert "__mulsf3" not in body and "__addsf3" not in body
        if tag != "tiny":
            loops = re.finditer(
                r"^(\.L\d+):\n((?:(?!^\.L\d+:).)*?^\s*b\w+\s+[^\n]*,\1\b)",
                body, re.MULTILINE | re.DOTALL,
            )
            assert any(
                loop[2].count("fmadd.s") >= 16 and not re.search(r"\bf[ls]w\s+[^\n]*\(sp\)", loop[2])
                for loop in loops
            )
