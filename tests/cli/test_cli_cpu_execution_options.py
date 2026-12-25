# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Public CLI contract for the cpu-aarch64 C++ route.

`compile` exposes --execution-policy / --worker-count / --weight-quantization and
passes them through CompileOptions into the rebuilt target; cpu-aarch64 defaults
to the C++ backend (not triton), while GPU targets keep their triton default.
These assertions exercise the whole parse -> _options -> compiler_host -> target
chain without compiling a model, so they run on any host.
"""

import pytest

from flagmega.cli import _options, _parser
from flagmega.compiler import Compiler
from flagmega.errors import CodegenError
from flagmega.options import CompileOptions
from flagmega.targets.cpu.aarch64.target import CpuAarch64Target


def _parse(command, *flags):
    return _parser().parse_args([*command.split(), "--input", "in.py", "--output", "out", *flags])


def test_cpu_aarch64_defaults_to_the_cpp_backend():
    options = _options(_parse("compile", "--target", "cpu-aarch64"))
    assert options.codegen_backend == "cpp"
    assert options.execution_policy is None
    assert options.worker_count is None
    assert options.weight_quantization is None
    assert Compiler(options).target.codegen_backend == "cpp"


def test_cpu_execution_options_pass_through_to_the_target():
    options = _options(_parse(
        "compile", "--target", "cpu-aarch64",
        "--execution-policy", "cpu-worker/v1", "--worker-count", "2", "--weight-quantization", "int8",
    ))
    assert options.codegen_backend == "cpp"
    assert options.execution_policy == "cpu-worker/v1"
    assert options.worker_count == 2
    assert options.weight_quantization == "int8"
    target = Compiler(options).target
    assert target.codegen_backend == "cpp"
    assert target.execution_policy == "cpu-worker/v1"
    assert target.worker_count == 2
    assert target.weight_quantization == "int8"
    assert target.execution_metadata() == {
        "execution_policy": "cpu-worker/v1", "worker_count": 2, "weight_quantization": "int8",
    }


def test_emulated_grid_policy_resolves_zero_workers():
    options = _options(_parse("compile", "--target", "cpu-aarch64", "--execution-policy", "emulated-grid/v1"))
    target = Compiler(options).target
    assert target.execution_policy == "emulated-grid/v1"
    assert target.worker_count == 0
    assert target.codegen_backend == "cpp"
    assert target.execution_metadata() == {"execution_policy": "emulated-grid/v1", "worker_count": 0}


def test_bf16_weight_quantization_records_no_mode():
    options = _options(_parse("compile", "--target", "cpu-aarch64", "--weight-quantization", "bf16"))
    assert options.weight_quantization == "bf16"
    target = Compiler(options).target
    assert target.weight_quantization is None
    assert target.execution_policy == "cpu-worker/v1"
    assert target.worker_count >= 1
    assert "weight_quantization" not in target.execution_metadata()


def test_gpu_target_keeps_the_triton_default():
    options = _options(_parse("compile", "--target", "nvidia-sm90"))
    assert options.codegen_backend == "triton"
    assert options.execution_policy is None
    assert Compiler(options).target.codegen_backend == "triton"


@pytest.mark.parametrize(("flag", "value"), [
    ("--execution-policy", "bogus"), ("--weight-quantization", "int4"),
])
def test_invalid_choices_are_rejected_by_the_parser(flag, value):
    with pytest.raises(SystemExit) as error:
        _parse("compile", "--target", "cpu-aarch64", flag, value)
    assert error.value.code == 2


def test_worker_count_requires_the_worker_policy():
    with pytest.raises(ValueError, match="worker_count requires execution_policy"):
        Compiler(CompileOptions(target="cpu-aarch64", execution_policy="emulated-grid/v1", worker_count=2)).target


def test_int8_weights_require_the_worker_policy():
    with pytest.raises(ValueError, match="int8 weights require the cpu-worker/v1"):
        Compiler(CompileOptions(target="cpu-aarch64", execution_policy="emulated-grid/v1",
                                weight_quantization="int8")).target


def test_target_rejects_a_non_cpp_backend():
    with pytest.raises(CodegenError, match="cpu-aarch64 requires the C\\+\\+ backend"):
        CpuAarch64Target(codegen_backend="triton")
    assert CpuAarch64Target().codegen_backend == "cpp"
    assert CpuAarch64Target(codegen_backend="cpp").codegen_backend == "cpp"


def test_reconfiguration_preserves_the_cpp_backend():
    target = CpuAarch64Target()
    assert target.with_execution_policy("cpu-worker/v1", worker_count=4).codegen_backend == "cpp"
    assert target.with_weight_quantization("int8").codegen_backend == "cpp"