# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""An executable can be verified and loaded without compiler packages."""

import os
import re
import shutil
import subprocess
import sys

import pytest

from flagmega import ir
from flagmega.artifacts import write_artifact
from flagmega.compiler import Compiler
from flagmega.options import CompileOptions


@pytest.mark.parametrize("quantized", [False, True], ids=["elementwise", "quantized"])
def test_runtime_loads_verified_triton_artifact_without_compiler(tmp_path, quantized):
    if quantized:
        from tests.codegen.triton.kernels.block_fp8.test_hc_epilogue_fusion import _compile

        module = _compile("IQ4_XS", False)
    else:
        module = _compile_elementwise()
    artifact = write_artifact(module, tmp_path / "artifact", target="nvidia-sm90", emit_executable=True)
    _load_in_isolated_process(artifact, quantized)


def _compile_elementwise(backend="triton"):
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    tensor = ir.tensor_type("float32", (16,))
    x = builder.var("x", tensor, id="x")
    result = builder.call("math.add", (x, x), tensor)
    builder.function("main", (x,), (result,))
    return Compiler(CompileOptions(target="nvidia-sm90", codegen_backend=backend)).compile(builder.build(entry="main")).module


def test_runtime_verifies_cpp_library_without_compiler(tmp_path, monkeypatch):
    from flagmega.codegen.cpp import package

    cxx = shutil.which("c++")
    if cxx is None:
        pytest.skip("requires a host C++ compiler")

    def build_test_library(source, destination, **kwargs):
        text = source.read_text()
        [count] = re.findall(r'int flagmega_argument_count\(\)\s*{\s*return (\d+);', text)
        version = 2  # NVIDIA launch ABI, including the scratch argument.
        declarations = [
            f'extern "C" int flagmega_argument_count() {{ return {count}; }}',
            f'extern "C" int flagmega_abi_version() {{ return {version}; }}',
        ]
        probe = tmp_path / "probe.cpp"
        probe.write_text("\n".join([
            *declarations,
            'extern "C" int flagmega_launch(void **, void *, void *) { return 0; }',
            'extern "C" int flagmega_resource_info(int *) { return 0; }',
        ]))
        subprocess.run([cxx, "-shared", "-fPIC", str(probe), "-o", str(destination)], check=True)
        return destination

    monkeypatch.setattr(package, "build_cpp_package", build_test_library)
    artifact = write_artifact(_compile_elementwise("cpp"), tmp_path / "artifact",
                              target="nvidia-sm90", emit_executable=True, codegen_backend="cpp")
    _load_in_isolated_process(artifact, False, backend="cpp")


def _load_in_isolated_process(artifact, quantized, *, backend="triton"):

    script = """
import importlib.abc
import sys

blocked = tuple(f"flagmega.{name}" for name in (
    "codegen", "passes", "rules", "egraph", "targets", "importer",
    "evaluator", "compiler", "stages",
))

def is_blocked(name):
    return any(name == prefix or name.startswith(prefix + ".") for prefix in blocked)

class BlockCompilerImportsFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if is_blocked(fullname):
            raise AssertionError(f"Runtime attempted to import {fullname}")

sys.meta_path.insert(0, BlockCompilerImportsFinder())
import flagmega.runtime
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
recipe = TaskLaunchRecipe.from_data({
    "schema": "flagmega.r006-glu-transport-row/v1",
    "work_size": 17408,
    "tile_size": 1,
    "program_kind": "persistent",
    "max_ctas": 36,
    "ctas_per_sm": 1,
    "capacity": 2,
    "whole_row": False,
})
assert recipe.resolve(sm_count=36) == (36, 1, 1)

from flagmega.runtime.programs.call_graph_runtime import BaseCallGraphRuntime
from flagmega.runtime.backends.cpp.runtime import CppCallGraphRuntime
from flagmega.runtime.backends.triton.runtime import TritonCallGraphRuntime
from flagmega.errors import RuntimeContractError

from flagmega.artifacts import load_artifact
manifest, module = load_artifact(sys.argv[1])
assert manifest["codegen_backend"] == sys.argv[3]
runtime = flagmega.runtime.load(sys.argv[1])
assert isinstance(runtime, BaseCallGraphRuntime)
assert CppCallGraphRuntime.__bases__ == TritonCallGraphRuntime.__bases__ == (BaseCallGraphRuntime,)
assert runtime.package_descriptor.abi.entry == "main"
assert runtime.prepare_arguments
if sys.argv[3] == "cpp":
    assert isinstance(runtime, CppCallGraphRuntime)
    library = runtime._cpp_library()
    assert library.abi_version == manifest["codegen"]["launch_abi_version"]
    assert library.argument_count == len(runtime.runtime_binding["signature"])
elif sys.argv[2] == "True":
    assert runtime._kernel_launch_specs()
    assert any(name.startswith("flagmega.runtime.backends.triton.kernels.") for name in sys.modules)
else:
    assert len(runtime.prepare_arguments) == 1
try:
    runtime._validate_external_arguments(())
except RuntimeContractError:
    pass
else:
    raise AssertionError("Runtime accepted missing external arguments")
assert not any(map(is_blocked, sys.modules))
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(artifact), str(quantized), backend],
        capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
