# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FP8 MMA variants are offered only where the active template resolver renders them."""

from tests.compiler_host import compiler_for_target

from math import ceil

import pytest

from flagmega.targets import get_target

SM90_MMA = "kernels/quantized/block_fp8/platforms/nvidia/sm90/mma.py.jinja"


def _projection_module(n=256, k=1024):
    from flagmega import ir as fm

    class Graph(fm.Module):

        def forward(self):
            value = self.input("value", fm.tensor_type("bfloat16", (1, k)), id="value")
            weight = self.input("weight", fm.tensor_type("float8_e4m3fn", (n, k)), id="weight")
            scale = self.input("weight_scale", fm.tensor_type("float32", (ceil(n / 128), ceil(k / 128))),
                               id="weight_scale")
            output = fm.F.math.block_scaled_matmul(value, weight, scale, weight_block_n=128, weight_block_k=128,
                                                   name="projection")
            self.function("main", (value, weight, scale), (output, ))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


def _compile(target, **options):
    from flagmega.compiler import Compiler
    from flagmega.options import CompileOptions

    return Compiler(CompileOptions(target=target, **options)).compile(_projection_module()).module


def _selected_block_fp8(module):
    point, = (point for point in module.selection_points
              if any(value.id.startswith("tir.block_fp8.") for value in point.candidates))
    return point.default_candidate


def _sm120_mma_registry():
    """An extension that renders block_fp8/mma on SM120, registered like the RDNA example."""
    from flagmega.codegen.triton.templates import TritonTemplateRegistry

    class Sm120MmaRegistry(TritonTemplateRegistry):

        def resolve(self, spec):
            if (spec.kernel, spec.variant, spec.platform, spec.architecture) == ("block_fp8", "mma", "nvidia",
                                                                                 "sm120"):
                return SM90_MMA
            return super().resolve(spec)

    return Sm120MmaRegistry


@pytest.mark.parametrize("target,mma", [("nvidia-sm90", True), ("nvidia-sm120", False), ("amd-gfx1201", False)])
def test_default_selection_falls_back_to_simt_without_an_mma_template(target, mma):
    selected = _selected_block_fp8(_compile(target))
    assert selected == ("tir.block_fp8.mma" if mma else "tir.block_fp8.simt")


def test_the_cpp_backend_admits_through_the_same_templates():
    # The C++ backend has no FP8 MMA template; its FP8 calls render through Triton.
    assert _selected_block_fp8(_compile("nvidia-sm120", codegen_backend="cpp")) == "tir.block_fp8.simt"


def test_an_installed_mma_template_stays_selectable(tmp_path, monkeypatch):
    from flagmega.artifacts import write_artifact
    from flagmega.codegen.triton import tir_package

    # The target model is built before the extension is installed, as when a
    # recipe obtains its target first.
    target = get_target("nvidia-sm120")
    assert "tir.block_fp8.mma" in {value.id for value in target.triton_implementation_model.implementations}
    monkeypatch.setattr(tir_package, "TritonTemplateRegistry", _sm120_mma_registry())

    lowered = _compile("nvidia-sm120")
    assert _selected_block_fp8(lowered) == "tir.block_fp8.mma"
    path = write_artifact(lowered, tmp_path / "artifact", target="nvidia-sm120", emit_executable=True)
    assert "# flagmega-kernel: block_fp8/mma" in (path / "generated_kernels.py").read_text()


@pytest.mark.parametrize("target", ["nvidia-sm90", "nvidia-sm120", "amd-gfx1201"])
def test_an_fp8_projection_renders_on_every_fp8_target(tmp_path, target):
    from flagmega.artifacts import write_artifact

    path = write_artifact(_compile(target), tmp_path / "artifact", target=target, emit_executable=True)
    assert "# flagmega-kernel: block_fp8/" in (path / "generated_kernels.py").read_text()


def _mma_only_target():
    """A custom SM120 target with the standard implementations that prefers only block_fp8/mma."""
    from copy import copy
    from dataclasses import replace

    # Registry targets are shared; change a copy's catalog, as Compiler does.
    target = copy(get_target("nvidia-sm120"))
    model = target.triton_implementation_model
    assert "tir.block_fp8.simt" in {value.id for value in model.implementations}
    target.triton_implementation_model = replace(model, preferences={**model.preferences,
                                                                     "block_fp8": ("tir.block_fp8.mma", )})
    return target


def _add_only_module():
    from flagmega import ir as fm

    class Graph(fm.Module):

        def forward(self):
            value = self.input("value", fm.tensor_type("float32", (128, )), id="value")
            self.function("main", (value, ), (fm.F.math.add(value, value), ))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


def test_a_preference_left_without_a_renderable_id_does_not_reject_the_target(tmp_path):
    from flagmega.artifacts import load_artifact, write_artifact
    from flagmega.compiler import Compiler
    from flagmega.options import CompileOptions

    shared = get_target("nvidia-sm120").triton_implementation_model
    compiler = compiler_for_target(_mma_only_target(), CompileOptions(target="nvidia-sm120"))
    assert get_target("nvidia-sm120").triton_implementation_model is shared
    lowered = compiler.compile(_add_only_module()).module
    path = write_artifact(lowered, tmp_path / "artifact", target="nvidia-sm120", emit_executable=True)
    _, loaded = load_artifact(path)  # what `flagmega artifact verify` runs
    assert loaded.semantic_hash == lowered.semantic_hash


def test_a_used_family_without_a_renderable_default_is_reported():
    from flagmega.compiler import Compiler
    from flagmega.errors import CodegenError
    from flagmega.options import CompileOptions

    compiler = compiler_for_target(_mma_only_target(), CompileOptions(target="nvidia-sm120"))
    with pytest.raises(CodegenError, match="no default for Triton family 'block_fp8'"):
        compiler.compile(_projection_module())
