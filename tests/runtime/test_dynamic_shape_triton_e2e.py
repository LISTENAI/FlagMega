# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
import io
from contextlib import redirect_stderr, redirect_stdout

import pytest

from flagmega import cli as flagmega_cli
from flagmega import ir

HIDDEN = 128
VOCAB = 256


class DynamicModel(ir.Module):
    def forward(self):
        tokens = ir.DimVar("tokens", 2, 64)
        ids = self.input("input_ids", ir.tensor_type("int64", (tokens,)), id="input_ids")
        embedding = self.weight("embedding", ir.tensor_type("bfloat16", (VOCAB, HIDDEN)), source="checkpoint", key="embedding")
        scale = self.weight("scale", ir.tensor_type("bfloat16", (HIDDEN,)), source="checkpoint", key="scale")
        weight = self.weight("weight", ir.tensor_type("bfloat16", (HIDDEN, HIDDEN)), source="checkpoint", key="weight")
        residual = ir.F.nn.embedding(ids, embedding, padding_idx=None, name="lookup")
        norm = ir.F.nn.rms_norm(residual, scale, epsilon=1e-5, name="norm")
        product = ir.F.math.matmul(norm, weight, transpose_b=True, name="product")
        activation = ir.F.math.silu(product, name="activation")
        result = ir.F.math.add(activation, residual, name="result")
        self.function("main", (ids,), (result,))


def cli(*args):
    argv = [*map(str, args), "--json"]
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = flagmega_cli.main(argv)
    assert rc == 0, (argv, out.getvalue(), err.getvalue())


@pytest.fixture(scope="module")
def dynamic_artifact(tmp_path_factory):
    work = tmp_path_factory.mktemp("dynamic_artifact")
    module = DynamicModel(dialect="high_level", stage="imported", entry="main").build()
    checkpoint = ir.emit_module(module, work / "imported.py")
    cli("verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
    import torch
    from safetensors.torch import save_file

    rng = torch.Generator().manual_seed(8128)
    weights = {
        "embedding": torch.randn(VOCAB, HIDDEN, generator=rng).to(torch.bfloat16),
        "scale": torch.ones(HIDDEN, dtype=torch.bfloat16),
        "weight": (torch.randn(HIDDEN, HIDDEN, generator=rng) / HIDDEN**0.5).to(torch.bfloat16),
    }
    storage = work / "weights.safetensors"
    save_file(weights, storage)
    artifact = work / "artifact"
    cli("compile", "--input", checkpoint, "--target", "nvidia-sm120",
        "--checkpoint", storage, "--emit-executable", "--output", artifact)
    cli("artifact", "verify", artifact)
    return artifact, module, weights


def test_dynamic_triton_source(dynamic_artifact):
    artifact, _, _ = dynamic_artifact
    source = (artifact / "generated_kernels.py").read_text()
    tree = ast.parse(source)
    dimensions = [node for node in ast.walk(tree) if isinstance(node, ast.arg) and node.arg == "dim_tokens"]
    assert dimensions
    assert "dim_tokens: tl.constexpr" not in source
    assert "def " in source and "dim_tokens: int" in source


@pytest.mark.gpu
def test_dynamic_triton_runtime(dynamic_artifact, monkeypatch):
    import torch

    from flagmega.errors import RuntimeContractError
    from flagmega.evaluator import DictWeightResolver, TorchEvaluator
    from flagmega.runtime import load

    if not torch.cuda.is_available():
        pytest.skip("Requires an SM120 GPU")
    if torch.cuda.get_device_capability(0) != (12, 0):
        pytest.skip("The artifact targets nvidia-sm120")

    artifact, module, weights = dynamic_artifact
    reference = TorchEvaluator(DictWeightResolver(weights))
    runtime = load(artifact, device="cuda:0")
    ids = torch.arange(64, dtype=torch.int64, device="cuda:0")
    runtime.prepare(ids[:2].clone())
    assert not runtime._step_graph_compatible

    launched = [[] for _ in runtime.kernels]
    cubins = []
    try:
        for entry, (kernel, prepared) in enumerate(zip(runtime.kernels, runtime._prepared, strict=True)):
            cache = kernel.device_caches[0][0]
            assert len(cache) == 1
            compiled = prepared.compiled_kernel
            cubins.append(compiled.asm["cubin"])

            def record(x, y, z, *args, entry=entry, launch=compiled.run):
                launched[entry].append((x, y, z))
                return launch(x, y, z, *args)

            monkeypatch.setattr(compiled, "_run", record)

        for tokens in (2, 7, 17, 64):
            # Clone to give each invocation its own tightly sized storage.
            actual_ids = ids[:tokens].clone()
            assert actual_ids.untyped_storage().nbytes() == tokens * 8
            expected, = reference.run(module, {"input_ids": actual_ids.cpu()})
            returned = runtime.run(actual_ids)
            output = torch.full_like(returned, float("nan"))
            runtime.run_into(output, actual_ids)
            for actual in (returned, output):
                assert actual.shape == (tokens, HIDDEN)
                assert actual.untyped_storage().nbytes() == tokens * HIDDEN * 2
                torch.testing.assert_close(actual.cpu(), expected, atol=0.03125, rtol=0.015625)
            for kernel, cubin in zip(runtime.kernels, cubins, strict=True):
                cache = kernel.device_caches[0][0]
                assert len(cache) == 1
                assert next(iter(cache.values())).asm["cubin"] == cubin
            assert runtime.prepare_count == 1

        assert any(grids[0][0] < grids[-1][0] for grids in launched)
        for entry, spec in enumerate(runtime.codegen["kernels"]):
            if spec.get("dynamic_grid_expressions"):
                assert launched[entry] == [(x, 1, 1) for x in (1, 1, 4, 4, 9, 9, 32, 32)]
        for tokens in (1, 65):
            with pytest.raises(RuntimeContractError, match=f"tokens.*{tokens}.*outside"):
                runtime.run(torch.zeros(tokens, dtype=torch.int64, device="cuda:0"))
        with pytest.raises(RuntimeContractError, match="tokens.*conflicting"):
            runtime.run_into(torch.empty((8, HIDDEN), dtype=torch.bfloat16, device="cuda:0"), ids[:7])
    finally:
        runtime.close()


def test_dynamic_cpp_abi_and_source(dynamic_artifact, tmp_path):
    import ctypes

    from flagmega.abi.native.program_abi import ArgSlot, ArgTag
    from flagmega.abi.native.program_validation import verify_native_programs
    from flagmega.abi.package.dim_format import emit_cpp_dimension
    from flagmega.codegen.cpp.renderer import render_cpp_source_package
    from flagmega.errors import RuntimeContractError
    from flagmega.runtime.programs.cpp_programs import bind_slots

    artifact, _, _ = dynamic_artifact
    tir = ir.load_module(artifact / "ir" / "final.py")
    package = render_cpp_source_package(tir, tmp_path)
    source = (tmp_path / package["source"]).read_text()
    native = verify_native_programs(package, tir)
    entry, = [entry for entry in native["entries"] if entry.get("dynamic_grid_expressions")]
    grid_x, _, _ = entry["dynamic_grid_expressions"]
    grid_expr = emit_cpp_dimension(ir.Dimension.from_data(grid_x), symbols={"tokens": "host_dim_tokens"})
    assert f"dim3({grid_expr}, 1, 1)" in source
    assert "int32_t dim_tokens" in source
    assert "int64_t host_dim_tokens;" in source
    signature = entry["signature"]
    dimension, = [formal for formal in signature if formal["name"] == "dim_tokens"]
    assert dimension == {"name": "dim_tokens", "tag": ArgTag.I64, "c_type": "int32_t",
                         "pointer": False, "runtime_dim_bounds": [2, 64]}

    class DeviceView:
        def __init__(self, nbytes):
            self.nbytes = nbytes

        def data_ptr(self):
            return 4096

        def numel(self):
            return self.nbytes

        def element_size(self):
            return 1

    invocation, = [item for item in native["invocations"] if item["entry_id"] == entry["entry_id"]]
    bindings = invocation["argument_bindings"]
    roots = [None] * len(package["signature_arguments"])
    slots = (ArgSlot * len(signature))()
    for tokens in (2, 7, 17, 64):
        for formal, binding in zip(signature, bindings, strict=True):
            span = formal.get("min_nbytes_expression")
            nbytes = ir.Dimension.from_data(span).evaluate({"tokens": tokens}) if span else formal.get("min_nbytes", 1)
            roots[binding["source"]] = DeviceView(nbytes) if formal["pointer"] else tokens
        bind_slots(bindings, roots, signature, slots)
        assert ctypes.c_int64(slots[signature.index(dimension)].payload).value == tokens
    roots[package["signature_arguments"].index("dim_tokens")] = 65
    with pytest.raises(RuntimeContractError, match="dim_tokens.*outside"):
        bind_slots(bindings, roots, signature, slots)


@pytest.mark.parametrize("tamper", ["constexpr", "static_grid"])
def test_verify_dynamic_triton_source_rejects_staticization(dynamic_artifact, tamper):
    import json
    import re

    from flagmega.artifacts.triton_source import _verify_source
    from flagmega.errors import ArtifactError

    artifact, _, _ = dynamic_artifact
    codegen = json.loads((artifact / "artifact.json").read_text())["codegen"]
    source = (artifact / codegen["source"]).read_text()
    if tamper == "constexpr":
        source = source.replace("        dim_tokens\n", "        dim_tokens: tl.constexpr\n")
    else:
        source = re.sub(r"(def _flagmega_grid_\w+\(dim_tokens: int\):\n)    return .*", r"\1    return (32, 1, 1)", source)
    with pytest.raises(ArtifactError, match="runtime dimension|runtime grid"):
        _verify_source(ast.parse(source), codegen, codegen["kernels"])


def test_runtime_shape_unification_with_derived_axes():
    from types import SimpleNamespace

    import torch

    from flagmega.errors import RuntimeContractError
    from flagmega.runtime.programs.call_graph_runtime import BaseCallGraphRuntime

    tokens = ir.DimVar("tokens", 1, 64)
    shapes = {"derived": (tokens + 1, ir.dim(4)), "direct": (tokens, ir.dim(4))}
    runtime = BaseCallGraphRuntime.__new__(BaseCallGraphRuntime)
    runtime._runtime_dim_names = {"tokens": "dim_tokens"}
    runtime.runtime_binding = {"dim_bounds": {"tokens": [1, 64]}}
    runtime.buffer_plan = SimpleNamespace(
        buffer_map={name: SimpleNamespace(dtype=ir.DType.FLOAT32) for name in shapes},
    )
    runtime._external_shapes = tuple(
        ({"name": name, "buffer": name, "capacity_shape": [axis.maximum for axis in shape],
          "strides": [4, 1]}, shape)
        for name, shape in shapes.items()
    )
    for size in (1, 7, 64):
        bound = {"derived": torch.empty(size + 1, 4), "direct": torch.empty(size, 4)}
        assert runtime._resolve_runtime_dims(bound) == {"tokens": size}
    with pytest.raises(RuntimeContractError, match="requires shape"):
        runtime._resolve_runtime_dims({"derived": torch.empty(7, 4), "direct": torch.empty(7, 4)})
    with pytest.raises(RuntimeContractError, match="requires strides"):
        runtime._resolve_runtime_dims({"direct": torch.empty_strided((1, 4), (8, 1))})
    with pytest.raises(RuntimeContractError, match="No external tensor axis"):
        runtime._resolve_runtime_dims({"derived": torch.empty(8, 4)})


def test_symbolic_work_with_fixed_tile_count():
    recipe = ir.TaskLaunchRecipe(ir.DimVar("tokens", 2, 64), 64, ir.KernelProgramKind.ORDINARY)
    assert recipe.resolve(sm_count=32) == (1, 1, 1)
