# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
import json
import runpy
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from flagmega import ir

KERNELS = (Path(__file__).resolve().parents[3] / "examples/04-qwen4-35b-a3b"
           / "nvidia-rtx5060ti-nvfp4/benchmark/kernels")
GRAPHS = runpy.run_path(str(KERNELS / "_prefill_graphs.py"))


def cli(*args):
    command = [sys.executable, "-m", "flagmega", *map(str, args), "--json"]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, (command, result.stdout, result.stderr)


def compile_graph(path, graph, *, decode=False):
    path.mkdir(parents=True, exist_ok=True)
    checkpoint = ir.emit_module(graph, path / "imported.py")
    cli("verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
    artifact = path / "artifact"
    placement = ("--placement", "x=1/b") if decode else ()
    cli("compile", "--input", checkpoint, "--target", "nvidia-sm120", "--topology", "nvidia-rtx5060ti",
        *placement, "--emit-executable", "--output", artifact)
    cli("artifact", "verify", artifact)
    return artifact


def _rendered_programs(artifact):
    return "\n".join(source.read_text() for source in sorted((artifact / "program_sources").glob("*.py")))


def _compile_dynamic_slice(tmp_path):
    tokens = ir.DimVar("tokens", 2, 2048)

    class RowSlice(ir.Module):
        def forward(self):
            x = self.input("x", ir.tensor_type("float32", (tokens, 3584)))
            sliced = ir.F.tensors.slice(x, starts=(512,), ends=(2560,), axes=(1,))
            self.function("slice_rows", (x,), (sliced,))
            value = self.input("value", x.type)
            result = ir.F.builtin.call(value, callee="slice_rows", result_type=sliced.type)
            self.function("main", (value,), (result,))

    graph = RowSlice(dialect="high_level", stage="imported", entry="main").build()
    return compile_graph(tmp_path, graph)


def test_dynamic_prefill_slice_uses_wide_ctas(tmp_path):
    artifact = _compile_dynamic_slice(tmp_path)
    kernels = json.loads((artifact / "program_abi.json").read_text())["kernels"]
    launch, = kernels
    assert launch["launch_recipe"]["tile_size"] == 1024
    assert launch["grid"] == [4096, 1, 1]
    assert "tl.arange(0, 1024)" in _rendered_programs(artifact)


@pytest.mark.gpu
def test_wide_prefill_slice_preserves_values(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    from flagmega.runtime import load

    with load(_compile_dynamic_slice(tmp_path), device="cuda:0") as runtime:
        for rows in (3, 32, 127, 1024, 2048):
            source = torch.randn(rows, 3584, device="cuda")
            assert torch.equal(runtime.run(source), source[:, 512:2560])
        assert runtime.resource_report["spill_bytes"] == 0


@pytest.mark.parametrize("suite", ["gdn", "qsa"])
def test_dynamic_prefill_compiles(tmp_path, suite):
    artifact = compile_graph(tmp_path, GRAPHS[f"{suite}_graph"]())
    source = _rendered_programs(artifact)
    tree = ast.parse(source)
    dim_args = [node for node in ast.walk(tree) if isinstance(node, ast.arg) and node.arg == "dim_tokens"]
    assert dim_args and all(node.annotation is None or ast.unparse(node.annotation) == "int" for node in dim_args)
    assert any(node.arg == "do_not_specialize" and "dim_tokens" in ast.literal_eval(node.value)
               for node in ast.walk(tree) if isinstance(node, ast.keyword))

    kernels = json.loads((artifact / "program_abi.json").read_text())["kernels"]
    assert all(not launch["requires_grid_wide_sync"] for launch in kernels)
    if suite == "gdn":
        assert "gdn_convolution/sm120_prefill" in source
        assert "sm120_chunked_wy" in source and "tl.dot" in source
        assert [tuple(launch["grid"]) for launch in kernels] == [(128, 1, 1), (2048, 1, 1), (128, 1, 1), (2048, 1, 1)]
    else:
        for family in ("rotary_embedding", "rms_norm_rope", "update_paged_attention_kv_cache", "qsa_indexer"):
            assert f"{family}/sm120_prefill" in source
        assert "sm120_paged_flash" in source and "tl.dot" in source
        wrapper = ast.parse((artifact / "generated_kernels.py").read_text())
        grids = [node for node in ast.walk(wrapper) if isinstance(node, ast.FunctionDef)
                 and node.name.startswith("_flagmega_grid_")]
        assert grids and all(node.args.args[0].arg == "dim_tokens" for node in grids)
        from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

        dynamic = [launch for launch in kernels if "dynamic_grid_expressions" in launch]
        assert len(dynamic) >= 7
        flash = next(
            launch for launch in dynamic
            if "dsa_paged_attention/sm120_paged_flash (local_shard)" in (
                artifact / "program_sources" / f'{launch["entry_symbol"]}.py'
            ).read_text()
        )
        recipe = TaskLaunchRecipe.from_data(flash["launch_recipe"])
        assert recipe.resolve(sm_count=36, runtime_dims={"tokens": 17}) == (5, 1, 1)
        assert recipe.resolve(sm_count=36, runtime_dims={"tokens": 128}) == (32, 1, 1)
        assert sum(launch.get("entry_symbol", "").endswith("_metadata") for launch in kernels) == 3


@pytest.mark.parametrize("suite", ["gdn", "qsa"])
def test_single_token_keeps_decode_path(tmp_path, suite):
    artifact = compile_graph(tmp_path, GRAPHS[f"{suite}_graph"](1), decode=True)
    source = (artifact / "generated_kernels.py").read_text()
    assert "sm120_prefill" not in source
    assert "sm120_chunked_wy" not in source
    assert "sm120_token_scan" not in source
    assert "sm120_paged_flash" not in source


@pytest.mark.gpu
@pytest.mark.nvidia
@pytest.mark.parametrize("suite", ["gdn", "qsa"])
def test_gpu_prefill_decode_parity(tmp_path, monkeypatch, suite):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
        pytest.skip("Requires an SM120 CUDA device")

    monkeypatch.syspath_prepend(str(KERNELS))
    from _prefill_bench import PARITY_LENGTHS, PAST_LENGTHS, parity

    from flagmega.runtime import load

    build = GRAPHS[f"{suite}_graph"]
    candidate = compile_graph(tmp_path / "candidate", build())
    decode = compile_graph(tmp_path / "decode", build(1), decode=True)
    with closing(load(candidate, device="cuda:0")) as candidate_runtime, closing(
            load(decode, device="cuda:0")) as decode_runtime:
        errors = {
            (t, past): parity(suite, candidate_runtime, decode_runtime, t, past, "cuda:0")
            for past in PAST_LENGTHS[suite] for t in PARITY_LENGTHS
        }
    assert not any(errors.values()), errors


@pytest.mark.gpu
@pytest.mark.nvidia
def test_gpu_chunked_wy_collinear_keys_match_decode(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
        pytest.skip("Requires an SM120 CUDA device")

    monkeypatch.syspath_prepend(str(KERNELS))
    import _prefill_bench
    from flagmega.runtime import load

    original_inputs = _prefill_bench._inputs

    def collinear_inputs(*args):
        arrays, state, outputs = original_inputs(*args)
        qkv, _, beta, decay, convolution, a_log, dt_bias, _ = arrays
        qkv[:, 2048:4096].fill_(1.0)
        beta.fill_(10.0)
        decay.zero_()
        convolution.zero_()
        convolution[:, -1].fill_(1.0)
        a_log.zero_()
        dt_bias.fill_(-20.0)
        state[0].zero_()
        return arrays, state, outputs

    monkeypatch.setattr(_prefill_bench, "_inputs", collinear_inputs)
    build = GRAPHS["gdn_graph"]
    candidate = compile_graph(tmp_path / "candidate", build())
    decode = compile_graph(tmp_path / "decode", build(1), decode=True)
    with closing(load(candidate, device="cuda:0")) as candidate_runtime, closing(
            load(decode, device="cuda:0")) as decode_runtime:
        failures = _prefill_bench.parity("gdn", candidate_runtime, decode_runtime, 32, 0, "cuda:0")
    assert not failures, failures
