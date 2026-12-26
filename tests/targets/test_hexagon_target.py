# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The Hexagon targets: one shared base, one capability value per architecture."""

import json
from pathlib import Path

import pytest

from flagmega import ir
from flagmega.cli import main as cli_main
from flagmega.codegen.cpp.build import _HEXAGON_BUILD_DEFAULTS
from flagmega.codegen.cpp.hexagon_fusion import apply_hexagon_fusions
from flagmega.errors import CodegenError, IRSchemaError
from flagmega.hosting import CompilerHost
from flagmega.options import CompileOptions
from flagmega.query import build_codebase_graph, query_target
from flagmega.targets import get_target
from flagmega.targets.hexagon import HEXAGON_V73, HEXAGON_V81, HexagonCapability, HexagonTarget

CAPABILITIES = (HEXAGON_V73, HEXAGON_V81)
ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("capability", CAPABILITIES, ids=lambda c: c.arch)
def test_target_names_its_architecture(capability):
    target = get_target(capability.target_name)
    assert isinstance(target, HexagonTarget)
    assert target.name == f"hexagon-{capability.arch}"
    assert target.default_capability == capability
    assert target.codegen_backend == "cpp"
    with pytest.raises(CodegenError, match="C\\+\\+ backend"):
        type(target)(codegen_backend="triton")


def test_every_target_has_a_toolchain():
    assert set(_HEXAGON_BUILD_DEFAULTS) == {capability.arch for capability in CAPABILITIES}


@pytest.mark.parametrize("capability", CAPABILITIES, ids=lambda c: c.arch)
def test_query_target_exposes_hexagon(capability):
    graph = build_codebase_graph(ROOT)
    names = {item["name"] for item in query_target(graph, ROOT)["targets"]}
    assert capability.target_name in names
    info = query_target(graph, ROOT, capability.target_name)
    assert info["vendor"] == "hexagon"
    assert info["arch"] == capability.arch
    assert info["path"].endswith(f"/hexagon/{capability.arch}/target.py")
    assert info["machines"]
    assert info["capabilities"]
    assert info["catalogs"]
    assert info["native_assets"]


def test_minimal_hexagon_compile_defaults_to_cpp_and_verifies_execution_plan(tmp_path):
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    vec = ir.tensor_type("float32", (1, 32))
    x = builder.var("x", vec, id="x")
    y = builder.call("math.silu", (x,), vec, id="y")
    builder.function("main", (x,), (y,))
    imported = tmp_path / "minimal.py"
    ir.emit_module(builder.build(entry="main"), imported)

    # CompilerHost session defaults codegen_backend to cpp without explicit flags.
    host = CompilerHost.create_default()
    session = host.create_session(CompileOptions(target="hexagon-v81"))
    assert session.codegen_backend is not None
    assert session.codegen_backend.name == "cpp"

    # Minimal CLI compile without --codegen-backend produces a verified C++ artifact.
    artifact = tmp_path / "artifact"
    assert cli_main([
        "compile", "--input", str(imported), "--target", "hexagon-v81",
        "--output", str(artifact), "--json",
    ]) == 0
    assert cli_main(["artifact", "verify", str(artifact), "--json"]) == 0

    # Source-only executable C++ artifact records & verifies hexagon_execution_plan.
    from flagmega.artifacts import load_artifact, write_artifact
    from flagmega.compiler import Compiler
    from flagmega.errors import ArtifactError

    compiled = Compiler(CompileOptions(target="hexagon-v81")).compile(ir.load_module(imported)).module
    exec_art = tmp_path / "exec_artifact"
    write_artifact(
        compiled, exec_art, target="hexagon-v81", emit_executable=True,
        codegen_backend="cpp", cpp_build_library=False,
    )
    manifest, _ = load_artifact(exec_art, backend=host.codegen_backends.get("cpp"))
    plan = manifest["codegen"]["hexagon_execution_plan"]
    assert plan["schema"] == "hexagon-execution-plan/v1"
    assert "skip-head/v1" in plan["launch_flags"]

    # Tampering the execution plan must fail artifact verification.
    manifest["codegen"]["hexagon_execution_plan"]["launch_flags"] = []
    (exec_art / "artifact.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ArtifactError):
        load_artifact(exec_art, backend=host.codegen_backends.get("cpp"))


def test_skip_head_uses_structured_outputs_not_generated_symbol_names():
    descriptor = {
        "runtime_binding": {
            "values": [
                {"role": "parameter", "value": "hidden", "runtime_argument": "hidden"},
                {"role": "result", "value": "logits", "runtime_argument": "logits"},
                {"role": "result", "value": "next_token", "runtime_argument": "next_token"},
            ],
        },
        "render_calls": [
            {
                "symbol": "_fn_call_0_opaque_proj",
                "call": "opaque_proj",
                "ordinal": 0,
                "family": "block_fp8",
                "variant": "simt",
                "outputs": [{"buffers": [{"runtime_argument": "logits"}]}],
            },
            {
                "symbol": "_fn_call_1_opaque_sample",
                "call": "opaque_sample",
                "ordinal": 1,
                "family": "greedy_sample",
                "variant": "distributed_argmax",
                "outputs": [{"buffers": [{"runtime_argument": "next_token"}]}],
            },
        ],
        "entry_events": [
            {"kind": "tir.kernel_call", "call": "opaque_proj", "symbol": "_fn_call_0_opaque_proj"},
            {"kind": "tir.kernel_call", "call": "opaque_sample", "symbol": "_fn_call_1_opaque_sample"},
        ],
    }
    apply_hexagon_fusions(descriptor)
    assert all(ev.get("hexagon_skip_head") is True for ev in descriptor["entry_events"])
    plan = descriptor["hexagon_execution_plan"]
    assert [item["call"] for item in plan["skip_head_events"]] == ["opaque_proj", "opaque_sample"]


@pytest.mark.parametrize("target", ["hexagon-v73", "hexagon-v81"])
def test_skip_head_guards_both_logits_and_sampler_on_real_abi(tmp_path, target):
    pytest.importorskip("gguf")
    pytest.importorskip("torch")
    from flagmega.artifacts import load_artifact, write_artifact
    from flagmega.compiler import Compiler
    from flagmega.importer import InPlaceGGUFCheckpoint, Qwen4ExpImporter
    from tests.importer.test_qwen4_exp import qwen4_gguf

    gguf_path = qwen4_gguf.__wrapped__(tmp_path)
    ckpt = InPlaceGGUFCheckpoint(gguf_path)
    module = Qwen4ExpImporter(
        ckpt,
        layers=(1,),
        part="suffix",
        num_blocks=1,
        block_size=256,
        execution_phase="prefill",
        num_tokens=8,
        last_logits=True,
        numerics="hexagon-prefill-fp16-softmax",
    ).import_module()
    compiled = Compiler(CompileOptions(target=target, bufferize_opt_level="optimized")).compile(module).module
    art_dir = tmp_path / f"prefill-{target}"
    write_artifact(
        compiled,
        art_dir,
        target=target,
        checkpoint=ckpt,
        emit_executable=True,
        codegen_backend="cpp",
        cpp_build_library=False,
    )
    host = CompilerHost.create_default()
    manifest, _ = load_artifact(art_dir, backend=host.codegen_backends.get("cpp"))
    skip_events = manifest["codegen"]["hexagon_execution_plan"]["skip_head_events"]
    assert [ev["call"] for ev in skip_events] == ["logits", "next_token"]

    cpp_source = (art_dir / manifest["codegen"]["source"]).read_text(encoding="utf-8")
    for ev in skip_events:
        assert f"if (!(ftt_hexagon_launch_flags & 1)) {ev['symbol']}(" in cpp_source


@pytest.mark.full_model
def test_cli_import_and_compile_in_place_gguf_qwen4(tmp_path):
    pytest.importorskip("gguf")
    pytest.importorskip("torch")
    from tests.importer.test_qwen4_exp import qwen4_gguf

    gguf_path = qwen4_gguf.__wrapped__(tmp_path)
    imported_ir = tmp_path / "qwen4_imported.py"
    assert cli_main([
        "import", "--model", str(gguf_path), "--full-model", "--in-place-gguf",
        "--output", str(imported_ir), "--json",
    ]) == 0
    assert imported_ir.is_file()

    art_dir = tmp_path / "qwen4_art"
    assert cli_main([
        "compile", "--model", str(gguf_path), "--full-model", "--in-place-gguf",
        "--target", "hexagon-v81", "--output", str(art_dir), "--json",
    ]) == 0
    assert cli_main(["artifact", "verify", str(art_dir), "--json"]) == 0


def test_compiler_host_registers_gguf_importers():
    host = CompilerHost.create_default()
    for config, expected in (
        ({"model_type": "minicpm5_moe"}, "minicpm5_moe"),
        ({"architectures": ["MiniCPM5MoEForCausalLM"]}, "minicpm5_moe"),
        ({"model_type": "qwen3_5_moe"}, "qwen3.5_moe"),
        ({"model_type": "qwen4exp"}, "qwen4_moe"),
    ):
        spec = host.importers.resolve(config, full_model=True)
        assert spec.name == expected


@pytest.mark.parametrize("capability", CAPABILITIES, ids=lambda c: c.arch)
def test_capability_round_trip(capability):
    assert HexagonCapability.from_data(capability.to_data()) == capability
    assert capability.supports({"hvx", "hmx_fp16"})
    assert capability.missing({"hvx", "hmx_bf16"}) == ("hmx_bf16",)


@pytest.mark.parametrize("arch", ["81", "v", "vx", ""])
def test_capability_rejects_a_malformed_architecture(arch):
    with pytest.raises(IRSchemaError):
        HexagonCapability(arch)
