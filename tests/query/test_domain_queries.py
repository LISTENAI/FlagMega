# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
from pathlib import Path

import pytest

from flagmega.query import (
    build_codebase_graph,
    query_deps,
    query_ext,
    query_op,
    query_recipe,
    query_stage,
    query_symbols,
    query_target,
    query_where,
)
from flagmega.query.registries import _stage_symbols

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def graph():
    return build_codebase_graph(ROOT)


def test_operator_definitions_and_references(graph):
    result = query_op(graph, ROOT, "nn.rms_norm")
    definition, = result["definitions"]
    assert definition["class"] == "RMSNorm"
    assert [item["name"] for item in definition["parameters"]] == ["value", "weight"]
    assert "epsilon" in [item["name"] for item in definition["attributes"]]
    assert any(row["path"].endswith("providers/nn/norm.py") for row in result["evaluator_providers"])
    assert any(row["path"].endswith("decompose_rms_norm.py") for row in result["rewrite_rules"])
    assert any(row["path"].endswith("candidates/norm/rms_norm.py") for row in result["candidates"])
    assert any(row["path"].endswith("kernels/norm/rms_norm/local.py.jinja") for row in result["templates"])
    assert result["tests"]
    packed = query_op(graph, ROOT, "ftt.packed_matmul")
    assert packed["definitions"][0]["path"].startswith("src/flagmega/dialects/ftt/ops/")
    assert any(op["id"] == "nn.rms_norm" for op in query_op(graph, ROOT, "rms_norm")["definitions"])


@pytest.mark.parametrize(("name", "architecture"), [
    ("nvidia-sm120", "sm120"), ("nvidia-sm90", "sm90"), ("amd-gfx1100", "gfx1100"),
    ("ascend-910", "c220"), ("iluvatar-bi-v150", "bi_v150"), ("iluvatar-mr100", "mr100"),
])
def test_target_platform_resolution(graph, name, architecture):
    assert name in {item["name"] for item in query_target(graph, ROOT)["targets"]}
    result = query_target(graph, ROOT, name)
    assert result["arch"] == architecture
    assert result["path"].endswith(f"/{architecture}/target.py")
    assert result["machines"]
    assert result["capabilities"]
    assert result["catalogs"]
    assert result["device_hal"][0]["path"].endswith(f"/{result['vendor']}/hal.py")
    assert result["tests"]
    test_groups = [not item["path"].startswith("tests/targets/") for item in result["tests"]]
    assert test_groups == sorted(test_groups)
    if architecture in {"sm90", "sm120"}:
        assert test_groups[0] is False
    if architecture == "sm120":
        for key in ("policies", "target_passes", "microkernels", "templates", "native_assets"):
            assert result[key], key


def test_stage_pipeline_and_dialects(graph):
    result = query_stage(graph, ROOT)
    stages = result["stages"]
    assert len(stages) >= 46
    assert stages[0]["name"] == "bind-shape-buckets"
    assert [stage["order"] for stage in stages] == list(range(1, len(stages) + 1))
    proposal = query_stage(graph, ROOT, "select-tir-variants")
    assert proposal["name"] == "propose-tir" and proposal["selection_point"]
    assert proposal["passes"]
    lowered = query_stage(graph, ROOT, "lower-tir")
    assert (lowered["input_dialect"], lowered["output_dialect"]) == ("high_level", "semantic_tir")
    buffered = query_stage(graph, ROOT, "bufferize")
    assert (buffered["input_dialect"], buffered["output_dialect"]) == ("semantic_tir", "bufferized_tir")
    assert proposal["order"] < lowered["order"] < buffered["order"]
    extension = query_stage(graph, ROOT, "form-dsa-attention")
    assert extension["target_registrations"] and extension["order"] < proposal["order"]
    assert any(item["name"].endswith(".bufferize") for item in buffered["passes"])


def test_stage_passes_exclude_annotations(graph):
    lowered = query_stage(graph, ROOT, "lower-tir")
    assert any(item["name"].endswith(".lower_to_tir") for item in lowered["passes"])
    schema_classes = {(module.path, cls.line) for module in graph.modules.values()
                      if module.domain in {"contracts", "ir", "errors"} for cls in module.classes}
    for stage in [lowered, *query_stage(graph, ROOT)["stages"]]:
        assert not [item for item in stage["passes"] if (item["path"], item["line"]) in schema_classes], stage["name"]
    frozen = query_stage(graph, ROOT, "pre-distribution-freeze")
    assert any(item["name"] == "verify_module" for item in frozen["passes"])


def test_stage_helper_expansion_walks_executable_bodies():
    helper, = ast.parse("""\
@decorator
async def helper(value: Argument = default) -> Result:
    state: Local = prepare(value)
    return (lambda param=lambda_default: target.transform(param))(state)
""").body
    names, hooks = _stage_symbols([ast.Name(id="helper", ctx=ast.Load())], {"helper": helper})
    assert names.isdisjoint({"decorator", "Argument", "default", "Result", "Local", "lambda_default"})
    assert {"prepare", "transform"} <= names
    assert hooks == {"transform"}


def test_extension_base_classes_and_registrations(graph):
    entries = query_ext(graph, ROOT)["extensions"]
    assert {"CompilerHost", "RuntimeHost", "DeviceHal", "CodegenBackend",
            "TargetPipelineExtension", "BaseCallGraphRuntime"}.issubset({entry["name"] for entry in entries})
    backend = query_ext(graph, ROOT, "CodegenBackend")
    assert backend["is_protocol"]
    assert {row["name"] for row in backend["registrations"]} == {"CppCodegenBackend", "TritonCodegenBackend"}
    assert all(method["path"].endswith("contracts/codegen.py") and method["line"] for method in backend["methods"])
    hal = query_ext(graph, ROOT, "flagmega.runtime.hal.base.DeviceHal")
    assert {row["name"] for row in hal["registrations"]} >= {"NvidiaDeviceHal", "AmdDeviceHal"}
    runtime = query_ext(graph, ROOT, "BaseCallGraphRuntime")
    assert {item["name"] for item in runtime["subclasses"]} >= {
        "CppCallGraphRuntime", "TritonCallGraphRuntime", "GeneratedTirSingleTensorModule",
    }


def test_primary_extension_implementations_and_registrations(graph):
    entries = {item["name"]: item for item in query_ext(graph, ROOT)["extensions"]}
    targets = entries["Target"]
    assert {row["name"] for row in targets["registrations"]} == {
        row["class"] for row in query_target(graph, ROOT)["targets"]
    }
    assert {row["name"] for row in targets["implementations"]} >= {"FttTarget", "PyFttTarget"}
    expected = {
        "TargetMachine": {"NvidiaSm120Machine", "AmdGfx1201Machine"},
        "TargetCapability": {"Sm120Capability", "AmdCapability"},
        "EvaluateProvider": {"_FunctionProvider"},
        "EvaluateDispatcher": {"EvaluateProviderRegistry"},
        "ImplementationCatalog": {"TritonImplementationModel"},
        "TirSelectionPolicy": {"TritonTirSelectionPolicy"},
        "TirLoweringPolicy": {"TritonTirLoweringPolicy"},
        "MicrokernelSelectionPolicy": {"TritonMicroKernelSelectionPolicy"},
        "WorkspaceAnnotator": {"attach_workspace_requirements"},
    }
    for name, implementations in expected.items():
        assert implementations <= {row["name"] for row in entries[name]["implementations"]}, name
    assert {row["name"] for row in entries["TirSelectionPolicy"]["implementations"]} == {"TritonTirSelectionPolicy"}
    assert {row["name"] for row in entries["StageRegistryProtocol"]["implementations"]} == {"StageRegistry"}
    assert any(row["path"].endswith("providers/nn/norm.py") for row in entries["EvaluateProvider"]["registrations"])
    pipeline = entries["TargetPipelineExtension"]["registrations"]
    assert any(row["name"] == "PreTIRProposalPasses" for row in pipeline)
    stage = query_stage(graph, ROOT, "form-dsa-attention")
    assert any({**row, "stage": stage["name"]} in pipeline for row in stage["target_registrations"])
    for host, factory in (("CompilerHost", "default_compiler_host"), ("RuntimeHost", "default_runtime_host")):
        assert {row["name"] for row in entries[host]["registrations"]} == {f"{host}.create_default", factory}


def test_placement_and_recipes():
    placement = query_where("microkernel", "nvidia/sm120", "quantized")
    assert placement["directory"] == "src/flagmega/codegen/triton/microkernels/quantized/platforms/nvidia/sm120"
    assert placement["layer"] == "L4" and placement["allowed_import_layers"] == ["L0", "L1", "L2", "L4"]
    assert query_where("renderer", category="quantized", dtype="iq4_xs_q8_1")["directory"].endswith(
        "/renderers/quantized/iq4_xs_q8_1"
    )
    assert query_where("runtime-kernel")["directory"].endswith("/kernels/portable")
    catalog = query_where("catalog", "nvidia/sm120")
    assert catalog["directory"].endswith("/catalogs/platforms/nvidia") and catalog["filename"] == "sm120.py"
    assert query_where("target-pass", "ascend/c220")["filename"] == "<verb>_<name>.py"
    assert query_where("test")["layer"] is None
    expected = {"add-op", "add-microkernel", "add-target", "add-quant-format", "add-pass", "add-importer"}
    assert {entry["id"] for entry in query_recipe()["recipes"]} == expected
    for task in expected:
        recipe = query_recipe(task)
        assert [step["step"] for step in recipe["steps"]] == list(range(1, len(recipe["steps"]) + 1))
        assert all((ROOT / step["example"]).exists() for step in recipe["steps"])
        pytest_command, lint, stubs = recipe["verify_commands"]
        assert all((ROOT / path).exists() for path in pytest_command.split()[3:-1])
        assert lint == "flagmega lint --json"
        assert stubs == "python scripts/generate_op_stubs.py --check"


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"role": "unknown"}, "microkernel"),
    ({"role": "hal", "platform": "other/a"}, "iluvatar"),
    ({"role": "target", "platform": "ascend/910"}, "ascend/c220"),
    ({"role": "candidate", "category": "generic"}, "matmul"),
    ({"role": "renderer", "dtype": "iq4_q8"}, "iq4_xs_q8_1"),
    ({"role": "cuda-asset", "platform": "amd/gfx1201"}, "nvidia/"),
])
def test_where_invalid_choices(kwargs, message):
    with pytest.raises(ValueError, match=message):
        query_where(**kwargs)


def test_unknown_queries(graph):
    for query in (query_op, query_target, query_stage, query_ext):
        with pytest.raises(ValueError, match="unknown|Unknown"):
            query(graph, ROOT, "missing-thing")
    for query in (query_deps, query_symbols):
        with pytest.raises(ValueError, match="Unknown module"):
            query(graph, "missing.thing")
    with pytest.raises(ValueError, match="add-op"):
        query_recipe("missing-thing")


def test_call_graph_base_lookup_resolves_current_source(graph):
    locations = query_symbols(graph, "flagmega.runtime.programs.call_graph_runtime")["modules"]
    assert [item["module"] for item in locations] == ["flagmega.runtime.programs.call_graph_runtime"]
    with pytest.raises(ValueError, match="Unknown module"):
        query_symbols(graph, "runtime.call_graph.base")


def test_where_quantized_and_runtime_placement():
    for role in ("renderer", "microkernel"):
        placement = query_where(role, "nvidia/sm120", dtype="nvfp4")
        assert placement["filename"] == "nvfp4_<name>.py"
    assert query_where("microkernel", dtype="nvfp4")["filename"] == "nvfp4_<name>.py"
    assert query_where("cuda-asset")["directory"].endswith("/cuda/nvidia/<arch>")
    for role in ("hal", "runtime-kernel"):
        domains = query_where(role)["allowed_import_domains"]
        assert "artifacts.manifest" in domains
        assert {"artifacts", "codegen", "targets"}.isdisjoint(domains)
