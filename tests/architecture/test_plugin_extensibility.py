# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""An isolated host can compile and verify an artifact from external plugins."""

from dataclasses import replace
import json

import pytest

from flagmega import CompileOptions, Compiler, ir
from flagmega.artifacts import load_artifact, write_artifact
from flagmega.contracts.codegen import ArtifactSectionSpec, CodegenBackend
from flagmega.contracts.evaluator import EvaluateProvider
from flagmega.dialects import DialectSpec
from flagmega.errors import ArtifactError
from flagmega.evaluator.providers import EvaluateProviderRegistry
from flagmega.hosting import CompilerHost, RuntimeHost
from flagmega.runtime.core.lifecycle import RuntimeModule
from flagmega.io.file_integrity import hash_file
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition
from flagmega.ir.types.type_pattern import is_tensor
from flagmega.passes.core.pipeline import PipelineGroup, PipelinePass
from flagmega.stages import Stage


def test_external_dialect_target_and_codegen_can_emit_and_verify_an_artifact(tmp_path):
    class MockDialect(EvaluateProvider):
        @op_definition("mock.scale", namespace="mock", functional_name="scale")
        class Scale(OpDefinition):
            value = input_parameter(is_tensor())
            factor = attribute_parameter()

            @classmethod
            def infer_type(cls, inputs, attrs):
                return cls.value.type_of(inputs)

        op_names = frozenset({"mock.scale"})

        def evaluate(self, node, arguments, context):
            return arguments[0] * node.attrs["factor"]

    class MockTarget:
        name = "mock-target"
        policy_version = "mock/v1"
        codegen_platform = "cpu"
        codegen_architecture = "mock"
        supports_symbolic_checkpoints = True
        execution_domain_policy = None

        def implementation_catalog(self, backend_name=None):
            return None

        def verify(self, module):
            assert module.stage == "mock_compiled"
            assert module.dialect == "mock"
            assert module.metadata["scale"] == 3

    class MockCodegenBackend(CodegenBackend):
        name = "mock"
        package_kind = "mock_package/v1"
        source_section_kind = "mock.python/v1"

        def validate_options(self, backend_options, *, target, emit_executable):
            assert target == "mock-target"
            assert emit_executable
            assert backend_options == {"entry_symbol": "scale"}

        def supports_expert_bank(self, target):
            return False

        def plan_package(self, module, target, kernels):
            scale, = (node for node in module.nodes if node.op == "mock.scale")
            factor = evaluators.evaluate_op(scale.op, scale, (1,), None)
            return replace(module, metadata={**module.metadata, "scale": factor})

        def render_artifact(self, request):
            factor = request.module.metadata["scale"]
            symbol = request.backend_options["entry_symbol"]
            source = request.destination / "mock_program.py"
            source.write_text(f"def {symbol}(value):\n    return value * {factor}\n", encoding="utf-8")
            (request.destination / "mock_info.json").write_text(json.dumps({"scale": factor}), encoding="utf-8")
            return (
                {"kind": self.package_kind, "source": source.name, "source_sha256": hash_file(source), "symbol": symbol},
                (ArtifactSectionSpec("mock.info", "mock.info/v1", "mock_info.json"),),
            )

        def required_sections(self, manifest):
            return {"mock.info": "mock.info/v1"}

        def verify_manifest_codegen(self, artifact, manifest, sections_by_name):
            details = json.loads((artifact / sections_by_name["mock.info"].path).read_text(encoding="utf-8"))
            if details["scale"] != manifest["metadata"]["scale"]:
                raise ArtifactError("Mock codegen scale does not match the compiled artifact.")

        def refresh_artifact(self, artifact, manifest, module, *, dumper=None, kernel_rewrite=None):
            raise ArtifactError("Mock backend requires fresh emission.")

        def dump_schedules(self, module, dumper):
            pass

    evaluators = EvaluateProviderRegistry()
    evaluators.register(MockDialect())
    backend = MockCodegenBackend()
    host = CompilerHost(pipeline_groups=(PipelineGroup(
        "MockCompilation", frozenset({"imported"}), "mock_compiled",
        (PipelinePass("CompileScale", "compile-mock-scale"),),
    ),))
    host.register_dialect(DialectSpec("mock", __name__))
    host.register_target(MockTarget.name, lambda context: MockTarget())
    host.register_codegen_backend(backend)
    host.register_stage(Stage(
        "compile-mock-scale", "imported", "mock_compiled", lambda module, target: module,
        output_dialect="mock",
        backend_transform=lambda module, target, registered_backend: registered_backend.plan_package(module, target, ()),
    ))

    class ScaleGraph(ir.Module):
        def forward(self):
            value = self.input("x", ir.tensor_type("float32", (1,)))
            scaled = ir.F.mock.scale(value, factor=3)
            self.function("main", (value,), (scaled,))

    module = ScaleGraph(dialect="high_level", stage="imported", entry="main").build()
    result = Compiler(CompileOptions(target=MockTarget.name, codegen_backend="mock"), host=host).compile(module)
    artifact = write_artifact(
        result.module, tmp_path / "artifact", target=MockTarget.name, emit_executable=True,
        codegen_backend="mock", backend=backend, backend_options={"entry_symbol": "scale"},
    )
    manifest, loaded = load_artifact(artifact, backend=backend)
    assert manifest["status"] == "executable"
    assert manifest["codegen_backend"] == "mock"
    assert manifest["codegen"]["kind"] == backend.package_kind
    assert loaded.semantic_hash == result.module.semantic_hash
    assert loaded.metadata["scale"] == 3

    class MockRuntimeAdapter(RuntimeModule):
        def __init__(self, artifact, manifest, module, kernel):
            super().__init__()
            assert module.semantic_hash == manifest["semantic_hash"]
            self.kernel = kernel

        def run(self, value):
            return self.kernel(value)

    runtime_host = RuntimeHost()
    runtime_host.packages.register("mock_package/v1", "mock-target", MockRuntimeAdapter)
    runtime = runtime_host.load(artifact)
    assert isinstance(runtime, MockRuntimeAdapter)
    assert runtime.run(7) == 21

    # Keep section integrity valid while corrupting the backend-specific contract.
    details = artifact / "mock_info.json"
    details.write_text(json.dumps({"scale": 5}), encoding="utf-8")
    section = next(section for section in manifest["sections"] if section["name"] == "mock.info")
    section.update(sha256=hash_file(details), nbytes=details.stat().st_size)
    (artifact / "artifact.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ArtifactError, match="Mock codegen scale"):
        load_artifact(artifact, backend=backend)
