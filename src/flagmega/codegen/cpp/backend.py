# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""C++ implementation of the artifact code generation contract."""

from flagmega.abi.package.package_descriptor import describe_execution_package
from flagmega.codegen.artifact_sections import verify_program_source_sections
from flagmega.codegen.backend_options import validate_builtin_options
from flagmega.codegen.cpp.package import render_cpp_package_artifact
from flagmega.codegen.package_diagnostics import dump_schedules
from flagmega.contracts.codegen import ArtifactSectionSpec, CodegenRenderRequest
from flagmega.errors import ArtifactError

_LIBRARY_KIND = "codegen.cpp-library/v1"


class CppCodegenBackend:
    name = "cpp"
    package_kind = "tir_call_graph_cpp/v1"
    source_section_kind = "codegen.cpp-source/v1"

    def validate_options(self, backend_options, *, target, emit_executable):
        validate_builtin_options(
            backend_options, target=target, backend=self.name, emit_executable=emit_executable,
        )

    def supports_expert_bank(self, target):
        return False

    def plan_package(self, module, target, kernels):
        return target.plan_execution_programs(module, kernels)

    def describe_package_abi(self, module):
        return describe_execution_package(module, pool_function_arguments=False).to_data()

    def render_artifact(self, request: CodegenRenderRequest):
        codegen = render_cpp_package_artifact(
            request.module, request.destination, target=request.target_name,
            cpp_max_registers=request.backend_options.get("cpp_max_registers"),
            cpp_operator_profile=request.backend_options.get("cpp_operator_profile"),
            dumper=request.dumper, capability_snapshot=request.capability_snapshot,
        )
        return codegen, (ArtifactSectionSpec("codegen.library", _LIBRARY_KIND, codegen["library"]),)

    def required_sections(self, manifest):
        return {"codegen.source": self.source_section_kind, "codegen.library": _LIBRARY_KIND}

    def verify_manifest_codegen(self, artifact, manifest, sections_by_name):
        codegen = manifest["codegen"]
        verify_program_source_sections(codegen, sections_by_name, supported=False)
        library = sections_by_name["codegen.library"]
        if codegen.get("library") != library.path or codegen.get("library_sha256") != library.sha256:
            raise ArtifactError("Artifact codegen descriptor does not match its built library section.")
        if codegen.get("triton_readonly_layout") is not None or "codegen.readonly_layout" in sections_by_name:
            raise ArtifactError("Readonly layout section requires the Triton codegen backend.")

    def verify_artifact_module(self, artifact, manifest, module):
        if any(
            "q8_schedule" in scope for scope in (manifest.get("metadata", {}), module.metadata, manifest["codegen"])
        ):
            raise ArtifactError("Artifact Q8_0 schedule requires the Triton codegen backend.")

    def validate_refresh(self, manifest):
        raise ArtifactError("Codegen refresh requires a current executable Triton artifact.")

    def refresh_artifact(self, artifact, manifest, module, *, dumper=None, kernel_rewrite=None):
        self.validate_refresh(manifest)

    def dump_schedules(self, module, dumper):
        dump_schedules(module, dumper)
