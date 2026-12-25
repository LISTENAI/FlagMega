# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""C++ implementation of the artifact code generation contract."""

from flagmega.abi.package.package_descriptor import describe_execution_package
from flagmega.codegen.artifact_sections import verify_program_source_sections
from flagmega.codegen.backend_options import validate_builtin_options
from flagmega.codegen.cpp.package import render_cpp_package_artifact
from flagmega.codegen.cpp.platforms.espressif.esp32p4.package import RUNNER_NAME, TARGET
from flagmega.codegen.cpp.platforms.spacemit.k3.build import is_riscv_elf
from flagmega.codegen.cpp.platforms.spacemit.k3.package import LIBRARY_NAME, RUNNER_SCHEMA, RUNNER_SCHEMA_V1
from flagmega.codegen.cpp.platforms.spacemit.k3.package import TARGET as K3_TARGET
from flagmega.codegen.package_diagnostics import dump_schedules
from flagmega.contracts.codegen import ArtifactSectionSpec, CodegenRenderRequest
from flagmega.errors import ArtifactError, CodegenError

_LIBRARY_KIND = "codegen.cpp-library/v1"


def _can_defer_library(target: str) -> bool:
    return target.startswith("hexagon-")


class CppCodegenBackend:
    name = "cpp"
    package_kind = "tir_call_graph_cpp/v1"
    source_section_kind = "codegen.cpp-source/v1"

    def validate_options(self, backend_options, *, target, emit_executable):
        validate_builtin_options(
            backend_options, target=target, backend=self.name, emit_executable=emit_executable,
        )
        if not backend_options.get("cpp_build_library", True) and not _can_defer_library(target):
            raise CodegenError(f"C++ target {target!r} requires a built library.")

    def supports_source_layout(self, target):
        return target != TARGET

    def supports_expert_bank(self, target):
        return False

    def plan_package(self, module, target, kernels):
        return target.plan_execution_programs(module, kernels)

    def describe_package_abi(self, module):
        return describe_execution_package(module, pool_function_arguments=False).to_data()

    def render_artifact(self, request: CodegenRenderRequest):
        build_library = bool(request.backend_options.get("cpp_build_library", True))
        codegen = render_cpp_package_artifact(
            request.module, request.destination, target=request.target_name,
            cpp_max_registers=request.backend_options.get("cpp_max_registers"),
            cpp_operator_profile=request.backend_options.get("cpp_operator_profile"),
            dumper=request.dumper, capability_snapshot=request.capability_snapshot,
            build_library=build_library,
        )
        if codegen.get("library") is None:
            return codegen, ()
        return codegen, (ArtifactSectionSpec("codegen.library", _LIBRARY_KIND, codegen["library"]),)

    def required_sections(self, manifest):
        sections = {"codegen.source": self.source_section_kind}
        if not _can_defer_library(manifest["target"]) or manifest.get("codegen", {}).get("library") is not None:
            sections["codegen.library"] = _LIBRARY_KIND
        return sections

    def verify_manifest_codegen(self, artifact, manifest, sections_by_name):
        codegen = manifest["codegen"]
        verify_program_source_sections(codegen, sections_by_name, supported=False)
        if codegen.get("library") is not None:
            library = sections_by_name["codegen.library"]
            if codegen.get("library") != library.path or codegen.get("library_sha256") != library.sha256:
                raise ArtifactError("Artifact codegen descriptor does not match its built library section.")
            if manifest["target"] == K3_TARGET:
                path = artifact / library.path
                with path.open("rb") as handle:
                    if path.name != LIBRARY_NAME or not is_riscv_elf(handle.read(64)):
                        raise ArtifactError("SpacemiT K3 requires an ELF64 RISC-V shared library.")
            if manifest["target"] == TARGET:
                if library.path != RUNNER_NAME:
                    raise ArtifactError("ESP32-P4 artifact is missing its bFLT runner.")
                with (artifact / RUNNER_NAME).open("rb") as handle:
                    if handle.read(4) != b"bFLT":
                        raise ArtifactError("ESP32-P4 artifact runner must be in bFLT format.")
                rdata = manifest.get("rdata")
                if rdata is not None and rdata.get("digest_kind") != "sha256":
                    raise ArtifactError("ESP32-P4 requires a contiguous readonly data image.")
        elif not _can_defer_library(manifest["target"]):
            raise ArtifactError(f"C++ target {manifest['target']!r} requires a built library.")
        elif "codegen.library" in sections_by_name:
            raise ArtifactError("Unexpected codegen.library section when codegen.library is null.")
        if codegen.get("triton_readonly_layout") is not None or "codegen.readonly_layout" in sections_by_name:
            raise ArtifactError("Readonly layout section requires the Triton codegen backend.")

    def verify_artifact_module(self, artifact, manifest, module):
        if any(
            "q8_schedule" in scope for scope in (manifest.get("metadata", {}), module.metadata, manifest["codegen"])
        ):
            raise ArtifactError("Artifact Q8_0 schedule requires the Triton codegen backend.")

        if manifest["target"] in {TARGET, K3_TARGET}:
            self._verify_runner_layout(manifest["codegen"], module)
        elif manifest["codegen"].get("platform") == "hexagon" or str(manifest.get("target", "")).startswith("hexagon-"):
            self._verify_hexagon_execution_plan(manifest["codegen"], module)

    @staticmethod
    def _verify_runner_layout(codegen, module):
        from flagmega.abi.native.config import CppCodegenConfig
        from flagmega.codegen.cpp.renderer import describe_cpp_package

        try:
            config = CppCodegenConfig.from_data(codegen["cpp_codegen_config"])
            expected = describe_cpp_package(module, config=config)["native_runner"]
        except (CodegenError, KeyError, TypeError, ValueError) as error:
            raise ArtifactError(f"Invalid native runner layout: {error}") from error
        actual = codegen.get("native_runner")
        if (isinstance(actual, dict) and actual.get("schema") == RUNNER_SCHEMA_V1
                and expected.get("schema") == RUNNER_SCHEMA):
            expected = {key: value for key, value in expected.items()
                        if key not in {"compact_readonly", "unused_readonly"}}
            expected["schema"] = RUNNER_SCHEMA_V1
        if expected != actual:
            raise ArtifactError("Native runner layout differs from the verified IR buffer plan.")

    @staticmethod
    def _verify_hexagon_execution_plan(codegen, module):
        from flagmega.abi.native.config import CppCodegenConfig
        from flagmega.abi.package.package_plan import plain_package_value
        from flagmega.codegen.cpp.renderer import describe_cpp_package

        try:
            config = CppCodegenConfig.from_data(codegen["cpp_codegen_config"])
            expected = describe_cpp_package(module, config=config)
            expected_plan = plain_package_value(expected["hexagon_execution_plan"])
            expected_flags = plain_package_value(expected["hexagon_launch_flags"])
        except (CodegenError, KeyError, TypeError, ValueError) as error:
            raise ArtifactError(f"Invalid Hexagon execution plan: {error}") from error
        if expected_plan != codegen.get("hexagon_execution_plan"):
            raise ArtifactError("Hexagon execution plan differs from the verified IR schedule.")
        if expected_flags != codegen.get("hexagon_launch_flags"):
            raise ArtifactError("Hexagon launch flags differ from the verified IR schedule.")

    def validate_refresh(self, manifest):
        raise ArtifactError("Codegen refresh requires a current executable Triton artifact.")

    def refresh_artifact(self, artifact, manifest, module, *, dumper=None, kernel_rewrite=None):
        self.validate_refresh(manifest)

    def dump_schedules(self, module, dumper):
        dump_schedules(module, dumper)
