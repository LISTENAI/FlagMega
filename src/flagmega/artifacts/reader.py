# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read and verify packaged IR, source and storage without bootstrapping a compiler."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path

from flagmega.abi.formats.q8_0.schedule import verify_q8_schedule
from flagmega.abi.memory.readonly_layout import validate_layout_section
from flagmega.abi.native.program_validation import verify_native_programs
from flagmega.abi.package.launch_attestation import (
    DIGEST_FIELD,
    SECTION_KIND,
    SECTION_NAME,
    VerifiedExecutionPackage,
    launch_facts,
    verify_launch_identity,
)
from flagmega.abi.package.package_descriptor import ExecutionPackageDescriptor, describe_execution_package
from flagmega.abi.package.package_plan import plain_package_value
from flagmega.abi.programs.validation import verify_launch_resources, verify_triton_programs
from flagmega.artifacts.host_staging import (
    HOST_STAGING_SOURCE_KIND,
    verify_host_staging,
    verify_host_staging_abi,
)
from flagmega.artifacts.manifest import (
    ARTIFACT_SCHEMA,
    module_abi,
    parse_sections,
    require_sections,
    resolve_artifact_path,
    section_map,
    verify_sections,
)
from flagmega.artifacts.program_sources import verify_program_source_sections
from flagmega.artifacts.rdata import RDATA_COMPOSITE_DIGEST_KINDS, verify_rdata
from flagmega.artifacts.source_layout import SOURCE_LAYOUT_DIGEST, strict_json_loads
from flagmega.artifacts.triton_source import verify_triton_source
from flagmega.contracts.codegen import CodegenBackend
from flagmega.errors import ArtifactError, CodegenError, IRVerificationError
from flagmega.ir import IRModule, load_module, text_source

ARTIFACT_VERSION = 2
PACKAGE_ABI_SECTION = "abi.package"
_BUILTIN_SOURCE_KINDS = {"triton": "codegen.triton-python/v1", "cpp": "codegen.cpp-source/v1"}


def load_artifact(
    path: str | Path, *, verify_rdata_payload: bool = True,
    backend: CodegenBackend | None = None, expert_bank_pins: Mapping[str, object] | None = None,
) -> tuple[dict[str, object], IRModule]:
    """Read verified artifact metadata and its trusted Python IR checkpoint."""
    manifest, module, _ = _read_artifact(
        path, verify_rdata_payload=verify_rdata_payload, backend=backend, expert_bank_pins=expert_bank_pins,
    )
    return manifest, module


def _supports_expert_bank(backend_name, target, backend):
    if backend is not None:
        return backend.supports_expert_bank(target)
    return backend_name == "triton" and target == "nvidia-sm120"


def _verify_launch_section(artifact, manifest, module, sections, records, *, required):
    section = sections.get(SECTION_NAME)
    codegen = manifest.get("codegen")
    if not isinstance(codegen, Mapping):
        raise ArtifactError("Executable package ABI has no codegen descriptor.")
    if not required and section is None and DIGEST_FIELD not in codegen:
        return None
    if section is None or DIGEST_FIELD not in codegen:
        raise ArtifactError("Executable artifact is missing required abi.programs launch attestation.")
    message = "Program options/resources differ from the rebuilt typed package ABI."
    if section.kind != SECTION_KIND:
        raise ArtifactError(message)
    verify_launch_identity(codegen, module, message=message)
    try:
        payload = resolve_artifact_path(artifact, section.path).read_bytes()
        if hashlib.sha256(payload).hexdigest() != section.sha256:
            raise ArtifactError("Program launch ABI section changed while reading.")
        facts = strict_json_loads(payload)
    except (OSError, ValueError) as error:
        raise ArtifactError("Cannot read the program launch ABI section.") from error
    if not isinstance(facts, dict):
        raise ArtifactError("Invalid program launch ABI section.")
    q8_sources = facts.pop("q8_sources", None)
    if facts != launch_facts(codegen, module.semantic_hash):
        raise ArtifactError("Program options/resources differ from the rebuilt typed package ABI.")
    if codegen.get("q8_schedule") is not None and q8_sources != {
        record["symbol"]: record["source_sha256"] for record in records
    }:
        raise ArtifactError("Artifact Q8_0 source differs from the resolved schedule.")
    return codegen[DIGEST_FIELD]


def _image_kind(digest_kind):
    if digest_kind == SOURCE_LAYOUT_DIGEST:
        return "rdata.image/v3"
    return "rdata.image/v2" if digest_kind in RDATA_COMPOSITE_DIGEST_KINDS else "rdata.image/v1"


def _verify_codegen_artifact(artifact, manifest, module, backend_name, sections):
    codegen = manifest.get("codegen")
    if not isinstance(codegen, Mapping):
        raise ArtifactError("Executable artifact must contain a codegen descriptor.")
    source = sections["codegen.source"]
    if str(codegen.get("source")) != source.path or codegen.get("source_sha256") != source.sha256:
        raise ArtifactError("Artifact codegen descriptor does not match its source section.")
    if not str(codegen.get("kind", "")) or not str(codegen.get("symbol", "")):
        raise ArtifactError("Artifact codegen descriptor requires non-empty kind and symbol.")
    if backend_name == "triton":
        validate_layout_section(artifact, codegen, sections, manifest["semantic_hash"])
    elif codegen.get("triton_readonly_layout") is not None or "codegen.readonly_layout" in sections:
        raise ArtifactError("Readonly layout section requires the Triton codegen backend.")
    records = verify_program_source_sections(codegen, sections, supported=backend_name == "triton")
    if backend_name == "cpp":
        require_sections(sections, {"codegen.library": "codegen.cpp-library/v1"})
        library = sections["codegen.library"]
        if codegen.get("library") != library.path or codegen.get("library_sha256") != library.sha256:
            raise ArtifactError("Artifact codegen descriptor does not match its built library section.")
    if any("q8_schedule" in scope for scope in (manifest.get("metadata", {}), module.metadata, codegen)):
        schedule = plain_package_value(module.metadata.get("q8_schedule"))
        if backend_name != "triton" or schedule is None or schedule != codegen.get("q8_schedule") or (
                schedule != manifest.get("metadata", {}).get("q8_schedule")):
            raise ArtifactError("Artifact Q8_0 schedule does not match its final IR or renderer.")
    return records


def verify_executable(artifact, manifest, module, backend_name, sections, backend=None):
    records = _verify_codegen_artifact(artifact, manifest, module, backend_name, sections)
    package = _verify_executable_abi(artifact, manifest, module, backend_name, sections, records)
    if backend is not None:
        backend.verify_manifest_codegen(artifact, manifest, sections)
        verify_module = getattr(backend, "verify_artifact_module", None)
        if verify_module is not None:
            verify_module(artifact, manifest, module)
    return package


def _verify_executable_abi(artifact, manifest, module, backend_name, sections, records):
    section = sections.get(PACKAGE_ABI_SECTION)
    codegen = manifest["codegen"]
    builtin = backend_name in _BUILTIN_SOURCE_KINDS
    if builtin and (manifest.get("package_abi") != PACKAGE_ABI_SECTION or section is None):
        raise ArtifactError("Executable artifact is missing required abi.package section.")
    if section is None:
        _verify_launch_section(artifact, manifest, module, sections, records, required=False)
        return None
    try:
        if section.kind != "abi.package/v1":
            raise ArtifactError("Invalid execution package ABI section kind.")
        data = strict_json_loads(resolve_artifact_path(artifact, section.path).read_bytes())
        data = ExecutionPackageDescriptor.from_data(data).to_data()
        abi = describe_execution_package(
            module, pool_function_arguments=(backend_name != "cpp"
                and module.metadata.get("codegen_template_target", {}).get("platform") != "ascend"),
        )
        if data != abi.to_data():
            raise ArtifactError("Execution package ABI differs from the artifact IR launch contract.")
        if builtin:
            verify_launch_resources(codegen, abi, backend=backend_name)
        digest = _verify_launch_section(artifact, manifest, module, sections, records, required=builtin)
        if not builtin:
            return None
        package = VerifiedExecutionPackage(abi, digest)
        if backend_name == "triton":
            verify_triton_programs(codegen, module, abi)
            verify_q8_schedule(module, abi, codegen)
            verify_triton_source(artifact, codegen, records, module, abi)
        elif backend_name == "cpp" and ("cpp_programs" in codegen or abi.package_plan.get("programs")):
            verify_native_programs(codegen, module, package=package)
        return package
    except (OSError, KeyError, TypeError, ValueError, CodegenError, IRVerificationError) as error:
        raise ArtifactError(f"Invalid executable ABI: {error}") from error


def read_artifact_manifest(artifact: Path) -> dict[str, object]:
    manifest_path = artifact / "artifact.json"
    if not manifest_path.is_file():
        raise ArtifactError(f"FlagMega artifact manifest is missing: {manifest_path}.")
    try:
        manifest = strict_json_loads(manifest_path.read_bytes())
    except (OSError, ValueError) as error:
        raise ArtifactError(f"Cannot read FlagMega artifact manifest {manifest_path}: {error}.") from error
    if not isinstance(manifest, dict):
        raise ArtifactError("FlagMega artifact manifest must be a JSON object.")
    return manifest


def _read_artifact(
    path: str | Path,
    *,
    verify_rdata_payload: bool = True,
    backend: CodegenBackend | None = None,
    expert_bank_pins: Mapping[str, object] | None = None,
):
    """Load and verify an artifact's manifest, sections and IR.

    ``verify_rdata_payload=False`` defers rdata, expert image, and host staging
    payload digests to the runtime. Expert tables and every metadata and
    contract check still run. Leave it enabled for artifact audits.
    """

    artifact = Path(path).resolve()
    manifest = read_artifact_manifest(artifact)
    version = manifest.get("flagmega_artifact_version")
    if version != ARTIFACT_VERSION or manifest.get("schema") != ARTIFACT_SCHEMA:
        raise ArtifactError(
            f"Unsupported FlagMega artifact version/schema {version!r}/{manifest.get('schema')!r}.")
    sections = parse_sections(manifest.get("sections"))
    rdata_descriptor = manifest.get("rdata")
    deferred_hashes = (
        frozenset({"rdata.image", *(section.name for section in sections if section.kind == "rdata.source/v1")})
        if rdata_descriptor is not None
        else frozenset()
    )
    bank_section_names = {section.name for section in sections if section.name.startswith("expert_bank.")}
    host_section_names = {section.name for section in sections if section.kind == HOST_STAGING_SOURCE_KIND}
    verify_sections(artifact, sections, defer_hashes=deferred_hashes | bank_section_names | host_section_names)
    by_name = section_map(sections)
    host_staging = manifest.get("host_staging")
    if "host_staging" in manifest and (host_staging is None or manifest.get("status") != "executable"):
        raise ArtifactError("Host staging requires a descriptor on an executable artifact.")
    verify_host_staging(artifact, host_staging, by_name, verify_payload=verify_rdata_payload)
    status, codegen_backend = _verify_artifact_section_contract(rdata_descriptor, manifest, backend, by_name)
    module = _load_ir(resolve_artifact_path(artifact, by_name["ir.python"].path))
    _verify_manifest_module_contract(manifest, module)
    package = None
    if status == "executable":
        package = verify_executable(artifact, manifest, module, codegen_backend, by_name, backend)
    elif manifest.get("codegen") is not None or {"abi.package", SECTION_NAME} & by_name.keys():
        raise ArtifactError("compiler_ir artifact cannot contain executable codegen or ABI sections.")
    if (status == "executable" and host_staging is None
            and module.metadata.get("host_staging_tables") is not None):
        raise ArtifactError("Host-staged decode requires a host staging descriptor.")
    if host_staging is not None:
        verify_host_staging_abi(module, host_staging)
    bank_descriptor = manifest.get("expert_bank")
    bank_request = module.metadata.get("expert_bank")
    if bank_request is not None and manifest["status"] == "executable":
        from flagmega.artifacts.source_layout import verify_expert_bank_assets
        from flagmega.ir import verify_buffer_plan

        if module.stage != "bufferized_tir" or not _supports_expert_bank(codegen_backend, manifest["target"], backend):
            raise ArtifactError("Expert bank execution requires bufferized SM120 Triton.")
        bank = verify_buffer_plan(module).expert_bank
        verify_expert_bank_assets(artifact, bank_descriptor, bank, by_name, verify_images=verify_rdata_payload,
                                  pins=expert_bank_pins)
    elif bank_descriptor is not None or bank_section_names or expert_bank_pins is not None:
        raise ArtifactError("Artifact has expert bank assets without an executable expert bank binding.")
    final_text = resolve_artifact_path(artifact, by_name["ir.text"].path)
    if final_text.read_text(encoding="utf-8") != text_source(module):
        raise ArtifactError("FlagMega artifact compact IL/script dump is stale.")
    rdata = rdata_descriptor
    _verify_readonly_artifact_sections(rdata, by_name, artifact, module, verify_rdata_payload)
    return manifest, module, package


def _verify_artifact_section_contract(rdata_descriptor, manifest, backend, by_name):
    required = {"ir.python": "ir.python/v1", "ir.text": "ir.text/v1"}
    if rdata_descriptor is not None:
        if not isinstance(rdata_descriptor, Mapping):
            raise ArtifactError("Artifact rdata descriptor must be an object or null.")
        image_kind = _image_kind(rdata_descriptor.get("digest_kind"))
        required.update({"rdata.index": "rdata.index/v1", "rdata.image": image_kind})
    codegen_backend = manifest.get("codegen_backend")
    if not isinstance(codegen_backend, str) or not codegen_backend:
        raise ArtifactError("Artifact manifest must declare a non-empty codegen_backend.")
    if backend is not None and backend.name != codegen_backend:
        raise ArtifactError(f"Codegen backend {backend.name!r} does not match artifact backend {codegen_backend!r}.")
    status = manifest.get("status")
    if not isinstance(status, str) or status not in {"executable", "compiler_ir"}:
        raise ArtifactError(f"Unsupported artifact status {status!r}.")
    if status == "executable":
        source = by_name.get("codegen.source")
        if source is None:
            raise ArtifactError("Executable artifact has no codegen.source section.")
        required["codegen.source"] = _BUILTIN_SOURCE_KINDS.get(codegen_backend, source.kind)
        if backend is not None:
            required["codegen.source"] = backend.source_section_kind
            require_sections(by_name, backend.required_sections(manifest))
    if status == "executable" and codegen_backend in _BUILTIN_SOURCE_KINDS:
        if manifest.get("package_abi") != PACKAGE_ABI_SECTION:
            raise ArtifactError("Executable artifact manifest must declare package_abi.")
        required.update({PACKAGE_ABI_SECTION: "abi.package/v1", SECTION_NAME: SECTION_KIND})
    elif "package_abi" in manifest:
        if manifest["package_abi"] != PACKAGE_ABI_SECTION or status != "executable":
            raise ArtifactError("Invalid execution package ABI section reference.")
        required["abi.package"] = "abi.package/v1"
    require_sections(by_name, required)
    if str(manifest.get("final_ir")) != by_name["ir.python"].path:
        raise ArtifactError("Artifact final_ir does not identify the ir.python section.")
    if str(manifest.get("final_text")) != by_name["ir.text"].path:
        raise ArtifactError("Artifact final_text does not identify the ir.text section.")
    return status, codegen_backend


def _verify_readonly_artifact_sections(rdata, by_name, artifact, module, verify_rdata_payload):
    if rdata is not None:
        if not isinstance(rdata, Mapping):
            raise ArtifactError("Artifact rdata descriptor must be an object or null.")
        if str(rdata.get("index")) != by_name["rdata.index"].path:
            raise ArtifactError("Artifact rdata index path does not match its section.")
        if str(rdata.get("image")) != by_name["rdata.image"].path:
            raise ArtifactError("Artifact rdata image path does not match its section.")
        # The payload digest is deferred to the component that maps the bytes, the
        # same delegation ``defer_hashes`` already applies to the image section.
        # Loading inspects metadata; it never reads the payload, and for a
        # chip-sharded image it cannot know which segment this rank will map.
        # Hashing here would cost a full pass over the image that the runtime
        # then repeats, scoped correctly, moments later.
        index = verify_rdata(
            resolve_artifact_path(artifact, by_name["rdata.index"].path).parent,
            module=module,
            verify_image_bytes=verify_rdata_payload,
        )
        if index["sha256"] != rdata.get("sha256") or index["nbytes"] != rdata.get("nbytes"):
            raise ArtifactError("FlagMega artifact rdata summary does not match its verified index.")
        if index.get("digest_kind", "sha256") != rdata.get("digest_kind", "sha256"):
            raise ArtifactError("FlagMega artifact rdata digest kind does not match its verified index.")
        image_section = by_name["rdata.image"]
        expected_kind = _image_kind(index.get("digest_kind"))
        if image_section.kind != expected_kind:
            raise ArtifactError("FlagMega artifact rdata image section digest kind does not match its index.")
        if index["sha256"] != image_section.sha256 or index["nbytes"] != image_section.nbytes:
            raise ArtifactError("FlagMega artifact rdata image section does not match its verified index.")
        source_sections = {name: section for name, section in by_name.items() if section.kind == "rdata.source/v1"}
        expected_sources = {f"rdata.source.{i}": source for i, source in enumerate(index.get("sources", []))}
        if set(source_sections) != set(expected_sources):
            raise ArtifactError("FlagMega artifact source sections do not cover its rdata snapshots.")
        for name, source in expected_sources.items():
            section = source_sections[name]
            if (section.path != f"assets/{source['path']}" or section.nbytes != source["nbytes"]
                    or section.sha256 != source["sha256"]):
                raise ArtifactError("FlagMega artifact source section differs from its rdata index.")


def _load_ir(path: Path) -> IRModule:
    try:
        return load_module(path)
    except ArtifactError:
        raise
    except Exception as error:
        raise ArtifactError(f"Cannot load artifact IR {path}: {error}.") from error


def _verify_manifest_module_contract(manifest: Mapping[str, object], module: IRModule) -> None:
    if module.semantic_hash != manifest.get("semantic_hash"):
        raise ArtifactError("FlagMega artifact semantic hash does not match final IR.")
    for field, actual in (
        ("entry", module.entry),
        ("dialect", module.dialect),
        ("stage", module.stage),
    ):
        if manifest.get(field) != actual:
            raise ArtifactError(f"Artifact {field} does not match final IR.")
    target = manifest.get("target")
    if not isinstance(target, str) or not target:
        raise ArtifactError("Artifact target must be a non-empty string.")
    if manifest.get("abi") != module_abi(module):
        raise ArtifactError("Artifact runtime ABI does not match final IR functions and types.")
