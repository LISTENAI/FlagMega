# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stable FlagMega compiler artifact with a strict section/ABI manifest."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from flagmega.artifacts.host_staging import (
    pack_host_staging,
    verify_host_staging_abi,
)
from flagmega.artifacts.manifest import (
    ARTIFACT_SCHEMA,
    ARTIFACT_SCHEMA_V3,
    hash_file,
    module_abi,
    parse_sections,
    record_section,
    require_sections,
    resolve_artifact_path,
    section_map,
    write_json_atomic,
)
from flagmega.artifacts.multi_bucket import (
    MULTI_BUCKET_ABI_SCHEMA,
    MULTI_BUCKET_ABI_SECTION,
    bucket_abi_facts,
    bucket_path,
    external_dim_bounds,
    external_shape_contract,
    verify_external_shape_contract,
    verify_shared_staging_requests,
)
from flagmega.artifacts.rdata import pack_rdata, verify_rdata
from flagmega.contracts.codegen import (
    ArtifactSectionSpec,
    CodegenBackend,
    CodegenRenderRequest,
    load_codegen_backend_registry,
)
from flagmega.errors import ArtifactError, IRSchemaError, IRVerificationError
from flagmega.ir import (
    IRModule,
    KernelDefinition,
    companion_suffix,
    emit_module,
    load_module,
    verify_buffer_plan,
    verify_module,
)
from flagmega.ir.core.model import _to_data
from flagmega.ir.schemas.pinned_readonly import extract_pinned_readonly_plan
from flagmega.ir.schemas.shape_bucket import DECLARATION_SCHEMA_V2
from flagmega.weight_quantization import uses_int8_weights

if TYPE_CHECKING:
    from flagmega.diagnostics import Dumper
    from flagmega.io.checkpoint_storage import CheckpointStorage


from flagmega.abi.package.launch_attestation import (
    DIGEST_FIELD,
    SECTION_KIND,
    SECTION_NAME,
    launch_facts,
    launch_identity,
)
from flagmega.abi.programs.contracts import program_source_records
from flagmega.artifacts.reader import (
    ARTIFACT_VERSION as ARTIFACT_VERSION,
)
from flagmega.artifacts.reader import (
    ARTIFACT_VERSION_V3,
    _image_kind,
    _read_artifact,
    verify_executable,
)
from flagmega.artifacts.reader import (
    load_artifact as load_artifact,
)


def _registered_codegen_backend(name: str, backend: CodegenBackend | None = None) -> CodegenBackend:
    if backend is not None:
        if backend.name != name:
            raise ArtifactError(f"Codegen backend {backend.name!r} does not match artifact backend {name!r}.")
        return backend
    try:
        return load_codegen_backend_registry().get(name)
    except ValueError as error:
        raise ArtifactError(str(error)) from error


def write_artifact(
    module: IRModule,
    output_dir: str | Path,
    *,
    target: str,
    checkpoint: CheckpointStorage | None = None,
    emit_executable: bool = False,
    emit_source: bool = False,
    codegen_backend: str = "triton",
    backend: CodegenBackend | None = None,
    backend_options: Mapping[str, object] | None = None,
    cpp_max_registers: int | None = None,
    cpp_operator_profile: str | None = None,
    cpp_build_library: bool = True,
    triton_trace=None,
    readonly_layout_policy=None,
    dumper: Dumper | None = None,
    rdata_cache_dir: str | Path | None = None,
    readonly_source=None,
    require_reflink: bool = False,
    expert_bank_manifest: str | Path | None = None,
    expert_bank_grid: str | Path | None = None,
    expert_bank_pins: Mapping[str, object] | None = None,
) -> Path:
    """Write an artifact, optionally requiring payload clones to share extents.

    The explicit policy crosses the asset worker boundary. It does not prohibit
    ordinary checkpoint materialization or copying small metadata files.

    ``cpp_build_library=False`` writes a Hexagon C++ intermediate for a caller
    that links several programs into one library. The linked library is
    required to run the programs.
    """
    if not cpp_build_library and (codegen_backend != "cpp" or not emit_executable):
        raise ArtifactError("cpp_build_library=False requires an executable C++ artifact.")
    if type(require_reflink) is not bool:
        raise TypeError("require_reflink must be a bool")
    backend = _registered_codegen_backend(codegen_backend, backend)
    options = dict(backend_options or {})
    options.update({key: value for key, value in (
        ("cpp_max_registers", cpp_max_registers),
        ("cpp_operator_profile", cpp_operator_profile),
        ("cpp_build_library", None if cpp_build_library else False),
        ("triton_trace", triton_trace),
        ("readonly_layout_policy", readonly_layout_policy),
    ) if value is not None})
    backend.validate_options(options, target=target, emit_executable=emit_executable)
    verify_module(module)
    plan = None
    if module.stage == "bufferized_tir":
        from flagmega.ir import verify_buffer_plan

        plan = verify_buffer_plan(module)
    if emit_source and (
        emit_executable or checkpoint is not None or backend.name != "triton" or module.stage != "bufferized_tir"
    ):
        raise ArtifactError("Source-only emission requires bufferized Triton IR and no executable or checkpoint.")
    if uses_int8_weights(module) and codegen_backend != "cpp":
        raise ArtifactError(
            "int8 weights are only implemented by the C++ backend; "
            f"codegen_backend is {codegen_backend!r}."
        )
    if checkpoint is not None and plan is None:
        raise ArtifactError("Readonly data can only be packed from bufferized_tir.")
    if emit_executable and plan is not None and plan.rdata_bytes and checkpoint is None:
        raise ArtifactError(
            "Executable artifacts with readonly-data buffers require a checkpoint to materialize rdata; "
            "pass --checkpoint when compiling or resuming edited Python IR.")
    if (emit_executable and checkpoint is None and
            (module.metadata.get("host_staging_tables") is not None)):
        raise ArtifactError("Executable artifacts with host staging require a checkpoint to snapshot lookup tables.")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=expert_bank_pins is None)
    bank = None if plan is None else plan.expert_bank
    bank_descriptor, bank_sections = _pack_expert_assets(
        module, bank, checkpoint, destination, emit_executable, target, backend,
        expert_bank_manifest, expert_bank_grid, expert_bank_pins, require_reflink,
    )
    host_staging, host_staging_sections = (
        pack_host_staging(module, checkpoint, destination, require_reflink=require_reflink)
        if emit_executable and checkpoint is not None else (None, [])
    )
    ir_dir = destination / "ir"
    ir_dir.mkdir(exist_ok=True)
    # IR and source emission read immutable compiler objects; packing writes
    # disjoint asset files and spends its time in NumPy, hashing and I/O. Start
    # both producers together rather than putting serialization on the weight
    # materialization critical path. Publish the manifest only after both join.
    source_layout = getattr(backend, "supports_source_layout", lambda target: True)(target)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="flagmega-assets") as worker:
        rdata_future = (
            worker.submit(pack_rdata, module, checkpoint, destination / "assets",
                          cache_dir=rdata_cache_dir, readonly_source=readonly_source,
                          require_reflink=require_reflink, source_layout=source_layout)
            if checkpoint is not None else None
        )
        final_ir = emit_module(module, ir_dir / "final.py")
        rendered, extra_sections = (
            backend.render_artifact(CodegenRenderRequest(
                module, destination, target, module.metadata.get("target_capability", {}), options, dumper,
            )) if emit_executable or emit_source else (None, ())
        )
        rdata = rdata_future.result() if rdata_future is not None else None
    if plan is not None and not emit_executable:
        backend.dump_schedules(module, dumper)
    sections = [
        record_section(destination, final_ir, name="ir.python", kind="ir.python/v1"),
        record_section(
            destination,
            final_ir.with_suffix(companion_suffix(module)),
            name="ir.text",
            kind="ir.text/v1",
        ),
    ]
    if rdata is not None:
        sections.extend(_readonly_sections(destination, rdata))
    codegen = rendered if emit_executable else None
    abi_section = None
    if codegen is not None:
        abi_section = _write_package_abi(destination, module, backend)
        if abi_section is not None:
            sections.append(abi_section)
    if rendered is not None:
        sections.extend(_record_codegen_sections(destination, backend, rendered, extra_sections))
    if codegen is not None:
        launch_section = _write_launch_abi(destination, module, codegen)
        if launch_section is not None:
            sections.append(launch_section)
    manifest = {
        "flagmega_artifact_version": ARTIFACT_VERSION,
        "schema": ARTIFACT_SCHEMA,
        "status": "executable" if codegen is not None else "compiler_ir",
        "target": target,
        "entry": module.entry,
        "dialect": module.dialect,
        "stage": module.stage,
        "semantic_hash": module.semantic_hash,
        "abi": module_abi(module),
        "sections": [section.to_data() for section in (*sections, *bank_sections, *host_staging_sections)],
        "final_ir": final_ir.relative_to(destination).as_posix(),
        "final_text": final_ir.with_suffix(companion_suffix(module)).relative_to(destination).as_posix(),
        "selections": [record.to_data() for record in module.selections],
        "metadata": _to_data(module.metadata),
        "rdata": None if rdata is None else {
            "index": "assets/rdata.index.json",
            "image": None if rdata["image"] is None else "assets/rdata.bin",
            "nbytes": rdata["nbytes"],
            "sha256": rdata["sha256"],
            "digest_kind": rdata.get("digest_kind", "sha256"),
        },
        **({"host_staging": host_staging} if host_staging is not None else {}),
        **({"expert_bank": bank_descriptor} if bank_descriptor is not None else {}),
        "codegen": codegen,
        **({"package_abi": "abi.package"} if abi_section is not None else {}),
        # Stated even for a compiler_ir artifact: "which backend would emit
        # this" is a property of the compile, and the loader needs it before
        # it has looked at the codegen descriptor.
        "codegen_backend": codegen_backend,
    }
    write_json_atomic(destination / "artifact.json", manifest)
    return destination


def _readonly_sections(destination, rdata):
    yield record_section(destination, destination / "assets" / "rdata.index.json",
                         name="rdata.index", kind="rdata.index/v1")
    if rdata["image"] is None:
        return
    yield record_section(
        destination, destination / "assets" / "rdata.bin", name="rdata.image",
        kind=_image_kind(rdata.get("digest_kind")), known_sha256=rdata["sha256"], known_nbytes=rdata["nbytes"],
    )
    for index, source in enumerate(rdata.get("sources", [])):
        if "external" in source:
            continue  # referenced in place, not part of the artifact (verified against the index at load)
        yield record_section(
            destination, destination / "assets" / source["path"], name=f"rdata.source.{index}", kind="rdata.source/v1",
            known_sha256=source["sha256"], known_nbytes=source["nbytes"],
        )


def write_multi_bucket_artifact(
    result, output_dir: str | Path, *, target: str,
    checkpoint: CheckpointStorage | None = None, codegen_backend: str = "triton",
    backend: CodegenBackend | None = None, backend_options: Mapping[str, object] | None = None,
    rdata_cache_dir: str | Path | None = None,
) -> Path:
    """Emit executable bucket packages over one verified readonly byte layout."""
    backend = _registered_codegen_backend(codegen_backend, backend)
    if backend.name not in {"triton", "cpp"}:
        raise ArtifactError("Multi-bucket artifacts require Triton or C++ call-graph codegen.")
    options = dict(backend_options or {})
    backend.validate_options(options, target=target, emit_executable=True)
    anchor = result.anchor
    if any(bucket.module.stage != "bufferized_tir" for bucket in result.buckets):
        raise ArtifactError("Executable multi-bucket emission requires bufferized_tir for every bucket.")
    try:
        pinned = extract_pinned_readonly_plan(anchor.module)
        for bucket in result.buckets:
            verify_shared_staging_requests(anchor.module, bucket.module)
            pinned.verify_matches(extract_pinned_readonly_plan(bucket.module), stage=bucket.module.stage)
    except IRVerificationError as error:
        raise ArtifactError(str(error)) from error
    if pinned.segment_nbytes and checkpoint is None:
        raise ArtifactError("Multi-bucket readonly weights require a checkpoint.")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    def write_bucket(bucket):
        return _write_bucket_package(destination, bucket, backend, target, options)

    if len(result.buckets) > 1 and os.getenv("FLAGMEGA_PARALLEL_BUCKET_BUILD") == "1":
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="flagmega-bucket") as workers:
            descriptors = list(workers.map(write_bucket, result.buckets))
    else:
        descriptors = [write_bucket(bucket) for bucket in result.buckets]
    anchor_descriptor = next(item for item in descriptors if item["id"] == anchor.spec.id)
    declaration = result.declaration
    declared = declaration is not None and declaration["schema"] == DECLARATION_SCHEMA_V2 and declaration["enable"]
    source = result.source_module if declared else anchor.module
    if not declared:
        # Publish the unbucketed executable as a single interval contract.
        declaration = {
            "schema": DECLARATION_SCHEMA_V2, "enable": False,
            "buckets": [{"id": anchor.spec.id, "ranges": anchor_descriptor["ranges"]}],
        }
    contract_module, contract_codegen = anchor.module, anchor_descriptor["codegen"]
    if anchor.module.metadata.get("prefill_taps_only") is True:
        decode, = (bucket for bucket in result.buckets if bucket.spec.ranges.get("tokens", (0, 0))[0] == 1)
        decode_descriptor, = (item for item in descriptors if item["id"] == decode.spec.id)
        contract_module, contract_codegen = decode.module, decode_descriptor["codegen"]
    contract = external_shape_contract(source, contract_module, contract_codegen)
    for bucket, descriptor in zip(result.buckets, descriptors, strict=True):
        verify_external_shape_contract(contract, bucket.spec, bucket.module, descriptor["codegen"])

    shared = {"segment_nbytes": pinned.segment_nbytes}
    sections = []
    if checkpoint is not None:
        index = pack_rdata(anchor.module, checkpoint, destination / "assets", cache_dir=rdata_cache_dir)
        sections.extend(_readonly_sections(destination, index))
        shared.update({
            "index": "assets/rdata.index.json", "image": None if index["image"] is None else "assets/rdata.bin",
            "nbytes": index["nbytes"],
            "sha256": index["sha256"], "digest_kind": index.get("digest_kind", "sha256"),
        })
    bank = verify_buffer_plan(anchor.module).expert_bank
    bank_descriptor, bank_sections = _pack_expert_assets(
        anchor.module, bank, checkpoint, destination, True, target, backend, None, None, None, False,
    )
    host_staging = None
    if anchor.module.metadata.get("host_staging_tables") is not None:
        if checkpoint is None:
            raise ArtifactError("Host staging requires a checkpoint to snapshot lookup tables.")
        host_staging, host_sections = pack_host_staging(anchor.module, checkpoint, destination)
        sections.extend(host_sections)
        for bucket in result.buckets:
            verify_host_staging_abi(bucket.module, host_staging)
    sections.extend(bank_sections)
    max_workspace = max(descriptor["workspace_nbytes"] for descriptor in descriptors)
    abi_path = destination / "multi_bucket_abi.json"
    write_json_atomic(abi_path, {
        "schema": MULTI_BUCKET_ABI_SCHEMA,
        "entry": anchor.module.entry,
        "arguments": contract,
        "dim_bounds": external_dim_bounds(contract),
        "max_workspace_nbytes": max_workspace,
        "rdata_segment_nbytes": pinned.segment_nbytes,
    })
    sections.append(record_section(destination, abi_path, name=MULTI_BUCKET_ABI_SECTION,
                                   kind=MULTI_BUCKET_ABI_SCHEMA))
    write_json_atomic(destination / "artifact.json", {
        "flagmega_artifact_version": ARTIFACT_VERSION_V3,
        "schema": ARTIFACT_SCHEMA_V3,
        "status": "executable",
        "target": target,
        "codegen_backend": backend.name,
        "default_entry": anchor.module.entry,
        "anchor_bucket_id": anchor.spec.id,
        "shape_bucket": _to_data(declaration),
        "shared_readonly": shared,
        **({"host_staging": host_staging} if host_staging is not None else {}),
        **({"expert_bank": bank_descriptor} if bank_descriptor is not None else {}),
        "max_workspace_nbytes": max_workspace,
        "buckets": descriptors,
        "sections": [section.to_data() for section in sections],
        "multi_bucket_abi": MULTI_BUCKET_ABI_SECTION,
    })
    return destination


def _write_bucket_package(destination, bucket, backend, target, options):
    module = bucket.module
    relative = bucket_path(bucket.spec.id)
    bucket_dir = destination / relative
    ir_dir = bucket_dir / "ir"
    ir_dir.mkdir(parents=True, exist_ok=True)
    final_ir = emit_module(module, ir_dir / "final.py")
    final_text = final_ir.with_suffix(companion_suffix(module))
    codegen, extra = backend.render_artifact(CodegenRenderRequest(
        module, bucket_dir, target, module.metadata.get("target_capability", {}), options, None,
    ))
    facts = bucket_abi_facts(bucket.spec, module, codegen)
    sections = [
        record_section(destination, final_ir, name="ir.python", kind="ir.python/v1"),
        record_section(destination, final_text, name="ir.text", kind="ir.text/v1"),
        _write_package_abi(destination, module, backend, relative=f"{relative}/package_abi.json"),
    ]
    sections.extend(_publish_bucket_sources(destination, bucket_dir, relative, backend, codegen, extra))
    sections.append(_write_launch_abi(destination, module, codegen, relative=f"{relative}/program_abi.json"))
    facts[DIGEST_FIELD] = codegen[DIGEST_FIELD]
    return {
        **facts, "entry": module.entry, "stage": module.stage, "dialect": module.dialect,
        "semantic_hash": module.semantic_hash, "abi": module_abi(module), "package_abi": "abi.package",
        "codegen": codegen, "metadata": _to_data(module.metadata),
        "ir_path": final_ir.relative_to(destination).as_posix(),
        "final_text": final_text.relative_to(destination).as_posix(),
        "sections": [section.to_data() for section in sections],
    }


def _publish_bucket_sources(destination, bucket_dir, relative, backend, codegen, extra):
    source_paths = {codegen["source"], *(record["source"] for record in program_source_records(codegen))}
    paths = {path: _share_program(destination, bucket_dir / path) for path in source_paths}
    codegen["source"] = paths[codegen["source"]]
    if "program_sources" in codegen:
        codegen["program_sources"] = [
            {**record, "source": paths[record["source"]]} for record in program_source_records(codegen)
        ]
    if "library" in codegen:
        codegen["library"] = f"{relative}/{codegen['library']}"
    extra = tuple(
        replace(section, relative_path=paths.get(section.relative_path, f"{relative}/{section.relative_path}"))
        for section in extra
    )
    return tuple(_record_codegen_sections(destination, backend, codegen, extra))


def _share_program(destination, source):
    digest = hash_file(source)
    relative = f"programs/{digest}{source.suffix}"
    shared = destination / relative
    shared.parent.mkdir(exist_ok=True)
    if shared.exists():
        if hash_file(shared) != digest:
            raise ArtifactError("Existing shared program source differs from its content identity.")
        source.unlink()
    else:
        os.replace(source, shared)
    return relative


def _pack_expert_assets(
    module, bank, checkpoint, destination, emit_executable, target, backend,
    expert_bank_manifest, expert_bank_grid, expert_bank_pins, require_reflink,
):
    bank_descriptor, bank_sections = None, []
    if bank is not None and emit_executable:
        if not backend.supports_expert_bank(target):
            raise ArtifactError("Expert bank execution requires the SM120 Triton runtime.")
        if bank.nvfp4 is not None:
            if checkpoint is None or any(value is not None for value in
                                         (expert_bank_manifest, expert_bank_grid, expert_bank_pins)):
                raise ArtifactError("ModelOpt expert bank requires its safetensors checkpoint.")
            from flagmega.artifacts.source_layout import pack_modelopt_expert_bank

            bank_descriptor, bank_sections = pack_modelopt_expert_bank(
                destination, bank, checkpoint, module.metadata["model_prefix"])
        else:
            from flagmega.artifacts.source_layout import snapshot_expert_bank

            bank_descriptor, bank_sections = snapshot_expert_bank(
                destination, bank, expert_bank_manifest, expert_bank_grid, require_reflink=require_reflink,
                pins=expert_bank_pins)
    elif expert_bank_manifest is not None or expert_bank_grid is not None or expert_bank_pins is not None:
        raise ArtifactError("Expert bank assets require an executable with a typed expert bank plan.")
    return bank_descriptor, bank_sections


def _write_package_abi(destination, module, backend, *, relative="package_abi.json"):
    describe = getattr(backend, "describe_package_abi", None)
    descriptor = None if describe is None else describe(module)
    if descriptor is None:
        return None
    path = destination / relative
    write_json_atomic(path, descriptor)
    return record_section(destination, path, name="abi.package", kind="abi.package/v1")


def _write_launch_abi(destination, module, codegen, *, relative="program_abi.json"):
    if DIGEST_FIELD not in codegen:
        return None
    codegen[DIGEST_FIELD] = launch_identity(codegen, module.semantic_hash)
    path = destination / relative
    facts = launch_facts(codegen, module.semantic_hash)
    if codegen.get("q8_schedule") is not None:
        facts["q8_sources"] = {
            record["symbol"]: record["source_sha256"] for record in program_source_records(codegen)
        }
    write_json_atomic(path, facts)
    return record_section(destination, path, name=SECTION_NAME, kind=SECTION_KIND)


def _record_codegen_sections(destination, backend, codegen, extra_sections):
    source = ArtifactSectionSpec("codegen.source", backend.source_section_kind, str(codegen["source"]))
    for spec in (source, *extra_sections):
        path = resolve_artifact_path(destination, spec.relative_path)
        if spec.required or path.exists():
            yield record_section(destination, path, name=spec.name, kind=spec.kind)


def refresh_artifact_codegen(
    path: str | Path, *, dumper: Dumper | None = None, backend: CodegenBackend | None = None,
    kernel_rewrite: Callable[[IRModule], Sequence[KernelDefinition]] | None = None,
    target: str | None = None,
    input_ir: str | Path | None = None,
) -> Path:
    """Re-render kernels while retaining the artifact's closed readonly snapshot.

    Readonly bytes and their integrity descriptors are retained verbatim.
    Payload checking remains at the runtime mapping boundary, as for ordinary
    metadata loads. An optional rewrite may change kernel dispatch attributes
    and schedules; graph, constants, buffer signatures, effects and workspaces
    stay fixed. Such an edit publishes a new verified IR checkpoint as well.
    A replacement bufferized IR can change transient allocations and launch
    boundaries if it retains the verified readonly data contract.
    The caller owns publication to this directory; readers can keep using the
    old source while a new content-addressed source is staged and the manifest
    is replaced atomically.
    """
    artifact = Path(path).resolve()
    manifest_path = artifact / "artifact.json"
    before = manifest_path.read_bytes() if manifest_path.is_file() else None
    if before is None:
        manifest, module = load_artifact(artifact, verify_rdata_payload=False, backend=backend)
        package = None
    else:
        manifest, module, package = _read_artifact(artifact, verify_rdata_payload=False, backend=backend)
    version = manifest.get("flagmega_artifact_version")
    if manifest.get("status") != "executable" or version not in (ARTIFACT_VERSION, ARTIFACT_VERSION_V3):
        raise ArtifactError("Codegen refresh requires a current executable artifact.")
    if target is not None and target != manifest["target"]:
        raise ArtifactError(f"Codegen refresh target {target!r} differs from the artifact target.")
    backend = _registered_codegen_backend(str(manifest["codegen_backend"]), backend)
    if version == ARTIFACT_VERSION_V3:
        return _refresh_triton_buckets(artifact, manifest, package, backend, dumper, before,
                                       input_ir=input_ir, kernel_rewrite=kernel_rewrite)
    validate_refresh = getattr(backend, "validate_refresh", None)
    if validate_refresh is not None:
        validate_refresh(manifest)
    previous_codegen = set(backend.required_sections(manifest)) | {"codegen.source", SECTION_NAME}
    original_hash = module.semantic_hash
    if input_ir is not None:
        if kernel_rewrite is not None:
            raise ArtifactError("Codegen refresh accepts either an IR checkpoint or a kernel rewrite.")
        replacement = load_module(input_ir, expected_stage="bufferized_tir", expected_dialect="bufferized_tir")
        _verify_refresh_readonly(artifact, manifest, module, replacement)
        module = replacement
    if kernel_rewrite is not None:
        module = _rewrite_refresh_kernels(module, kernel_rewrite)
    with tempfile.TemporaryDirectory(prefix=".flagmega-codegen-", dir=artifact) as staging:
        staging = Path(staging)
        replacement_sections = {}
        if module.semantic_hash != original_hash:
            final_ir = emit_module(module, staging / f"final-{module.semantic_hash}.py")
            for file, name, kind in ((final_ir, "ir.python", "ir.python/v1"),
                                     (final_ir.with_suffix(companion_suffix(module)), "ir.text", "ir.text/v1")):
                destination = resolve_artifact_path(artifact, f"ir/{file.name}")
                os.replace(file, destination)
                replacement_sections[name] = record_section(artifact, destination, name=name, kind=kind).to_data()
            manifest = {**manifest, "semantic_hash": module.semantic_hash, "abi": module_abi(module),
                        "metadata": _to_data(module.metadata),
                        "selections": [record.to_data() for record in module.selections],
                        "final_ir": replacement_sections["ir.python"]["path"],
                        "final_text": replacement_sections["ir.text"]["path"]}
        if module.semantic_hash != original_hash:
            abi_section = _write_package_abi(
                artifact, module, backend, relative=f"package_abi-{module.semantic_hash}.json",
            )
            if abi_section is not None:
                replacement_sections["abi.package"] = abi_section.to_data()
                manifest = {**manifest, "package_abi": "abi.package"}
        codegen, extra_sections = backend.refresh_artifact(artifact, manifest, module, dumper=dumper)
        for section in _record_codegen_sections(artifact, backend, codegen, extra_sections):
            replacement_sections[section.name] = section.to_data()
        launch_section = _write_launch_abi(
            artifact, module, codegen, relative=f"program_abi-{codegen['source_sha256']}.json",
        )
        if launch_section is not None:
            replacement_sections[SECTION_NAME] = launch_section.to_data()
        sections = {value["name"]: value for value in manifest["sections"] if value["name"] not in previous_codegen}
        sections.update(replacement_sections)
        updated = {**manifest, "codegen": codegen, "sections": list(sections.values())}
        by_name = section_map(parse_sections(updated["sections"]))
        require_sections(by_name, {"codegen.source": backend.source_section_kind})
        require_sections(by_name, backend.required_sections(updated))
        verify_executable(artifact, updated, module, backend.name, by_name, backend)
        if manifest_path.read_bytes() != before:
            raise ArtifactError("Artifact manifest changed during codegen refresh; refusing to overwrite it.")
        write_json_atomic(manifest_path, updated)
    return artifact


def _rewrite_refresh_kernels(module, kernel_rewrite):
    try:
        definitions = tuple(kernel_rewrite(module))
        originals = {value.name: value for value in module.kernel_definitions}
        if (len(definitions) != len(originals) or {value.name for value in definitions} != set(originals)):
            raise ArtifactError("Kernel rewrite must preserve the complete kernel ABI.")
        for value in definitions:
            old = originals[value.name]
            expected = replace(old, dispatch=replace(old.dispatch, microkernel=value.dispatch.microkernel,
                                                     semantic_attrs=value.dispatch.semantic_attrs))
            if (value != expected
                    or value.dispatch.microkernel.shared_workspaces != old.dispatch.microkernel.shared_workspaces
                    or value.dispatch.microkernel.transfer_pipeline != old.dispatch.microkernel.transfer_pipeline):
                raise ArtifactError("Kernel rewrite must preserve kernel signatures, effects and workspace ABI.")
        return verify_module(replace(module, kernel_definitions=definitions))
    except IRSchemaError as error:
        raise ArtifactError(f"Kernel rewrite violates the verified kernel signature/ABI: {error}") from error


def _refresh_triton_buckets(artifact, manifest, package, backend, dumper, before, *, input_ir, kernel_rewrite):
    if backend.name != "triton" or input_ir is not None or kernel_rewrite is not None:
        raise ArtifactError("Multi-bucket refresh requires Triton and the existing bucket IR.")
    refreshed = []
    for descriptor, bucket in zip(manifest["buckets"], package.buckets, strict=True):
        module = bucket.module
        relative = bucket_path(bucket.spec.id)
        backend.validate_refresh(bucket.manifest)
        with tempfile.TemporaryDirectory(prefix=".flagmega-codegen-", dir=artifact) as staging:
            bucket_dir = Path(staging)
            codegen, extra = backend.render_artifact(CodegenRenderRequest(
                module, bucket_dir, manifest["target"], module.metadata.get("target_capability", {}), {}, dumper,
            ))
            sections = _publish_bucket_sources(artifact, bucket_dir, relative, backend, codegen, extra)
        previous = set(backend.required_sections(bucket.manifest)) | {"codegen.source", SECTION_NAME}
        launch_path = f"{relative}/program_abi-{launch_identity(codegen, module.semantic_hash)}.json"
        launch = _write_launch_abi(artifact, module, codegen, relative=launch_path)
        updated_sections = [section for section in descriptor["sections"] if section["name"] not in previous]
        updated_sections.extend(section.to_data() for section in (*sections, launch))
        facts = bucket_abi_facts(bucket.spec, module, codegen)
        if any(value != descriptor[key] for key, value in facts.items() if key != DIGEST_FIELD):
            raise ArtifactError(f"Codegen refresh would change bucket {bucket.spec.id!r} execution geometry.")
        updated = {**descriptor, **facts, "codegen": codegen, "sections": updated_sections}
        by_name = section_map(parse_sections(updated_sections, allow_shared_programs=True))
        verify_executable(artifact, {**bucket.manifest, **updated}, module, backend.name, by_name, backend)
        verify_external_shape_contract(package.abi["arguments"], bucket.spec, module, codegen)
        refreshed.append(updated)
    manifest_path = artifact / "artifact.json"
    if manifest_path.read_bytes() != before:
        raise ArtifactError("Artifact manifest changed during codegen refresh; refusing to overwrite it.")
    write_json_atomic(manifest_path, {**manifest, "buckets": refreshed})
    return artifact


def _verify_refresh_readonly(artifact, manifest, original, replacement):
    if (original.entry != replacement.entry
            or original.metadata.get("target") != replacement.metadata.get("target")
            or {output: recipe.fingerprint for recipe in original.constant_recipes for output in recipe.outputs}
            != {output: recipe.fingerprint for recipe in replacement.constant_recipes for output in recipe.outputs}):
        raise ArtifactError("Replacement IR differs in entry, target or readonly recipes.")
    for key in ("expert_bank", "host_staging_tables", "host_token_embedding", "ple_layer_ids",
                "checkpoint_path", "revision", "model_prefix"):
        if original.metadata.get(key) != replacement.metadata.get(key):
            raise ArtifactError(f"Replacement IR differs in readonly metadata {key!r}.")
    if manifest.get("host_staging") is not None:
        verify_host_staging_abi(replacement, manifest["host_staging"])
    if manifest.get("rdata") is not None:
        root = resolve_artifact_path(artifact, manifest["rdata"]["index"]).parent
        verify_rdata(root, module=replacement, verify_image_bytes=False)
