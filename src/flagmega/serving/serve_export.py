# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Export a compiled FlagMega artifact + precompiled cubins into a minimal serve-only package."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from flagmega.artifacts.reader import VerifiedMultiBucketPackage, _read_artifact
from flagmega.artifacts.serve_package import (
    SERVE_ARTIFACT_SCHEMA,
    ServeExportResult,
    extend_cpp_serve_bundle,
    write_serve_artifact,
)
from flagmega.errors import ArtifactError
from flagmega.ir import verify_buffer_plan
from flagmega.ir.bufferization.access_analysis import _node_accesses
from flagmega.ir.bufferization.call_accesses import CallAccessResolver
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.tir import WorkspaceLifetime
from flagmega.runtime.backends.triton.precompiled_cubins import (
    DirectCubinKernelProxy,
    artifact_semantic_hash_of,
)
from flagmega.runtime.hal import builtin_device_hal
from flagmega.runtime.hal.base import BaseDeviceHal
from flagmega.runtime.memory.host_staging import HostStagedDecodeEntry, bank_graph_split_boundaries
from flagmega.runtime.profiling.workspace_diagnostics import memory_pool_view_specs
from flagmega.runtime.programs.kernel_programs import verified_kernel_programs


def _requires_grid_wide_sync(ir_module: Any) -> bool:
    launch_contract = ir_module.metadata.get("launch_contract")
    return isinstance(launch_contract, Mapping) and bool(launch_contract.get("cooperative_grid", False))


def _compute_external_writes(
    ir_module: Any,
    binding: Mapping[str, Any],
    specs: Sequence[Mapping[str, Any]],
) -> list[int]:
    if specs and all("external_writes" in spec for spec in specs):
        return sorted({int(index) for spec in specs for index in spec["external_writes"]})
    plan = verify_buffer_plan(ir_module)
    entry = ir_module.function_map[ir_module.entry]
    bindings = dict(plan.function_map[entry.name].values)
    resolver = CallAccessResolver(ir_module, plan, _node_accesses)
    written = {
        access.physical_id
        for node in function_nodes(ir_module, entry)
        if node.op in {"tir.call", "tir.kernel", "builtin.call", "control.for"}
        for access in resolver.accesses(entry.name, node, bindings)
        if access.mode != "read"
    }
    return sorted(
        index
        for index, arg in enumerate(binding.get("arguments", ()))
        if str(plan.buffer_map[arg["buffer"]].physical_id) in written
    )


def _compute_bank_graph_split_plan(
    ir_module: Any,
    manifest: Mapping[str, Any],
    specs: Sequence[Mapping[str, Any]],
) -> list[list[int]] | None:
    host_staging = manifest.get("host_staging")
    if not isinstance(host_staging, Mapping):
        return None
    tables = host_staging.get("tables") or ()
    embedding = host_staging.get("token_embedding")
    if not tables or embedding is None:
        return None
    plan = verify_buffer_plan(ir_module)
    entry_fn = plan.function_map[ir_module.entry]
    slow_names = {entry_fn.parameters[table["rows_parameter_index"]][0] for table in tables}
    slow_calls, readonly_buffers = HostStagedDecodeEntry._ple_buffer_sets(ir_module.nodes, slow_names)
    if not slow_calls:
        return None
    boundaries = set(bank_graph_split_boundaries(specs))
    first_idx = None
    for idx, spec in enumerate(specs):
        if any(call in slow_calls for call in spec.get("calls", ())):
            if idx > 0 and idx in boundaries:
                first_idx = idx
            break
    if first_idx is None:
        return None
    consumer_idx = HostStagedDecodeEntry._defer_ple_pre_projection(
        ir_module, specs, first_idx, slow_calls, readonly_buffers,
    )
    if consumer_idx is not None:
        pre_indices = [*range(0, first_idx), *range(first_idx + 1, consumer_idx)]
        post_indices = [first_idx, *range(consumer_idx, len(specs))]
    else:
        pre_indices = list(range(0, first_idx))
        post_indices = list(range(first_idx, len(specs)))
    return [pre_indices, post_indices]


def _resolve_bucket_facts(
    manifest: Mapping[str, Any],
    ir_module: Any,
    *,
    device: str = "cuda:0",
    is_decode: bool = False,
) -> dict[str, Any]:
    codegen = manifest.get("codegen") or {}
    backend = str(manifest.get("codegen_backend") or "triton")
    plan = verify_buffer_plan(ir_module)
    zeroed_role = WorkspaceLifetime.PERSISTENT_ZEROED.buffer_role
    zeroed_spaces = {buf.storage for buf in plan.buffers if buf.role == zeroed_role}
    zeroed_views = {
        str(space): [
            [int(v.byte_offset), int(v.byte_size)]
            for v in memory_pool_view_specs(plan, entry=str(ir_module.entry), memory_space=space, role=zeroed_role)
        ]
        for space in sorted(zeroed_spaces)
    }
    if backend == "cpp":
        raw_kernels = codegen.get("kernels") or ()
        return {
            "external_writes": _compute_external_writes(ir_module, codegen.get("runtime_binding") or {}, raw_kernels),
            "zeroed_views": zeroed_views,
        }
    target = str(manifest.get("target") or "")
    hal = builtin_device_hal(target)

    def hal_method(name: str):
        return getattr(hal, name, None) or getattr(BaseDeviceHal, name).__get__(hal)

    program_context = hal_method("triton_program_context")(ir_module)
    raw_kernels = codegen.get("kernels")
    if "kernel_program_schema" in codegen and raw_kernels is not None:
        seen: dict[str, DirectCubinKernelProxy] = {}
        proxies = tuple(
            seen.setdefault(
                str(spec.get("entry_symbol") or spec["symbol"]),
                DirectCubinKernelProxy(
                    str(spec.get("entry_symbol") or spec["symbol"]),
                    bucket_semantic_hash=str(manifest.get("semantic_hash") or ""),
                ),
            )
            for spec in raw_kernels
        )
        specs = verified_kernel_programs(codegen, proxies, ir_module, trust_verified=True)
    elif raw_kernels is not None:
        specs = tuple(raw_kernels)
    else:
        specs = (
            {
                "symbol": str(codegen.get("symbol") or ""),
                "grid": tuple(int(v) for v in codegen["grid"]),
                "dynamic_argument_indices": tuple(int(v) for v in codegen["dynamic_argument_indices"]),
            },
        )

    capability_snapshot = ir_module.metadata.get("target_capability")
    resolved_kernels: list[dict[str, Any]] = []
    for spec in specs:
        grid = tuple(int(v) for v in spec["grid"])
        contract = hal.build_resource_contract(
            {**codegen, "num_warps": spec.get("num_warps", codegen["num_warps"])},
            target,
            requires_grid_wide_sync=spec.get("requires_grid_wide_sync", _requires_grid_wide_sync(ir_module)),
            device=None,
            capability_snapshot=capability_snapshot,
        )
        contract, options = hal_method("triton_program_options")(
            ir_module, target, device, spec, grid, contract, program_context,
        )
        options.pop("extern_libs", None)
        resolved_kernels.append(
            {
                "resolved_launch_options": dict(options),
                "resolved_resident_blocks_per_sm": int(contract.resident_blocks_per_sm),
                "resolved_registers_per_thread_limit": int(contract.registers_per_thread_limit),
            }
        )

    facts: dict[str, Any] = {
        "kernels": resolved_kernels,
        "external_writes": _compute_external_writes(ir_module, codegen.get("runtime_binding") or {}, specs),
        "zeroed_views": zeroed_views,
    }
    if target == "nvidia-sm120":
        from flagmega.runtime.backends.triton.cpu_nvfp4_experts import prefill_cpu_bindings
        from flagmega.runtime.backends.triton.small_t_cpu_experts import compact_cpu_bindings

        bindings = compact_cpu_bindings(specs, codegen["runtime_binding"], ir_module)
        if bindings:
            facts["compact_cpu_bindings"] = bindings
        prefill_bindings = prefill_cpu_bindings(
            range(len(specs)), specs, codegen["runtime_binding"], module=ir_module,
        )
        if prefill_bindings:
            facts["prefill_cpu_bindings"] = prefill_bindings
    if is_decode:
        split = _compute_bank_graph_split_plan(ir_module, manifest, specs)
        if split is not None:
            facts["bank_graph_split_plan"] = split
    return facts


from flagmega.serving.hardware import resolve_hardware
from flagmega.serving.hexagon_ggml import export_hexagon_ggml_artifact


def is_unpacked_hexagon_runtime_bundle(source_dir: str | Path) -> bool:
    """Return True for an unpacked Hexagon runtime bundle (``release.json`` without ``artifact.json``)."""
    src = Path(source_dir).expanduser().resolve()
    return src.is_dir() and (src / "release.json").is_file() and not (src / "artifact.json").is_file()


def export_serve_artifact(
    source_dir: str | Path,
    output_dir: str | Path,
    *,
    prefill_artifacts: Sequence[str | Path] = (),
    device: str = "cuda:0",
    verify: bool = True,
    trust_verified: bool = False,
    hardware: str | None = None,
    quantization: str | None = None,
    gguf_path: str | Path | None = None,
    gguf_sha256: str | None = None,
    model_family: str | None = None,
    parameter_size: str | None = None,
    hardlink_gguf: bool = True,
    dflash2_checkpoint: Path | None = None,
    dflash2_vocab: Path | None = None,
) -> ServeExportResult:
    """Export a compiled artifact or unpacked Hexagon runtime bundle into a minimal serve-only artifact."""
    src = Path(source_dir).expanduser().resolve()
    if dflash2_vocab is not None and dflash2_checkpoint is None:
        raise ArtifactError("--dflash2-vocab requires --dflash2-checkpoint.")
    if is_unpacked_hexagon_runtime_bundle(src):
        if dflash2_checkpoint is not None:
            raise ArtifactError("DFlash2 export requires a compiled Triton artifact.")
        if prefill_artifacts:
            raise ArtifactError("--prefill-artifact requires a compiled C++ artifact or C++ serve bundle.")
        profile = resolve_hardware(hardware=hardware or "qualcomm-x2-elite-extreme")
        return export_hexagon_ggml_artifact(
            src,
            output_dir,
            hardware=profile.hardware,
            quantization=quantization,
            gguf_path=gguf_path,
            gguf_sha256=gguf_sha256,
            target=profile.target,
            model_family=model_family,
            parameter_size=parameter_size,
            hardlink_gguf=hardlink_gguf,
            verify=verify,
        )
    if any(
        value is not None
        for value in (hardware, quantization, gguf_path, gguf_sha256, model_family, parameter_size)
    ) or not hardlink_gguf:
        raise ArtifactError(
            "Hexagon bundle options (--hardware, --quantization, --gguf, --gguf-sha256, --model-family, "
            "--parameter-size, --no-hardlink-gguf) require an unpacked Hexagon runtime directory containing "
            "release.json."
        )
    verify_source_payload = not trust_verified
    manifest, anchor_module, package = _read_artifact(
        src, verify_rdata_payload=verify_source_payload, trust_verified=trust_verified,
    )
    if manifest.get("status") != "executable":
        raise ArtifactError("Only executable FlagMega artifacts can be exported for serving.")

    extra_cpp_programs = []
    for raw_prefill in prefill_artifacts:
        p_src = Path(raw_prefill).expanduser().resolve()
        p_manifest, p_module, p_package = _read_artifact(
            p_src, verify_rdata_payload=verify_source_payload, trust_verified=trust_verified,
        )
        if (
            p_manifest.get("status") != "executable"
            or isinstance(p_package, VerifiedMultiBucketPackage)
            or p_manifest.get("schema") == SERVE_ARTIFACT_SCHEMA
            or str(p_manifest.get("codegen_backend") or "") != "cpp"
        ):
            raise ArtifactError(f"Prefill artifact {p_src} must be a single executable C++ artifact.")
        p_facts = _resolve_bucket_facts(p_manifest, p_module, device=device, is_decode=False)
        entry = p_module.function_map.get(p_module.entry)
        if entry is None or not entry.parameters:
            raise ArtifactError(f"Prefill artifact {p_src} entry function has no input parameters.")
        shape = getattr(p_module.node_map[entry.parameters[0]].type, "shape", ())
        first_fixed = getattr(shape[0], "fixed_value", None) if shape else None
        if not isinstance(first_fixed, int) or isinstance(first_fixed, bool) or first_fixed <= 0:
            raise ArtifactError(f"Prefill artifact {p_src} must declare a fixed positive token count.")
        tokens = int(first_fixed)
        extra_cpp_programs.append((f"s{tokens}", p_src, p_manifest, p_module, p_facts))

    if manifest.get("schema") == SERVE_ARTIFACT_SCHEMA:
        if dflash2_checkpoint is not None:
            raise ArtifactError("Export DFlash2 from the compiled artifact that identifies the target checkpoint.")
        return extend_cpp_serve_bundle(
            src,
            output_dir,
            existing_manifest=manifest,
            extra_cpp_programs=tuple(extra_cpp_programs),
            verify=verify,
            trust_verified=True,
        )

    root_hash = artifact_semantic_hash_of(manifest)
    bucket_facts: dict[str, dict[str, Any]] = {}
    if isinstance(package, VerifiedMultiBucketPackage):
        if prefill_artifacts:
            raise ArtifactError("--prefill-artifact cannot be combined with a v3 multi-bucket artifact.")
        shared = {k: manifest[k] for k in ("host_staging", "expert_bank") if k in manifest}
        for bucket in package.buckets:
            token_bounds = bucket.spec.ranges.get("tokens")
            is_decode = bucket.spec.id == "decode" or (
                token_bounds is not None and int(token_bounds[0]) == 1
            )
            bucket_facts[bucket.spec.id] = _resolve_bucket_facts(
                {**bucket.manifest, **shared},
                bucket.module,
                device=device,
                is_decode=is_decode,
            )
    else:
        bucket_facts["single"] = _resolve_bucket_facts(
            manifest, anchor_module, device=device, is_decode=True,
        )

    return write_serve_artifact(
        src,
        output_dir,
        source_manifest=manifest,
        anchor_module=anchor_module,
        multi_bucket_package=package if isinstance(package, VerifiedMultiBucketPackage) else None,
        bucket_runtime_facts=bucket_facts,
        artifact_semantic_hash=root_hash,
        extra_cpp_programs=tuple(extra_cpp_programs),
        dflash2_checkpoint=dflash2_checkpoint,
        dflash2_vocab=dflash2_vocab,
        verify=verify,
        trust_verified=True,
    )


__all__ = ["export_serve_artifact", "is_unpacked_hexagon_runtime_bundle"]
