# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Minimal serve-only binary artifact format (flagmega.serve-artifact/v1).

Strips all compilation-only files (programs/*.py, buckets/*/ir/final.py,
final.script, package_abi.json, program_abi.json, assets/sources/) and bakes
source-composed rdata directly into a single flat assets/rdata.bin alongside
precompiled direct-launch cubins.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import prod
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from flagmega.artifacts.manifest import hash_file, resolve_artifact_path
from flagmega.artifacts.rdata import read_rdata_index
from flagmega.artifacts.source_layout import SOURCE_LAYOUT_DIGEST, component_layouts
from flagmega.errors import ArtifactError
from flagmega.ir import (
    AnyType,
    Dimension,
    DistributedType,
    IRType,
    NoneType,
    RefType,
    TensorLayout,
    TensorType,
    TupleType,
    verify_buffer_plan,
)
from flagmega.ir.bufferization.memory_pool import ExpertBank
from flagmega.ir.schemas.shape_bucket import ShapeBucketSpec, shape_bucket_specs
from flagmega.ir.tir import WorkspaceLifetime
from flagmega.ir.types import data_type_from_data
from flagmega.ir.types.distributed_type import placement_from_data, sbp_from_data

SERVE_ARTIFACT_SCHEMA = "flagmega.serve-artifact/v1"
_COPY_CHUNK_BYTES = 8 * 1024 * 1024

_SERVE_IR_METADATA_KEYS = (
    "architecture",
    "model_type",
    "vocab_size",
    "hidden_size",
    "context_length",
    "num_layers",
    "num_hidden_layers",
    "num_experts",
    "num_experts_per_tok",
    "numerical_contract",
    "target_capability",
    "launch_contract",
    "floating_point_contract",
    "expert_bank",
    "nvfp4_expert_cache",
    "nvfp4_extra_resident_experts",
    "nvfp4_dynamic_slots",
    "nvfp4_cache_victims",
    "host_token_embedding",
    "host_table_storage",
    "shape_bucket_binding",
    "kv_cache_config",
    "model_config",
    "generation_config",
)

_SERVE_KERNEL_FIELDS = (
    "symbol",
    "entry_symbol",
    "grid",
    "num_warps",
    "argument_bindings",
    "dynamic_argument_indices",
    "requires_grid_wide_sync",
    "program_kind",
    "launch_recipe",
    "dynamic_grid_expressions",
    "launch_pdl",
    "enable_static_shared",
    "maxnreg",
    "compile_options",
    "continuous_stream_contract",
    "stream_index",
    "fork_gather",
    "join_gather",
    "task_owner_partition",
    "expert_cache_phase",
    "expert_projection_phase",
    "calls",
    "call_path",
    "external_writes",
)

_SERVE_BINDING_KEYS = (
    "schema",
    "function",
    "signature",
    "pools",
    "arguments",
    "values",
    "dim_bounds",
    "external_dim_bindings",
    "runtime_dim_symbols",
)


@dataclass(frozen=True)
class ServeExportResult:
    """Summary of exporting a minimal serve-only binary artifact."""

    source_dir: Path
    output_dir: Path
    file_count: int
    total_bytes: int
    manifest_bytes: int
    rdata_bytes: int
    artifact_schema: str = SERVE_ARTIFACT_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_dir": str(self.source_dir),
            "output_dir": str(self.output_dir),
            "artifact_schema": self.artifact_schema,
            "file_count": self.file_count,
            "total_bytes": self.total_bytes,
            "manifest_bytes": self.manifest_bytes,
            "rdata_bytes": self.rdata_bytes,
        }


class ServeBufferPlanProxy:
    """Minimal buffer-plan object reconstructed in <1 ms from serve manifest JSON."""

    def __init__(self, data: Mapping[str, Any], *, expert_bank_data: Mapping[str, Any] | None) -> None:
        self.alignment = int(data.get("alignment", 256))
        self.default_workspace = str(data.get("default_workspace", "workspace"))
        self.expert_bank = ExpertBank.from_data(expert_bank_data) if expert_bank_data is not None else None
        self.function_map = {
            name: SimpleNamespace(
                parameters=tuple((str(node), tuple(str(b) for b in bufs)) for node, bufs in fn["parameters"]),
                outputs=tuple((str(node), tuple(str(b) for b in bufs)) for node, bufs in fn["outputs"]),
            )
            for name, fn in data.get("function_map", {}).items()
        }
        self.memory_space_map = {
            name: SimpleNamespace(
                kind=str(space["kind"]),
                allocation_scope=SimpleNamespace(value=str(space["allocation_scope"])),
                supports_lifetime_reuse=bool(space.get("supports_lifetime_reuse", False)),
            )
            for name, space in data.get("memory_space_map", {}).items()
        }
        self.zeroed_views = {
            str(space): tuple(
                SimpleNamespace(byte_offset=int(v[0]), byte_size=int(v[1]))
                for v in views
            )
            for space, views in data.get("zeroed_views", {}).items()
        }
        zeroed_role = WorkspaceLifetime.PERSISTENT_ZEROED.buffer_role
        self.buffers = tuple(
            SimpleNamespace(role=zeroed_role, memory_space=space)
            for space, views in self.zeroed_views.items()
            if views
        )
        self.buffer_map: dict[str, Any] = {
            str(buf_id): SimpleNamespace(
                id=str(buf_id),
                dtype=data_type_from_data(desc["dtype"]),
                physical_access_span=SimpleNamespace(nbytes=int(desc["nbytes"])),
            )
            for buf_id, desc in data.get("external_buffers", {}).items()
        }


def _ir_type_from_data(data: Mapping[str, Any]) -> IRType:
    kind = str(data.get("kind") or "")
    if kind == "tensor":
        return TensorType(
            dtype=data_type_from_data(data["dtype"]),
            shape=tuple(Dimension.from_data(axis) for axis in data.get("shape", ())),
            layout=TensorLayout.from_data(data.get("layout") or {}),
        )
    if kind == "tuple":
        return TupleType(
            fields=tuple(_ir_type_from_data(item) for item in data.get("fields", ())),
            is_variadic=bool(data.get("is_variadic", False)),
        )
    if kind == "ref":
        fields = tuple((str(item["name"]), _ir_type_from_data(item["type"])) for item in data.get("fields", ()))
        raw_params = data.get("parameters") or {}
        params = tuple(
            (str(k), _ir_type_from_data(v) if isinstance(v, Mapping) else tuple(int(x) for x in v))
            for k, v in raw_params.items()
        )
        return RefType(name=str(data["name"]), fields=fields, parameters=params)
    if kind == "distributed":
        tensor = _ir_type_from_data(data["tensor"])
        if not isinstance(tensor, TensorType):
            raise ArtifactError("DistributedType in serve manifest must wrap a TensorType.")
        partial = None if data.get("partial") is None else sbp_from_data(data["partial"])
        exclusive = None if data.get("exclusive") is None else sbp_from_data(data["exclusive"])
        return DistributedType(
            tensor=tensor,
            axis_policies=tuple(sbp_from_data(p) for p in data.get("axis_policies", ())),
            placement=placement_from_data(data["placement"]),
            partial=partial,
            exclusive=exclusive,
        )
    if kind == "none":
        return NoneType()
    if kind == "any":
        return AnyType()
    raise ArtifactError(f"Unsupported IR type kind {kind!r} in serve artifact manifest.")


class ServeIRModuleProxy:
    """Minimal IR module proxy reconstructed from serve manifest JSON (zero IR Python exec)."""

    is_serve_artifact = True

    def __init__(self, data: Mapping[str, Any], plan_data: Mapping[str, Any]) -> None:
        self.entry = str(data["entry"])
        self.semantic_hash = str(data["semantic_hash"])
        self.dialect = str(data.get("dialect", "tir"))
        self.stage = str(data.get("stage", "bufferized_tir"))
        self.metadata = dict(data.get("metadata") or {})
        self.function_map = {
            name: SimpleNamespace(
                name=name,
                parameters=tuple(str(p) for p in fn["parameters"]),
                outputs=tuple(str(o) for o in fn["outputs"]),
            )
            for name, fn in data.get("function_map", {}).items()
        }
        self.node_map = {
            node_id: SimpleNamespace(
                id=node_id,
                op=str(node["op"]),
                type=_ir_type_from_data(node["type"]),
                attrs=dict(node.get("attrs") or {}),
            )
            for node_id, node in data.get("node_map", {}).items()
        }
        self.nodes = ()
        self.serve_buffer_plan = ServeBufferPlanProxy(
            plan_data,
            expert_bank_data=self.metadata.get("expert_bank"),
        )


def _byte_addresses(program: Mapping[str, Any], shape: Sequence[int], maps: Sequence[Any], start: int, count: int):
    import numpy as np

    local = np.arange(start, start + count, dtype=np.int64)
    flat = np.zeros(count, dtype=np.int64)
    valid = np.ones(count, dtype=np.bool_)
    for axis, capacity in enumerate(shape):
        coord = local // prod(shape[axis + 1:]) % capacity
        if axis < len(maps):
            active, stages = maps[axis]
            valid &= coord < active
            for index, block, shards, cap in stages:
                coord = (
                    coord + index * cap
                    if block == 0
                    else (coord // block) * (shards * block) + index * block + coord % block
                )
        flat += coord * prod(program["shape"][axis + 1:])
    for transform in program["transforms"]:
        t_shape = transform["shape"]
        flat = sum(
            (flat // prod(t_shape[axis + 1:]) % capacity) * transform["source_strides"][axis]
            for axis, capacity in enumerate(t_shape)
        )
    concat = program["concat_shape"]
    axis = program["axis"]
    trailing = prod(concat[axis + 1:])
    axis_coord = flat // trailing % concat[axis]
    prefix = np.concatenate(([0], np.cumsum([operand["extent"] for operand in program["operands"]])))
    child = np.searchsorted(prefix, axis_coord, side="right") - 1
    extent = np.diff(prefix)[child]
    address = ((flat // (concat[axis] * trailing)) * extent + axis_coord - prefix[child]) * trailing + flat % trailing
    return child, address, valid


def materialize_dense_rdata(
    src_assets: Path,
    dst_rdata_path: Path,
    module: Any,
    *,
    chip: int = 0,
) -> dict[str, Any]:
    """Bake rdata physical chunks and all assets/sources/ programs into one flat dense rdata.bin."""
    import numpy as np

    index = read_rdata_index(src_assets)
    dst_rdata_path.parent.mkdir(parents=True, exist_ok=True)
    digest_kind = str(index.get("digest_kind") or "sha256")
    segment_nbytes = int(index.get("segment_nbytes", index["nbytes"]))

    if digest_kind != SOURCE_LAYOUT_DIGEST:
        src_image = resolve_artifact_path(src_assets, str(index["image"]))
        start = chip * segment_nbytes
        if start == 0 and src_image.stat().st_size == segment_nbytes:
            _link_or_copy(src_image, dst_rdata_path)
            known_sha = index.get("sha256")
            digest = (
                known_sha
                if isinstance(known_sha, str) and len(known_sha) == 64
                else hash_file(dst_rdata_path)
            )
            return {
                "dense_image": "assets/rdata.bin",
                "segment_nbytes": segment_nbytes,
                "nbytes": segment_nbytes,
                "sha256": digest,
            }
        hasher = hashlib.sha256()
        with src_image.open("rb") as reader, dst_rdata_path.open("wb") as writer:
            reader.seek(start)
            remaining = segment_nbytes
            while remaining > 0:
                chunk = reader.read(min(_COPY_CHUNK_BYTES, remaining))
                if not chunk:
                    raise ArtifactError("Truncated rdata image while materializing dense serve rdata.")
                writer.write(chunk)
                hasher.update(chunk)
                remaining -= len(chunk)
        return {
            "dense_image": "assets/rdata.bin",
            "segment_nbytes": segment_nbytes,
            "nbytes": segment_nbytes,
            "sha256": hasher.hexdigest(),
        }

    # Source-composed rdata.image/v3: materialize chunks + all source programs into one flat file.
    buffers = verify_buffer_plan(module).buffer_map
    src_image = resolve_artifact_path(src_assets, str(index["image"]))
    sources = [
        np.memmap(resolve_artifact_path(src_assets, str(src["path"])), dtype=np.uint8, mode="r")
        for src in index.get("sources", ())
    ]
    try:
        with dst_rdata_path.open("wb") as writer:
            writer.truncate(segment_nbytes)
        with dst_rdata_path.open("r+b") as writer, src_image.open("rb") as reader:
            for chunk in index["segment_chunks"][chip]:
                if chunk.get("zero"):
                    continue
                offset = int(chunk["offset"])
                count = int(chunk["nbytes"])
                src_off = chip * segment_nbytes + offset
                reader.seek(src_off)
                writer.seek(offset)
                remaining = count
                while remaining > 0:
                    data = reader.read(min(_COPY_CHUNK_BYTES, remaining))
                    if not data:
                        raise ArtifactError("Truncated source-composed rdata chunk.")
                    writer.write(data)
                    remaining -= len(data)
            for program in index.get("programs", ()):
                for offset, shape, maps in component_layouts(buffers[program["buffer"]], chip):
                    total = prod(shape)
                    for start in range(0, total, 1024 * 1024):
                        count = min(1024 * 1024, total - start)
                        child, addresses, valid = _byte_addresses(program, shape, maps, start, count)
                        piece = np.zeros(count, dtype=np.uint8)
                        for i, operand in enumerate(program["operands"]):
                            selected = valid & (child == i)
                            piece[selected] = sources[operand["source"]][operand["offset"] + addresses[selected]]
                        writer.seek(offset + start)
                        writer.write(piece.tobytes())
    finally:
        for mm in sources:
            mm._mmap.close()

    digest = hash_file(dst_rdata_path)
    return {
        "dense_image": "assets/rdata.bin",
        "segment_nbytes": segment_nbytes,
        "nbytes": segment_nbytes,
        "sha256": digest,
    }


def _plain_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json(v) for v in value]
    to_data = getattr(value, "to_data", None)
    if callable(to_data):
        return _plain_json(to_data())
    return value


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _extract_serve_ir_and_plan(
    module: Any,
    *,
    zeroed_views: Mapping[str, Sequence[Sequence[int]]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    plan = verify_buffer_plan(module)
    entry_name = str(module.entry)
    entry_fn = module.function_map[entry_name]
    plan_fn = plan.function_map[entry_name]

    referenced_nodes = set(entry_fn.parameters) | set(entry_fn.outputs)
    for node_id, _ in (*plan_fn.parameters, *plan_fn.outputs):
        referenced_nodes.add(node_id)

    node_map_data = {}
    for node_id in sorted(referenced_nodes):
        node = module.node_map[node_id]
        node_map_data[str(node_id)] = {
            "op": str(node.op),
            "type": node.type.to_data(),
            "attrs": dict(node.attrs) if node.attrs else {},
        }

    metadata = {
        key: module.metadata[key]
        for key in _SERVE_IR_METADATA_KEYS
        if key in module.metadata
    }

    serve_ir = {
        "entry": entry_name,
        "semantic_hash": str(module.semantic_hash),
        "dialect": str(module.dialect),
        "stage": str(module.stage),
        "metadata": metadata,
        "function_map": {
            entry_name: {
                "parameters": [str(p) for p in entry_fn.parameters],
                "outputs": [str(o) for o in entry_fn.outputs],
            }
        },
        "node_map": node_map_data,
    }

    external_buf_ids: set[str] = set()
    for _, bufs in (*plan_fn.parameters, *plan_fn.outputs):
        external_buf_ids.update(str(b) for b in bufs)
    external_buffers = {}
    for buf_id in sorted(external_buf_ids):
        buf = plan.buffer_map.get(buf_id)
        if buf is not None:
            from flagmega.ir.types import data_type_to_data

            external_buffers[buf_id] = {
                "dtype": data_type_to_data(buf.dtype),
                "nbytes": int(buf.physical_access_span.nbytes),
            }

    serve_plan = {
        "alignment": int(plan.alignment),
        "default_workspace": str(plan.default_workspace),
        "function_map": {
            entry_name: {
                "parameters": [[str(node), [str(b) for b in bufs]] for node, bufs in plan_fn.parameters],
                "outputs": [[str(node), [str(b) for b in bufs]] for node, bufs in plan_fn.outputs],
            }
        },
        "memory_space_map": {
            str(name): {
                "kind": str(space.kind),
                "allocation_scope": str(space.allocation_scope.value),
                "supports_lifetime_reuse": bool(space.supports_lifetime_reuse),
            }
            for name, space in plan.memory_space_map.items()
        },
        "zeroed_views": {str(k): [[int(v[0]), int(v[1])] for v in vs] for k, vs in (zeroed_views or {}).items()},
        "external_buffers": external_buffers,
    }
    return serve_ir, serve_plan


def _strip_codegen_for_serve(
    codegen: Mapping[str, Any],
    runtime_facts: Mapping[str, Any],
) -> dict[str, Any]:
    binding = codegen.get("runtime_binding") or {}
    minimal_binding = {k: binding[k] for k in _SERVE_BINDING_KEYS if k in binding}

    resolved_kernels = runtime_facts.get("kernels") or ()
    raw_kernels = codegen.get("kernels")
    minimal_kernels = None
    if raw_kernels is not None:
        minimal_kernels = []
        for idx, spec in enumerate(raw_kernels):
            entry = {k: spec[k] for k in _SERVE_KERNEL_FIELDS if k in spec}
            if idx < len(resolved_kernels):
                entry.update(resolved_kernels[idx])
            minimal_kernels.append(entry)

    result: dict[str, Any] = {
        "kind": str(codegen.get("kind") or ""),
        "symbol": str(codegen.get("symbol") or ""),
        "num_warps": int(codegen.get("num_warps", 4)),
        "runtime_binding": minimal_binding,
    }
    for opt_key in (
        "kernel_program_schema",
        "dynamic_argument_indices",
        "grid",
        "function_offset_tables",
        "continuous_stream_contract",
        "host_tensor_descriptors",
        "persistent_window_resources",
        "device_window_storage",
        "distributed_device_dptr",
        "triton_readonly_device_layout",
        "library",
        "library_sha256",
        "launch_admission",
        "launch_abi_version",
        "block_threads",
        "warp_size",
        "signature_arguments",
        "native_runtime_dimensions",
    ):
        if opt_key in codegen:
            result[opt_key] = codegen[opt_key]
    if minimal_kernels is not None:
        result["kernels"] = minimal_kernels
    if "external_writes" in runtime_facts:
        result["external_writes"] = list(runtime_facts["external_writes"])
    if runtime_facts.get("bank_graph_split_plan") is not None:
        result["bank_graph_split_plan"] = runtime_facts["bank_graph_split_plan"]
    return result


def _is_riscv_elf_header(header: bytes) -> bool:
    elf_type = int.from_bytes(header[16:18], "little")
    return (
        len(header) >= 64
        and header[:7] == b"\x7fELF\x02\x01\x01"
        and int.from_bytes(header[18:20], "little") == 243
        and elf_type == 3
    )


def _copy_binary_assets(
    src_root: Path,
    dst_root: Path,
    manifest: Mapping[str, Any],
    *,
    multi_bucket_package: Any | None = None,
) -> dict[str, dict[str, Any]]:
    files: dict[str, dict[str, Any]] = {}

    def record_copied(rel_path: str, known_sha256: str | None = None) -> None:
        src = resolve_artifact_path(src_root, rel_path)
        if not src.is_file():
            raise ArtifactError(f"Missing required binary asset {rel_path!r} in {src_root}.")
        dst = resolve_artifact_path(dst_root, rel_path)
        _link_or_copy(src, dst)
        nbytes = dst.stat().st_size
        sha = known_sha256 if isinstance(known_sha256, str) and len(known_sha256) == 64 else hash_file(dst)
        files[rel_path] = {"nbytes": nbytes, "sha256": sha}

    # Expert bank assets
    bank = manifest.get("expert_bank")
    if isinstance(bank, Mapping):
        for key in ("packing_manifest", "manifest"):
            if isinstance(bank.get(key), str):
                record_copied(bank[key], bank.get("manifest_sha256"))
        for root_desc in (bank.get("roots") or {}).values():
            if isinstance(root_desc, Mapping) and isinstance(root_desc.get("path"), str):
                record_copied(root_desc["path"], root_desc.get("sha256"))

    # Host staging tables
    host_staging = manifest.get("host_staging")
    if isinstance(host_staging, Mapping):
        for source in host_staging.get("sources") or ():
            if isinstance(source, Mapping) and isinstance(source.get("path"), str):
                record_copied(source["path"], source.get("sha256"))

    if str(manifest.get("codegen_backend") or "triton") == "cpp":
        if multi_bucket_package is not None:
            for bucket in multi_bucket_package.buckets:
                codegen = bucket.manifest.get("codegen") or {}
                lib = codegen.get("library")
                if not isinstance(lib, str) or not lib:
                    raise ArtifactError(f"C++ bucket {bucket.spec.id!r} codegen descriptor names no built library.")
                record_copied(lib, codegen.get("library_sha256"))
        else:
            codegen = manifest.get("codegen") or {}
            lib = codegen.get("library")
            if not isinstance(lib, str) or not lib:
                raise ArtifactError("C++ artifact codegen descriptor names no built library.")
            record_copied(lib, codegen.get("library_sha256"))
        return files

    # Precompiled cubin bundle (mandatory for Triton serve-only binary artifacts)
    cubins_dir = src_root / "assets" / "cubins"
    cubin_manifest_path = cubins_dir / "manifest.json"
    cubin_blob_path = cubins_dir / "kernels.bin"
    if not cubin_manifest_path.is_file() or not cubin_blob_path.is_file():
        raise ArtifactError(
            "Minimal serve artifact requires precompiled cubins (assets/cubins/manifest.json and kernels.bin). "
            "Run `flagmega artifact precompile-cubins` first."
        )
    cubin_manifest = json.loads(cubin_manifest_path.read_text(encoding="utf-8"))
    if not cubin_manifest.get("direct_launch"):
        raise ArtifactError(
            "Precompiled cubin manifest does not have direct_launch=true; re-run `flagmega artifact precompile-cubins`."
        )
    record_copied("assets/cubins/manifest.json")
    record_copied("assets/cubins/kernels.bin", cubin_manifest.get("blob_sha256"))
    return files


def write_serve_artifact(
    source_dir: str | Path,
    output_dir: str | Path,
    *,
    source_manifest: Mapping[str, Any],
    anchor_module: Any,
    multi_bucket_package: Any | None,
    bucket_runtime_facts: Mapping[str, Mapping[str, Any]],
    artifact_semantic_hash: str,
    verify: bool = True,
) -> ServeExportResult:
    """Write a minimal verified serve-only binary artifact (flagmega.serve-artifact/v1)."""
    src_root = Path(source_dir).expanduser().resolve()
    dst_root = Path(output_dir).expanduser().resolve()
    if dst_root == src_root:
        raise ArtifactError("Serve artifact output directory must differ from the source directory.")
    if dst_root.exists():
        shutil.rmtree(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)

    files = _copy_binary_assets(
        src_root, dst_root, source_manifest, multi_bucket_package=multi_bucket_package,
    )

    # Materialize single flat dense assets/rdata.bin (baking in all assets/sources/!).
    shared_readonly = source_manifest.get("shared_readonly") or source_manifest.get("rdata")
    dense_rdata_desc = None
    if isinstance(shared_readonly, Mapping):
        dense_rdata_desc = materialize_dense_rdata(
            src_root / "assets",
            dst_root / "assets" / "rdata.bin",
            anchor_module,
            chip=0,
        )
        files["assets/rdata.bin"] = {
            "nbytes": dense_rdata_desc["nbytes"],
            "sha256": dense_rdata_desc["sha256"],
        }

    # Build minimal manifest.
    out_manifest: dict[str, Any] = {
        "schema": SERVE_ARTIFACT_SCHEMA,
        "status": "executable",
        "target": str(source_manifest.get("target") or ""),
        "codegen_backend": str(source_manifest.get("codegen_backend") or "triton"),
        "artifact_semantic_hash": str(artifact_semantic_hash),
        "files": files,
    }
    if dense_rdata_desc is not None:
        out_manifest["shared_readonly"] = dense_rdata_desc
    for shared_key in ("expert_bank", "host_staging"):
        if shared_key in source_manifest and source_manifest[shared_key] is not None:
            out_manifest[shared_key] = source_manifest[shared_key]

    if multi_bucket_package is not None:
        out_manifest["anchor_bucket_id"] = str(source_manifest["anchor_bucket_id"])
        out_manifest["max_workspace_nbytes"] = int(source_manifest["max_workspace_nbytes"])
        out_manifest["multi_bucket_abi"] = multi_bucket_package.abi
        if "shape_bucket" in source_manifest:
            out_manifest["shape_bucket"] = source_manifest["shape_bucket"]
        out_buckets = []
        for bucket in multi_bucket_package.buckets:
            bid = bucket.spec.id
            bm = bucket.manifest
            facts = bucket_runtime_facts.get(bid, {})
            serve_ir, serve_plan = _extract_serve_ir_and_plan(
                bucket.module, zeroed_views=facts.get("zeroed_views"),
            )
            out_buckets.append(
                {
                    "id": bid,
                    "index": int(bucket.spec.index),
                    "semantic_hash": str(bm["semantic_hash"]),
                    "launch_contract_sha256": str(bm.get("launch_contract_sha256") or ""),
                    "execution_mode": str(bm["execution_mode"]),
                    "ranges": bm["ranges"],
                    "dim_bounds": bm["dim_bounds"],
                    "fix_var_map": bm["fix_var_map"],
                    "runtime_dim_symbols": list(bm["runtime_dim_symbols"]),
                    "is_static_point": bool(bm["is_static_point"]),
                    "workspace_nbytes": int(bm["workspace_nbytes"]),
                    "workspace_pools": bm["workspace_pools"],
                    "target": str(bm.get("target") or source_manifest["target"]),
                    "status": "executable",
                    "codegen_backend": str(bm.get("codegen_backend") or "triton"),
                    "codegen": _strip_codegen_for_serve(bm["codegen"], facts),
                    "serve_ir": serve_ir,
                    "serve_plan": serve_plan,
                }
            )
        out_manifest["buckets"] = out_buckets
    else:
        facts = bucket_runtime_facts.get("single", {})
        serve_ir, serve_plan = _extract_serve_ir_and_plan(
            anchor_module, zeroed_views=facts.get("zeroed_views"),
        )
        out_manifest["semantic_hash"] = str(source_manifest["semantic_hash"])
        out_manifest["launch_contract_sha256"] = str(source_manifest.get("launch_contract_sha256") or "")
        out_manifest["codegen"] = _strip_codegen_for_serve(source_manifest["codegen"], facts)
        out_manifest["serve_ir"] = serve_ir
        out_manifest["serve_plan"] = serve_plan

    # Write compact JSON atomically (no indentation bloat).
    manifest_path = dst_root / "artifact.json"
    compact_text = json.dumps(_plain_json(out_manifest), sort_keys=True, separators=(",", ":"))
    tmp_manifest = dst_root / ".artifact.json.compact.tmp"
    tmp_manifest.write_text(compact_text, encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)

    if verify:
        verify_serve_artifact(dst_root, verify_payloads=True, trust_verified=False)

    all_files = [p for p in dst_root.rglob("*") if p.is_file()]
    total_bytes = sum(p.stat().st_size for p in all_files)
    return ServeExportResult(
        source_dir=src_root,
        output_dir=dst_root,
        file_count=len(all_files),
        total_bytes=total_bytes,
        manifest_bytes=manifest_path.stat().st_size,
        rdata_bytes=int(dense_rdata_desc["nbytes"]) if dense_rdata_desc is not None else 0,
    )


def verify_serve_file_entries(
    root: Path,
    files: Mapping[str, Any],
    *,
    verify_payloads: bool,
    trust_verified: bool,
    required_files: Sequence[str] = (),
) -> None:
    """Verify every file record in a serve artifact manifest against disk size and SHA-256."""
    for required in required_files:
        if required not in files:
            raise ArtifactError(f"Serve artifact is missing required file {required!r}.")
    for rel_path, desc in files.items():
        if not isinstance(rel_path, str) or not rel_path:
            raise ArtifactError(f"Invalid relative file path {rel_path!r} in serve artifact manifest.")
        if not isinstance(desc, Mapping) or "nbytes" not in desc or "sha256" not in desc:
            raise ArtifactError(f"Malformed file entry {rel_path!r} in serve artifact manifest.")
        target = resolve_artifact_path(root, rel_path)
        if not target.is_file():
            raise ArtifactError(f"Missing serve artifact file {rel_path!r}.")
        expected_nbytes = int(desc["nbytes"])
        actual_nbytes = target.stat().st_size
        if actual_nbytes != expected_nbytes:
            raise ArtifactError(
                f"Size mismatch for serve artifact file {rel_path!r}: "
                f"expected {expected_nbytes} bytes, got {actual_nbytes}."
            )
        if verify_payloads and not trust_verified:
            expected_sha = str(desc["sha256"]).strip().lower()
            actual_sha = hash_file(target).lower()
            if actual_sha != expected_sha:
                raise ArtifactError(
                    f"SHA-256 digest mismatch for serve artifact file {rel_path!r}: "
                    f"expected {expected_sha}, got {actual_sha}."
                )


def _verify_serve_files(
    root: Path,
    files: Mapping[str, Any],
    *,
    require_cubins: bool = True,
    verify_payloads: bool,
    trust_verified: bool,
) -> None:
    required_files = ("assets/cubins/manifest.json", "assets/cubins/kernels.bin") if require_cubins else ()
    verify_serve_file_entries(
        root,
        files,
        verify_payloads=verify_payloads,
        trust_verified=trust_verified,
        required_files=required_files,
    )


def _verify_serve_cpp_libraries(root: Path, manifest: Mapping[str, Any], files: Mapping[str, Any]) -> None:
    entries = manifest.get("buckets", (manifest,))
    target = str(manifest.get("target") or "")
    for entry in entries:
        codegen = entry.get("codegen") or {}
        lib = codegen.get("library")
        if not isinstance(lib, str) or lib not in files:
            raise ArtifactError(f"Serve C++ artifact is missing verified library entry {lib!r}.")
        expected_sha = str(codegen.get("library_sha256") or "")
        if expected_sha and expected_sha != str(files[lib].get("sha256") or ""):
            raise ArtifactError(f"Serve C++ artifact library digest mismatch for {lib!r}.")
        if target == "spacemit-k3":
            lib_path = resolve_artifact_path(root, lib)
            with lib_path.open("rb") as handle:
                if lib_path.name != "libflagmega_generated.so" or not _is_riscv_elf_header(handle.read(64)):
                    raise ArtifactError("SpacemiT K3 serve artifact requires an ELF64 RISC-V shared library.")


def _build_serve_buckets(
    manifest: Mapping[str, Any],
    cubin_buckets: Mapping[str, Any] | None,
) -> tuple[ServeIRModuleProxy, Any]:
    from flagmega.artifacts.reader import VerifiedBucket, VerifiedMultiBucketPackage

    specs_by_id: dict[str, ShapeBucketSpec] = {}
    if "shape_bucket" in manifest:
        for spec in shape_bucket_specs(manifest["shape_bucket"]):
            specs_by_id[spec.id] = spec
    verified_buckets = []
    anchor_module = None
    for b_data in manifest["buckets"]:
        bid = str(b_data["id"])
        b_hash = str(b_data["semantic_hash"])
        if cubin_buckets is not None and b_hash not in cubin_buckets:
            raise ArtifactError(f"Serve artifact cubin bundle does not cover bucket {bid!r}.")
        ir_proxy = ServeIRModuleProxy(b_data["serve_ir"], b_data["serve_plan"])
        spec = specs_by_id.get(bid)
        if spec is None:
            ranges = {str(k): (int(v[0]), int(v[1])) for k, v in b_data["ranges"].items()}
            spec = ShapeBucketSpec(
                id=bid,
                index=int(b_data["index"]),
                ranges=ranges,
                fix_var_map={str(k): int(v) for k, v in b_data.get("fix_var_map", {}).items()},
                is_static_point=bool(b_data.get("is_static_point", False)),
            )
        verified_buckets.append(VerifiedBucket(spec=spec, manifest=dict(b_data), module=ir_proxy, package=None))
        if bid == manifest.get("anchor_bucket_id"):
            anchor_module = ir_proxy
    if anchor_module is None or not verified_buckets:
        raise ArtifactError("Serve artifact has no valid anchor bucket.")
    return anchor_module, VerifiedMultiBucketPackage(abi=manifest["multi_bucket_abi"], buckets=tuple(verified_buckets))


def verify_serve_artifact(
    artifact_dir: str | Path,
    *,
    verify_payloads: bool = True,
    trust_verified: bool = False,
) -> tuple[dict[str, Any], ServeIRModuleProxy, Any | None]:
    """Verify a flagmega.serve-artifact/v1 binary artifact and build lightweight runtime proxies."""
    root = Path(artifact_dir).expanduser().resolve()
    manifest_path = root / "artifact.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ArtifactError(f"Cannot read serve artifact manifest {manifest_path}: {error}") from error
    if not isinstance(manifest, Mapping) or manifest.get("schema") != SERVE_ARTIFACT_SCHEMA:
        raise ArtifactError(f"Unsupported serve artifact schema in {manifest_path}.")
    if manifest.get("status") != "executable":
        raise ArtifactError("Serve artifact must have status='executable'.")

    files = manifest.get("files")
    if not isinstance(files, Mapping) or not files:
        raise ArtifactError("Serve artifact manifest is missing its verified files table.")
    is_cpp = str(manifest.get("codegen_backend") or "triton") == "cpp"
    _verify_serve_files(
        root, files, require_cubins=not is_cpp, verify_payloads=verify_payloads, trust_verified=trust_verified,
    )

    cubin_buckets: Mapping[str, Any] | None = None
    if is_cpp:
        _verify_serve_cpp_libraries(root, manifest, files)
    else:
        cubin_manifest = json.loads((root / "assets" / "cubins" / "manifest.json").read_text(encoding="utf-8"))
        if not cubin_manifest.get("direct_launch"):
            raise ArtifactError("Serve artifact cubin bundle must enable direct_launch.")
        if str(cubin_manifest.get("artifact_semantic_hash") or "") != str(manifest.get("artifact_semantic_hash") or ""):
            raise ArtifactError("Serve artifact cubin manifest semantic hash does not match artifact.json.")
        if str(cubin_manifest.get("blob_sha256") or "") != str(files["assets/cubins/kernels.bin"]["sha256"]):
            raise ArtifactError("Serve artifact cubin blob SHA-256 differs between manifests.")
        cubin_buckets = cubin_manifest.get("buckets") or {}

    if "buckets" in manifest:
        anchor_module, package = _build_serve_buckets(manifest, cubin_buckets)
        return dict(manifest), anchor_module, package

    b_hash = str(manifest.get("semantic_hash") or "")
    if cubin_buckets is not None and b_hash not in cubin_buckets:
        raise ArtifactError("Serve artifact cubin bundle does not cover the single-bucket module.")
    return dict(manifest), ServeIRModuleProxy(manifest["serve_ir"], manifest["serve_plan"]), None


__all__ = [
    "SERVE_ARTIFACT_SCHEMA",
    "ServeBufferPlanProxy",
    "ServeExportResult",
    "ServeIRModuleProxy",
    "materialize_dense_rdata",
    "verify_serve_artifact",
    "verify_serve_file_entries",
    "write_serve_artifact",
]
