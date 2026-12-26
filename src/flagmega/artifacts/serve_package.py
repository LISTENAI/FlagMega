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
import secrets
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.resources import files as package_files
from math import prod
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from flagmega.artifacts.manifest import hash_file, resolve_artifact_path
from flagmega.artifacts.rdata import read_rdata_index, verify_rdata
from flagmega.artifacts.source_layout import SOURCE_LAYOUT_DIGEST, SOURCE_LAYOUT_SCHEMA, component_layouts
from flagmega.artifacts.speculative import add_dflash2_assets, speculative_files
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
_NVFP4_HOST_SOURCE = "assets/host_kernels/cpu_nvfp4_experts.c"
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
    "host_staging_tables",
    "checkpoint_provenance",
    "tokens_per_call",
    "rollback_slots",
    "prefill_kept_rows",
    "prefill_tap_window",
    "prefill_taps_only",
    "verify_external_head",
    "dflash_tap_layers",
    "dflash_head_key",
    "int8_head_weight_layout",
    "speculative_state_abi",
    "sm120_lazy_gdn_commit",
    "ple_layer_ids",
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
    "publish_gather_inputs",
    "fork_shared",
    "join_shared",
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


from flagmega.artifacts.reader import VerifiedCppProgram, VerifiedCppProgramBundle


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
        self.zeroed_views = {}
        for space, views in data.get("zeroed_views", {}).items():
            if space not in self.memory_space_map:
                raise ArtifactError(f"Unknown zeroed_views storage {space!r}.")
            memory = self.memory_space_map[space]
            if views and (memory.kind == "shared" or memory.allocation_scope.value == "external"):
                raise ArtifactError(f"Unsupported zeroed_views storage {space!r}.")
            ranges = []
            for view in views:
                if (not isinstance(view, (list, tuple)) or len(view) != 2
                        or any(type(v) is not int for v in view) or view[0] < 0 or view[1] <= 0):
                    raise ArtifactError(f"Invalid zeroed_views range for {space!r}.")
                ranges.append(SimpleNamespace(byte_offset=view[0], byte_size=view[1]))
            self.zeroed_views[space] = tuple(ranges)
        zeroed_role = WorkspaceLifetime.PERSISTENT_ZEROED.buffer_role
        zeroed_buffers = [
            SimpleNamespace(role=zeroed_role, storage=space, weight_key=None, alias=None)
            for space, views in self.zeroed_views.items()
            if views
        ]
        rdata_weight_buffers = [
            SimpleNamespace(
                role=None,
                weight_key=str(item["weight_key"]),
                storage=str(item.get("storage", "rdata")),
                alias=item.get("alias"),
                shape=tuple(int(d) for d in item["shape"]),
                strides=tuple(int(s) for s in item["strides"]),
                dtype=data_type_from_data(item["dtype"]),
                offset=int(item["offset"]),
                mem_span=SimpleNamespace(nbytes=int(item["nbytes"])),
            )
            for item in data.get("rdata_weights", ())
        ]
        self.buffers = tuple(zeroed_buffers + rdata_weight_buffers)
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
        self.ir_version = str(data.get("ir_version", "serve/v1"))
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
        self.functions = tuple(self.function_map.values())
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
        self.constant_recipes = ()
        self.selection_points = ()
        self.selections = ()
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
    trust_verified: bool = False,
) -> dict[str, Any]:
    """Bake rdata physical chunks and all assets/sources/ programs into one flat dense rdata.bin."""
    import numpy as np

    index = read_rdata_index(src_assets)
    dst_rdata_path.parent.mkdir(parents=True, exist_ok=True)
    digest_kind = str(index.get("digest_kind") or "sha256")
    segment_nbytes = int(index.get("segment_nbytes", index["nbytes"]))

    if digest_kind != SOURCE_LAYOUT_DIGEST:
        if not trust_verified:
            verify_rdata(src_assets, verify_image_bytes=True)
        src_image = resolve_artifact_path(src_assets, str(index["image"]))
        start = chip * segment_nbytes
        if start == 0 and int(index.get("chip_count", 1)) == 1 and src_image.stat().st_size == segment_nbytes:
            _link_or_copy(src_image, dst_rdata_path)
            seg_shas = index.get("segment_sha256")
            known_sha = (
                seg_shas[0]
                if isinstance(seg_shas, list) and seg_shas and isinstance(seg_shas[0], str)
                else index.get("sha256")
            )
            digest = (
                str(known_sha)
                if trust_verified and isinstance(known_sha, str) and len(known_sha) == 64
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


def _sanitize_host_staging_tables(raw: Any) -> Any:
    """Strip build-host absolute file paths from host_staging_tables before export/comparison."""
    if not isinstance(raw, Mapping):
        return raw
    sanitized = dict(raw)
    sources = raw.get("sources")
    if isinstance(sources, Sequence) and not isinstance(sources, (str, bytes)):
        sanitized["sources"] = [{"index": i} for i in range(len(sources))]
    return sanitized


def _validate_prog_id(prog_id: str) -> str:
    if (
        not isinstance(prog_id, str)
        or not prog_id
        or prog_id in (".", "..")
        or "/" in prog_id
        or "\\" in prog_id
    ):
        raise ArtifactError(f"Invalid C++ serve bundle program id {prog_id!r}.")
    return prog_id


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
        key: (
            _sanitize_host_staging_tables(module.metadata[key])
            if key == "host_staging_tables"
            else module.metadata[key]
        )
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

    rdata_weights = []
    head_key = metadata.get("dflash_head_key")
    if isinstance(head_key, str) and head_key:
        from flagmega.ir.types import data_type_to_data

        wanted = {f"{head_key}.codes", f"{head_key}.scales"}
        for buf in plan.buffers:
            if (
                buf.storage == "rdata"
                and buf.alias is None
                and buf.weight_key in wanted
            ):
                rdata_weights.append(
                    {
                        "weight_key": str(buf.weight_key),
                        "storage": "rdata",
                        "alias": None,
                        "shape": [int(d) for d in buf.shape],
                        "strides": [int(s) for s in buf.strides],
                        "dtype": data_type_to_data(buf.dtype),
                        "offset": int(buf.offset),
                        "nbytes": int(buf.mem_span.nbytes),
                    }
                )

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
        **({"rdata_weights": rdata_weights} if rdata_weights else {}),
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
        "block_threads",
        "launch_abi_version",
        "launch_admission",
        "launch_scratch",
        "grid_barrier_counter_slots",
        "distributed_entry",
        "library",
        "library_sha256",
        "source_sha256",
        "platform",
        "target_architecture",
        "cpp_programs",
        "cpp_counter_epoch_plan",
        "readonly_device_layout",
        "operator_profile",
        "function_offset_tables",
        "continuous_stream_contract",
        "host_tensor_descriptors",
        "persistent_window_resources",
        "device_window_storage",
        "distributed_device_dptr",
        "triton_readonly_device_layout",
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
    if runtime_facts.get("compact_cpu_bindings"):
        result["compact_cpu_bindings"] = runtime_facts["compact_cpu_bindings"]
    if runtime_facts.get("prefill_cpu_bindings"):
        result["prefill_cpu_bindings"] = runtime_facts["prefill_cpu_bindings"]
    return result


def _common_leading_rdata_bytes(indices: Sequence[Mapping[str, Any]], *, granularity: int = 2 << 20) -> int:
    runs = [sorted((int(entry["offset"]), int(entry["nbytes"])) for entry in index["entries"]) for index in indices]
    end = 0
    for entries in zip(*runs, strict=False):
        if len(set(entries)) != 1:
            break
        end = entries[0][0] + entries[0][1]
    return end // granularity * granularity


def _copy_slice_and_hash(src: Path, dst: Path, start: int, nbytes: int) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    hasher = hashlib.sha256()
    with src.open("rb") as reader, dst.open("wb") as writer:
        reader.seek(start)
        remaining = nbytes
        while remaining > 0:
            chunk = reader.read(min(_COPY_CHUNK_BYTES, remaining))
            if not chunk:
                raise ArtifactError(f"Truncated readonly image read from {src}.")
            writer.write(chunk)
            hasher.update(chunk)
            remaining -= len(chunk)
    return hasher.hexdigest()


def _hash_slice(src: Path, start: int, nbytes: int) -> str:
    hasher = hashlib.sha256()
    with src.open("rb") as reader:
        reader.seek(start)
        remaining = nbytes
        while remaining > 0:
            chunk = reader.read(min(_COPY_CHUNK_BYTES, remaining))
            if not chunk:
                raise ArtifactError(f"Truncated readonly image read from {src}.")
            hasher.update(chunk)
            remaining -= len(chunk)
    return hasher.hexdigest()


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
    skip_primary_library: bool = False,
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
        if not skip_primary_library:
            entries = (manifest,) if multi_bucket_package is None else (
                bucket.manifest for bucket in multi_bucket_package.buckets
            )
            for entry in entries:
                codegen = entry.get("codegen") or {}
                lib = codegen.get("library")
                if not isinstance(lib, str) or not lib:
                    raise ArtifactError("C++ artifact codegen descriptor names no built library.")
                lib_sha = codegen.get("library_sha256")
                if not isinstance(lib_sha, str) or len(lib_sha) != 64:
                    sections = {s["name"]: s for s in entry.get("sections") or () if isinstance(s, Mapping)}
                    lib_sha = sections.get("codegen.library", {}).get("sha256")
                record_copied(lib, lib_sha)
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


def _program_token_count(module: Any) -> int:
    entry = module.function_map[module.entry]
    first_param = module.node_map[entry.parameters[0]]
    shape = getattr(first_param.type, "shape", None)
    if not shape:
        return 1
    first = shape[0]
    fixed = getattr(first, "fixed_value", None)
    return int(fixed) if fixed is not None else 1


def _assert_disjoint_paths(dst_root: Path, sources: Sequence[Path]) -> None:
    """Reject equal or nested output/input paths before touching any files."""
    for src in sources:
        resolved = src.expanduser().resolve()
        if dst_root == resolved or dst_root.is_relative_to(resolved) or resolved.is_relative_to(dst_root):
            raise ArtifactError(
                f"Serve artifact output directory {dst_root} must not overlap input directory {resolved}."
            )


def _replace_directory_atomically(stage_dir: Path, dst_root: Path) -> None:
    """Commit a verified staging directory into ``dst_root``, restoring any prior path on failure."""
    if not dst_root.exists() and not dst_root.is_symlink():
        os.replace(stage_dir, dst_root)
        return
    backup_dir = dst_root.parent / f".{dst_root.name}.backup-{os.getpid()}-{secrets.token_hex(4)}"
    os.replace(dst_root, backup_dir)
    try:
        os.replace(stage_dir, dst_root)
    except Exception:
        if (backup_dir.exists() or backup_dir.is_symlink()) and not dst_root.exists() and not dst_root.is_symlink():
            os.replace(backup_dir, dst_root)
        raise
    if backup_dir.is_dir() and not backup_dir.is_symlink():
        shutil.rmtree(backup_dir, ignore_errors=True)
    elif backup_dir.exists() or backup_dir.is_symlink():
        backup_dir.unlink(missing_ok=True)


def _dflash2_export_sources(checkpoint, vocab, dst_root, source_manifest, anchor_module, package):
    if checkpoint is None:
        return None
    if (source_manifest.get("target") != "nvidia-sm120" or source_manifest.get("codegen_backend") != "triton"
            or package is None or not any(bucket.manifest.get("role") == "speculative_verify"
                                         for bucket in package.buckets)):
        raise ArtifactError("DFlash2 export requires a compiled nvidia-sm120 speculative verification artifact.")
    checkpoint = checkpoint.resolve()
    vocab = (vocab or checkpoint / "draft_vocab.txt").resolve()
    sources = [checkpoint, vocab]
    if target_checkpoint := anchor_module.metadata.get("checkpoint_path"):
        sources.append(Path(target_checkpoint))
    _assert_disjoint_paths(dst_root, sources)
    return checkpoint, vocab


def write_serve_artifact(
    source_dir: str | Path,
    output_dir: str | Path,
    *,
    source_manifest: Mapping[str, Any],
    anchor_module: Any,
    multi_bucket_package: Any | None,
    bucket_runtime_facts: Mapping[str, Mapping[str, Any]],
    artifact_semantic_hash: str,
    extra_cpp_programs: Sequence[tuple[str, Path, Mapping[str, Any], Any, Mapping[str, Any]]] = (),
    dflash2_checkpoint: Path | None = None,
    dflash2_vocab: Path | None = None,
    verify: bool = True,
    trust_verified: bool = False,
) -> ServeExportResult:
    """Write a minimal verified serve-only binary artifact (flagmega.serve-artifact/v1)."""
    src_root = Path(source_dir).expanduser().resolve()
    dst_root = Path(output_dir).expanduser().resolve()
    _assert_disjoint_paths(dst_root, [src_root, *(Path(p[1]) for p in extra_cpp_programs)])

    backend = str(source_manifest.get("codegen_backend") or "triton")
    dflash2 = _dflash2_export_sources(
        dflash2_checkpoint, dflash2_vocab, dst_root, source_manifest, anchor_module, multi_bucket_package,
    )
    is_cpp_bundle = backend == "cpp" and bool(extra_cpp_programs)
    if extra_cpp_programs and backend != "cpp":
        raise ArtifactError("Multi-program serve bundles are only supported for the C++ backend.")

    dst_root.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{dst_root.name}.staging-", dir=dst_root.parent))
    try:
        files = _copy_binary_assets(
            src_root, stage_dir, source_manifest,
            multi_bucket_package=multi_bucket_package, skip_primary_library=is_cpp_bundle,
        )

        if is_cpp_bundle:
            result = _write_cpp_bundle_serve_artifact(
                src_root,
                stage_dir,
                source_manifest=source_manifest,
                decode_module=anchor_module,
                decode_facts=bucket_runtime_facts.get("single", {}),
                extra_cpp_programs=extra_cpp_programs,
                files=files,
                artifact_semantic_hash=artifact_semantic_hash,
                verify=verify,
                trust_verified=trust_verified,
            )
            _replace_directory_atomically(stage_dir, dst_root)
            return ServeExportResult(
                source_dir=result.source_dir,
                output_dir=dst_root,
                file_count=result.file_count,
                total_bytes=result.total_bytes,
                manifest_bytes=result.manifest_bytes,
                rdata_bytes=result.rdata_bytes,
            )

        # Materialize single flat dense assets/rdata.bin (baking in all assets/sources/!).
        shared_readonly = source_manifest.get("shared_readonly") or source_manifest.get("rdata")
        dense_rdata_desc = None
        if isinstance(shared_readonly, Mapping):
            dense_rdata_desc = materialize_dense_rdata(
                src_root / "assets",
                stage_dir / "assets" / "rdata.bin",
                anchor_module,
                chip=0,
                trust_verified=trust_verified,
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
            "codegen_backend": backend,
            "artifact_semantic_hash": str(artifact_semantic_hash),
            "files": files,
        }
        if dense_rdata_desc is not None:
            out_manifest["shared_readonly"] = dense_rdata_desc
        for shared_key in ("expert_bank", "host_staging"):
            if shared_key in source_manifest and source_manifest[shared_key] is not None:
                out_manifest[shared_key] = source_manifest[shared_key]
        bank = anchor_module.metadata.get("expert_bank") or source_manifest.get("expert_bank")
        if isinstance(bank, Mapping) and bank.get("nvfp4") is not None and bank.get("cold_bytes", 0) > 0:
            source = package_files("flagmega.runtime.backends.triton").joinpath("cpu_nvfp4_experts.c")
            destination = stage_dir / _NVFP4_HOST_SOURCE
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(source.read_bytes())
            files[_NVFP4_HOST_SOURCE] = {"nbytes": destination.stat().st_size, "sha256": hash_file(destination)}
            out_manifest["host_kernels"] = {"nvfp4_experts": _NVFP4_HOST_SOURCE}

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
                codegen = _strip_codegen_for_serve(bm["codegen"], facts)
                if backend == "cpp":
                    codegen["library_sha256"] = files[codegen["library"]]["sha256"]
                out_buckets.append(
                    {
                        "id": bid,
                        "index": int(bucket.spec.index),
                        "semantic_hash": str(bm["semantic_hash"]),
                        "launch_contract_sha256": str(bm.get("launch_contract_sha256") or ""),
                        "execution_mode": str(bm["execution_mode"]),
                        **({"role": bm["role"]} if "role" in bm else {}),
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
                        "codegen": codegen,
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
            stripped = _strip_codegen_for_serve(source_manifest["codegen"], facts)
            if backend == "cpp":
                lib_rel = str(stripped.get("library") or "")
                if lib_rel in files:
                    stripped["library_sha256"] = str(files[lib_rel]["sha256"])
            out_manifest["codegen"] = stripped
            out_manifest["serve_ir"] = serve_ir
            out_manifest["serve_plan"] = serve_plan

        if dflash2 is not None:
            add_dflash2_assets(stage_dir, out_manifest, anchor_module.metadata, *dflash2)

        # Write compact JSON atomically (no indentation bloat).
        manifest_path = stage_dir / "artifact.json"
        compact_text = json.dumps(_plain_json(out_manifest), sort_keys=True, separators=(",", ":"))
        tmp_manifest = stage_dir / ".artifact.json.compact.tmp"
        tmp_manifest.write_text(compact_text, encoding="utf-8")
        os.replace(tmp_manifest, manifest_path)

        if verify:
            verify_serve_artifact(stage_dir, verify_payloads=True, trust_verified=False)

        all_files = [p for p in stage_dir.rglob("*") if p.is_file()]
        total_bytes = sum(p.stat().st_size for p in all_files)
        manifest_bytes = manifest_path.stat().st_size
        _replace_directory_atomically(stage_dir, dst_root)
        return ServeExportResult(
            source_dir=src_root,
            output_dir=dst_root,
            file_count=len(all_files),
            total_bytes=total_bytes,
            manifest_bytes=manifest_bytes,
            rdata_bytes=int(dense_rdata_desc["nbytes"]) if dense_rdata_desc is not None else 0,
        )
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


_SHARED_CPP_BUNDLE_METADATA_KEYS = (
    "architecture",
    "model_type",
    "vocab_size",
    "hidden_size",
    "context_length",
    "num_layers",
    "num_hidden_layers",
    "num_experts",
    "num_experts_per_tok",
    "ple_layer_ids",
    "kv_cache_config",
    "host_token_embedding",
    "host_table_storage",
    "host_staging_tables",
)


def _verify_source_rdata_for_split(
    prog_id: str,
    prog_src: Path,
    *,
    trust_verified: bool,
) -> Mapping[str, Any]:
    assets_dir = prog_src / "assets"
    index = read_rdata_index(assets_dir)
    if int(index.get("chip_count", 1)) != 1:
        raise ArtifactError(
            f"Program {prog_id!r} uses multi-chip rdata (chip_count={index.get('chip_count')}), "
            "which is not supported for split C++ serve bundles."
        )
    digest_kind = str(index.get("digest_kind") or "sha256")
    if digest_kind == SOURCE_LAYOUT_DIGEST or index.get("schema") == SOURCE_LAYOUT_SCHEMA:
        raise ArtifactError(
            f"Program {prog_id!r} uses source-composed rdata layout ({SOURCE_LAYOUT_DIGEST}), "
            "which is not supported for split C++ serve bundles; materialize dense rdata first."
        )
    if not trust_verified:
        verify_rdata(assets_dir, verify_image_bytes=True)
    return index


def _extract_program_state_signature(module: Any, tokens: int, prog_id: str) -> dict[str, Any]:
    entry = module.function_map.get(module.entry)
    if entry is None or not entry.parameters or not entry.outputs:
        raise ArtifactError(f"Program {prog_id!r} entry signature is missing parameters or outputs.")
    first_type = module.node_map[entry.parameters[0]].type
    first_shape = getattr(first_type, "shape", ())
    first_fixed = getattr(first_shape[0], "fixed_value", None) if first_shape else None
    if len(first_shape) != 1 or first_fixed != tokens:
        raise ArtifactError(
            f"Program {prog_id!r} input_ids shape does not match declared token count T={tokens}."
        )
    ref_params: list[RefType] = []
    ple_rows: list[tuple[Any, tuple[Any, ...]]] = []
    ple_history: list[tuple[Any, tuple[Any, ...]]] = []
    for pid in entry.parameters[1:]:
        ptype = module.node_map[pid].type
        if isinstance(ptype, RefType):
            ref_params.append(ptype)
        elif isinstance(ptype, TensorType) and str(pid).startswith("ple_rows_"):
            if not ptype.shape or getattr(ptype.shape[0], "fixed_value", None) != tokens:
                raise ArtifactError(
                    f"Program {prog_id!r} host-staged input {pid!r} leading extent must equal T={tokens}."
                )
            ple_rows.append((ptype.dtype, ptype.shape[1:]))
        elif isinstance(ptype, TensorType) and str(pid).startswith("ple_history_"):
            ple_history.append((ptype.dtype, ptype.shape))
    out_type = module.node_map[entry.outputs[0]].type
    out_sig = (getattr(out_type, "dtype", None), getattr(out_type, "shape", ()))
    return {
        "input_dtype": getattr(first_type, "dtype", None),
        "ref_params": tuple(ref_params),
        "ple_rows": tuple(ple_rows),
        "ple_history": tuple(ple_history),
        "output": out_sig,
    }


def _validate_cpp_bundle_compatibility(
    decode_module: Any,
    prog_module: Any,
    prog_id: str,
    prog_tokens: int,
    *,
    decode_manifest: Mapping[str, Any] | None = None,
    prog_manifest: Mapping[str, Any] | None = None,
) -> None:
    decode_meta = getattr(decode_module, "metadata", {}) or {}
    prog_meta = getattr(prog_module, "metadata", {}) or {}
    for key in _SHARED_CPP_BUNDLE_METADATA_KEYS:
        d_val = decode_meta.get(key)
        p_val = prog_meta.get(key)
        if key == "host_staging_tables":
            d_val = _sanitize_host_staging_tables(d_val)
            p_val = _sanitize_host_staging_tables(p_val)
        # An existing bundle has JSON lists where a compiled module has frozen tuples.
        if (key in decode_meta or key in prog_meta) and _plain_json(d_val) != _plain_json(p_val):
            raise ArtifactError(
                f"Program {prog_id!r} metadata {key!r} ({p_val!r}) "
                f"disagrees with decode program ({d_val!r})."
            )
    if "tokens_per_call" in prog_meta and int(prog_meta["tokens_per_call"]) != prog_tokens:
        raise ArtifactError(
            f"Program {prog_id!r} metadata tokens_per_call={prog_meta['tokens_per_call']!r} "
            f"disagrees with T={prog_tokens}."
        )
    ctx_len = prog_meta.get("context_length")
    if isinstance(ctx_len, int) and prog_tokens > ctx_len:
        raise ArtifactError(
            f"Program {prog_id!r} token count T={prog_tokens} exceeds context_length={ctx_len}."
        )
    if (
        decode_manifest is not None
        and prog_manifest is not None
        and decode_manifest.get("host_staging") != prog_manifest.get("host_staging")
    ):
        raise ArtifactError(f"Program {prog_id!r} host_staging manifest differs from decode program.")

    decode_sig = _extract_program_state_signature(decode_module, 1, "decode")
    prog_sig = _extract_program_state_signature(prog_module, prog_tokens, prog_id)
    for field in ("input_dtype", "ref_params", "ple_rows", "ple_history", "output"):
        if decode_sig[field] != prog_sig[field]:
            raise ArtifactError(
                f"Program {prog_id!r} state/IO ABI {field!r} is incompatible with decode program."
            )


def _write_cpp_bundle_serve_artifact(
    decode_src_root: Path,
    dst_root: Path,
    *,
    source_manifest: Mapping[str, Any],
    decode_module: Any,
    decode_facts: Mapping[str, Any],
    extra_cpp_programs: Sequence[tuple[str, Path, Mapping[str, Any], Any, Mapping[str, Any]]],
    files: dict[str, dict[str, Any]],
    artifact_semantic_hash: str,
    verify: bool,
    trust_verified: bool = False,
) -> ServeExportResult:
    target = str(source_manifest.get("target") or "")
    decode_tokens = _program_token_count(decode_module)
    if decode_tokens != 1:
        raise ArtifactError(f"Primary serve artifact must be single-token decode (T=1), got T={decode_tokens}.")

    entries = [
        (f"s{decode_tokens}", decode_src_root, source_manifest, decode_module, decode_facts),
        *extra_cpp_programs,
    ]
    seen_tokens: set[int] = set()
    seen_ids: set[str] = set()
    for prog_id, prog_src, prog_manifest, prog_module, _ in entries:
        _validate_prog_id(prog_id)
        if prog_id in seen_ids:
            raise ArtifactError(f"Duplicate program id {prog_id!r} in C++ serve bundle.")
        seen_ids.add(prog_id)
        if str(prog_manifest.get("codegen_backend") or "") != "cpp":
            raise ArtifactError(f"Program {prog_id!r} must use codegen_backend='cpp'.")
        if str(prog_manifest.get("target") or "") != target:
            raise ArtifactError(f"Program {prog_id!r} target differs from decode target {target!r}.")
        tokens = _program_token_count(prog_module)
        if tokens in seen_tokens:
            raise ArtifactError(f"Duplicate token count T={tokens} in C++ serve bundle.")
        seen_tokens.add(tokens)
        if prog_src != decode_src_root:
            _validate_cpp_bundle_compatibility(
                decode_module,
                prog_module,
                prog_id,
                tokens,
                decode_manifest=source_manifest,
                prog_manifest=prog_manifest,
            )
    _require_cpp_bundle_staging(source_manifest)
    indices = [
        _verify_source_rdata_for_split(prog_id, prog_src, trust_verified=trust_verified)
        for prog_id, prog_src, _, _, _ in entries
    ]

    leading_nbytes = _common_leading_rdata_bytes(indices, granularity=2 << 20)
    if leading_nbytes <= 0:
        raise ArtifactError(
            "Programs in a C++ serve bundle must share leading readonly weights; compile from one checkpoint."
        )

    decode_image = resolve_artifact_path(decode_src_root / "assets", str(indices[0]["image"]))
    leading_rel = "assets/rdata_leading.bin"
    leading_dst = resolve_artifact_path(dst_root, leading_rel)
    leading_sha = _copy_slice_and_hash(decode_image, leading_dst, 0, leading_nbytes)
    files[leading_rel] = {"nbytes": leading_nbytes, "sha256": leading_sha}
    shared_leading_desc = {"path": leading_rel, "nbytes": leading_nbytes, "sha256": leading_sha}

    out_programs: list[dict[str, Any]] = []
    total_rdata_bytes = leading_nbytes
    decode_entry_payload: dict[str, Any] | None = None

    for (prog_id, prog_src, prog_manifest, prog_module, prog_facts), index in zip(entries, indices, strict=True):
        tokens = _program_token_count(prog_module)
        prog_image = resolve_artifact_path(prog_src / "assets", str(index["image"]))
        seg_nbytes = int(index.get("segment_nbytes", index["nbytes"]))
        if seg_nbytes < leading_nbytes:
            raise ArtifactError(f"Program {prog_id!r} readonly image is smaller than shared leading extent.")
        if prog_src != decode_src_root and _hash_slice(prog_image, 0, leading_nbytes) != leading_sha:
            raise ArtifactError(f"Program {prog_id!r} leading readonly weights differ from decode program.")

        tail_nbytes = seg_nbytes - leading_nbytes
        tail_rel = f"programs/{prog_id}/rdata_tail.bin"
        tail_dst = resolve_artifact_path(dst_root, tail_rel)
        tail_sha = _copy_slice_and_hash(prog_image, tail_dst, leading_nbytes, tail_nbytes)
        files[tail_rel] = {"nbytes": tail_nbytes, "sha256": tail_sha}
        total_rdata_bytes += tail_nbytes

        codegen = dict(prog_manifest["codegen"])
        src_lib = resolve_artifact_path(prog_src, str(codegen["library"]))
        dst_lib_rel = f"programs/{prog_id}/libflagmega_generated.so"
        dst_lib = resolve_artifact_path(dst_root, dst_lib_rel)
        _link_or_copy(src_lib, dst_lib)
        lib_sha = hash_file(dst_lib)
        expected_lib_sha = codegen.get("library_sha256")
        if isinstance(expected_lib_sha, str) and len(expected_lib_sha) == 64 and lib_sha != expected_lib_sha:
            raise ArtifactError(f"Program {prog_id!r} library SHA-256 differs from its source manifest.")
        files[dst_lib_rel] = {"nbytes": dst_lib.stat().st_size, "sha256": lib_sha}

        stripped_codegen = _strip_codegen_for_serve(codegen, prog_facts)
        stripped_codegen["library"] = dst_lib_rel
        stripped_codegen["library_sha256"] = lib_sha

        serve_ir, serve_plan = _extract_serve_ir_and_plan(
            prog_module, zeroed_views=prog_facts.get("zeroed_views"),
        )
        prog_rdata = {
            "leading_image": leading_rel,
            "leading_nbytes": leading_nbytes,
            "leading_sha256": leading_sha,
            "tail_image": tail_rel,
            "tail_nbytes": tail_nbytes,
            "tail_sha256": tail_sha,
            "segment_nbytes": seg_nbytes,
            "nbytes": seg_nbytes,
        }
        prog_payload = {
            "id": prog_id,
            "tokens": tokens,
            "semantic_hash": str(prog_manifest["semantic_hash"]),
            "launch_contract_sha256": str(prog_manifest.get("launch_contract_sha256") or ""),
            "target": target,
            "status": "executable",
            "codegen_backend": "cpp",
            "rdata": prog_rdata,
            "codegen": stripped_codegen,
            "serve_ir": serve_ir,
            "serve_plan": serve_plan,
        }
        out_programs.append(prog_payload)
        if tokens == 1:
            decode_entry_payload = prog_payload

    assert decode_entry_payload is not None
    out_manifest: dict[str, Any] = {
        "schema": SERVE_ARTIFACT_SCHEMA,
        "status": "executable",
        "target": target,
        "codegen_backend": "cpp",
        "artifact_semantic_hash": str(artifact_semantic_hash),
        "decode_program_id": decode_entry_payload["id"],
        "shared_leading_rdata": shared_leading_desc,
        "shared_readonly": {
            "leading_image": leading_rel,
            "nbytes": total_rdata_bytes,
            "leading_nbytes": leading_nbytes,
            "sha256": leading_sha,
        },
        "files": files,
        "programs": out_programs,
        "semantic_hash": decode_entry_payload["semantic_hash"],
        "launch_contract_sha256": decode_entry_payload["launch_contract_sha256"],
        "codegen": decode_entry_payload["codegen"],
        "serve_ir": decode_entry_payload["serve_ir"],
        "serve_plan": decode_entry_payload["serve_plan"],
    }
    for shared_key in ("expert_bank", "host_staging"):
        if shared_key in source_manifest and source_manifest[shared_key] is not None:
            out_manifest[shared_key] = source_manifest[shared_key]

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
        source_dir=decode_src_root,
        output_dir=dst_root,
        file_count=len(all_files),
        total_bytes=total_bytes,
        manifest_bytes=manifest_path.stat().st_size,
        rdata_bytes=total_rdata_bytes,
    )


def extend_cpp_serve_bundle(
    source_bundle_dir: str | Path,
    output_dir: str | Path,
    *,
    existing_manifest: Mapping[str, Any],
    extra_cpp_programs: Sequence[tuple[str, Path, Mapping[str, Any], Any, Mapping[str, Any]]],
    verify: bool = True,
    trust_verified: bool = False,
) -> ServeExportResult:
    """Append additional fixed-T C++ prefill programs to an existing C++ serve bundle."""
    src_root = Path(source_bundle_dir).expanduser().resolve()
    dst_root = Path(output_dir).expanduser().resolve()
    _assert_disjoint_paths(dst_root, [src_root, *(Path(p[1]) for p in extra_cpp_programs)])
    if existing_manifest.get("schema") != SERVE_ARTIFACT_SCHEMA or existing_manifest.get("codegen_backend") != "cpp":
        raise ArtifactError("Only C++ flagmega.serve-artifact/v1 bundles can be extended with --prefill-artifact.")
    if "programs" not in existing_manifest or not isinstance(existing_manifest.get("shared_leading_rdata"), Mapping):
        raise ArtifactError("Source C++ serve artifact must be a multi-program bundle with shared_leading_rdata.")
    _require_cpp_bundle_staging(existing_manifest)
    if not extra_cpp_programs:
        raise ArtifactError("At least one --prefill-artifact is required to extend a C++ serve bundle.")

    dst_root.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{dst_root.name}.staging-", dir=dst_root.parent))
    try:
        target = str(existing_manifest.get("target") or "")
        leading_desc = dict(existing_manifest["shared_leading_rdata"])
        leading_rel = str(leading_desc["path"])
        leading_nbytes = int(leading_desc["nbytes"])
        leading_sha = str(leading_desc["sha256"])

        files: dict[str, dict[str, Any]] = {}
        for rel_path, desc in (existing_manifest.get("files") or {}).items():
            src_file = resolve_artifact_path(src_root, str(rel_path))
            dst_file = resolve_artifact_path(stage_dir, str(rel_path))
            _link_or_copy(src_file, dst_file)
            files[str(rel_path)] = {"nbytes": int(desc["nbytes"]), "sha256": str(desc["sha256"])}

        out_programs: list[dict[str, Any]] = [dict(p) for p in existing_manifest["programs"]]
        seen_tokens = {int(p["tokens"]) for p in out_programs}
        seen_ids = {str(p.get("id") or "") for p in out_programs}
        total_rdata_bytes = int((existing_manifest.get("shared_readonly") or {}).get("nbytes", leading_nbytes))
        decode_id = str(existing_manifest.get("decode_program_id") or "")
        decode_data = next((p for p in out_programs if str(p.get("id") or "") == decode_id), None)
        if decode_data is None:
            raise ArtifactError("Source C++ serve bundle has no valid decode program.")
        decode_proxy = ServeIRModuleProxy(decode_data["serve_ir"], decode_data["serve_plan"])

        for prog_id, prog_src, prog_manifest, prog_module, prog_facts in extra_cpp_programs:
            _validate_prog_id(prog_id)
            if prog_id in seen_ids:
                raise ArtifactError(f"Duplicate program id {prog_id!r} in C++ serve bundle.")
            seen_ids.add(prog_id)
            if str(prog_manifest.get("codegen_backend") or "") != "cpp":
                raise ArtifactError(f"Program {prog_id!r} must use codegen_backend='cpp'.")
            if str(prog_manifest.get("target") or "") != target:
                raise ArtifactError(f"Program {prog_id!r} target differs from bundle target {target!r}.")
            tokens = _program_token_count(prog_module)
            if tokens in seen_tokens:
                raise ArtifactError(f"Duplicate token count T={tokens} in C++ serve bundle.")
            seen_tokens.add(tokens)
            _validate_cpp_bundle_compatibility(
                decode_proxy,
                prog_module,
                prog_id,
                tokens,
                decode_manifest=existing_manifest,
                prog_manifest=prog_manifest,
            )

            index = _verify_source_rdata_for_split(prog_id, prog_src, trust_verified=trust_verified)
            prog_image = resolve_artifact_path(prog_src / "assets", str(index["image"]))
            seg_nbytes = int(index.get("segment_nbytes", index["nbytes"]))
            if seg_nbytes < leading_nbytes:
                raise ArtifactError(f"Program {prog_id!r} readonly image is smaller than bundle leading extent.")
            if _hash_slice(prog_image, 0, leading_nbytes) != leading_sha:
                raise ArtifactError(f"Program {prog_id!r} leading readonly weights differ from the existing bundle.")

            tail_nbytes = seg_nbytes - leading_nbytes
            tail_rel = f"programs/{prog_id}/rdata_tail.bin"
            tail_dst = resolve_artifact_path(stage_dir, tail_rel)
            tail_sha = _copy_slice_and_hash(prog_image, tail_dst, leading_nbytes, tail_nbytes)
            files[tail_rel] = {"nbytes": tail_nbytes, "sha256": tail_sha}
            total_rdata_bytes += tail_nbytes

            codegen = dict(prog_manifest["codegen"])
            src_lib = resolve_artifact_path(prog_src, str(codegen["library"]))
            dst_lib_rel = f"programs/{prog_id}/libflagmega_generated.so"
            dst_lib = resolve_artifact_path(stage_dir, dst_lib_rel)
            _link_or_copy(src_lib, dst_lib)
            lib_sha = hash_file(dst_lib)
            expected_lib_sha = codegen.get("library_sha256")
            if isinstance(expected_lib_sha, str) and len(expected_lib_sha) == 64 and lib_sha != expected_lib_sha:
                raise ArtifactError(f"Program {prog_id!r} library SHA-256 differs from its source manifest.")
            files[dst_lib_rel] = {"nbytes": dst_lib.stat().st_size, "sha256": lib_sha}

            stripped_codegen = _strip_codegen_for_serve(codegen, prog_facts)
            stripped_codegen["library"] = dst_lib_rel
            stripped_codegen["library_sha256"] = lib_sha

            serve_ir, serve_plan = _extract_serve_ir_and_plan(
                prog_module, zeroed_views=prog_facts.get("zeroed_views"),
            )
            out_programs.append(
                {
                    "id": prog_id,
                    "tokens": tokens,
                    "semantic_hash": str(prog_manifest["semantic_hash"]),
                    "launch_contract_sha256": str(prog_manifest.get("launch_contract_sha256") or ""),
                    "target": target,
                    "status": "executable",
                    "codegen_backend": "cpp",
                    "rdata": {
                        "leading_image": leading_rel,
                        "leading_nbytes": leading_nbytes,
                        "leading_sha256": leading_sha,
                        "tail_image": tail_rel,
                        "tail_nbytes": tail_nbytes,
                        "tail_sha256": tail_sha,
                        "segment_nbytes": seg_nbytes,
                        "nbytes": seg_nbytes,
                    },
                    "codegen": stripped_codegen,
                    "serve_ir": serve_ir,
                    "serve_plan": serve_plan,
                }
            )

        out_programs.sort(key=lambda item: int(item["tokens"]))
        out_manifest = dict(existing_manifest)
        out_manifest["files"] = files
        out_manifest["programs"] = out_programs
        out_manifest["shared_readonly"] = {
            "leading_image": leading_rel,
            "nbytes": total_rdata_bytes,
            "leading_nbytes": leading_nbytes,
            "sha256": leading_sha,
        }

        manifest_path = stage_dir / "artifact.json"
        compact_text = json.dumps(_plain_json(out_manifest), sort_keys=True, separators=(",", ":"))
        tmp_manifest = stage_dir / ".artifact.json.compact.tmp"
        tmp_manifest.write_text(compact_text, encoding="utf-8")
        os.replace(tmp_manifest, manifest_path)

        if verify:
            verify_serve_artifact(stage_dir, verify_payloads=True, trust_verified=False)

        all_files = [p for p in stage_dir.rglob("*") if p.is_file()]
        total_bytes = sum(p.stat().st_size for p in all_files)
        manifest_bytes = manifest_path.stat().st_size
        _replace_directory_atomically(stage_dir, dst_root)
        return ServeExportResult(
            source_dir=src_root,
            output_dir=dst_root,
            file_count=len(all_files),
            total_bytes=total_bytes,
            manifest_bytes=manifest_bytes,
            rdata_bytes=total_rdata_bytes,
        )
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def verify_serve_file_entries(
    root: Path,
    files: Mapping[str, Any],
    *,
    verify_payloads: bool,
    trust_verified: bool,
    always_hash: frozenset[str] = frozenset(),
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
        must_hash = (
            verify_payloads
            or rel_path in always_hash
            or rel_path.endswith(".so")
            or rel_path == "assets/cubins/manifest.json"
        )
        if rel_path == _NVFP4_HOST_SOURCE or (must_hash and not trust_verified):
            expected_sha = str(desc["sha256"]).strip().lower()
            actual_sha = hash_file(target).lower()
            if actual_sha != expected_sha:
                raise ArtifactError(
                    f"SHA-256 digest mismatch for serve artifact file {rel_path!r}: "
                    f"expected {expected_sha}, got {actual_sha}."
                )


def _verify_serve_cpp_libraries(root: Path, manifest: Mapping[str, Any], files: Mapping[str, Any]) -> None:
    entries = manifest.get("programs", manifest.get("buckets", (manifest,)))
    target = str(manifest.get("target") or "")
    for entry in entries:
        codegen = entry.get("codegen") or {}
        lib = codegen.get("library")
        if not isinstance(lib, str) or lib not in files:
            raise ArtifactError(f"Serve C++ artifact is missing verified library entry {lib!r}.")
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
                execution_mode=b_data["execution_mode"],
                role=b_data.get("role"),
            )
        verified_buckets.append(VerifiedBucket(spec=spec, manifest=dict(b_data), module=ir_proxy, package=None))
        if bid == manifest.get("anchor_bucket_id"):
            anchor_module = ir_proxy
    if anchor_module is None or not verified_buckets:
        raise ArtifactError("Serve artifact has no valid anchor bucket.")
    return anchor_module, VerifiedMultiBucketPackage(abi=manifest["multi_bucket_abi"], buckets=tuple(verified_buckets))


def _verify_cpp_codegen_descriptor(
    codegen: Any,
    files: Mapping[str, Any],
    context: str,
) -> None:
    if not isinstance(codegen, Mapping):
        raise ArtifactError(f"{context} is missing its codegen descriptor.")
    lib_rel = str(codegen.get("library") or "")
    if not lib_rel or lib_rel not in files:
        raise ArtifactError(f"{context} is missing verified library {lib_rel!r}.")
    lib_sha = codegen.get("library_sha256")
    if not isinstance(lib_sha, str) or len(lib_sha) != 64 or lib_sha != str(files[lib_rel]["sha256"]):
        raise ArtifactError(f"{context} library {lib_rel!r} SHA-256 is missing or disagrees with files table.")
    cpp_programs = codegen.get("cpp_programs")
    if cpp_programs is not None:
        from flagmega.abi.native.program_abi import PROGRAM_SCHEMA
        from flagmega.abi.native.program_abi import identity as program_identity

        if not isinstance(cpp_programs, Mapping) or cpp_programs.get("schema") != PROGRAM_SCHEMA:
            raise ArtifactError(f"{context} cpp_programs has an unsupported or missing schema.")
        expected_plan = program_identity({k: v for k, v in cpp_programs.items() if k != "plan_sha256"})
        if cpp_programs.get("plan_sha256") != expected_plan:
            raise ArtifactError(f"{context} cpp_programs plan_sha256 does not match its manifest payload.")
        entries = cpp_programs.get("entries")
        if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)) or not entries:
            raise ArtifactError(f"{context} cpp_programs must declare a non-empty entries list.")
        for entry in entries:
            if (
                not isinstance(entry, Mapping)
                or type(entry.get("entry_id")) is not int
                or not isinstance(entry.get("signature"), Sequence)
                or isinstance(entry.get("signature"), (str, bytes))
            ):
                raise ArtifactError(f"{context} cpp_programs entry is missing required entry_id or signature.")


def _verify_cpp_program_entry(
    p_data: Mapping[str, Any],
    files: Mapping[str, Any],
    *,
    target: str,
    leading_rel: str,
    leading_nbytes: int,
    leading_sha: str,
    seen_tokens: set[int],
    seen_ids: set[str],
) -> tuple[VerifiedCppProgram, int]:
    pid = _validate_prog_id(str(p_data.get("id") or ""))
    if pid in seen_ids:
        raise ArtifactError(f"C++ serve bundle has duplicate program id {pid!r}.")
    seen_ids.add(pid)
    if str(p_data.get("target") or "") != target or str(p_data.get("codegen_backend") or "") != "cpp":
        raise ArtifactError(f"C++ serve bundle program {pid!r} target/backend disagrees with bundle manifest.")
    if p_data.get("status") != "executable":
        raise ArtifactError(f"C++ serve bundle program {pid!r} must have status='executable'.")
    tokens = int(p_data.get("tokens", 0))
    if tokens <= 0 or tokens in seen_tokens:
        raise ArtifactError(f"C++ serve bundle program {pid!r} has invalid or duplicate token count {tokens}.")
    seen_tokens.add(tokens)

    _verify_cpp_codegen_descriptor(p_data.get("codegen"), files, f"C++ serve bundle program {pid!r}")

    rdata = p_data.get("rdata")
    if not isinstance(rdata, Mapping):
        raise ArtifactError(f"C++ serve bundle program {pid!r} is missing its rdata descriptor.")
    tail_rel = str(rdata.get("tail_image") or "")
    if tail_rel not in files:
        raise ArtifactError(f"C++ serve bundle is missing rdata tail {tail_rel!r} for program {pid!r}.")
    tail_nbytes = int(rdata.get("tail_nbytes", -1))
    seg_nbytes = int(rdata.get("segment_nbytes", -1))
    total_nbytes = int(rdata.get("nbytes", -1))
    if (
        str(rdata.get("leading_image") or "") != leading_rel
        or int(rdata.get("leading_nbytes", -1)) != leading_nbytes
        or str(rdata.get("leading_sha256") or "") != leading_sha
        or tail_nbytes < 0
        or tail_nbytes != int(files[tail_rel]["nbytes"])
        or str(rdata.get("tail_sha256") or "") != str(files[tail_rel]["sha256"])
        or seg_nbytes != leading_nbytes + tail_nbytes
        or total_nbytes != seg_nbytes
    ):
        raise ArtifactError(f"C++ serve bundle program {pid!r} readonly split layout is inconsistent.")

    ir_proxy = ServeIRModuleProxy(p_data["serve_ir"], p_data["serve_plan"])
    _verify_cpp_zeroed_views(ir_proxy, p_data["codegen"])
    prog_manifest = {**dict(p_data), "schema": SERVE_ARTIFACT_SCHEMA, "files": dict(files)}
    return VerifiedCppProgram(id=pid, tokens=tokens, manifest=prog_manifest, module=ir_proxy), tail_nbytes


def _verify_cpp_zeroed_views(module: ServeIRModuleProxy, codegen: Mapping[str, Any]) -> None:
    views = module.serve_buffer_plan.zeroed_views
    pending = {space for space, ranges in views.items() if ranges}
    if not pending:
        return
    for pool in codegen.get("runtime_binding", {}).get("pools", ()):
        storage = pool["storage"]
        if not views.get(storage):
            continue
        nbytes = pool["nbytes"]
        count = pool.get("scope_count", 1)
        extent = pool.get("scope_nbytes", nbytes)
        if (storage == "rdata" or pool.get("expert_bank") is not None
                or any(type(v) is not int or v <= 0 for v in (nbytes, count, extent))
                or count * extent > nbytes
                or any(view.byte_offset + view.byte_size > extent for view in views[storage])):
            raise ArtifactError(f"Invalid zeroed_views pool or scope for {storage!r}.")
        pending.discard(storage)
    if pending:
        raise ArtifactError(f"Missing zeroed_views pools for {sorted(pending)}.")


def _require_cpp_bundle_staging(manifest: Mapping[str, Any]) -> None:
    if not isinstance(manifest.get("host_staging"), Mapping):
        raise ArtifactError("C++ serve bundle is missing its host_staging descriptor.")


def _verify_cpp_host_staging(
    manifest: Mapping[str, Any],
    files: Mapping[str, Any],
    modules: Sequence[ServeIRModuleProxy],
) -> None:
    host_staging = manifest.get("host_staging")
    if host_staging is None:
        if any(mod.metadata.get("host_staging_tables") is not None for mod in modules):
            raise ArtifactError("Host-staged C++ serve artifact is missing its host_staging descriptor.")
        return
    if not isinstance(host_staging, Mapping):
        raise ArtifactError("C++ serve artifact host_staging descriptor must be a mapping.")
    from flagmega.artifacts.host_staging import _validate_descriptor, verify_host_staging_abi

    _validate_descriptor(host_staging)
    sources = host_staging.get("sources")
    if not isinstance(sources, Sequence) or isinstance(sources, (str, bytes)) or not sources:
        raise ArtifactError("C++ serve bundle host_staging descriptor must declare verified sources.")
    for source in sources:
        src_path = str(source.get("path") or "") if isinstance(source, Mapping) else ""
        if (
            not src_path
            or src_path not in files
            or int(source.get("nbytes", -1)) != int(files[src_path]["nbytes"])
            or str(source.get("sha256") or "") != str(files[src_path]["sha256"])
        ):
            raise ArtifactError(f"C++ serve bundle host_staging source {src_path!r} disagrees with files table.")
    for mod in modules:
        verify_host_staging_abi(mod, host_staging)


def _verify_single_cpp_serve_artifact(
    manifest: Mapping[str, Any],
    files: Mapping[str, Any],
) -> tuple[dict[str, Any], ServeIRModuleProxy, None]:
    _verify_cpp_codegen_descriptor(manifest.get("codegen"), files, "C++ serve artifact")
    shared_ro = manifest.get("shared_readonly")
    if "shared_readonly" in manifest or "assets/rdata.bin" in files:
        if not isinstance(shared_ro, Mapping) or not isinstance(shared_ro.get("dense_image"), str):
            raise ArtifactError("C++ serve artifact shared_readonly descriptor is missing or malformed.")
        rdata_rel = str(shared_ro["dense_image"])
        if (
            rdata_rel not in files
            or int(shared_ro.get("nbytes", -1)) != int(files[rdata_rel]["nbytes"])
            or str(shared_ro.get("sha256") or "") != str(files[rdata_rel]["sha256"])
        ):
            raise ArtifactError(f"C++ serve artifact readonly image {rdata_rel!r} disagrees with files table.")
    ir_proxy = ServeIRModuleProxy(manifest["serve_ir"], manifest["serve_plan"])
    _verify_cpp_zeroed_views(ir_proxy, manifest["codegen"])
    _verify_cpp_host_staging(manifest, files, (ir_proxy,))
    return dict(manifest), ir_proxy, None


def _verify_cpp_serve_artifact(
    manifest: Mapping[str, Any],
    files: Mapping[str, Any],
) -> tuple[dict[str, Any], ServeIRModuleProxy, Any | None]:
    if "programs" not in manifest:
        return _verify_single_cpp_serve_artifact(manifest, files)
    leading_desc = manifest.get("shared_leading_rdata")
    leading_rel = str(leading_desc.get("path") or "") if isinstance(leading_desc, Mapping) else ""
    if not leading_rel or leading_rel not in files:
        raise ArtifactError("C++ multi-program serve artifact is missing shared_leading_rdata.")
    leading_nbytes = int(leading_desc.get("nbytes", -1))
    leading_sha = str(leading_desc.get("sha256") or "")
    if (
        leading_nbytes <= 0
        or leading_nbytes != int(files[leading_rel]["nbytes"])
        or leading_sha != str(files[leading_rel]["sha256"])
    ):
        raise ArtifactError("C++ serve bundle shared_leading_rdata disagrees with files table.")

    target = str(manifest.get("target") or "")
    decode_id = str(manifest.get("decode_program_id") or "")
    verified_programs: list[VerifiedCppProgram] = []
    decode_program: VerifiedCppProgram | None = None
    seen_tokens: set[int] = set()
    seen_ids: set[str] = set()
    total_rdata_bytes = leading_nbytes
    for p_data in manifest["programs"]:
        prog, tail_nbytes = _verify_cpp_program_entry(
            p_data,
            files,
            target=target,
            leading_rel=leading_rel,
            leading_nbytes=leading_nbytes,
            leading_sha=leading_sha,
            seen_tokens=seen_tokens,
            seen_ids=seen_ids,
        )
        total_rdata_bytes += tail_nbytes
        verified_programs.append(prog)
        if prog.id == decode_id:
            decode_program = prog
    if decode_program is None or decode_program.tokens != 1 or not verified_programs:
        raise ArtifactError("C++ serve bundle has no valid T=1 decode program.")
    for key in ("semantic_hash", "launch_contract_sha256", "codegen", "serve_ir", "serve_plan"):
        if manifest.get(key) != decode_program.manifest.get(key):
            raise ArtifactError(
                f"C++ serve bundle top-level decode field {key!r} disagrees with decode program entry."
            )
    shared_ro = manifest.get("shared_readonly")
    if not isinstance(shared_ro, Mapping) or (
        str(shared_ro.get("leading_image") or "") != leading_rel
        or int(shared_ro.get("leading_nbytes", -1)) != leading_nbytes
        or str(shared_ro.get("sha256") or "") != leading_sha
        or int(shared_ro.get("nbytes", -1)) != total_rdata_bytes
    ):
        raise ArtifactError(
            "C++ serve bundle shared_readonly summary is missing or disagrees with program split sizes."
        )
    _require_cpp_bundle_staging(manifest)
    _verify_cpp_host_staging(manifest, files, tuple(prog.module for prog in verified_programs))
    _extract_program_state_signature(decode_program.module, 1, decode_program.id)
    for prog in verified_programs:
        if prog.id != decode_program.id:
            _validate_cpp_bundle_compatibility(decode_program.module, prog.module, prog.id, prog.tokens)
    return dict(manifest), decode_program.module, VerifiedCppProgramBundle(
        decode_id=decode_id, programs=tuple(verified_programs),
    )


def _verify_cpp_serve_layout(root, manifest, files):
    _verify_serve_cpp_libraries(root, manifest, files)
    if "buckets" not in manifest:
        return _verify_cpp_serve_artifact(manifest, files)

    anchor, package = _build_serve_buckets(manifest, None)
    proxies = []
    for bucket in package.buckets:
        codegen = bucket.manifest.get("codegen")
        _verify_cpp_codegen_descriptor(codegen, files, f"C++ serve bucket {bucket.spec.id!r}")
        _verify_cpp_zeroed_views(bucket.module, codegen)
        proxies.append(bucket.module)
    _verify_cpp_host_staging(manifest, files, tuple(proxies))
    return dict(manifest), anchor, package


def _cpp_always_hash_libraries(manifest: Mapping[str, Any]) -> frozenset[str]:
    always_hash_set: set[str] = set()
    top_codegen = manifest.get("codegen")
    if isinstance(top_codegen, Mapping) and isinstance(top_codegen.get("library"), str):
        always_hash_set.add(top_codegen["library"])
    raw_programs = manifest.get("programs")
    if isinstance(raw_programs, Sequence) and not isinstance(raw_programs, (str, bytes)):
        for prog in raw_programs:
            p_cg = prog.get("codegen") if isinstance(prog, Mapping) else None
            if isinstance(p_cg, Mapping) and isinstance(p_cg.get("library"), str):
                always_hash_set.add(p_cg["library"])
    return frozenset(always_hash_set)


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
    try:
        if "host_kernels" in manifest and (
            manifest["host_kernels"] != {"nvfp4_experts": _NVFP4_HOST_SOURCE} or _NVFP4_HOST_SOURCE not in files
        ):
            raise ArtifactError("Serve artifact NVFP4 host kernel must refer to its verified source file.")
        backend = str(manifest.get("codegen_backend") or "triton")
        always_hash = _cpp_always_hash_libraries(manifest) if backend == "cpp" else frozenset()
        required_files = (
            ("assets/cubins/manifest.json", "assets/cubins/kernels.bin") if backend != "cpp" else ()
        )
        verify_serve_file_entries(
            root,
            files,
            verify_payloads=verify_payloads,
            trust_verified=trust_verified,
            always_hash=always_hash,
            required_files=(*required_files, *speculative_files(manifest)),
        )

        if backend == "cpp":
            return _verify_cpp_serve_layout(root, manifest, files)

        cubin_manifest = json.loads((root / "assets" / "cubins" / "manifest.json").read_text(encoding="utf-8"))
        if not cubin_manifest.get("direct_launch"):
            raise ArtifactError("Serve artifact cubin bundle must enable direct_launch.")
        if str(cubin_manifest.get("artifact_semantic_hash") or "") != str(
            manifest.get("artifact_semantic_hash") or ""
        ):
            raise ArtifactError("Serve artifact cubin manifest semantic hash does not match artifact.json.")
        if str(cubin_manifest.get("blob_sha256") or "") != str(files["assets/cubins/kernels.bin"]["sha256"]):
            raise ArtifactError("Serve artifact cubin blob SHA-256 differs between manifests.")
        cubin_buckets = cubin_manifest.get("buckets") or {}

        if "buckets" in manifest:
            anchor_module, package = _build_serve_buckets(manifest, cubin_buckets)
            return dict(manifest), anchor_module, package

        b_hash = str(manifest.get("semantic_hash") or "")
        if b_hash not in cubin_buckets:
            raise ArtifactError("Serve artifact cubin bundle does not cover the single-bucket module.")
        return dict(manifest), ServeIRModuleProxy(manifest["serve_ir"], manifest["serve_plan"]), None
    except ArtifactError:
        raise
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
        raise ArtifactError(f"Malformed serve artifact in {root}: {error}") from error


__all__ = [
    "SERVE_ARTIFACT_SCHEMA",
    "ServeBufferPlanProxy",
    "ServeExportResult",
    "ServeIRModuleProxy",
    "VerifiedCppProgram",
    "VerifiedCppProgramBundle",
    "extend_cpp_serve_bundle",
    "materialize_dense_rdata",
    "verify_serve_artifact",
    "verify_serve_file_entries",
    "write_serve_artifact",
]
