# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Package and verify the byte ranges needed for host-staged n-gram lookup."""

from collections.abc import Mapping
from math import prod
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from flagmega.artifacts.manifest import hash_file, record_section, resolve_artifact_path
from flagmega.artifacts.source_verification import (
    file_identity,
    remember_snapshot_digest,
    verified_source_digest,
)
from flagmega.errors import ArtifactError, ImporterError, RuntimeContractError
from flagmega.ir import DType, TensorType, logical_type

HOST_STAGING_SCHEMA = "flagmega.host-staging/v1"
HOST_STAGING_SOURCE_KIND = "host_staging.source/v1"

_DIMENSIONS = ("vocab_size", "eos_token_id", "ngram_size", "ngram_heads", "heads_per_ngram")
_INDEX_FIELDS = ("rows_parameter_index", "history_parameter_index", "next_history_output_index")
_HOST_DTYPES = {"uint8": DType.UINT8, "bfloat16": DType.BFLOAT16}


def _table_indices(index):
    return dict(zip(_INDEX_FIELDS, (4 + 2 * index, 5 + 2 * index, 5 + index), strict=True))


def _checkpoint_tables(module, checkpoint):
    """Extract the legacy importer metadata at the artifact boundary."""
    from flagmega.importer.qwen4_moe.config import Qwen4MoeConfig
    from flagmega.importer.qwen4_moe.ple_staging import PleHostTable

    config = Qwen4MoeConfig.parse(checkpoint.config)
    packed = bool(checkpoint.config.get("gguf"))
    paths = []
    source_indices = {}
    tables = []
    for index, layer in enumerate(module.metadata["ple_layer_ids"]):
        table = PleHostTable(checkpoint, config, module.metadata["model_prefix"], layer - 1)
        try:
            shards = []
            for span, row_end in zip(table.ranges, table.shard_ends, strict=True):
                path = span.path.resolve()
                if path not in source_indices:
                    source_indices[path] = len(paths)
                    paths.append(path)
                shards.append({"source": source_indices[path], "offset": span.offset,
                               "nbytes": span.nbytes, "row_end": row_end})
            tables.append({
                "multipliers": list(table.multipliers), "sizes": list(table.sizes), "offsets": list(table.offsets),
                "row_bytes": table.row_bytes, "host_dtype": "uint8" if packed else "bfloat16",
                "host_shape": [config.ngram_heads, table.row_bytes] if packed else [1, config.ple_embed_dim],
                "shards": shards, **_table_indices(index),
            })
        finally:
            table.close()
    return {name: getattr(config, name) for name in _DIMENSIONS}, paths, tables


def _object_list(value, label):
    if not isinstance(value, (list, tuple)) or not value or not all(isinstance(item, Mapping) for item in value):
        raise ArtifactError(f"Host staging {label} must be a nonempty list of objects.")
    return value


def _generic_tables(metadata):
    """Read the descriptor-shaped IR metadata, with paths to checkpoint sources."""
    if not isinstance(metadata, Mapping):
        raise ArtifactError("Host staging metadata must be an object.")
    paths = []
    for source in _object_list(metadata.get("sources"), "metadata sources"):
        path = source.get("path")
        if not isinstance(path, (str, Path)) or not path:
            raise ArtifactError("Host staging metadata source needs a checkpoint path.")
        paths.append(Path(path).resolve())
    tables = []
    for index, table in enumerate(_object_list(metadata.get("tables"), "metadata tables")):
        tables.append({**_table_indices(index), **table,
                       "shards": [dict(shard) for shard in _object_list(table.get("shards"), "table shards")]})
    return {name: metadata.get(name) for name in _DIMENSIONS}, paths, tables


def _descriptor(config, sources, tables):
    return {"schema": HOST_STAGING_SCHEMA, **config, "sources": sources, "tables": tables}


def pack_host_staging(module, checkpoint, destination, *, require_reflink=False):
    generic = module.metadata.get("host_staging_tables")
    if generic is not None:
        config, paths, tables = _generic_tables(generic)
    elif module.metadata.get("ple_layer_ids"):
        config, paths, tables = _checkpoint_tables(module, checkpoint)
    else:
        return None, []

    destination = Path(destination)
    directory = destination / "assets" / "host_tables"
    directory.mkdir(parents=True, exist_ok=True)
    from flagmega.artifacts.rdata import _clone_file

    unique_paths = sorted(set(paths))
    source_indices = {path: index for index, path in enumerate(unique_paths)}
    for table in tables:
        for shard in table["shards"]:
            index = shard.get("source")
            if type(index) is not int or not 0 <= index < len(paths):
                raise ArtifactError("Host staging shard source is out of bounds.")
            shard["source"] = source_indices[paths[index]]

    sources, sections = [], []
    with TemporaryDirectory(prefix=".host-table-snapshots-", dir=directory) as temporary:
        staging = Path(temporary)
        snapshots = []
        for index, source in enumerate(unique_paths):
            before = file_identity(source)
            digest = checkpoint.source_file_digest(source)
            snapshot = staging / f"{index:04d}.bin"
            _clone_file(source, snapshot, require_reflink=require_reflink)
            if file_identity(source) != before:
                raise ArtifactError(f"Source {source} changed while snapshotting host staging data.")
            sources.append({"path": f"assets/host_tables/{snapshot.name}", "nbytes": before[2], "sha256": digest})
            snapshots.append((snapshot, file_identity(snapshot)))

        descriptor = _descriptor(config, sources, tables)
        _validate_descriptor(descriptor)
        verify_host_staging_abi(module, descriptor)
        for index, (source, (snapshot, identity)) in enumerate(zip(sources, snapshots, strict=True)):
            target = destination / source["path"]
            os.replace(snapshot, target)
            relocated = file_identity(target)
            if relocated[:4] != identity[:4]:
                raise ArtifactError(f"Host staging source snapshot changed while publishing: {target}.")
            remember_snapshot_digest(target, source["sha256"], relocated)
            sections.append(record_section(
                destination, target, name=f"host_staging.source.{index}", kind=HOST_STAGING_SOURCE_KIND,
                known_sha256=source["sha256"], known_nbytes=source["nbytes"],
            ))
    return descriptor, sections


def _integers(values, count, *, minimum=None):
    return (isinstance(values, (list, tuple)) and len(values) == count
            and all(type(value) is int and (minimum is None or value >= minimum) for value in values))


def _validate_descriptor(descriptor):
    if not isinstance(descriptor, Mapping) or descriptor.get("schema") != HOST_STAGING_SCHEMA:
        raise ArtifactError("Invalid host staging schema.")
    vocab, eos, ngram, heads, per_ngram = (descriptor.get(name) for name in _DIMENSIONS)
    if (not _integers((vocab, eos, ngram, heads, per_ngram), 5, minimum=0)
            or not 0 <= eos < vocab or ngram < 2 or not per_ngram or heads != (ngram - 1) * per_ngram):
        raise ArtifactError("Invalid host staging vocabulary or n-gram dimensions.")
    sources = _object_list(descriptor.get("sources"), "sources")
    if not _integers([source.get("nbytes") for source in sources], len(sources), minimum=1):
        raise ArtifactError("Host staging source sizes must be positive integers.")
    used_sources = set()
    for index, table in enumerate(_object_list(descriptor.get("tables"), "tables")):
        if any(type(table.get(key)) is not int or table[key] != value
               for key, value in _table_indices(index).items()):
            raise ArtifactError("Invalid host staging entry indices.")
        row_bytes, dtype, shape = (table.get(key) for key in ("row_bytes", "host_dtype", "host_shape"))
        if (type(row_bytes) is not int or row_bytes <= 0 or not _integers(shape, 2, minimum=1)
                or not isinstance(dtype, str) or dtype not in _HOST_DTYPES
                or prod(shape) * _HOST_DTYPES[dtype].itemsize != heads * row_bytes
                or (dtype == "uint8" and tuple(shape) != (heads, row_bytes))
                or (dtype == "bfloat16" and (shape[0] != 1 or row_bytes % 2))):
            raise ArtifactError("Invalid host staging row storage.")
        multipliers, sizes, offsets = (table.get(key) for key in ("multipliers", "sizes", "offsets"))
        if (not _integers(multipliers, ngram) or not _integers(sizes, heads, minimum=1)
                or not _integers(offsets, heads, minimum=0)):
            raise ArtifactError("Invalid host staging n-gram lookup parameters.")
        previous_end = 0
        for shard in _object_list(table.get("shards"), "table shards"):
            source, offset, nbytes, row_end = (shard.get(key) for key in ("source", "offset", "nbytes", "row_end"))
            if (not _integers((source, offset, nbytes, row_end), 4, minimum=0)
                    or source >= len(sources) or row_end <= previous_end
                    or nbytes != (row_end - previous_end) * row_bytes
                    or offset + nbytes > sources[source]["nbytes"]):
                raise ArtifactError("Invalid host staging shard byte range.")
            used_sources.add(source)
            previous_end = row_end
        if any(size + offset > previous_end for size, offset in zip(sizes, offsets, strict=True)):
            raise ArtifactError("Host staging lookup exceeds its sharded table.")
    if used_sources != set(range(len(sources))):
        raise ArtifactError("Host staging contains an unused source.")


def verify_host_staging_abi(module, descriptor):
    tables = descriptor["tables"]
    entry = module.function_map[module.entry]
    if len(entry.parameters) != 4 + 2 * len(tables) or len(entry.outputs) != 5 + len(tables):
        raise ArtifactError("Host staging table count does not match the entry ABI.")
    logits = logical_type(module.node_map[entry.outputs[0]].type)
    expected_shape = (1, descriptor["vocab_size"])
    if (not isinstance(logits, TensorType)
            or tuple(dim.fixed_value if dim.is_fixed else None for dim in logits.shape) != expected_shape):
        raise ArtifactError("Host staging vocabulary does not match the entry logits shape.")
    for table in tables:
        rows, history = (logical_type(module.node_map[entry.parameters[table[key]]].type)
                         for key in _INDEX_FIELDS[:2])
        next_history = logical_type(module.node_map[entry.outputs[table[_INDEX_FIELDS[2]]]].type)
        if (not isinstance(rows, TensorType) or rows.dtype != _HOST_DTYPES[table["host_dtype"]]
                or tuple(dim.fixed_value if dim.is_fixed else None for dim in rows.shape) != tuple(table["host_shape"])
                or not isinstance(history, TensorType) or history != next_history):
            raise ArtifactError("Host staging rows or history do not match the entry ABI.")


def verify_host_staging_payload(artifact, sources):
    for source in sources:
        path = resolve_artifact_path(artifact, source["path"])
        if verified_source_digest(path, source["sha256"], hash_file) != source["sha256"]:
            raise ArtifactError(f"Host staging source hash mismatch: {source['path']}.")


def verify_host_staging(artifact, descriptor, sections_by_name, *, verify_payload=True):
    sections = {name: section for name, section in sections_by_name.items()
                if section.kind == HOST_STAGING_SOURCE_KIND or name.startswith("host_staging.")}
    if descriptor is None:
        if sections:
            raise ArtifactError("Unexpected host staging source sections without a descriptor.")
        return
    _validate_descriptor(descriptor)
    sources = descriptor["sources"]
    if set(sections) != {f"host_staging.source.{i}" for i in range(len(sources))}:
        raise ArtifactError("Host staging source sections do not match the descriptor.")
    for index, source in enumerate(sources):
        section = sections[f"host_staging.source.{index}"]
        if ("external_path" in source or source.get("path") != f"assets/host_tables/{index:04d}.bin"
                or section.kind != HOST_STAGING_SOURCE_KIND
                or (source["path"], source["nbytes"], source.get("sha256"))
                != (section.path, section.nbytes, section.sha256)):
            raise ArtifactError("Host staging source does not match its artifact section.")
    if verify_payload:
        verify_host_staging_payload(artifact, sources)


def resolve_legacy_host_staging(ir_module):
    """Read external table locations for artifacts made before host staging was packed."""
    checkpoint_path = ir_module.metadata.get("checkpoint_path")
    if not checkpoint_path or not Path(checkpoint_path).exists() or not ir_module.metadata.get("ple_layer_ids"):
        raise RuntimeContractError("Legacy host staging requires its original checkpoint.")
    from flagmega.importer.checkpoint import checkpoint_from_path

    try:
        config, paths, tables = _checkpoint_tables(ir_module, checkpoint_from_path(checkpoint_path))
        descriptor = _descriptor(
            config, [{"external_path": str(path), "nbytes": path.stat().st_size} for path in paths], tables,
        )
        _validate_descriptor(descriptor)
        verify_host_staging_abi(ir_module, descriptor)
    except (ArtifactError, ImporterError, OSError) as error:
        raise RuntimeContractError(f"Cannot resolve legacy host staging: {error}") from error
    return descriptor
