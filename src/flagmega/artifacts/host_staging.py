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
_HOST_DTYPES = {"uint8": DType.UINT8, "bfloat16": DType.BFLOAT16, "float32": DType.FLOAT32}


def _table_indices(index):
    return dict(zip(_INDEX_FIELDS, (4 + 2 * index, 5 + 2 * index, 5 + index), strict=True))


def _checkpoint_tables(module, checkpoint):
    """Extract the legacy importer metadata at the artifact boundary."""
    from flagmega.importer.qwen4_moe.config import Qwen4MoeConfig
    from flagmega.importer.qwen4_moe.ple_staging import PleHostTable

    config = Qwen4MoeConfig.parse(checkpoint.config, modelopt=module.metadata.get("expert_bank", {}).get("nvfp4") is not None)
    packed = bool(checkpoint.config.get("gguf"))
    paths = []
    source_indices = {}
    tables = []

    def span_record(span):
        path = span.path.resolve()
        if path not in source_indices:
            source_indices[path] = len(paths)
            paths.append(path)
        return {"source": source_indices[path], "offset": span.offset, "nbytes": span.nbytes}

    for index, layer in enumerate(module.metadata["ple_layer_ids"]):
        table = PleHostTable(checkpoint, config, module.metadata["model_prefix"], layer - 1)
        try:
            shards = [{**span_record(span), "row_end": row_end}
                      for span, row_end in zip(table.ranges, table.shard_ends, strict=True)]
            if table.scale_ranges is not None:
                for shard, (span, per_row) in zip(shards, table.scale_ranges, strict=True):
                    shard["weight_scale"] = {**span_record(span), "per_row": per_row}
            tables.append({
                "multipliers": list(table.multipliers), "sizes": list(table.sizes), "offsets": list(table.offsets),
                "row_bytes": table.row_bytes, "host_dtype": "uint8" if packed else "bfloat16",
                "host_shape": [config.ngram_heads, table.row_bytes] if packed else [1, config.ple_embed_dim],
                "shards": shards, **_table_indices(index),
                **({"source_dtype": "float8_e4m3fn"} if table.scale_ranges is not None else {}),
            })
        finally:
            table.close()
    embedding = None
    metadata = module.metadata.get("host_token_embedding")
    if metadata is not None:
        key = module.metadata["model_prefix"] + "embed_tokens.weight"
        expected = {"key": key, "padding_idx": config.padding_idx, "width": config.hidden_size}
        if metadata != expected:
            raise ArtifactError("Host token embedding metadata does not match the checkpoint.")
        info = checkpoint.tensor_info(key)
        span = checkpoint.tensor_byte_range(key)
        if (span is None or info.dtype != DType.BFLOAT16
                or info.shape != (config.vocab_size, config.hidden_size)):
            raise ArtifactError("Host token embedding must be a contiguous BF16 checkpoint tensor.")
        embedding = {**span_record(span), "padding_idx": config.padding_idx,
                     "host_shape": [1, config.hidden_size], "rows_parameter_index": 4 + 2 * len(tables)}
    return {name: getattr(config, name) for name in _DIMENSIONS}, paths, tables, embedding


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


def _descriptor(config, sources, tables, embedding=None):
    return {"schema": HOST_STAGING_SCHEMA, **config, "sources": sources, "tables": tables,
            **({"token_embedding": embedding} if embedding is not None else {})}


def _pack_q8_0_host_staging(module, checkpoint, destination, directory, config, paths, tables, embedding):
    from flagmega.artifacts.host_q8_0 import snapshot_q8_0_table

    sources, sections = [], []

    def snapshot(records, width, rows, name, *, fp8=False):
        index = len(sources)
        target = directory / f"{index:04d}.bin"
        row_bytes = width // 32 * 34
        nbytes = rows * row_bytes
        if width <= 0 or width % 32:
            raise ArtifactError("Q8_0 host staging requires complete K32 blocks per row.")
        digest = snapshot_q8_0_table(checkpoint, paths, records, width, nbytes, name, target, fp8=fp8)
        sources.append({"path": target.relative_to(destination).as_posix(), "nbytes": nbytes, "sha256": digest})
        sections.append(record_section(
            destination, target, name=f"host_staging.source.{index}", kind=HOST_STAGING_SOURCE_KIND,
            known_sha256=digest, known_nbytes=nbytes,
        ))
        return {"source": index, "offset": 0, "nbytes": nbytes}, row_bytes

    if embedding is None:
        raise ArtifactError("Q8_0 host table staging requires a host token embedding.")
    span, row_bytes = snapshot([embedding], embedding["host_shape"][1], config["vocab_size"], "token_embd_q8_0.bin")
    embedding.update(span, encoding="q8_0", block_size=32, row_bytes=row_bytes)
    for index, table in enumerate(tables):
        if table.get("source_dtype") != "float8_e4m3fn":
            raise ArtifactError("Q8_0 host table staging requires FP8 checkpoint PLE tables.")
        rows = table["shards"][-1]["row_end"]
        suffix = f"_{index}" if index else ""
        span, row_bytes = snapshot(table["shards"], table["row_bytes"], rows, f"ple_ngram_q8_0{suffix}.bin", fp8=True)
        table.update(encoding="q8_0", block_size=32, row_bytes=row_bytes, source_dtype="q8_0",
                     shards=[{**span, "row_end": rows}])
    descriptor = _descriptor(config, sources, tables, embedding)
    _validate_descriptor(descriptor)
    verify_host_staging_abi(module, descriptor)
    return descriptor, sections


def pack_host_staging(module, checkpoint, destination, *, require_reflink=False):
    embedding = None
    generic = module.metadata.get("host_staging_tables")
    if generic is not None:
        config, paths, tables = _generic_tables(generic)
    elif module.metadata.get("ple_layer_ids") or module.metadata.get("host_token_embedding"):
        config, paths, tables, embedding = _checkpoint_tables(module, checkpoint)
    else:
        return None, []

    destination = Path(destination)
    directory = destination / "assets" / "host_tables"
    directory.mkdir(parents=True, exist_ok=True)
    if module.metadata.get("host_table_storage") == "q8_0":
        return _pack_q8_0_host_staging(module, checkpoint, destination, directory, config, paths, tables, embedding)
    from flagmega.artifacts.rdata import _clone_file

    unique_paths = sorted(set(paths))
    source_indices = {path: index for index, path in enumerate(unique_paths)}
    spans = [] if embedding is None else [embedding]
    for table in tables:
        for shard in table["shards"]:
            spans.append(shard)
            if "weight_scale" in shard:
                shard["weight_scale"] = dict(shard["weight_scale"])
                spans.append(shard["weight_scale"])
    for record in spans:
        index = record.get("source")
        if type(index) is not int or not 0 <= index < len(paths):
            raise ArtifactError("Host staging source is out of bounds.")
        record["source"] = source_indices[paths[index]]

    sources, sections = [], []
    with TemporaryDirectory(prefix=".host-table-snapshots-", dir=directory) as temporary:
        staging = Path(temporary)
        snapshots = []
        for index, source in enumerate(unique_paths):
            before = file_identity(source)
            digest = checkpoint.source_file_digest(source)
            target = directory / f"{index:04d}.bin"
            existing = file_identity(target) if not require_reflink and target.is_file() else None
            if (existing is not None and existing[2] == before[2]
                    and verified_source_digest(target, digest, hash_file) == digest):
                snapshot, identity = target, existing
            else:
                snapshot = staging / target.name
                _clone_file(source, snapshot, require_reflink=require_reflink)
                identity = file_identity(snapshot)
            if file_identity(source) != before:
                raise ArtifactError(f"Source {source} changed while snapshotting host staging data.")
            sources.append({"path": f"assets/host_tables/{target.name}", "nbytes": before[2], "sha256": digest})
            snapshots.append((snapshot, identity))

        descriptor = _descriptor(config, sources, tables, embedding)
        _validate_descriptor(descriptor)
        verify_host_staging_abi(module, descriptor)
        for index, (source, (snapshot, identity)) in enumerate(zip(sources, snapshots, strict=True)):
            target = destination / source["path"]
            if snapshot != target:
                os.replace(snapshot, target)
            relocated = file_identity(target)
            if (relocated != identity if snapshot == target else relocated[:4] != identity[:4]):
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
    tables = descriptor.get("tables")
    embedding = descriptor.get("token_embedding")
    if tables or embedding is None or not isinstance(tables, (tuple, list)):
        tables = _object_list(tables, "tables")
    if embedding is not None:
        if not isinstance(embedding, Mapping):
            raise ArtifactError("Host token embedding must be an object.")
        source, offset, nbytes, parameter = (embedding.get(key) for key in
                                            ("source", "offset", "nbytes", "rows_parameter_index"))
        shape = embedding.get("host_shape")
        padding = embedding.get("padding_idx")
        encoding = embedding.get("encoding")
        q8_0 = encoding == "q8_0"
        width = shape[1] if _integers(shape, 2, minimum=1) else 0
        row_bytes = embedding.get("row_bytes") if q8_0 else width * DType.BFLOAT16.itemsize
        if (not _integers((source, offset, nbytes, parameter), 4, minimum=0)
                or source >= len(sources) or not _integers(shape, 2, minimum=1) or shape[0] != 1
                or encoding not in (None, "q8_0")
                or (q8_0 and (type(row_bytes) is not int or width % 32 or row_bytes != width // 32 * 34
                              or type(embedding.get("block_size")) is not int
                              or embedding["block_size"] != 32 or offset != 0 or nbytes != sources[source]["nbytes"]))
                or nbytes != vocab * row_bytes
                or offset + nbytes > sources[source]["nbytes"] or parameter != 4 + 2 * len(tables)
                or (padding is not None and (type(padding) is not int or not 0 <= padding < vocab))):
            raise ArtifactError("Invalid host token embedding range or entry index.")
        used_sources.add(source)
    for index, table in enumerate(tables):
        if any(type(table.get(key)) is not int or table[key] != value
               for key, value in _table_indices(index).items()):
            raise ArtifactError("Invalid host staging entry indices.")
        row_bytes, dtype, shape = (table.get(key) for key in ("row_bytes", "host_dtype", "host_shape"))
        source_dtype = table.get("source_dtype", dtype)
        fp8 = source_dtype == "float8_e4m3fn"
        encoding = table.get("encoding")
        q8_0 = encoding == "q8_0"
        if (type(row_bytes) is not int or row_bytes <= 0 or not _integers(shape, 2, minimum=1)
                or not isinstance(dtype, str) or dtype not in _HOST_DTYPES
                or (fp8 and (dtype == "uint8" or tuple(shape) != (1, heads * row_bytes)))
                or encoding not in (None, "q8_0")
                or (q8_0 and (source_dtype != "q8_0" or dtype == "uint8" or type(table.get("block_size")) is not int
                              or table["block_size"] != 32 or row_bytes % 34 or tuple(shape) != (1, heads * (row_bytes // 34) * 32)))
                or (not fp8 and not q8_0 and (source_dtype != dtype or dtype == "float32"
                                 or prod(shape) * _HOST_DTYPES[dtype].itemsize != heads * row_bytes))
                or (dtype == "uint8" and tuple(shape) != (heads, row_bytes))
                or (dtype != "uint8" and shape[0] != 1)
                or (not fp8 and dtype == "bfloat16" and row_bytes % 2)):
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
                    or (q8_0 and (offset != 0 or nbytes != sources[source]["nbytes"]))
                    or offset + nbytes > sources[source]["nbytes"]):
                raise ArtifactError("Invalid host staging shard byte range.")
            used_sources.add(source)
            scale = shard.get("weight_scale")
            if fp8:
                if not isinstance(scale, Mapping) or type(scale.get("per_row")) is not bool:
                    raise ArtifactError("FP8 host staging requires a scalar or per-row FP32 weight scale.")
                source, offset, nbytes = (scale.get(key) for key in ("source", "offset", "nbytes"))
                count = row_end - previous_end if scale["per_row"] else 1
                if (not _integers((source, offset, nbytes), 3, minimum=0) or source >= len(sources)
                        or nbytes != 4 * count or offset + nbytes > sources[source]["nbytes"]):
                    raise ArtifactError("Invalid FP8 host staging weight scale byte range.")
                used_sources.add(source)
            elif scale is not None:
                raise ArtifactError("Host staging weight scales require FP8 rows.")
            previous_end = row_end
        if any(size + offset > previous_end for size, offset in zip(sizes, offsets, strict=True)):
            raise ArtifactError("Host staging lookup exceeds its sharded table.")
    if used_sources != set(range(len(sources))):
        raise ArtifactError("Host staging contains an unused source.")


def verify_host_staging_abi(module, descriptor):
    tables = descriptor["tables"]
    entry = module.function_map[module.entry]
    bank = module.metadata.get("expert_bank")
    if bank is not None:
        from flagmega.ir.bufferization.memory_pool import ExpertBank

        internal = ExpertBank.from_data(bank).roots.keys() - {"stage_base"}
        parameters = tuple(value for value in entry.parameters if value not in internal)
    else:
        parameters = entry.parameters
    embedding = descriptor.get("token_embedding")
    metadata = module.metadata.get("host_token_embedding")
    if (embedding is None) != (metadata is None):
        raise ArtifactError("Host token embedding descriptor does not match the entry ABI.")
    if module.metadata.get("host_table_storage") == "q8_0" and (
            embedding is None or embedding.get("encoding") != "q8_0"
            or any(table.get("encoding") != "q8_0" for table in tables)
    ):
        raise ArtifactError("Q8_0 host table staging requires Q8_0 storage descriptors.")
    if len(parameters) != 4 + 2 * len(tables) + (embedding is not None) or len(entry.outputs) != 5 + len(tables):
        raise ArtifactError("Host staging table count does not match the entry ABI.")
    logits = logical_type(module.node_map[entry.outputs[0]].type)
    expected_shape = (1, descriptor["vocab_size"])
    if (not isinstance(logits, TensorType)
            or tuple(dim.fixed_value if dim.is_fixed else None for dim in logits.shape) != expected_shape):
        raise ArtifactError("Host staging vocabulary does not match the entry logits shape.")
    if embedding is not None:
        parameter = parameters[embedding["rows_parameter_index"]]
        row = logical_type(module.node_map[parameter].type)
        if (parameter != "token_embedding_row" or not isinstance(row, TensorType) or row.dtype not in
                ((DType.BFLOAT16, DType.FLOAT32) if embedding.get("encoding") == "q8_0" else (DType.BFLOAT16,))
                or row.dtype.value != embedding.get("host_dtype", "bfloat16")
                or tuple(dim.fixed_value if dim.is_fixed else None for dim in row.shape) != tuple(embedding["host_shape"])
                or metadata.get("width") != embedding["host_shape"][1]
                or metadata.get("padding_idx") != embedding["padding_idx"]):
            raise ArtifactError("Host token embedding row does not match the entry ABI.")
    for table in tables:
        rows, history = (logical_type(module.node_map[parameters[table[key]]].type)
                         for key in _INDEX_FIELDS[:2])
        next_history = logical_type(module.node_map[entry.outputs[table[_INDEX_FIELDS[2]]]].type)
        if (not isinstance(rows, TensorType) or rows.dtype != _HOST_DTYPES[table["host_dtype"]]
                or tuple(dim.fixed_value if dim.is_fixed else None for dim in rows.shape) != tuple(table["host_shape"])
                or not isinstance(history, TensorType) or history != next_history):
            raise ArtifactError("Host staging rows or history do not match the entry ABI.")


def verify_host_staging_payload(artifact, sources):
    for source in sources:
        path = resolve_artifact_path(artifact, source["path"])
        if path.stat().st_size != source["nbytes"]:
            raise ArtifactError(f"Host staging source size mismatch: {source['path']}.")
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
        config, paths, tables, embedding = _checkpoint_tables(ir_module, checkpoint_from_path(checkpoint_path))
        descriptor = _descriptor(
            config, [{"external_path": str(path), "nbytes": path.stat().st_size} for path in paths], tables, embedding,
        )
        _validate_descriptor(descriptor)
        verify_host_staging_abi(ir_module, descriptor)
    except (ArtifactError, ImporterError, OSError) as error:
        raise RuntimeContractError(f"Cannot resolve legacy host staging: {error}") from error
    return descriptor
