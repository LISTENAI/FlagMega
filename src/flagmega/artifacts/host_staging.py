# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Package and verify the byte ranges needed for host-staged n-gram lookup."""

import hashlib
import os
from collections.abc import Mapping
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

from flagmega.abi.package.package_plan import plain_package_value
from flagmega.artifacts.manifest import record_section, resolve_artifact_path
from flagmega.artifacts.source_verification import (
    remember_snapshot_digest,
    verified_source_digest,
)
from flagmega.errors import ArtifactError
from flagmega.io.checkpoint_storage import CheckpointStorage
from flagmega.io.file_integrity import clone_file, file_identity, hash_file
from flagmega.ir import DType, TensorType, logical_type, tensor_type
from flagmega.ir.formats.quantized import BLOCK_BYTES, block_elements
from flagmega.ir.schemas.host_staging import HOST_STAGING_DIMENSIONS as _DIMENSIONS
from flagmega.ir.schemas.host_staging import HOST_STAGING_INDEX_FIELDS as _INDEX_FIELDS
from flagmega.ir.schemas.host_staging import host_staging_table_indices as _table_indices
from flagmega.ir.schemas.states.speculative_verify import verify_uses_external_head
from flagmega.ir.types.dim_expr import dim_min

HOST_STAGING_SCHEMA = "flagmega.host-staging/v1"
HOST_STAGING_SOURCE_KIND = "host_staging.source/v1"

_HOST_DTYPES = {"uint8": DType.UINT8, "bfloat16": DType.BFLOAT16, "float32": DType.FLOAT32}


def _object_list(value, label):
    if not isinstance(value, (list, tuple)) or not value or not all(isinstance(item, Mapping) for item in value):
        raise ArtifactError(f"Host staging {label} must be a nonempty list of objects.")
    return value


def _generic_tables(metadata):
    """Read the descriptor-shaped IR metadata, with paths to checkpoint sources."""
    if not isinstance(metadata, Mapping):
        raise ArtifactError("Host staging metadata must be an object.")
    metadata = plain_package_value(metadata)
    paths = []
    for source in _object_list(metadata.get("sources"), "metadata sources"):
        path = source.get("path")
        if not isinstance(path, (str, Path)) or not path:
            raise ArtifactError("Host staging metadata source needs a checkpoint path.")
        paths.append(Path(path).resolve())
    tables = []
    embedding = dict(metadata["token_embedding"]) if "token_embedding" in metadata else None
    values = metadata.get("tables")
    if values or embedding is None:
        values = _object_list(values, "metadata tables")
    for index, table in enumerate(values):
        tables.append({
            **_table_indices(index), **table,
            "shards": [dict(shard) for shard in _object_list(table.get("shards"), "table shards")],
        })
    return {name: metadata.get(name) for name in _DIMENSIONS}, paths, tables, embedding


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


def _pack_gguf_host_staging(module, destination, directory, config, paths, tables, embedding):
    """Extract only the referenced GGUF embedding/PLE byte slices into self-contained host_tables/*.bin."""
    chunk_bytes = 8 * 1024 * 1024
    sources, sections = [], []

    def copy_spans(spans):
        index = len(sources)
        target = directory / f"{index:04d}.bin"
        hasher = hashlib.sha256()
        total = 0
        with TemporaryDirectory(prefix=".host-gguf-", dir=directory) as tmp:
            staged = Path(tmp) / target.name
            with staged.open("wb") as out:
                for span in spans:
                    src_idx = span.get("source")
                    if type(src_idx) is not int or not 0 <= src_idx < len(paths):
                        raise ArtifactError("Host staging source is out of bounds.")
                    src_path = paths[src_idx]
                    remaining = int(span["nbytes"])
                    with src_path.open("rb") as inp:
                        inp.seek(int(span["offset"]))
                        while remaining > 0:
                            data = inp.read(min(chunk_bytes, remaining))
                            if not data:
                                raise ArtifactError(f"Unexpected EOF while staging host table from {src_path}.")
                            out.write(data)
                            hasher.update(data)
                            remaining -= len(data)
                            total += len(data)
                out.flush()
                os.fsync(out.fileno())
            os.replace(staged, target)
        digest = hasher.hexdigest()
        rel = f"assets/host_tables/{target.name}"
        sources.append({"path": rel, "nbytes": total, "sha256": digest})
        remember_snapshot_digest(target, digest, file_identity(target))
        sections.append(record_section(
            destination, target, name=f"host_staging.source.{index}", kind=HOST_STAGING_SOURCE_KIND,
            known_sha256=digest, known_nbytes=total,
        ))
        return {"source": index, "offset": 0, "nbytes": total}

    if embedding is not None:
        embedding.update(copy_spans([embedding]))
    for table in tables:
        shards = table["shards"]
        if any("weight_scale" in shard for shard in shards):
            for shard in shards:
                scale = shard.get("weight_scale")
                shard.update(copy_spans([shard]))
                if scale is not None:
                    shard["weight_scale"] = {**scale, **copy_spans([scale])}
        else:
            span = copy_spans(shards)
            table["shards"] = [{**span, "row_end": shards[-1]["row_end"]}]
    descriptor = _descriptor(config, sources, tables, embedding)
    _validate_descriptor(descriptor)
    verify_host_staging_abi(module, descriptor)
    return descriptor, sections


def pack_host_staging(module, checkpoint: CheckpointStorage, destination, *,
                      require_reflink=False):
    generic = module.metadata.get("host_staging_tables")
    if generic is None:
        return None, []
    config, paths, tables, embedding = _generic_tables(generic)
    destination = Path(destination)
    directory = destination / "assets" / "host_tables"
    directory.mkdir(parents=True, exist_ok=True)
    if module.metadata.get("host_table_storage") == "q8_0":
        return _pack_q8_0_host_staging(module, checkpoint, destination, directory, config, paths, tables, embedding)
    # GGUF host tables can share source files with the device weights.
    pack_spans = all(path.suffix.lower() == ".gguf" for path in paths)
    if (pack_spans
            or (embedding is not None and (embedding.get("encoding") == "gguf" or "ggml_type" in embedding))
            or any(table.get("encoding") == "gguf" or "ggml_type" in table for table in tables)):
        return _pack_gguf_host_staging(module, destination, directory, config, paths, tables, embedding)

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
                clone_file(source, snapshot, require_reflink=require_reflink)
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
    if descriptor.get("storage") is not None:
        raise ArtifactError("Unknown host staging storage kind.")
    used_sources = set()
    tables = descriptor.get("tables")
    embedding = descriptor.get("token_embedding")
    if tables or embedding is None or not isinstance(tables, (tuple, list)):
        tables = _object_list(tables, "tables")
    if embedding is not None:
        used_sources.add(_validate_token_embedding(embedding, sources, vocab, len(tables)))
    for index, table in enumerate(tables):
        if any(type(table.get(key)) is not int or table[key] != value
               for key, value in _table_indices(index).items()):
            raise ArtifactError("Invalid host staging entry indices.")
        row_bytes, dtype, shape = (table.get(key) for key in ("row_bytes", "host_dtype", "host_shape"))
        source_dtype = table.get("source_dtype", dtype)
        fp8 = source_dtype == "float8_e4m3fn"
        encoding = table.get("encoding")
        q8_0 = encoding == "q8_0"
        native = encoding == "gguf"
        ggml_type = table.get("ggml_type")
        supported_native = {"IQ4_NL", "Q4_0", "Q8_0"}
        native_type = isinstance(ggml_type, str) and ggml_type in supported_native
        if native and not native_type:
            raise ArtifactError("Invalid native host staging table encoding.")
        if (type(row_bytes) is not int or row_bytes <= 0 or not _integers(shape, 2, minimum=1)
                or not isinstance(dtype, str) or dtype not in _HOST_DTYPES
                or (fp8 and (dtype == "uint8" or tuple(shape) != (1, heads * row_bytes)))
                or encoding not in (None, "q8_0", "gguf")
                or (native and (dtype != "float32" or row_bytes % BLOCK_BYTES[ggml_type]
                                or tuple(shape) != (1, heads * row_bytes // BLOCK_BYTES[ggml_type]
                                                    * block_elements(ggml_type))))
                or (q8_0 and (source_dtype != "q8_0" or dtype == "uint8" or type(table.get("block_size")) is not int
                              or table["block_size"] != 32 or row_bytes % 34
                              or tuple(shape) != (1, heads * (row_bytes // 34) * 32)))
                or (not fp8 and not q8_0 and not native and (source_dtype != dtype or dtype == "float32"
                                 or prod(shape) * _HOST_DTYPES[dtype].itemsize != heads * row_bytes))
                or (dtype == "uint8" and tuple(shape) != (heads, row_bytes))
                or (dtype != "uint8" and shape[0] != 1)
                or (not fp8 and dtype == "bfloat16" and row_bytes % 2)):
            raise ArtifactError("Invalid host staging row storage.")
        multipliers, sizes, offsets = (table.get(key) for key in ("multipliers", "sizes", "offsets"))
        if (not _integers(multipliers, ngram) or not _integers(sizes, heads, minimum=1)
                or not _integers(offsets, heads, minimum=0)):
            raise ArtifactError("Invalid host staging n-gram lookup parameters.")
        _validate_table_shards(table, sources, used_sources, row_bytes, fp8, q8_0, sizes, offsets)
    if used_sources != set(range(len(sources))):
        raise ArtifactError("Host staging contains an unused source.")


def _validate_token_embedding(embedding, sources, vocab, table_count):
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
                          or embedding["block_size"] != 32
                          or offset != 0 or nbytes != sources[source]["nbytes"]))
            or nbytes != vocab * row_bytes
            or offset + nbytes > sources[source]["nbytes"] or parameter != 4 + 2 * table_count
            or (padding is not None and (type(padding) is not int or not 0 <= padding < vocab))):
        raise ArtifactError("Invalid host token embedding range or entry index.")
    return source


def _validate_table_shards(table, sources, used_sources, row_bytes, fp8, q8_0, sizes, offsets):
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



def _verify_host_staging_entry_shape(module, entry, parameters, tables, embedding, descriptor, tokens):
    slots = int(module.metadata.get("rollback_slots", tokens - 1))
    external_head = verify_uses_external_head(module.metadata)
    head_outputs = 0 if external_head else 2
    base_outputs = head_outputs + 3 + len(tables)
    has_taps = "dflash_tap_layers" in module.metadata
    taps_only = module.metadata.get("prefill_taps_only") is True
    auxiliary_count = (1 if taps_only else 2) if has_taps else 0
    if tokens > 1:
        extra = len(entry.outputs) - 5 - len(tables) - slots - (len(tables) if slots else 0) - 1
        if (len(parameters) != 4 + 2 * len(tables) + (embedding is not None) + slots + (slots > 0)
                + 2 * bool(module.metadata.get("prefill_kept_rows"))
                or extra not in (0, 1)):
            raise ArtifactError("Host staging table count does not match the entry ABI.")
        expected_shape = (tokens if slots else 1, descriptor["vocab_size"])
    else:
        if (len(parameters) != 4 + 2 * len(tables) + (embedding is not None)
                or len(entry.outputs) != base_outputs + auxiliary_count):
            raise ArtifactError("Host staging table count does not match the entry ABI.")
        if external_head:
            if not has_taps or taps_only or tuple(module.node_map[node].type for node in entry.outputs[:3]) != tuple(
                    module.node_map[node].type for node in parameters[1:4]):
                raise ArtifactError("External verification head requires state and tap outputs.")
            return head_outputs, has_taps, taps_only, auxiliary_count
        expected_shape = (1, descriptor["vocab_size"])
    logits = logical_type(module.node_map[entry.outputs[0]].type)
    if (not isinstance(logits, TensorType)
            or tuple(dim.fixed_value if dim.is_fixed else None for dim in logits.shape) != expected_shape):
        raise ArtifactError("Host staging vocabulary does not match the entry logits shape.")
    return head_outputs, has_taps, taps_only, auxiliary_count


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
    # The descriptor holds one token's rows; a fixed multi-token step stages one per token, and a
    # verify step also takes T - 1 GDN states and updates and returns rollback PLE histories.
    tokens = int(module.metadata.get("tokens_per_call", 1))
    head_outputs, has_taps, taps_only, auxiliary_count = _verify_host_staging_entry_shape(
        module, entry, parameters, tables, embedding, descriptor, tokens,
    )
    ids_node = module.node_map.get(parameters[0])
    ids = logical_type(ids_node.type) if ids_node is not None else None
    if has_taps and tokens == 1:
        taps = logical_type(module.node_map[entry.outputs[-auxiliary_count]].type)
        head_input = None if taps_only else logical_type(module.node_map[entry.outputs[-1]].type)
        if not isinstance(ids, TensorType) or ids.rank != 1:
            raise ArtifactError("DFlash2 host staging requires a vector of token IDs.")
        window = module.metadata.get("prefill_tap_window")
        tap_rows = dim_min(ids.shape[0], window) if window else ids.shape[0]
        if (taps != tensor_type(DType.BFLOAT16, (tap_rows, 10240))
                or not taps_only and head_input != tensor_type(DType.FLOAT32, (ids.shape[0], 2048))):
            raise ArtifactError("DFlash2 tap and head outputs do not match the host staging ABI.")

    def expected_row(dtype, shape):
        if shape[0] == 1 and dtype != DType.UINT8 and isinstance(ids, TensorType) and ids.rank == 1:
            return tensor_type(dtype, (ids.shape[0], *shape[1:]))
        return tensor_type(dtype, (tokens * shape[0], *shape[1:]))

    if embedding is not None:
        parameter = parameters[embedding["rows_parameter_index"]]
        row = logical_type(module.node_map[parameter].type)
        if (parameter != "token_embedding_row" or not isinstance(row, TensorType) or row.dtype not in
                ((DType.BFLOAT16, DType.FLOAT32) if embedding.get("encoding") == "q8_0" else (DType.BFLOAT16,))
                or row.dtype.value != embedding.get("host_dtype", "bfloat16")
                or row != expected_row(row.dtype, embedding["host_shape"])
                or metadata.get("width") != embedding["host_shape"][1]
                or metadata.get("padding_idx") != embedding["padding_idx"]):
            raise ArtifactError("Host token embedding row does not match the entry ABI.")
    for table in tables:
        rows, history = (logical_type(module.node_map[parameters[table[key]]].type)
                         for key in _INDEX_FIELDS[:2])
        output_index = table[_INDEX_FIELDS[2]] - (2 - head_outputs)
        next_history = logical_type(module.node_map[entry.outputs[output_index]].type)
        if (rows != expected_row(_HOST_DTYPES[table["host_dtype"]], table["host_shape"])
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
