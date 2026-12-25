# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Lazy access to safetensors and GGUF storage.

The GGUF reader deliberately exposes quantized tensors as their packed byte
range.  Quantized weights are never dequantized on the host; consumers can
use raw metadata to identify the encoding.
"""

from __future__ import annotations

import json
import re
import struct
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import pairwise
from math import prod
from pathlib import Path
from threading import RLock
from typing import Any, Protocol

from flagmega.errors import ImporterError
from flagmega.io.file_integrity import FileIdentity, hash_file, stat_identity

_SAFETENSORS_DTYPES = {
    "BOOL": ("bool", 1),
    "U8": ("uint8", 1),
    "I32": ("int32", 4),
    "I64": ("int64", 8),
    "BF16": ("bfloat16", 2),
    "F16": ("float16", 2),
    "F32": ("float32", 4),
    "F8_E4M3": ("float8_e4m3fn", 1),
    "F8_E4M3FN": ("float8_e4m3fn", 1),
}


@dataclass(frozen=True)
class RawTensorMeta:
    """Physical checkpoint metadata with a canonical scalar dtype name."""

    key: str
    dtype_name: str
    shape: tuple[int, ...]
    source: str
    data_offsets: tuple[int, int] | None = None
    quant_type: str | None = None
    physical_shape: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(self.shape))
        if self.physical_shape is not None:
            object.__setattr__(self, "physical_shape", tuple(self.physical_shape))
        if not self.key or not self.source:
            raise ImporterError("RawTensorMeta requires non-empty key and source.")
        if not isinstance(self.dtype_name, str) or not self.dtype_name:
            raise ImporterError(f"Tensor {self.key!r} has an invalid dtype descriptor.")
        if any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in self.shape):
            raise ImporterError(f"Tensor {self.key!r} has invalid shape {self.shape!r}.")
        if self.data_offsets is not None:
            object.__setattr__(self, "data_offsets", tuple(self.data_offsets))
            if (len(self.data_offsets) != 2
                    or any(not isinstance(value, int) or isinstance(value, bool) for value in self.data_offsets)
                    or not 0 <= self.data_offsets[0] <= self.data_offsets[1]):
                raise ImporterError(f"Tensor {self.key!r} has invalid data offsets {self.data_offsets!r}.")
        if self.quant_type is not None and not str(self.quant_type):
            raise ImporterError(f"Tensor {self.key!r} has an empty quantization type.")
        if self.physical_shape is not None and any(not isinstance(value, int) or isinstance(value, bool) or value < 0
                                                   for value in self.physical_shape):
            raise ImporterError(f"Tensor {self.key!r} has invalid physical shape {self.physical_shape!r}.")


@dataclass(frozen=True)
class TensorByteRange:
    """Verified contiguous tensor payload inside a local checkpoint shard.

    Artifact packing can copy representation-preserving constant recipes from
    this range without importing PyTorch or constructing a model-sized tensor.
    The range is an optional checkpoint capability; semantic transforms still
    use ``load_tensor``.
    """

    path: Path
    offset: int
    nbytes: int
    quant_type: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path).resolve())
        self._validate_limits()

    def _validate_limits(self) -> None:
        if (
            isinstance(self.offset, bool)
            or not isinstance(self.offset, int)
            or self.offset < 0
            or isinstance(self.nbytes, bool)
            or not isinstance(self.nbytes, int)
            or self.nbytes < 0
        ):
            raise ImporterError("TensorByteRange offset/nbytes must be non-negative integers.")

    def read_bytes(self) -> bytes:
        """Read precisely the declared range."""
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            data = stream.read(self.nbytes)
        if len(data) != self.nbytes:
            raise ImporterError(f"Short tensor byte range read from {self.path}.")
        return data

    @classmethod
    def _from_resolved_shard(cls, path: Path, offset: int, nbytes: int):
        """Use SafetensorsStorage's already canonical, verified shard path.

        Shard resolution enforces containment/existence and pins one path for
        the checkpoint handle. Every tensor still checks its range limits;
        re-resolving that same file per tensor adds no new validation.
        """
        result = object.__new__(cls)
        object.__setattr__(result, "path", path)
        object.__setattr__(result, "offset", offset)
        object.__setattr__(result, "nbytes", nbytes)
        result._validate_limits()
        return result


class CheckpointStorage(Protocol):
    """Physical reads shared by importers, evaluators and artifact writers."""

    @property
    def config(self) -> Mapping[str, object]: ...

    @property
    def keys(self) -> Iterable[str]: ...

    def raw_tensor_meta(self, key: str) -> RawTensorMeta: ...

    @property
    def alignment(self) -> int:
        return int(self._reader.alignment)

    def metadata(self, key: str, default: Any = None) -> Any:
        return self._metadata(key, default)

    def raw_tensor_range(self, key: str) -> TensorByteRange:
        """Return the raw GGUF file byte range for any stored tensor (quantized or scalar)."""
        raw = self._aliases.get(key, key)
        tensor = self._raw.get(raw)
        if tensor is None:
            raise ImporterError(f"GGUF tensor {key!r} is missing.")
        raw_type = str(tensor.tensor_type.name)
        quant_type = raw_type if raw_type in self._QUANTIZED else None
        return TensorByteRange(self._tensor_files[raw], int(tensor.data_offset), int(tensor.n_bytes), quant_type)

    def read_raw_bytes(self, key: str, offset: int, nbytes: int) -> bytes:
        """Read ``nbytes`` starting at ``offset`` bytes inside raw GGUF tensor ``key``."""
        span = self.raw_tensor_range(key)
        reader = self._readers[span.path]
        start = span.offset + offset
        return bytes(reader.data[start:start + nbytes])

    def tensor_byte_range(self, key: str) -> TensorByteRange | None: ...

    def load_tensor(self, key: str, *, device: str = "cpu") -> Any: ...

    def source_file_digest(self, path: str | Path) -> str: ...

    def cache_identity(self, keys: Iterable[str]) -> Mapping[str, object] | None: ...


def _source_digest(source, cache):
    before = stat_identity(source.stat())
    cached = cache.get(source)
    if cached is not None and cached[0] == before:
        return cached[1]
    value = hash_file(source)
    if stat_identity(source.stat()) != before:
        raise ImporterError(f"Checkpoint source {source} changed during its digest.")
    cache[source] = (before, value)
    return value


def _integrity_digests(path, checkpoint, resolve_source):
    """Reuse local SHA-256 audit evidence only for unchanged source files."""
    report_path = Path(path)
    report = json.loads(report_path.read_text())
    if (report.get("ok") is not True or Path(report.get("checkpoint", "")).resolve() != checkpoint
            or not isinstance(report.get("shards"), list)):
        raise ImporterError("Checkpoint integrity report does not describe this verified input.")
    audited_at = report_path.stat().st_mtime_ns
    bound = {}
    for record in report["shards"]:
        source = resolve_source(str(record.get("file", "")))
        stat = source.stat()
        digest = record.get("sha256")
        if (source in bound or record.get("ok") is not True or record.get("size") != stat.st_size
                or not isinstance(digest, str) or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)
                or record.get("expected_sha256", digest) != digest
                or max(stat.st_mtime_ns, stat.st_ctime_ns) > audited_at):
            raise ImporterError(f"Checkpoint integrity report is stale or invalid for {source}.")
        bound[source] = (stat_identity(stat), digest)
    return bound

class SafetensorsStorage:
    """A metadata-first checkpoint reader that never instantiates a model."""

    def __init__(self, root: str | Path, *, integrity_report: str | Path | None = None) -> None:
        path = Path(root).absolute()
        self._single_shard = path.name if path.is_file() and path.suffix == ".safetensors" else None
        self.root = path.parent.resolve() if self._single_shard else path.resolve()
        config_path = self.root / "config.json"
        if not config_path.is_file() and not self._single_shard:
            raise ImporterError(f"Checkpoint config.json is missing under {self.root}.")
        try:
            self._config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
        except (OSError, json.JSONDecodeError) as error:
            raise ImporterError(f"Failed to read checkpoint config {config_path}: {error}") from error
        self._headers: dict[str, dict[str, Any]] = {}
        self._payload_offsets: dict[str, int] = {}
        self._tensor_ranges: dict[str, TensorByteRange] = {}
        self._resolved_shards: dict[str, Path] = {}
        self._weight_map = self._load_weight_map()
        self._source_digests: dict[Path, tuple[FileIdentity, str]] = {}
        self._tensor_handles = OrderedDict()
        self._tensor_handles_lock = RLock()
        if integrity_report is not None:
            self.attach_integrity_report(integrity_report)

    def attach_integrity_report(self, path: str | Path) -> None:
        self._source_digests.update(_integrity_digests(path, self.root, self._resolve_shard))

    @staticmethod
    def _source_identity(stat) -> FileIdentity:
        return stat_identity(stat)

    def verified_source_digest(self, path: str | Path) -> str | None:
        """Return an existing digest proof for this unchanged version, without payload I/O.

        Unknown or changed versions need the ordinary source_file_digest audit.
        Cache admission can require this proof while forbidding payload reads.
        """
        source = Path(path).resolve()
        if source not in set(self._resolved_shards.values()):
            return None
        cached = self._source_digests.get(source)
        if cached is None or cached[0] != self._source_identity(source.stat()):
            return None
        return cached[1]

    def source_file_digest(self, path: str | Path) -> str:
        """Digest one source file once, or reuse an unchanged audited identity."""
        source = Path(path).resolve()
        if source not in set(self._resolved_shards.values()):
            # A host lookup can name an indexed shard by byte range before any
            # tensor in it has been resolved by the checkpoint reader.
            for name in dict.fromkeys(self._weight_map.values()):
                if self._resolve_shard(name, require_exists=False) == source and self._resolve_shard(name) == source:
                    break
            else:
                raise ImporterError(f"Digest source {source} is not a resolved checkpoint shard.")
        return _source_digest(source, self._source_digests)

    @property
    def config(self) -> Mapping[str, Any]:
        return self._config

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._weight_map))

    def raw_tensor_meta(self, key: str) -> RawTensorMeta:
        try:
            source = self._weight_map[key]
        except KeyError as error:
            raise ImporterError(f"Checkpoint tensor {key!r} is missing.") from error
        header = self._header(source)
        try:
            metadata = header[key]
        except KeyError as error:
            raise ImporterError(f"Tensor {key!r} is absent from its indexed shard {source!r}.") from error
        raw_dtype = str(metadata.get("dtype"))
        try:
            dtype, _ = _SAFETENSORS_DTYPES[raw_dtype]
        except KeyError as error:
            raise ImporterError(f"Tensor {key!r} uses unsupported safetensors dtype {raw_dtype!r}.") from error
        shape = tuple(int(value) for value in metadata.get("shape", ()))
        offsets = metadata.get("data_offsets")
        return RawTensorMeta(
            key,
            dtype,
            shape,
            source,
            None if offsets is None else (int(offsets[0]), int(offsets[1])),
        )

    def load_tensor(self, key: str, *, device: str = "cpu"):
        info = self.raw_tensor_meta(key)
        try:
            from safetensors import safe_open
        except ImportError as error:
            raise ImporterError("Loading checkpoint values requires the optional 'safetensors' package.") from error
        path = self._resolve_shard(info.source)
        # Each returned tensor retains its source storage. Opening one file
        # per tensor therefore retains one whole-shard mapping per weight,
        # exhausting the process's mapping budget on large expert banks.
        # Share a bounded set of readers; returned tensor views keep their
        # storage alive independently when a reader is evicted.
        cache_key = (path, str(device))
        with self._tensor_handles_lock:
            identity = self._source_identity(path.stat())
            cached = self._tensor_handles.pop(cache_key, None)
            if cached is not None and cached[0] != identity:
                cached[1].__exit__(None, None, None)
                cached = None
            if cached is None:
                handle = safe_open(path, framework="pt", device=device)
                handle.__enter__()
                cached = (identity, handle)
            self._tensor_handles[cache_key] = cached
            if len(self._tensor_handles) > 128:
                _, (_, evicted) = self._tensor_handles.popitem(last=False)
                evicted.__exit__(None, None, None)
            handle = cached[1]
            return handle.get_tensor(key)

    def tensor_byte_range(self, key: str) -> TensorByteRange:
        """Return the already-validated raw safetensors payload range."""

        cached = self._tensor_ranges.get(key)
        if cached is not None:
            return cached
        info = self.raw_tensor_meta(key)
        if info.data_offsets is None:  # pragma: no cover - safetensors requires it.
            raise ImporterError(f"Tensor {key!r} has no safetensors data offsets.")
        path = self._resolve_shard(info.source)
        payload_offset = self._payload_offsets.get(info.source)
        if payload_offset is None:
            # ``raw_tensor_meta`` has already parsed and validated the complete
            # header. Reading its fixed prefix again avoids retaining a second
            # model-sized metadata structure solely for one scalar offset.
            try:
                with path.open("rb") as stream:
                    prefix = stream.read(8)
                if len(prefix) != 8:
                    raise ImporterError(
                        f"Safetensors shard {path} is shorter than its header prefix."
                    )
                payload_offset = 8 + struct.unpack("<Q", prefix)[0]
            except ImporterError:
                raise
            except (OSError, struct.error) as error:
                raise ImporterError(
                    f"Failed to locate safetensors payload in {path}: {error}"
                ) from error
            self._payload_offsets[info.source] = payload_offset
        start, end = info.data_offsets
        result = TensorByteRange._from_resolved_shard(path, payload_offset + start, end - start)
        self._tensor_ranges[key] = result
        return result

    def cache_identity(self, keys: Iterable[str]) -> Mapping[str, Any]:
        """Return a cheap identity for build-cache invalidation.

        The identity deliberately includes both the validated tensor metadata
        and the backing shard's file identity. Replacing or editing a shard
        therefore invalidates cached materializations without reading all
        model payload bytes on every compiler iteration.
        """

        tensors = []
        sources: dict[str, dict[str, object]] = {}
        for key in sorted(set(str(value) for value in keys)):
            info = self.raw_tensor_meta(key)
            if info.source not in sources:
                path = self._resolve_shard(info.source)
                stat = path.stat()
                sources[info.source] = {
                    "source": info.source,
                    "path": str(path),
                    "device": stat.st_dev,
                    "inode": stat.st_ino,
                    "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                }
            tensors.append({
                "key": info.key,
                "dtype": info.dtype_name,
                "shape": list(info.shape),
                "source": info.source,
                "data_offsets": (
                    None
                    if info.data_offsets is None
                    else list(info.data_offsets)
                ),
            })
        return {
            "schema": "flagmega.directory-checkpoint-cache-identity/v1",
            "tensors": tensors,
            "sources": [sources[key] for key in sorted(sources)],
        }

    def _load_weight_map(self) -> dict[str, str]:
        index_candidates = [] if self._single_shard else sorted(self.root.glob("*.safetensors.index.json"))
        if index_candidates:
            if len(index_candidates) != 1:
                raise ImporterError(
                    f"Checkpoint {self.root} contains multiple safetensors indices: "
                    f"{[value.name for value in index_candidates]}.")
            try:
                data = json.loads(index_candidates[0].read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise ImporterError(
                    f"Failed to read safetensors index {index_candidates[0]}: {error}"
                ) from error
            weight_map = data.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ImporterError(f"Safetensors index {index_candidates[0]} has no non-empty weight_map.")
            result = {}
            validated_sources = set()
            for key, value in weight_map.items():
                tensor_key = str(key)
                source = str(value)
                if not tensor_key or tensor_key == "__metadata__":
                    raise ImporterError(
                        f"Safetensors index {index_candidates[0]} contains invalid tensor key {tensor_key!r}."
                    )
                if source not in validated_sources:
                    self._resolve_shard(source, require_exists=False)
                    validated_sources.add(source)
                result[tensor_key] = source
            return result

        shards = ([self.root / self._single_shard] if self._single_shard
                  else sorted(self.root.glob("*.safetensors")))
        if not shards:
            raise ImporterError(f"Checkpoint {self.root} has no .safetensors files or index.")
        weight_map: dict[str, str] = {}
        for shard in shards:
            # ``glob`` follows the directory entry but does not establish that
            # a symlink target belongs to this checkpoint.  Route unindexed
            # shards through the same resolver as indexed shards.
            path = self._resolve_shard(shard.name)
            header = _read_safetensors_header(path)
            for key in header:
                if key == "__metadata__":
                    continue
                if key in weight_map:
                    raise ImporterError(f"Tensor {key!r} appears in both {weight_map[key]!r} and {shard.name!r}.")
                weight_map[key] = shard.name
            self._headers[shard.name] = header
        return weight_map

    def _header(self, source: str) -> dict[str, Any]:
        if source not in self._headers:
            path = self._resolve_shard(source)
            self._headers[source] = _read_safetensors_header(path)
        return self._headers[source]

    def _resolve_shard(self, source: str, *, require_exists: bool = True) -> Path:
        if require_exists and source in self._resolved_shards:
            return self._resolved_shards[source]
        candidate = Path(source)
        if (
            not source
            or candidate.is_absolute()
            or candidate.suffix != ".safetensors"
            or any(part in {"", ".", ".."} for part in candidate.parts)
        ):
            raise ImporterError(
                f"Checkpoint shard path {source!r} must be a safe relative .safetensors path."
            )
        path = (self.root / candidate).resolve()
        try:
            path.relative_to(self.root)
        except ValueError as error:
            if not self._is_huggingface_blob(path):
                raise ImporterError(
                    f"Checkpoint shard path {source!r} escapes root {self.root}."
                ) from error
        if require_exists and not path.is_file():
            raise ImporterError(
                f"Checkpoint shard {source!r} does not exist under {self.root}."
            )
        if require_exists:
            # Retain the canonical path, including an accepted HF blob target.
            # A later symlink change cannot redirect a cached reader outside
            # the validated tree. cache_identity still stats this backing file.
            self._resolved_shards[source] = path
        return path

    def _is_huggingface_blob(self, path: Path) -> bool:
        """Accept the canonical HF snapshot-to-blob symlink, and only it.

        Hugging Face stores immutable objects at
        ``models--ORG--NAME/blobs`` and exposes a revision through symlinks in
        ``snapshots/REV``.  A generic escaping symlink remains rejected.
        """

        snapshots = self.root.parent
        model_root = snapshots.parent
        if snapshots.name != "snapshots" or not model_root.name.startswith("models--"):
            return False
        blob_root = (model_root / "blobs").resolve()
        try:
            relative = path.relative_to(blob_root)
        except ValueError:
            return False
        return bool(relative.parts) and all(part not in {"", ".", ".."} for part in relative.parts)


class DictStorage:
    """Metadata/tensor checkpoint used by tests and programmatic importers."""

    def __init__(
        self,
        config: Mapping[str, Any],
        tensors: Mapping[str, RawTensorMeta],
        values: Mapping[str, Any] | None = None,
    ) -> None:
        self._config = dict(config)
        self._tensors = dict(tensors)
        self._values = dict(values or {})

    @property
    def config(self) -> Mapping[str, Any]:
        return self._config

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._tensors))

    def raw_tensor_meta(self, key: str) -> RawTensorMeta:
        try:
            return self._tensors[key]
        except KeyError as error:
            raise ImporterError(f"Checkpoint tensor {key!r} is missing.") from error

    def load_tensor(self, key: str, *, device: str = "cpu"):
        try:
            value = self._values[key]
        except KeyError as error:
            raise ImporterError(f"Memory checkpoint has no tensor value for {key!r}.") from error
        return value.to(device=device) if hasattr(value, "to") else value

    def tensor_byte_range(self, key: str) -> None:
        # In-memory values have no stable external byte range. Artifact writers
        # deliberately fall back to the ordinary tensor evaluator.
        self.raw_tensor_meta(key)
        return None

    def source_file_digest(self, path: str | Path) -> str:
        raise ImporterError(f"Memory checkpoint has no source file {path}.")

    def cache_identity(self, keys: Iterable[str]) -> None:
        # Mutable in-memory tensor objects do not have a stable cheap identity.
        for key in keys:
            self.raw_tensor_meta(str(key))
        return None


class GgufStorage:
    """Metadata-first GGUF checkpoint with packed quantized tensor ranges.

    ``gguf`` is an optional dependency because ordinary FlagMega users only
    need safetensors.  The package's ``GGUFReader`` uses a read-only memmap;
    quantized tensor values are never copied or dequantized by this class.
    """

    # GGUF already packs its readonly weights from native byte ranges.
    supports_source_layout = False
    _SPLIT_NAME = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf")
    _QUANT_SUFFIX = re.compile(r"-(?:[IT]?Q[0-9]+(?:_[A-Z0-9]+)*|(?:BF|F|MXFP|NVFP)[0-9]+)$", re.IGNORECASE)
    _QUANTIZED = frozenset({
        "Q4_0",
        "Q4_1",
        "Q5_0",
        "Q5_1",
        "Q8_0",
        "Q8_1",
        "Q2_K",
        "Q3_K",
        "Q3_K_S",
        "Q3_K_M",
        "Q3_K_L",
        "Q4_K",
        "Q4_K_S",
        "Q4_K_M",
        "Q5_K",
        "Q5_K_S",
        "Q5_K_M",
        "Q6_K",
        "Q8_K",
        "IQ2_XXS",
        "IQ2_XS",
        "IQ3_XXS",
        "IQ1_S",
        "IQ4_NL",
        "IQ3_S",
        "IQ2_S",
        "IQ4_XS",
        "IQ1_M",
        "TQ1_0",
        "TQ2_0",
        "MXFP4",
        "NVFP4",
        "Q1_0",
    })

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).resolve()
        if not self.path.is_file() or self.path.suffix.lower() != ".gguf":
            raise ImporterError(f"GGUF checkpoint must be an existing .gguf file: {self.path}")
        match = self._SPLIT_NAME.fullmatch(self.path.name)
        if match:
            stem, ordinal, count = match.groups()
            files = tuple(self.path.with_name(f"{stem}-{i:05d}-of-{count}.gguf")
                          for i in range(1, int(count) + 1))
            if not 1 <= int(ordinal) <= len(files):
                raise ImporterError(f"Invalid GGUF split filename: {self.path}.")
            self.path = files[0]
        else:
            stem, files = self.path.stem, (self.path,)
        self._reader = self._read_shard(self.path)
        self._readers = {self.path: self._reader}
        self._source_digests: dict[Path, tuple[FileIdentity, str]] = {}
        self._raw = {}
        self._tensor_files = {}
        arch = self._metadata("general.architecture")

        def add(file, reader):
            for tensor in reader.tensors:
                if tensor.name in self._raw:
                    raise ImporterError(f"Duplicate GGUF tensor {tensor.name!r} in {file}.")
                self._raw[tensor.name] = tensor
                self._tensor_files[tensor.name] = file

        if self._metadata("split.count", 1) != len(files):
            raise ImporterError(f"GGUF split.count does not match the shard filenames: {self.path}.")
        for index, file in enumerate(files):
            reader = self._reader if index == 0 else self._read_shard(file)
            self._readers[file] = reader
            if match and (self._reader_metadata(reader, "split.no") != index
                          or self._reader_metadata(reader, "split.count") != len(files)):
                raise ImporterError(f"Invalid GGUF split metadata at {file}; expected split.no={index}.")
            add(file, reader)
        backbone_count = len(self._raw)
        count = self._metadata("split.tensors.count")
        sidecar = self._ple_sidecar(arch, stem)
        if sidecar is not None:
            reader = self._read_shard(sidecar)
            if [tensor.name for tensor in reader.tensors] != ["per_layer_token_embd.weight"]:
                raise ImporterError(f"Qwen4 PLE sidecar must contain only the token embedding table: {sidecar}.")
            self._readers[sidecar] = reader
            add(sidecar, reader)
        self._digest_sources = frozenset(file.resolve() for file in self._readers)
        if count is not None and count not in {backbone_count, len(self._raw)}:
            raise ImporterError(f"GGUF split tensor count is {backbone_count}, expected {count}: {self.path}.")
        if not self._raw:
            raise ImporterError(f"GGUF checkpoint {self.path} contains no tensors.")
        self._initialize_tensor_views(arch)

    @staticmethod
    def _read_shard(file):
        try:
            from gguf import GGUFEndian, GGUFReader
        except ImportError as error:
            raise ImporterError("GGUF checkpoints require the optional 'gguf' package; "
                                "install it with `python -m pip install gguf`.") from error
        try:
            reader = GGUFReader(file)
        except Exception as error:
            raise ImporterError(f"Failed to read GGUF checkpoint {file}: {error}") from error
        if reader.endianess != GGUFEndian.LITTLE:
            raise ImporterError(f"Native GGUF kernels require a little-endian checkpoint: {file}.")
        return reader

    def _initialize_tensor_views(self, arch):
        self._aliases: dict[str, str] = {}
        self._row_slices: dict[str, slice] = {}
        self._virtual_scales: dict[str, str] = {}
        self._infos: dict[str, RawTensorMeta] = {}
        self._configure_tensors(arch)
        self._config = self._build_config()

    def _configure_tensors(self, architecture: str) -> None:
        """Allow a typed checkpoint to add aliases and views of storage."""

    def _ple_sidecar(self, architecture: str, stem: str) -> Path | None:
        if (architecture == "qwen4exp" and self._metadata("qwen4exp.ple.layers")
                and "per_layer_token_embd.weight" not in self._raw):
            return self._find_ple_sidecar(stem)
        return None

    def _find_ple_sidecar(self, stem: str) -> Path:
        model_name = self._QUANT_SUFFIX.sub("", stem)
        base = f"ple-{model_name}"
        suffix = stem[len(model_name):]
        if suffix:
            preferred_suffixes = ("-IQ4_NL", suffix) if suffix.upper() == "-IQ4_XS" else (suffix,)
            for preferred_suffix in preferred_suffixes:
                preferred = self.path.with_name(f"{base}{preferred_suffix}.gguf")
                if preferred.is_file():
                    return preferred
        candidates = sorted(path for path in self.path.parent.glob("ple-*.gguf")
                            if path.is_file() and base in {path.stem, self._QUANT_SUFFIX.sub("", path.stem)})
        if not candidates:
            raise ImporterError(f"Missing GGUF PLE sidecar for {self.path.name}; expected {base}.gguf "
                                f"or {base}-<quant>.gguf in {self.path.parent}.")
        if len(candidates) > 1:
            names = ", ".join(path.name for path in candidates)
            raise ImporterError(f"Ambiguous GGUF PLE sidecars for {self.path.name}: {names}.")
        return candidates[0]

    @property
    def config(self) -> Mapping[str, Any]:
        return self._config

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(sorted((*self._raw.keys(), *self._aliases.keys(), *self._virtual_scales.keys())))

    def raw_tensor_meta(self, key: str) -> RawTensorMeta:
        if key in self._infos:
            return self._infos[key]
        virtual_base = self._virtual_scales.get(key)
        if virtual_base is not None:
            base = self.raw_tensor_meta(virtual_base)
            if len(base.shape) != 2:
                raise ImporterError(f"GGUF virtual scale source {virtual_base!r} is not a matrix.")
            shape = tuple((int(value) + 127) // 128 for value in base.shape)
            info = RawTensorMeta(key, "float32", shape, self.path.name)
            self._infos[key] = info
            return info
        raw_key = self._aliases.get(key, key)
        tensor = self._raw.get(raw_key)
        if tensor is None:
            raise ImporterError(f"GGUF tensor {key!r} is missing.")
        raw_type = str(tensor.tensor_type.name)
        shape = tuple(int(value) for value in reversed(tuple(tensor.shape)))
        physical_shape = tuple(int(value) for value in tensor.data.shape)
        shape, physical_shape = self._tensor_shapes(key, shape, physical_shape)
        if (rows := self._row_slices.get(key)) is not None:
            shape = (rows.stop - rows.start, *shape[1:])
            physical_shape = (shape[0], *physical_shape[1:])
        if raw_type in self._QUANTIZED:
            # Logical dimensions describe decoded matrix elements; storage
            # is explicitly packed UINT8, never an FP8 or dense weight tensor.
            dtype = "uint8"
        else:
            dtype = {
                "F32": "float32",
                "F16": "float16",
                "BF16": "bfloat16",
                "F64": "float32",
                "I8": "int32",
                "I16": "int32",
                "I32": "int32",
                "I64": "int64",
            }.get(raw_type)
            if dtype is None:
                raise ImporterError(f"GGUF tensor {key!r} uses unsupported storage type {raw_type!r}.")
        info = RawTensorMeta(
            key,
            dtype,
            shape,
            self._tensor_files[raw_key].name,
            quant_type=raw_type if raw_type in self._QUANTIZED else None,
            physical_shape=physical_shape,
        )
        self._infos[key] = info
        return info

    def _tensor_shapes(self, key, shape, physical_shape):
        return shape, physical_shape

    def load_tensor(self, key: str, *, device: str = "cpu"):
        info = self.raw_tensor_meta(key)
        if key in self._virtual_scales:
            try:
                import torch
            except ImportError as error:
                raise ImporterError("Loading GGUF virtual scales requires PyTorch.") from error
            return torch.ones(info.shape, dtype=torch.float32, device=device)
        if info.quant_type is not None:
            raise ImporterError(f"GGUF tensor {key!r} is packed as {info.quant_type}; "
                                "use a native quantized FlagMega kernel instead of loading a dequantized tensor.")
        tensor = self._raw[self._aliases.get(key, key)]
        try:
            import torch
        except ImportError as error:
            raise ImporterError("Loading scalar GGUF tensors requires PyTorch.") from error
        # gguf stores dimensions in reverse order.  Scalar tensors are the
        # only values currently materialized by the compiler-side loader.
        import numpy as np
        values = np.asarray(self._tensor_data(self._aliases.get(key, key)))
        if key in self._row_slices:
            values = values[self._row_slices[key]]
        if str(tensor.tensor_type.name) == "BF16":
            if values.dtype == np.uint8:
                values = values.view("<u2")
            values = (values.astype(np.uint32) << 16).view(np.float32)
        values = self._transform_loaded_values(key, values)
        # Scalar metadata is the only GGUF payload materialized by the loader;
        # copy the read-only memmap before handing it to PyTorch so callers do
        # not receive a tensor whose writes have undefined behavior.
        result = torch.from_numpy(np.array(values, copy=True, order="C")).reshape(info.shape)
        dtype = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "int32": torch.int32,
            "int64": torch.int64,
        }[info.dtype_name]
        return result.to(device=device, dtype=dtype)

    def _tensor_data(self, raw_key):
        return self._raw[raw_key].data

    def _transform_loaded_values(self, key, values):
        return values

    @property
    def alignment(self) -> int:
        return int(self._reader.alignment)

    def metadata(self, key: str, default: Any = None) -> Any:
        return self._metadata(key, default)

    def raw_tensor_range(self, key: str) -> TensorByteRange:
        """Return the raw GGUF file byte range for any stored tensor (quantized or scalar)."""
        raw = self._aliases.get(key, key)
        tensor = self._raw.get(raw)
        if tensor is None:
            raise ImporterError(f"GGUF tensor {key!r} is missing.")
        raw_type = str(tensor.tensor_type.name)
        quant_type = raw_type if raw_type in self._QUANTIZED else None
        return TensorByteRange(self._tensor_files[raw], int(tensor.data_offset), int(tensor.n_bytes), quant_type)

    def read_raw_bytes(self, key: str, offset: int, nbytes: int) -> bytes:
        """Read ``nbytes`` starting at ``offset`` bytes inside raw GGUF tensor ``key``."""
        span = self.raw_tensor_range(key)
        reader = self._readers[span.path]
        start = span.offset + offset
        return bytes(reader.data[start:start + nbytes])

    def tensor_byte_range(self, key: str) -> TensorByteRange | None:
        info = self.raw_tensor_meta(key)
        raw = self._aliases.get(key, key)
        if info.quant_type is None and not (
            raw == "per_layer_token_embd.weight" and info.dtype_name == "bfloat16"
        ):
            return None
        tensor = self._raw[raw]
        offset, size = int(tensor.data_offset), int(tensor.n_bytes)
        if (rows := self._row_slices.get(key)) is not None:
            row_bytes = size // tensor.data.shape[0]
            offset += rows.start * row_bytes
            size = (rows.stop - rows.start) * row_bytes
        return TensorByteRange(self._tensor_files[raw], offset, size, info.quant_type)

    def attach_integrity_report(self, path: str | Path) -> None:
        sources = {source.name: source for source in self._digest_sources}

        def resolve_source(name):
            if name not in sources:
                raise ImporterError(f"Integrity report names an unknown GGUF shard: {name!r}.")
            return sources[name]

        self._source_digests.update(_integrity_digests(path, self.path, resolve_source))

    def source_file_digest(self, path: str | Path) -> str:
        source = Path(path).resolve()
        if source not in self._digest_sources:
            raise ImporterError(f"Digest source {source} is not a resolved checkpoint shard.")
        return _source_digest(source, self._source_digests)

    def cache_identity(self, keys: Iterable[str]) -> Mapping[str, Any]:
        stat = self.path.stat()
        tensors = []
        for key in sorted(set(str(value) for value in keys)):
            info = self.raw_tensor_meta(key)
            tensors.append({
                "key": key,
                "dtype": info.dtype_name,
                "shape": list(info.shape),
                "quant_type": info.quant_type,
                "physical_shape": None if info.physical_shape is None else list(info.physical_shape),
            })
        identity = {
            "schema": "flagmega.gguf-checkpoint-cache-identity/v2",
            "path": str(self.path),
            "device": stat.st_dev,
            "inode": stat.st_ino,
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "tensors": tensors,
        }
        if len(self._readers) > 1:
            identity["shards"] = [
                {"path": str(path), "device": shard.st_dev, "inode": shard.st_ino,
                 "size": shard.st_size, "mtime_ns": shard.st_mtime_ns}
                for path in self._readers for shard in (path.stat(),)
            ]
        return identity

    def _metadata(self, key: str, default: Any = None) -> Any:
        return self._reader_metadata(self._reader, key, default)

    @staticmethod
    def _reader_metadata(reader, key: str, default: Any = None) -> Any:
        field = reader.get_field(key)
        if field is None:
            return default
        try:
            return field.contents()
        except Exception as error:
            raise ImporterError(f"Failed to decode GGUF metadata {key!r}: {error}") from error

    def _build_config(self) -> dict[str, Any]:
        architecture = self._metadata("general.architecture", "")
        gguf = {"architecture": architecture, "path": self.path.name}
        if architecture != "qwen4exp" or not self._metadata("qwen4exp.ple.layers"):
            return {"gguf": gguf}

        # Older Python IR checkpoints only retain PLE layer IDs. Read the
        # original table geometry from GGUF without a model importer.
        def field(name, default=None):
            return self._metadata(f"qwen4exp.{name}", default)

        ngram = field("ple.ngram_size", 2)
        per_ngram = field("ple.heads_per_ngram", 1)
        row_width = field("embedding_length_per_layer_input", 1)
        if any(type(value) is not int or value <= 0 for value in (ngram, per_ngram, row_width)) or ngram < 2:
            raise ImporterError("Qwen4 GGUF PLE n-gram dimensions must be positive.")
        heads = (ngram - 1) * per_ngram
        return {
            "vocab_size": self.raw_tensor_meta("token_embd.weight").shape[0],
            "eos_token_id": field("ple.eos_token_id", self._metadata("tokenizer.ggml.eos_token_id")),
            "ngram_size": ngram,
            "ngram_heads": heads,
            "heads_per_ngram": per_ngram,
            "ple_embed_dim": row_width * heads,
            "split_ngram_parts": 1,
            "gguf": {
                **gguf,
                "ple_tensor_key": "per_layer_token_embd.weight",
                "ple_layers": field("ple.layers"),
                "ple_multipliers": field("ple.layer_multipliers", ()),
                "ple_sizes": field("ple.head_vocab_sizes", ()),
                "ple_offsets": field("ple.head_offsets", ()),
            },
        }


def open_checkpoint_storage(path: str | Path, *, revision: str | None = None) -> CheckpointStorage:
    """Open local storage. For a versioned snapshot, pass its resolved path."""
    value = Path(path)
    if value.is_file() and value.suffix.lower() == ".gguf":
        return GgufStorage(value)
    return SafetensorsStorage(value)


def _read_safetensors_header(path: Path) -> dict[str, Any]:
    try:
        file_bytes = path.stat().st_size
        with path.open("rb") as stream:
            length_bytes = stream.read(8)
            if len(length_bytes) != 8:
                raise ImporterError(f"Safetensors shard {path} is shorter than its header prefix.")
            header_length = struct.unpack("<Q", length_bytes)[0]
            if header_length <= 0 or header_length > 256 * 1024 * 1024:
                raise ImporterError(f"Safetensors shard {path} has invalid header length {header_length}.")
            payload = stream.read(header_length)
            if len(payload) != header_length:
                raise ImporterError(f"Safetensors shard {path} has a truncated header.")
        header = json.loads(payload)
    except ImporterError:
        raise
    except (OSError, json.JSONDecodeError, struct.error) as error:
        raise ImporterError(f"Failed to read safetensors header {path}: {error}") from error
    if not isinstance(header, dict):
        raise ImporterError(f"Safetensors header {path} must be a JSON object.")
    data_bytes = file_bytes - 8 - header_length
    intervals = []
    for key, metadata in header.items():
        if key == "__metadata__":
            if not isinstance(metadata, dict):
                raise ImporterError(f"Safetensors __metadata__ in {path} must be an object.")
            continue
        if not isinstance(key, str) or not key or not isinstance(metadata, dict):
            raise ImporterError(f"Safetensors header {path} contains an invalid tensor entry.")
        raw_dtype = metadata.get("dtype")
        shape = metadata.get("shape")
        offsets = metadata.get("data_offsets")
        if raw_dtype not in _SAFETENSORS_DTYPES:
            raise ImporterError(
                f"Tensor {key!r} uses unsupported safetensors dtype {raw_dtype!r}."
            )
        if not isinstance(shape, list) or any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in shape
        ):
            raise ImporterError(f"Tensor {key!r} has invalid safetensors shape {shape!r}.")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(not isinstance(value, int) or isinstance(value, bool) for value in offsets)
            or not 0 <= offsets[0] <= offsets[1] <= data_bytes
        ):
            raise ImporterError(f"Tensor {key!r} has invalid safetensors offsets {offsets!r}.")
        expected = prod(shape, start=1) * _SAFETENSORS_DTYPES[raw_dtype][1]
        if offsets[1] - offsets[0] != expected:
            raise ImporterError(
                f"Tensor {key!r} byte range has size {offsets[1] - offsets[0]}, expected {expected}."
            )
        intervals.append((offsets[0], offsets[1], key))
    intervals.sort()
    for lhs, rhs in pairwise(intervals):
        if lhs[1] > rhs[0]:
            raise ImporterError(
                f"Safetensors tensors {lhs[2]!r} and {rhs[2]!r} overlap in {path}."
            )
    return header
