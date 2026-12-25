# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""ListenAI Nebula W4A16 checkpoint metadata and packing helpers.

The ModelScope Nebula checkpoint stores int4 codes in an I8 safetensors
container.  This module keeps that representation opt-in and separate from
the generic safetensors reader.  It describes the three physical tensors used
by the Nebula ``dot_quant`` contract and provides the offline byte-layout
conversion needed by a private ListenAI codegen path.

This module deliberately does not make a dequantized FP16 tensor appear as a
native W4A16 weight.  The logical ``.weight`` alias remains marked with the
ListenAI encoding and its packed bytes are materialized only by the explicit
packing helper.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from itertools import pairwise
from math import prod
from pathlib import Path
from typing import Any

from flagmega.errors import ImporterError
from flagmega.importer.core.checkpoint import DirectoryCheckpoint, RawTensorMeta, TensorInfo
from flagmega.ir import DType

LISTENAI_W4A16_ENCODING = "LISTENAI_W4A16"
_QWEIGHT_SUFFIX = ".qweight"
_L1_SUFFIX = ".l1_code"
_L2_SUFFIX = ".l2_scale"


@dataclass(frozen=True)
class ListenAIW4A16Layout:
    """Physical tensor names and logical shape for one quantized matrix."""

    logical_key: str
    qweight_key: str
    l1_code_key: str
    l2_scale_key: str
    shape: tuple[int, int]
    group_size: int

    @property
    def rows(self) -> int:
        return self.shape[0]

    @property
    def cols(self) -> int:
        return self.shape[1]

    @property
    def groups(self) -> int:
        return (self.cols + self.group_size - 1) // self.group_size


class ListenAIW4A16Checkpoint(DirectoryCheckpoint):
    """Opt-in reader for the ModelScope Nebula W4A16 layout.

    Generic ``DirectoryCheckpoint`` still rejects I8 safetensors.  This class
    admits only a checkpoint carrying the Nebula manifest and aliases each
    manifest ``*.weight`` entry to its qweight container.  The alias is a
    logical FP16 matrix with an explicit quantization encoding.  Consumers
    must use :meth:`layout` and :func:`pack_w4a16_components` to materialize
    the native byte buffers.
    """

    def __init__(self, root: str | Path, *, integrity_report: str | Path | None = None) -> None:
        path = Path(root).resolve()
        manifest_path = path / "manifest.json"
        quant_config_path = path / "nebula_quant_config.json"
        if not manifest_path.is_file() or not quant_config_path.is_file():
            raise ImporterError(
                "ListenAI W4A16 checkpoint requires manifest.json and nebula_quant_config.json."
            )
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            quant_config = json.loads(quant_config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ImporterError(f"Failed to read ListenAI W4A16 metadata under {path}: {error}") from error
        if manifest.get("platform") != "l-quant" or manifest.get("chip") != "nebula":
            raise ImporterError("Checkpoint manifest is not a ListenAI Nebula quantized checkpoint.")
        if str(manifest.get("weight_dtype", "")).lower() != "int4":
            raise ImporterError("ListenAI W4A16 manifest must declare weight_dtype='int4'.")
        if str(manifest.get("activation_dtype", "")).lower() not in {"fp16", "f16"}:
            raise ImporterError("ListenAI W4A16 requires FP16 activations.")
        group_size = int(manifest.get("group_size", 0))
        if group_size not in {8, 16, 32, 64}:
            raise ImporterError("ListenAI W4A16 group_size must be one of 8, 16, 32 or 64.")
        if not isinstance(quant_config.get("rules"), list):
            raise ImporterError("ListenAI W4A16 quantization config has no rules list.")
        self._listenai_manifest = manifest
        self._listenai_quant_config = quant_config
        tensors = manifest.get("tensors")
        if not isinstance(tensors, dict) or not tensors:
            raise ImporterError("ListenAI W4A16 manifest has no tensor layout records.")
        layouts: dict[str, ListenAIW4A16Layout] = {}
        for logical_key, record in tensors.items():
            if not isinstance(record, dict) or record.get("weight_dtype") != "i4":
                continue
            shape = tuple(int(value) for value in record.get("shape", ()))
            if len(shape) != 2 or any(value <= 0 for value in shape):
                raise ImporterError(f"ListenAI W4A16 tensor {logical_key!r} has an invalid matrix shape.")
            if shape[1] % group_size:
                raise ImporterError(
                    f"ListenAI W4A16 tensor {logical_key!r} K={shape[1]} is not divisible by group_size={group_size}."
                )
            layouts[logical_key] = ListenAIW4A16Layout(
                logical_key=logical_key,
                qweight_key=logical_key.removesuffix(".weight") + _QWEIGHT_SUFFIX,
                l1_code_key=logical_key.removesuffix(".weight") + _L1_SUFFIX,
                l2_scale_key=logical_key.removesuffix(".weight") + _L2_SUFFIX,
                shape=(shape[0], shape[1]),
                group_size=group_size,
            )
        if not layouts:
            raise ImporterError("ListenAI W4A16 manifest has no int4 matrix layouts.")
        self._listenai_layouts = layouts
        super().__init__(path, integrity_report=integrity_report)

    @property
    def keys(self) -> tuple[str, ...]:
        # Keep physical keys available for explicit component reads and add
        # only the logical aliases described by the manifest.
        return tuple(sorted(set(super().keys) | set(self._listenai_layouts)))

    def layout(self, logical_key: str) -> ListenAIW4A16Layout:
        try:
            return self._listenai_layouts[logical_key]
        except KeyError as error:
            raise ImporterError(f"Tensor {logical_key!r} is not a ListenAI W4A16 matrix.") from error

    def raw_tensor_meta(self, key: str) -> RawTensorMeta:
        layout = self._listenai_layouts.get(key)
        physical_key = layout.qweight_key if layout is not None else key
        try:
            source = self._weight_map[physical_key]
        except KeyError as error:
            raise ImporterError(f"Checkpoint tensor {physical_key!r} is missing.") from error
        metadata = self._header(source).get(physical_key)
        if metadata is None:
            raise ImporterError(f"Tensor {physical_key!r} is absent from its indexed shard {source!r}.")
        raw_dtype = str(metadata.get("dtype"))
        if raw_dtype == "I8" and physical_key.endswith(_QWEIGHT_SUFFIX):
            dtype = "uint8"
        else:
            # Delegate all ordinary tensors to the canonical reader, retaining
            # its supported-dtype checks and error text.
            if layout is None:
                return super().raw_tensor_meta(key)
            raise ImporterError(
                f"ListenAI W4A16 tensor {physical_key!r} must use safetensors dtype I8, got {raw_dtype!r}."
            )
        shape = tuple(int(value) for value in metadata.get("shape", ()))
        offsets = metadata.get("data_offsets")
        return RawTensorMeta(
            physical_key,
            dtype,
            shape,
            source,
            None if offsets is None else (int(offsets[0]), int(offsets[1])),
        )

    def tensor_info(self, key: str) -> TensorInfo:
        layout = self._listenai_layouts.get(key)
        if layout is None:
            return super().tensor_info(key)
        raw = self.raw_tensor_meta(layout.qweight_key)
        # The logical matrix is FP16 for importer type checking.  The native
        # storage remains the original I8 container until explicit packing.
        return TensorInfo(
            key,
            DType.FLOAT16,
            layout.shape,
            raw.source,
            raw.data_offsets,
            LISTENAI_W4A16_ENCODING,
            raw.shape,
        )

    def quantization_of(self, key: str) -> str | None:
        return LISTENAI_W4A16_ENCODING if key in self._listenai_layouts else super().quantization_of(key)

    def _load_weight_map(self) -> dict[str, str]:
        """Read this checkpoint's headers with the opt-in I8 container rule."""
        shards = sorted(self.root.glob("*.safetensors"))
        if not shards:
            raise ImporterError(f"ListenAI W4A16 checkpoint {self.root} has no safetensors shards.")
        result: dict[str, str] = {}
        for shard in shards:
            path = self._resolve_shard(shard.name)
            header = _read_listenai_header(path)
            for key in header:
                if key == "__metadata__":
                    continue
                if key in result:
                    raise ImporterError(f"Tensor {key!r} appears in multiple ListenAI shards.")
                result[key] = shard.name
            self._headers[shard.name] = header
        return result


def pack_w4a16_components(qweight, l1_code, l2_scale, *, group_size: int) -> tuple[bytes, bytes, bytes]:
    """Pack raw ModelScope components into Nebula ``dot_quant`` byte layouts.

    ``qweight`` is an ``[N,K]`` signed-int8 container holding values in
    ``[-8,7]``.  ``l1_code`` is ``[K/group,N]`` UE4M0 exponent codes and
    ``l2_scale`` is ``[1,N]`` FP16 per-output-channel scale.  The function
    accepts array-like values and returns packed RHS, group-scale and per-OC
    buffers in the exact order used by FlagTree's ListenAI packing helpers.
    """

    q = _to_rows(qweight)
    groups = _to_rows(l1_code)
    oc = _to_flat(l2_scale)
    n, k = len(q), len(q[0]) if q else 0
    if n <= 0 or k <= 0 or n % 64 or k % 64:
        raise ImporterError("ListenAI W4A16 packing requires N and K to be positive multiples of 64.")
    if len(groups) != k // group_size or any(len(row) != n for row in groups):
        raise ImporterError("ListenAI W4A16 l1_code shape must be [K/group_size, N].")
    if len(oc) != n:
        raise ImporterError("ListenAI W4A16 l2_scale shape must contain one value per output channel.")
    if any(not -8 <= int(value) <= 7 for row in q for value in row):
        raise ImporterError("ListenAI W4A16 qweight codes must be in [-8, 7].")
    if any(not 0 <= int(value) <= 15 for row in groups for value in row):
        raise ImporterError("ListenAI UE4M0 l1_code values must be in [0, 15].")

    rhs = bytearray()
    for po in range((n + 7) // 8):
        for co in range((k + 63) // 64):
            for c8o in range(8):
                for pi in range(8):
                    row = po * 8 + pi
                    for c8i in range(0, 8, 2):
                        lo = int(q[row][co * 64 + c8o * 8 + c8i]) if row < n else 0
                        hi = int(q[row][co * 64 + c8o * 8 + c8i + 1]) if row < n else 0
                        rhs.append((lo & 0xF) | ((hi & 0xF) << 4))

    group_bytes = bytearray()
    q_groups = max(1, (64 + group_size - 1) // group_size)
    g_outer = (len(groups) + q_groups - 1) // q_groups
    for ko in range((n + 63) // 64):
        for go in range(g_outer):
            for qi in range(q_groups):
                for byte_i in range(32):
                    c0 = ko * 64 + byte_i * 2
                    g = go * q_groups + qi
                    lo = int(groups[g][c0]) if g < len(groups) and c0 < n else 0
                    hi = int(groups[g][c0 + 1]) if g < len(groups) and c0 + 1 < n else 0
                    group_bytes.append((lo & 0xF) | ((hi & 0xF) << 4))

    peroc = bytearray(((n + 63) // 64) * 64 * 16)
    for channel, scale in enumerate(oc):
        block, local = divmod(channel, 64)
        pair, lane = divmod(local, 2)
        slot = 2 * ((pair % 4) * 8 + pair // 4) + lane
        offset = (block * 64 + slot) * 16
        bits = _fp16_bits(scale)
        struct.pack_into("<H", peroc, offset, bits)
        peroc[offset + 4] = 0
        struct.pack_into("<H", peroc, offset + 8, _fp16_bits(-65504.0))
        struct.pack_into("<H", peroc, offset + 10, _fp16_bits(65504.0))
        struct.pack_into("<I", peroc, offset + 12, 0)
    return bytes(rhs), bytes(group_bytes), bytes(peroc)


def _to_rows(value) -> list[list[int]]:
    if hasattr(value, "detach"):
        value = value.detach().cpu().tolist()
    elif hasattr(value, "tolist"):
        value = value.tolist()
    return [list(row) for row in value]


def _to_flat(value) -> list[float]:
    if hasattr(value, "detach"):
        value = value.detach().cpu().reshape(-1).tolist()
    elif hasattr(value, "reshape"):
        value = value.reshape(-1).tolist()
    elif isinstance(value, (list, tuple)) and value and isinstance(value[0], (list, tuple)):
        value = [item for row in value for item in row]
    return list(value)


def _fp16_bits(value: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(value)))[0]


def _read_listenai_header(path: Path) -> dict[str, Any]:
    """Safetensors header validation with I8 allowed only for qweight keys."""
    try:
        file_bytes = path.stat().st_size
        with path.open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise ImporterError(f"Safetensors shard {path} is shorter than its header prefix.")
            header_length = struct.unpack("<Q", prefix)[0]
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
        allowed = raw_dtype in {"I8", "U8", "F16", "F32", "BF16", "I32", "I64", "BOOL"}
        if not allowed or (raw_dtype == "I8" and not key.endswith(_QWEIGHT_SUFFIX)):
            raise ImporterError(f"Tensor {key!r} uses unsupported safetensors dtype {raw_dtype!r}.")
        shape = metadata.get("shape")
        offsets = metadata.get("data_offsets")
        if not isinstance(shape, list) or any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in shape
        ):
            raise ImporterError(f"Tensor {key!r} has invalid safetensors shape {shape!r}.")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(not isinstance(value, int) or isinstance(value, bool) for value in offsets)
            or not 0 <= offsets[0] <= offsets[1] <= data_bytes
        ):
            raise ImporterError(f"Tensor {key!r} has invalid safetensors offsets {offsets!r}.")
        # I8 and U8 both occupy one byte.  The logical reinterpretation is
        # explicit in raw_tensor_meta and does not alter source bytes.
        itemsize = 1 if raw_dtype in {"I8", "U8", "BOOL"} else {
            "F16": 2, "BF16": 2, "F32": 4, "I32": 4, "I64": 8,
        }[raw_dtype]
        expected = prod(shape, start=1) * itemsize
        if offsets[1] - offsets[0] != expected:
            raise ImporterError(
                f"Tensor {key!r} byte range has size {offsets[1] - offsets[0]}, expected {expected}."
            )
        intervals.append((offsets[0], offsets[1], key))
    intervals.sort()
    for lhs, rhs in pairwise(intervals):
        if lhs[1] > rhs[0]:
            raise ImporterError(f"Safetensors tensors {lhs[2]!r} and {rhs[2]!r} overlap in {path}.")
    return header


__all__ = [
    "LISTENAI_W4A16_ENCODING",
    "ListenAIW4A16Checkpoint",
    "ListenAIW4A16Layout",
    "pack_w4a16_components",
]
