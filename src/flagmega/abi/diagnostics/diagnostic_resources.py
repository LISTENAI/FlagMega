# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bound diagnostic native resource proofs."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path

from flagmega.errors import ArtifactError, RuntimeContractError

_SEAL = object()

def _error(message):
    raise ArtifactError("Diagnostic resource contract: " + message)

def _sha(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        _error("requires complete SHA256 identities.")


def _object(value, keys, label):
    if type(value) is not dict or set(value) != set(keys):
        _error(f"invalid {label} fields.")


def _pin(value):
    _object(value, {"path", "sha256", "nbytes"}, "file identity")
    _sha(value["sha256"])
    if not isinstance(value["path"], str) or not Path(value["path"]).is_absolute():
        _error("file identities require absolute paths.")
    if type(value["nbytes"]) is not int or value["nbytes"] < 0:
        _error("file byte counts must be nonnegative integers.")

def _read(value):
    _pin(value)
    try:
        payload = Path(value["path"]).read_bytes()
    except OSError as error:
        raise ArtifactError(f"Cannot read diagnostic identity {value['path']}.") from error
    if len(payload) != value["nbytes"] or hashlib.sha256(payload).hexdigest() != value["sha256"]:
        _error(f"changed file identity {value['path']}.")
    return payload

def _json(value):
    try:
        data = json.loads(_read(value))
    except (ValueError, UnicodeError) as error:
        raise ArtifactError("Diagnostic identity must contain valid JSON.") from error
    if type(data) is not dict:
        _error("diagnostic JSON identity must contain an object.")
    return data

def _plain(value):
    if is_dataclass(value):
        return _plain(asdict(value))
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value

def _same_typed_value(actual, expected, *, types_only=False):
    """Compare JSON leaf types without treating bool/int/float as aliases.

    Container normalization happens in _plain: compiled tuple fields and the
    target dataclass retain their JSON representation. The early type pass
    defers missing fields to the existing assembler/complete-identity checks.
    """
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        if any(type(key) is not str for key in actual):
            return False
        if not types_only and actual.keys() != expected.keys():
            return False
        return all(_same_typed_value(actual[key], expected[key], types_only=types_only)
                   for key in actual.keys() & expected.keys())
    if isinstance(expected, list):
        return ((types_only or len(actual) == len(expected))
                and all(_same_typed_value(value, reference, types_only=types_only)
                        for value, reference in zip(actual, expected, strict=False)))
    return types_only or actual == expected

def _require_driver_counter_types(compiled, *, required):
    # CompiledKernel installs these plain integer attributes when run loads
    # its handles. Check already loaded values early, and require both later.
    unloaded = object()
    for field in ("n_regs", "n_spills"):
        value = getattr(compiled, field, unloaded)
        if value is unloaded and not required:
            continue
        if type(value) is not int or value < 0:
            raise RuntimeContractError(f"Diagnostic driver counter {field} requires a nonnegative integer type.")

@dataclass(frozen=True)
class BoundDiagnosticEntry:
    _entry: str
    _pins: tuple[str, ...]
    _payload: str
    _seal: object

    def require_bound(self):
        if self._seal is not _SEAL:
            raise RuntimeContractError("Unbound diagnostic resource entry.")

    def verify_identity(self, compiled):
        """Verify byte identities before reading the driver-loading launcher."""
        self.require_bound()
        for identity in self._pins:
            _read(json.loads(identity))
        entry = json.loads(self._entry)
        if compiled.name != entry["symbol"] or getattr(compiled, "hash", None) != entry["native_key"]:
            raise RuntimeContractError("Diagnostic native entry/key identity differs.")
        cubin = getattr(compiled, "asm", {}).get("cubin")
        if (
            not isinstance(cubin, bytes)
            or hashlib.sha256(cubin).hexdigest() != entry["native_cubin_identity"]["sha256"]
        ):
            raise RuntimeContractError("Diagnostic actual cubin identity differs.")
        group = getattr(compiled, "metadata_group", {})
        metadata_path = group.get(entry["symbol"] + ".json")
        binary_path = group.get(entry["symbol"] + ".cubin")
        if not metadata_path or not binary_path or sum(key.endswith(".json") for key in group) != 1:
            raise RuntimeContractError("Diagnostic native metadata group is incomplete.")
        for path, field in ((metadata_path, "native_metadata_identity"), (binary_path, "native_cubin_identity")):
            _read({**entry[field], "path": str(Path(path).resolve())})
        expected = _json(entry["native_metadata_identity"])
        expected.setdefault("cluster_dims", [1, 1, 1])
        metadata = compiled.metadata
        actual = metadata._asdict() if hasattr(metadata, "_asdict") else vars(metadata)
        if not _same_typed_value(_plain(actual), expected, types_only=True):
            raise RuntimeContractError("Diagnostic actual native metadata type differs.")
        _require_driver_counter_types(compiled, required=False)
        return entry, expected

    def verify(self, compiled, resources, grid):
        entry, expected = self.verify_identity(compiled)
        _require_driver_counter_types(compiled, required=True)
        metadata = compiled.metadata
        actual = metadata._asdict() if hasattr(metadata, "_asdict") else vars(metadata)
        if not _same_typed_value(_plain(actual), expected):
            raise RuntimeContractError("Diagnostic actual native metadata differs.")
        target = expected.get("target", {})
        if target.get("backend") != "cuda" or target.get("arch") != 90 or target.get("warp_size") != 32:
            raise RuntimeContractError("Diagnostic native target differs.")
        actual_resources = dict(resources, registers_per_thread=compiled.n_regs,
                                physical_num_warps=metadata.num_warps,
                                block_threads=metadata.num_warps * target["warp_size"],
                                dynamic_shared_memory_bytes=metadata.shared, grid=list(grid),
                                global_scratch_bytes_per_CTA=getattr(metadata, "global_scratch_size", 0),
                                global_scratch_alignment=getattr(metadata, "global_scratch_align", 1),
                                profile_scratch_bytes_per_CTA=getattr(metadata, "profile_scratch_size", 0),
                                profile_scratch_alignment=getattr(metadata, "profile_scratch_align", 1))
        if not _same_typed_value(actual_resources, entry["exact_resources"]):
            raise RuntimeContractError("Diagnostic native resource component differs from reviewed footprint.")

    @property
    def policy_report(self):
        self.require_bound()
        entry = json.loads(self._entry)
        return dict(execution_purpose="diagnostic_only", accepted_timing_eligible=False,
                    diagnostic_native_key=entry["native_key"],
                    diagnostic_cubin_sha256=entry["native_cubin_identity"]["sha256"])
