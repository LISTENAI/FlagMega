# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Accelerator discovery and exclusive device leases.

A lease is an ``flock`` on one file per physical NVIDIA GPU or Ascend die, keyed by
the device UUID when available.  The lease directory is shared by every run
on the host (``$FLAGMEGA_LEASE_DIR``, default ``/tmp/flagmega-leases-<uid>``),
so two work directories cannot benchmark the same card at once.  ``flock``
locks disappear when every holder of the open file exits, so a crashed job
never wedges a card; the job worker hands the lock descriptor to the workload
so the card stays held for as long as the workload runs.
"""

from __future__ import annotations

try:
    import fcntl
except ImportError:
    fcntl = None
import json
import os
import re
import subprocess
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from flagmega.optimize import clock
from flagmega.optimize.errors import ResourceError

LEASE_DIR_ENV = "FLAGMEGA_LEASE_DIR"
NVIDIA_SMI = "nvidia-smi"
QUERY = "index,name,memory.total,uuid"
POLL_SECONDS = 0.05

_SAFE_KEY = re.compile(r"[^A-Za-z0-9_.-]")
_VDIE_ID = re.compile(r"[0-9a-f]{8}(?:\s+[0-9a-f]{8}){4}")


def parse_devices(text: str) -> list[dict[str, Any]]:
    """Parse ``nvidia-smi --format=csv,noheader,nounits`` index,name,memory[,uuid] rows."""

    devices: list[dict[str, Any]] = []
    for line in text.splitlines():
        row = line.strip()
        if not row:
            continue
        parts = [part.strip() for part in row.split(",")]
        if len(parts) < 3:
            continue
        try:
            index = int(parts[0])
            memory = float(parts[2])
        except ValueError:
            continue
        device: dict[str, Any] = {"index": index, "name": parts[1], "memory_mib": memory}
        if len(parts) >= 4 and parts[3]:
            device["uuid"] = parts[3]
        devices.append(device)
    return devices


def _query(command: Sequence[str]) -> str:
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return completed.stdout if completed.returncode == 0 else ""


def _smi_fields(text: str) -> dict[str, str]:
    return {
        key.strip(): value.strip()
        for key, colon, value in (line.partition(":") for line in text.splitlines())
        if colon
    }


def _ascend_devices(command: Sequence[str]) -> list[dict[str, Any]]:
    devices: list[dict[str, Any]] = []
    for line in _query([*command, "info", "-m"]).splitlines():
        columns = line.split(maxsplit=4)
        if len(columns) != 5 or columns[2] == "-" or columns[4].lower() == "mcu":
            continue
        card, chip, logic_id, phy_id, chip_name = columns
        if not all(value.isdecimal() for value in (card, chip, logic_id, phy_id)):
            continue
        selector = ["-i", card, "-c", chip]
        board = _smi_fields(_query([*command, "info", "-t", "board", *selector]))
        identity = board.get("VDie ID", "").lower()
        if not _VDIE_ID.fullmatch(identity):
            # A partial scan must never offer a different lease for this die.
            continue
        vdie = "".join(identity.split())
        if not vdie.strip("0"):
            continue
        memory = _smi_fields(_query([*command, "info", "-t", "memory", *selector]))
        name = board.get("Chip Name") or chip_name
        model = board.get("NPU Name")
        if model and model.upper() != "NA" and model.lower() != name.lower():
            name = model if model.lower().startswith("ascend") else f"{name}_{model}"
        capacity = memory.get("HBM Capacity(MB)", "")
        devices.append({
            "index": int(logic_id),
            "name": name,
            "memory_mib": float(capacity) if re.fullmatch(r"\d+(?:\.\d+)?", capacity) else 0.0,
            "uuid": f"ascend-{vdie}-phy-{int(phy_id)}",
            "vendor": "ascend",
        })
    return sorted(devices, key=lambda device: device["index"])


def detect_devices(
    argv: Sequence[str] | None = None, *, vendor: str | None = None,
) -> list[dict[str, Any]]:
    """Discover devices of the requested vendor, or try NVIDIA then Ascend."""

    if vendor == "ascend":
        return _ascend_devices(list(argv) if argv is not None else ["npu-smi"])
    command = list(argv) if argv is not None else [NVIDIA_SMI]
    devices = parse_devices(_query([*command, f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"]))
    if devices or argv is not None or vendor:
        return devices
    return _ascend_devices(["npu-smi"])


def matches_model(device: Mapping[str, Any], model: str | None) -> bool:
    """True when ``model`` (the task's device model) names this card."""

    wanted = str(model or "").strip().lower()
    return not wanted or wanted in str(device.get("name") or "").lower()


# ---------------------------------------------------------------------------
# leases

def lease_dir() -> Path:
    configured = os.environ.get(LEASE_DIR_ENV)
    if configured:
        return Path(configured)
    return Path("/tmp") / f"flagmega-leases-{os.getuid()}"


def as_device(value: Any) -> dict[str, Any]:
    """Accept an index or a device mapping; keep its identity and vendor."""

    if isinstance(value, Mapping):
        device: dict[str, Any] = {
            "index": int(value["index"]),
            "name": str(value.get("name") or ""),
        }
        if value.get("uuid"):
            device["uuid"] = str(value["uuid"])
        if value.get("vendor"):
            device["vendor"] = str(value["vendor"])
        return device
    return {"index": int(value), "name": ""}


def lease_key(device: Any) -> str:
    """The physical identity a lease is keyed by: the UUID, else the index."""

    item = as_device(device)
    if item.get("uuid"):
        return _SAFE_KEY.sub("_", str(item["uuid"]))
    return f"index-{item['index']}"


def lease_path(device: Any) -> Path:
    return lease_dir() / f"gpu-{lease_key(device)}.lock"


class Lease:
    """An exclusive hold on one card, released by :meth:`release` or exit."""

    def __init__(self, device: Any) -> None:
        self.device = as_device(device)
        self.index = int(self.device["index"])
        self.path = lease_path(self.device)
        self._handle: Any = None

    @property
    def held(self) -> bool:
        return self._handle is not None

    def fileno(self) -> int:
        if self._handle is None:
            raise ResourceError(f"GPU {self.index} lease is not held")
        return self._handle.fileno()

    def acquire(self, timeout: float | None = None, *, job: str = "") -> bool:
        deadline = None if timeout is None else time.monotonic() + max(timeout, 0.0)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            handle = self.path.open("a+", encoding="utf-8")
            if fcntl is not None:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    handle.close()
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is None or remaining <= 0:
                        return False
                    time.sleep(min(POLL_SECONDS, remaining))
                    continue
            handle.seek(0)
            handle.truncate()
            handle.write(
                json.dumps(
                    {"pid": os.getpid(), "job": job, "at": clock.utcnow(), **self.device},
                    sort_keys=True,
                )
                + "\n"
            )
            handle.flush()
            self._handle = handle
            return True

    def release(self) -> None:
        if self._handle is None:
            return
        try:
            self._handle.seek(0)
            self._handle.truncate()
            self._handle.flush()
            if fcntl is not None:
                fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        finally:
            self._handle.close()
            self._handle = None

    def __enter__(self) -> Lease:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.release()


def try_lease(device: Any, *, job: str = "") -> Lease | None:
    """Take the card now, or return ``None`` when another holder has it."""

    lease = Lease(device)
    return lease if lease.acquire(job=job) else None


def wait_lease(device: Any, timeout: float = 0.0, *, job: str = "") -> Lease:
    """Take the card, waiting up to ``timeout`` seconds for it to become free."""

    lease = Lease(device)
    if lease.acquire(timeout=timeout, job=job):
        return lease
    raise ResourceError(f"GPU {lease.index} is busy")


def acquire(device: Any, *, timeout: float | None = None, job: str = "") -> Lease:
    """Take the card or raise :class:`ResourceError`."""

    if timeout is None:
        lease = try_lease(device, job=job)
        if lease is None:
            raise ResourceError(f"GPU {as_device(device)['index']} is busy")
        return lease
    return wait_lease(device, timeout=timeout, job=job)


def is_free(device: Any) -> bool:
    path = lease_path(device)
    if not path.is_file():
        return True
    with path.open("a+", encoding="utf-8") as handle:
        if fcntl is None:
            return True
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return True


def holder(device: Any) -> dict[str, Any] | None:
    """What the lease file says about its holder, or ``None`` when the card is free."""

    if is_free(device):
        return None
    try:
        document = json.loads(lease_path(device).read_text(encoding="utf-8") or "{}")
    except (OSError, json.JSONDecodeError):
        return {}
    return document if isinstance(document, dict) else {}


def holder_pid(device: Any) -> int | None:
    """The pid that took the lease, or ``None`` when the card is free."""

    document = holder(device)
    if document is None:
        return None
    value = document.get("pid")
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def available(devices: Iterable[Any]) -> list[dict[str, Any]]:
    """The subset of ``devices`` that is free right now."""

    return [as_device(device) for device in devices if is_free(device)]


def pick(
    devices: Sequence[Any] | None = None,
    *,
    model: str | None = None,
    count: int = 1,
    vendor: str | None = None,
) -> list[dict[str, Any]]:
    """The ``count`` lowest-index free cards that match ``model``."""

    pool = list(devices) if devices is not None else detect_devices(vendor=vendor)
    if not pool:
        raise ResourceError("no GPU detected; pass an explicit --gpu index")
    matching = [as_device(device) for device in pool if matches_model(as_device(device), model)]
    if not matching:
        raise ResourceError(f"no detected GPU matches the task device {model!r}")
    if count > len(matching):
        raise ResourceError(
            f"the job needs {count} GPU(s) but only {len(matching)} match {model!r}"
        )
    free = sorted(available(matching), key=lambda item: item["index"])
    if len(free) < count:
        raise ResourceError(
            f"only {len(free)} of {len(matching)} matching GPU(s) are free; the job needs {count}"
        )
    return free[:count]


__all__ = [
    "LEASE_DIR_ENV",
    "Lease",
    "acquire",
    "as_device",
    "available",
    "detect_devices",
    "holder",
    "holder_pid",
    "is_free",
    "lease_dir",
    "lease_key",
    "lease_path",
    "matches_model",
    "parse_devices",
    "pick",
    "try_lease",
    "wait_lease",
]
