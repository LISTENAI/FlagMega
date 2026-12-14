# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""GPU discovery and exclusive per-card leases."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from flagmega.optimize import resources

SMI_OUTPUT = """\
0, NVIDIA GeForce RTX 5090, 32607, GPU-aaaa
1, NVIDIA GeForce RTX 5090, 32607, GPU-bbbb
"""

CARD0 = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "uuid": "GPU-aaaa"}
CARD1 = {"index": 1, "name": "NVIDIA GeForce RTX 5090", "uuid": "GPU-bbbb"}
H800 = {"index": 2, "name": "NVIDIA H800", "uuid": "GPU-cccc"}


def test_parse_devices_reads_each_row() -> None:
    assert resources.parse_devices(SMI_OUTPUT) == [
        {"index": 0, "name": "NVIDIA GeForce RTX 5090", "memory_mib": 32607.0, "uuid": "GPU-aaaa"},
        {"index": 1, "name": "NVIDIA GeForce RTX 5090", "memory_mib": 32607.0, "uuid": "GPU-bbbb"},
    ]


def test_parse_devices_skips_rows_it_cannot_read() -> None:
    text = "not a smi row\n0, garbled\n2, NVIDIA GeForce RTX 5090, 32607\n"
    assert resources.parse_devices(text) == [
        {"index": 2, "name": "NVIDIA GeForce RTX 5090", "memory_mib": 32607.0},
    ]
    assert resources.parse_devices("") == []


def test_detect_devices_tolerates_a_missing_binary() -> None:
    assert resources.detect_devices(["definitely-not-a-real-binary"]) == []


def test_leases_are_keyed_by_the_physical_card(lease_dir) -> None:
    assert resources.lease_dir() == lease_dir
    assert resources.lease_path(CARD0) == lease_dir / "gpu-GPU-aaaa.lock"
    assert resources.lease_path(3) == lease_dir / "gpu-index-3.lock"
    # The same physical card seen under another index shares the lease.
    assert resources.lease_path({**CARD0, "index": 5}) == resources.lease_path(CARD0)


def test_a_second_lease_on_the_same_card_is_refused() -> None:
    first = resources.try_lease(CARD0, job="j1")
    assert first is not None
    try:
        assert first.held
        assert resources.try_lease(CARD0) is None
        assert resources.holder_pid(CARD0) == os.getpid()
        assert resources.holder(CARD0)["job"] == "j1"
        assert [item["index"] for item in resources.available([CARD0, CARD1])] == [1]
    finally:
        first.release()
    assert [item["index"] for item in resources.available([CARD0, CARD1])] == [0, 1]


def test_a_lease_excludes_another_process_on_the_host() -> None:
    """Two work directories share one lease directory, so a card is exclusive host-wide."""

    holder = resources.try_lease(CARD0)
    assert holder is not None
    try:
        probe = (
            "import sys; from flagmega.optimize import resources; "
            f"sys.exit(0 if resources.try_lease({CARD0!r}) is None else 3)"
        )
        completed = subprocess.run([sys.executable, "-c", probe], env=os.environ.copy(), check=False)
        assert completed.returncode == 0
    finally:
        holder.release()


def test_wait_lease_reports_the_busy_card() -> None:
    holder = resources.try_lease(CARD1)
    assert holder is not None
    try:
        with pytest.raises(resources.ResourceError, match="GPU 1 is busy"):
            resources.wait_lease(CARD1, timeout=0.05)
    finally:
        holder.release()


def test_acquire_waits_for_a_requested_card() -> None:
    lease = resources.acquire(3, timeout=1.0)
    try:
        assert lease.held
        with pytest.raises(resources.ResourceError, match="GPU 3 is busy"):
            resources.acquire(3)
    finally:
        lease.release()


def test_a_taken_card_is_released_on_exit() -> None:
    with resources.acquire(2) as lease:
        assert lease.held
        assert resources.available([2]) == []
    assert lease.held is False
    assert resources.available([2]) == [{"index": 2, "name": ""}]


def test_pick_prefers_the_lowest_free_matching_card() -> None:
    taken = resources.try_lease(CARD0)
    assert taken is not None
    try:
        assert [item["index"] for item in resources.pick([CARD0, CARD1])] == [1]
    finally:
        taken.release()
    assert [item["index"] for item in resources.pick([CARD1, CARD0])] == [0]


def test_pick_honours_the_task_device_model() -> None:
    picked = resources.pick([H800, CARD1], model="RTX 5090")
    assert [item["uuid"] for item in picked] == ["GPU-bbbb"]
    with pytest.raises(resources.ResourceError, match="matches the task device"):
        resources.pick([H800], model="RTX 5090")


def test_pick_acquires_the_requested_count_or_refuses() -> None:
    assert [item["index"] for item in resources.pick([CARD0, CARD1], count=2)] == [0, 1]
    with pytest.raises(resources.ResourceError, match="needs 3 GPU"):
        resources.pick([CARD0, CARD1], count=3)

    taken = resources.try_lease(CARD1)
    assert taken is not None
    try:
        with pytest.raises(resources.ResourceError, match="only 1 of 2"):
            resources.pick([CARD0, CARD1], count=2)
    finally:
        taken.release()


def test_pick_without_devices_explains_itself(monkeypatch) -> None:
    monkeypatch.setattr(resources, "detect_devices", lambda *args, **kwargs: [])
    with pytest.raises(resources.ResourceError, match="no GPU detected"):
        resources.pick()
