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


@pytest.mark.parametrize("vendor", [None, "ascend"])
def test_ascend_discovers_and_leases_individual_dies(monkeypatch, vendor) -> None:
    def smi(command, **kwargs):
        if command[0] == "nvidia-smi":
            return subprocess.CompletedProcess(command, 0, stdout="")
        assert command[0] == "npu-smi"
        if command[1:] == ["info", "-m"]:
            output = """NPU ID  Chip ID  Chip Logic ID  Chip Phy-ID  Chip Name
0  0  4  6  Ascend910
0  1  5  7  Ascend910
0  2  -  -  Mcu
1  0  9  8  Ascend910
1  1  10  9  Ascend910
"""
        else:
            _, _, _, query, _, card, _, chip = command
            assert chip in {"0", "1"}
            vdie = f"EA612A64 0060D0F1 45752353 9CD00485 144301E{card}"
            output = (
                f"NPU Name : 9382\nChip Name : Ascend910\nVDie ID : {vdie}\n"
                if query == "board" else "DDR Capacity(MB): 0\nHBM Capacity(MB): 65536\n"
            )
        return subprocess.CompletedProcess(command, 0, stdout=output)

    monkeypatch.setattr(resources.subprocess, "run", smi)
    devices = resources.detect_devices(vendor=vendor)
    assert [device["index"] for device in devices] == [4, 5, 9, 10]
    assert all(
        (device["name"], device["memory_mib"], device["vendor"])
        == ("Ascend910_9382", 65536.0, "ascend")
        for device in devices
    )
    assert len({device["uuid"] for device in devices}) == 4
    assert "ea612a640060d0f1457523539cd00485144301e0" in devices[0]["uuid"].lower()
    with resources.acquire(devices[0]) as first, resources.acquire(devices[1]) as second:
        assert first.path != second.path
        assert first.device["vendor"] == "ascend"
        assert resources.try_lease(devices[0]) is None
    assert resources.is_free(devices[0])


@pytest.mark.parametrize("identity", [
    None, "", "NA", "EA612A64", "EA612A64 0060D0F1 45752353 9CD00485 144301E",
    "EA612A6 40060D0F1 45752353 9CD00485 144301E0",
    "00000000 00000000 00000000 00000000 00000000", "not-hex",
])
def test_ascend_omits_a_die_without_a_valid_board_identity(monkeypatch, identity) -> None:
    board_missing = False

    def smi(command, **kwargs):
        if command[1:] == ["info", "-m"]:
            output = "0 0 4 6 Ascend910\n0 1 5 7 Ascend910\n"
        elif command[3] == "board":
            if command[-1] == "0" and board_missing:
                if identity is None:
                    return subprocess.CompletedProcess(command, 1, stdout="")
                output = f"Chip Name: Ascend910\nVDie ID: {identity}\n"
            else:
                output = f"VDie ID: EA612A64 0060D0F1 45752353 9CD00485 144301E{command[-1]}\n"
        else:
            output = "HBM Capacity(MB): 65536\n"
        return subprocess.CompletedProcess(command, 0, stdout=output)

    monkeypatch.setattr(resources.subprocess, "run", smi)
    working, sibling = resources.detect_devices(vendor="ascend")
    with resources.acquire(working) as held:
        board_missing = True
        assert resources.detect_devices(vendor="ascend") == [sibling]
        board_missing = False
        recovered, _ = resources.detect_devices(vendor="ascend")
        assert resources.lease_path(recovered) == held.path
        assert resources.try_lease(recovered) is None


def test_ascend_omits_a_die_without_a_physical_id(monkeypatch) -> None:
    monkeypatch.setattr(
        resources, "_query",
        lambda command: "0 0 4 - Ascend910\n" if command[2] == "-m" else "VDie ID: EA612A64\n",
    )
    assert resources.detect_devices(vendor="ascend") == []
