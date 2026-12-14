# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Assertions for device data movement in generated TTGIR."""

from flagmega.analyze.ttgir import parse_convert_layouts


def assert_no_layout_changes(ttgir: str) -> None:
    operations = parse_convert_layouts(ttgir)
    assert len(operations) == ttgir.count("ttg.convert_layout ")
    # FlagTree can retain a same-layout operation carrying TLE encoding metadata.
    changes = [op for op in operations if op.in_layout != op.out_layout]
    assert not changes, changes
