#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Generate the public type stubs for FlagMega's registered operators."""

from __future__ import annotations

import argparse
from pathlib import Path

from flagmega.lint.op_stubs import expected_stubs

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true", help="write the generated stubs")
    action.add_argument("--check", action="store_true", help="check the committed stub contents")
    args = parser.parse_args()
    stale = []
    for relative, expected in expected_stubs():
        path = ROOT / relative
        if args.write:
            path.write_bytes(expected)
        elif not path.exists() or path.read_bytes() != expected:
            stale.append(path.relative_to(ROOT))
    if stale:
        for path in stale:
            print(f"{path} is out of date. Run python scripts/generate_op_stubs.py --write.")
    return int(bool(stale))


if __name__ == "__main__":
    raise SystemExit(main())
