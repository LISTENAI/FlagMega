# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepare and compare a small FP32 ListenAI simulator workload."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from flagmega import ir as fm


def prepare(work_dir: Path) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    value_type = fm.tensor_type("float32", (16,))
    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    lhs = builder.var("lhs", value_type, id="lhs")
    rhs = builder.var("rhs", value_type, id="rhs")
    result = builder.call("math.add", (lhs, rhs), value_type, id="sum")
    builder.function("main", (lhs, rhs), (result,))
    fm.emit_module(builder.build(entry="main"), work_dir / "smoke.py")

    lhs_value = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32)
    rhs_value = torch.linspace(0.5, 2.0, 16, dtype=torch.float32)
    torch.save(lhs_value, work_dir / "lhs.pt")
    torch.save(rhs_value, work_dir / "rhs.pt")
    torch.save(lhs_value + rhs_value, work_dir / "expected.pt")


def check(work_dir: Path) -> None:
    actual = torch.load(work_dir / "output.pt", map_location="cpu", weights_only=True)
    expected = torch.load(work_dir / "expected.pt", map_location="cpu", weights_only=True)
    if isinstance(actual, tuple):
        if len(actual) != 1:
            raise RuntimeError("Expected the artifact runner to return one output tensor.")
        actual = actual[0]
    if not isinstance(actual, torch.Tensor):
        raise RuntimeError("Expected the artifact runner to return one output tensor.")
    torch.testing.assert_close(actual.reshape_as(expected), expected, rtol=0.0, atol=0.0)
    print("ListenAI simulator FP32 add matches the reference exactly")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check"))
    parser.add_argument("work_dir", type=Path)
    args = parser.parse_args()
    (prepare if args.action == "prepare" else check)(args.work_dir)


if __name__ == "__main__":
    main()
