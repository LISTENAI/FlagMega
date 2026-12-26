# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepare and compare small FP32 ListenAI simulator workloads.

Two workloads are available:

``add``
    A 16-element vector add. Exercises the compile, artifact-verification, and
    simulator execution path with an empty runtime pool list.
``layer_norm``
    A ``[2, 16]`` LayerNorm with mean subtraction. Compiling it allocates a
    typed workspace pool, so the emitted artifact carries a non-empty
    ``source_root_views`` table and running it exercises the typed
    source-root materialization path on the simulator.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from flagmega import ir as fm


def _prepare_add(builder: fm.IRBuilder, work_dir: Path) -> None:
    value_type = fm.tensor_type("float32", (16,))
    lhs = builder.var("lhs", value_type, id="lhs")
    rhs = builder.var("rhs", value_type, id="rhs")
    result = builder.call("math.add", (lhs, rhs), value_type, id="sum")
    builder.function("main", (lhs, rhs), (result,))

    lhs_value = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32)
    rhs_value = torch.linspace(0.5, 2.0, 16, dtype=torch.float32)
    torch.save(lhs_value, work_dir / "lhs.pt")
    torch.save(rhs_value, work_dir / "rhs.pt")
    torch.save(lhs_value + rhs_value, work_dir / "expected.pt")


def _layer_norm_module() -> fm.Module:
    """Build the LayerNorm checkpoint through the canonical static F API."""

    class _LayerNorm(fm.Module):

        def __init__(self):
            super().__init__(dialect="nn", stage="imported", entry="main")

        def forward(self):
            value = self.input("value", fm.tensor_type("float32", [2, 16]))
            scale = self.input("scale", fm.tensor_type("float32", [16]))
            bias = self.input("bias", fm.tensor_type("float32", [16]))
            output = fm.F.nn.layer_norm(
                value, scale, bias, axis=-1, epsilon=1e-5, use_mean=True, name="output",
            )
            self.function("main", (value, scale, bias), (output,))

    return _LayerNorm().build()


def _prepare_layer_norm(work_dir: Path) -> None:
    generator = torch.Generator().manual_seed(0)
    value_tensor = torch.randn((2, 16), dtype=torch.float32, generator=generator)
    scale_tensor = torch.randn((16,), dtype=torch.float32, generator=generator)
    bias_tensor = torch.randn((16,), dtype=torch.float32, generator=generator)
    torch.save(value_tensor, work_dir / "value.pt")
    torch.save(scale_tensor, work_dir / "scale.pt")
    torch.save(bias_tensor, work_dir / "bias.pt")
    torch.save(
        torch.nn.functional.layer_norm(value_tensor, (16,), scale_tensor, bias_tensor, 1e-5),
        work_dir / "expected.pt",
    )


_WORKLOADS = {
    "add": (_prepare_add, "FP32 add"),
    "layer_norm": (_prepare_layer_norm, "FP32 layer_norm"),
}




def prepare(work_dir: Path, workload: str) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    if workload == "layer_norm":
        module = _layer_norm_module()
        _prepare_layer_norm(work_dir)
    else:
        builder = fm.IRBuilder(dialect="high_level", stage="imported")
        _prepare_add(builder, work_dir)
        module = builder.build(entry="main")
    fm.emit_module(module, work_dir / "smoke.py")


def _load_single_output(work_dir: Path) -> tuple[torch.Tensor, torch.Tensor]:
    actual = torch.load(work_dir / "output.pt", map_location="cpu", weights_only=True)
    expected = torch.load(work_dir / "expected.pt", map_location="cpu", weights_only=True)
    if isinstance(actual, tuple):
        if len(actual) != 1:
            raise RuntimeError("Expected the artifact runner to return one output tensor.")
        actual = actual[0]
    if not isinstance(actual, torch.Tensor):
        raise RuntimeError("Expected the artifact runner to return one output tensor.")
    return actual, expected


def check(work_dir: Path, workload: str, *, tolerance: float = 0.0) -> None:
    _, label = _WORKLOADS[workload]
    actual, expected = _load_single_output(work_dir)
    # Check shape before values so a reshaped output cannot pass through a reshape.
    if tuple(actual.shape) != tuple(expected.shape):
        raise AssertionError(
            f"ListenAI simulator {label} output shape {tuple(actual.shape)} "
            f"does not match the reference shape {tuple(expected.shape)}."
        )
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    if tolerance == 0.0:
        print(f"ListenAI simulator {label} matches the reference exactly")
    else:
        print(f"ListenAI simulator {label} matches the reference within {tolerance}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check"))
    parser.add_argument("work_dir", type=Path)
    parser.add_argument("--workload", choices=tuple(_WORKLOADS), default="add")
    parser.add_argument(
        "--tolerance", type=float, default=0.0,
        help="Absolute/relative tolerance for check; 0 keeps the bit-exact comparison.",
    )
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.work_dir, args.workload)
    else:
        check(args.work_dir, args.workload, tolerance=args.tolerance)


if __name__ == "__main__":
    main()
