# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Vendor integration checks for the ListenAI Nebula operator smoke harness.

The executable simulator run needs the ListenAI runtime, so these tests cover
the parts that do not: reference-tensor generation, the shape-and-value
comparison, and the workload definitions the vendor guide links to.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

_HARNESS = Path(__file__).parents[2] / "examples" / "listenai" / "simulator_smoke.py"


def _load_harness():
    """Load the checked-in example by path so collection does not depend on packaging."""
    spec = importlib.util.spec_from_file_location("listenai_simulator_smoke", _HARNESS)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


_HARNESS_MODULE = _load_harness()


@pytest.fixture(scope="module")
def harness():
    return _HARNESS_MODULE


def test_harness_defines_both_workloads(harness):
    assert set(harness._WORKLOADS) == {"add", "layer_norm"}


@pytest.mark.parametrize("workload", ["add", "layer_norm"])
def test_prepare_writes_a_verifiable_reference(harness, tmp_path, workload):
    harness.prepare(tmp_path, workload)
    assert (tmp_path / "smoke.py").is_file()
    expected = torch.load(tmp_path / "expected.pt", map_location="cpu", weights_only=True)
    assert isinstance(expected, torch.Tensor)


def test_add_reference_is_exact(harness, tmp_path):
    harness.prepare(tmp_path, "add")
    lhs = torch.load(tmp_path / "lhs.pt", map_location="cpu", weights_only=True)
    rhs = torch.load(tmp_path / "rhs.pt", map_location="cpu", weights_only=True)
    expected = torch.load(tmp_path / "expected.pt", map_location="cpu", weights_only=True)
    assert torch.equal(expected, lhs + rhs)


def test_layer_norm_reference_matches_torch(harness, tmp_path):
    harness.prepare(tmp_path, "layer_norm")
    value = torch.load(tmp_path / "value.pt", map_location="cpu", weights_only=True)
    scale = torch.load(tmp_path / "scale.pt", map_location="cpu", weights_only=True)
    bias = torch.load(tmp_path / "bias.pt", map_location="cpu", weights_only=True)
    expected = torch.load(tmp_path / "expected.pt", map_location="cpu", weights_only=True)
    reference = torch.nn.functional.layer_norm(value, (16,), scale, bias, 1e-5)
    torch.testing.assert_close(expected, reference, rtol=0.0, atol=0.0)


def test_check_accepts_a_matching_output(harness, tmp_path):
    harness.prepare(tmp_path, "layer_norm")
    expected = torch.load(tmp_path / "expected.pt", map_location="cpu", weights_only=True)
    torch.save(expected, tmp_path / "output.pt")
    harness.check(tmp_path, "layer_norm", tolerance=0.0)


def test_check_rejects_a_two_dimensional_shape_regression(harness, tmp_path):
    """A [16, 2] output with the same elements as the [2, 16] reference must fail.

    Only ``layer_norm`` has a rank-2 reference; the ``add`` workload is a rank-1
    vector, where a transposition cannot change the shape. The error has to be a
    shape mismatch, not a numerical one, which the message assertion checks.
    """
    harness.prepare(tmp_path, "layer_norm")
    expected = torch.load(tmp_path / "expected.pt", map_location="cpu", weights_only=True)
    assert expected.shape == (2, 16)
    transposed = expected.reshape(16, 2)
    assert transposed.shape == (16, 2)
    assert torch.equal(transposed.reshape(-1), expected.reshape(-1))
    torch.save(transposed, tmp_path / "output.pt")
    with pytest.raises(AssertionError, match="output shape"):
        harness.check(tmp_path, "layer_norm", tolerance=0.0)


def test_check_rejects_a_rank_one_length_change(harness, tmp_path):
    """The ``add`` workload must catch an output of a different length."""
    harness.prepare(tmp_path, "add")
    expected = torch.load(tmp_path / "expected.pt", map_location="cpu", weights_only=True)
    assert expected.shape == (16,)
    shorter = expected[:8].clone()
    torch.save(shorter, tmp_path / "output.pt")
    with pytest.raises(AssertionError, match="output shape"):
        harness.check(tmp_path, "add", tolerance=0.0)


def test_check_rejects_a_numerical_mismatch(harness, tmp_path):
    harness.prepare(tmp_path, "add")
    expected = torch.load(tmp_path / "expected.pt", map_location="cpu", weights_only=True)
    torch.save(expected + 1.0, tmp_path / "output.pt")
    with pytest.raises(AssertionError):
        harness.check(tmp_path, "add", tolerance=0.0)


def test_check_accepts_a_mismatch_inside_the_stated_tolerance(harness, tmp_path):
    harness.prepare(tmp_path, "layer_norm")
    expected = torch.load(tmp_path / "expected.pt", map_location="cpu", weights_only=True)
    torch.save(expected + 1e-7, tmp_path / "output.pt")
    harness.check(tmp_path, "layer_norm", tolerance=1e-5)


def _compile(work_dir: Path, target: str = "listenai-nebula") -> dict:
    """Compile through the documented CLI so the test exercises the real entry point."""
    subprocess.run(
        [sys.executable, "-m", "flagmega", "compile",
         "--input", str(work_dir / "smoke.py"), "--target", target,
         "--emit-executable", "--output", str(work_dir / "artifact")],
        check=True, capture_output=True, text=True,
    )
    subprocess.run(
        [sys.executable, "-m", "flagmega", "artifact", "verify",
         str(work_dir / "artifact"), "--json"],
        check=True, capture_output=True, text=True,
    )
    return json.loads((work_dir / "artifact" / "artifact.json").read_text())


@pytest.mark.full_model
def test_layer_norm_checkpoint_compiles_with_a_typed_workspace_root(tmp_path):
    """The checked-in checkpoint must carry a typed root, not just claim one."""
    harness = _HARNESS_MODULE
    harness.prepare(tmp_path, "layer_norm")
    manifest = _compile(tmp_path)
    views = manifest["codegen"].get("source_root_views")
    assert views, "layer_norm artifact must carry a typed source root"
    assert [view["storage"] for view in views] == ["workspace"]
    assert views[0]["dtype"] == "float32"
    # The convention is platform-derived and does not enter per-model metadata.
    metadata_target = manifest["metadata"]["codegen_template_target"]
    assert set(metadata_target) == {"platform", "architecture"}
    from flagmega.abi.platforms import pool_function_arguments_for_platform
    assert pool_function_arguments_for_platform(metadata_target["platform"]) is False


@pytest.mark.full_model
def test_add_checkpoint_compiles_without_typed_roots(tmp_path):
    harness = _HARNESS_MODULE
    harness.prepare(tmp_path, "add")
    manifest = _compile(tmp_path)
    assert not manifest["codegen"].get("source_root_views")
