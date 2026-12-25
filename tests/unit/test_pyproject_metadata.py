# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression checks for pyproject.toml Python version and platform dependency markers."""

from pathlib import Path

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_project() -> dict:
    return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def test_requires_python_allows_python_310_through_314_and_rejects_39():
    spec = SpecifierSet(_load_project()["requires-python"])
    assert "3.9.19" not in spec
    for version in ("3.10.0", "3.11.9", "3.12.10", "3.13.3", "3.14.4"):
        assert version in spec, f"expected Python {version} to satisfy {spec}"


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"platform_system": "Linux", "platform_machine": "x86_64", "python_version": "3.12"}, True),
        ({"platform_system": "Linux", "platform_machine": "aarch64", "python_version": "3.12"}, True),
        ({"platform_system": "Darwin", "platform_machine": "arm64", "python_version": "3.12"}, True),
        ({"platform_system": "Windows", "platform_machine": "AMD64", "python_version": "3.12"}, True),
        ({"platform_system": "Windows", "platform_machine": "ARM64", "python_version": "3.12"}, False),
        ({"platform_system": "Linux", "platform_machine": "riscv64", "python_version": "3.12"}, False),
        ({"platform_system": "Linux", "platform_machine": "riscv64", "python_version": "3.14"}, False),
        ({"platform_system": "Linux", "platform_machine": "x86_64", "python_version": "3.13"}, False),
        ({"platform_system": "Linux", "platform_machine": "x86_64", "python_version": "3.14"}, False),
    ],
)
def test_ortools_marker_skips_platforms_without_prebuilt_wheels(env, expected):
    deps = [Requirement(dep) for dep in _load_project()["dependencies"]]
    ortools_reqs = [req for req in deps if req.name == "ortools"]
    assert len(ortools_reqs) == 1
    req = ortools_reqs[0]
    assert req.marker is not None
    assert req.marker.evaluate(env) is expected
