# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Platform-owned function-pool convention for Triton entry code.

The convention is derived from the template target's ``platform`` and, where a
platform needs it, ``architecture``. These tests pin that resolution, the
two-key invariant on ``codegen_template_target``, and the fact that the generic
ABI path never eagerly imports a vendor package.
"""

from __future__ import annotations

import os
import subprocess
import sys
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

from flagmega.abi.package.conventions import pool_function_arguments_for_module
from flagmega.abi.platforms import pool_function_arguments_for_platform


def _module(*, template_target=None):
    metadata = {}
    if template_target is not None:
        metadata["codegen_template_target"] = template_target
    return SimpleNamespace(metadata=metadata)


def test_platform_decides_the_convention():
    assert pool_function_arguments_for_module(
        _module(template_target={"platform": "listenai"})) is False
    assert pool_function_arguments_for_module(
        _module(template_target={"platform": "ascend"})) is False
    assert pool_function_arguments_for_module(
        _module(template_target={"platform": "ascend", "architecture": "c220"})) is False
    assert pool_function_arguments_for_module(
        _module(template_target={"platform": "ascend", "architecture": "future-chip"})) is True
    assert pool_function_arguments_for_module(
        _module(template_target={"platform": "nvidia"})) is True


def test_platform_packages_declare_the_non_default_convention():
    assert pool_function_arguments_for_platform("listenai") is False
    assert pool_function_arguments_for_platform("ascend") is False
    assert pool_function_arguments_for_platform("ascend", "c220") is False
    assert pool_function_arguments_for_platform("ascend", "future-chip") is True
    assert pool_function_arguments_for_platform("nvidia") is True


@pytest.mark.parametrize("architecture", [None, "", 0, False, [], object()])
def test_a_missing_architecture_keeps_the_platform_default(architecture):
    """Absent architecture data is not evidence that pooling works.

    An architecture policy that only knows 'c220' must not read a missing or
    empty value as a different, pooling-capable chip: that would silently flip
    Ascend back to the pooled ABI for any checkpoint whose metadata lost the
    key.
    """
    assert pool_function_arguments_for_platform("ascend", architecture) is False
    module = _module(template_target={"platform": "ascend", "architecture": architecture})
    assert pool_function_arguments_for_module(module) is False


def test_unknown_or_missing_target_keeps_the_pooled_default():
    assert pool_function_arguments_for_module(_module()) is True
    assert pool_function_arguments_for_module(_module(template_target={"platform": "unknown"})) is True


def test_a_stale_metadata_key_cannot_override_the_platform():
    """Per-model metadata is not a source of truth for a platform ABI fact.

    Lowering never writes this key, so honouring one would let a hand-edited or
    long-dead checkpoint silently contradict the platform it was built for.
    """
    module = _module(
        template_target={
            "platform": "listenai",
            "architecture": "nebula",
            "pool_function_arguments": True,
        },
    )
    assert pool_function_arguments_for_module(module) is False


@pytest.mark.parametrize("target_name", ["listenai-nebula", "ascend-910", "nvidia-sm90", "amd-gfx1201"])
def test_template_metadata_never_serializes_the_convention(target_name):
    """The convention is a platform fact and stays out of per-model metadata.

    Serializing it would fold a platform-level fact into IR content identity: the
    same kernel compiled for the same platform would hash differently after a
    convention fix, and every new model on that platform would restate it.
    """
    from flagmega.codegen.triton.lowering import codegen_template_target_metadata
    from flagmega.targets import get_target

    target = get_target(target_name)
    metadata = codegen_template_target_metadata(target)
    assert set(metadata) == {"platform", "architecture"}
    # Readers resolve the convention from the platform and architecture.
    resolved = pool_function_arguments_for_module(
        _module(template_target=dict(metadata)))
    assert resolved is pool_function_arguments_for_platform(
        target.codegen_platform, target.codegen_architecture,
    )


def test_a_model_declaring_the_convention_no_longer_affects_metadata():
    """A per-model override must not leak into shared, hashed IR metadata."""
    from flagmega.codegen.triton.lowering import codegen_template_target_metadata

    declared = SimpleNamespace(
        codegen_platform="future_vendor",
        codegen_architecture="future_chip",
        pool_function_arguments=False,
    )
    assert set(codegen_template_target_metadata(declared)) == {"platform", "architecture"}


def test_no_target_or_shared_base_restates_the_platform_convention():
    """No target class may carry a private copy of a platform-level fact.

    The check walks the whole MRO, not just the class's own ``__dict__``: parking
    the flag on a shared base such as ``FttTarget`` would reintroduce a
    per-model restatement for every target at once while the own-dict check
    still reported nothing.
    """
    from flagmega.targets import get_target, target_names

    offenders = [
        name for name in target_names()
        if any("pool_function_arguments" in vars(base) for base in type(get_target(name)).__mro__)
    ]
    assert offenders == [], offenders


def test_every_shipped_platform_resolves_without_a_metadata_key():
    """No shipped platform depends on a convention key that lowering never writes.

    Asserted as a set over the registry rather than a count, so adding a target
    does not fail the test for no behavioural reason.
    """
    from flagmega.targets import get_target, target_names

    resolved = {
        get_target(name).codegen_platform: pool_function_arguments_for_module(
            _module(template_target={
                "platform": get_target(name).codegen_platform,
                "architecture": get_target(name).codegen_architecture,
            })
        )
        for name in target_names()
    }
    per_buffer = {platform for platform, value in resolved.items() if value is False}
    assert per_buffer == {"ascend", "listenai"}, resolved


def test_non_default_platforms_declare_the_constant():
    """A platform with a non-pooled convention must say so in its own package."""
    pools = {"ascend", "listenai", "nvidia"}
    for platform in pools:
        module = f"flagmega.abi.platforms.{platform}"
        assert find_spec(module) is not None, platform
        declared = getattr(__import__(module, fromlist=["x"]), "POOL_FUNCTION_ARGUMENTS", None)
        if platform == "nvidia":
            assert declared is None, "nvidia is pooled and must not declare the constant"
        else:
            assert declared is False, f"{platform} must export POOL_FUNCTION_ARGUMENTS = False"


def test_generic_abi_imports_keep_vendor_platforms_lazy():
    script = """
import importlib
import sys

importlib.import_module(sys.argv[1])
assert not any(name.startswith("flagmega.abi.platforms.") for name in sys.modules)
"""
    for module in (
        "flagmega.runtime.programs.kernel_programs",
        "flagmega.artifacts.reader",
        "flagmega.abi.package.package_descriptor",
    ):
        result = subprocess.run(
            [sys.executable, "-c", script, module],
            capture_output=True,
            text=True,
            env=os.environ.copy(),
        )
        assert result.returncode == 0, result.stdout + result.stderr


def test_descriptor_schema_and_shape_remain_v1():
    from flagmega.abi.package.package_descriptor import (
        EXECUTION_PACKAGE_ABI_SCHEMA,
        ExecutionPackageDescriptor,
    )

    assert EXECUTION_PACKAGE_ABI_SCHEMA == "flagmega.execution-package-abi/v1"
    assert "pool_function_arguments" not in ExecutionPackageDescriptor.__dataclass_fields__
