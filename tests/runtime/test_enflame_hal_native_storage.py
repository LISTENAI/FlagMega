# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native 64-bit storage enforcement for the Enflame GCU400 runtime."""

import pytest

from flagmega.errors import RuntimeContractError
from flagmega.runtime.core.device_backend import (
    gcu_native_64bit_storage_disabled,
    require_gcu_native_64bit_storage,
)
from flagmega.runtime.hal.enflame.hal import EnflameDeviceHal

_TARGET = "enflame-gcu400"
_ENV = "TORCH_GCU_ENABLE_INT64_AND_UINT64"


@pytest.mark.parametrize("value", ["0", "false", "", "00", "off"])
def test_enflame_runtime_rejects_narrowed_int64_storage(monkeypatch, value):
    monkeypatch.setenv(_ENV, value)
    assert gcu_native_64bit_storage_disabled()
    manifest = {
        "target": _TARGET,
        "metadata": {"buffer_plan": {"buffers": [{"storage": "state", "dtype": "int64"}]}},
    }
    with pytest.raises(RuntimeContractError, match=_ENV):
        EnflameDeviceHal().validate_artifact_storage(manifest, _TARGET)
    with pytest.raises(RuntimeContractError, match=_ENV):
        require_gcu_native_64bit_storage()


def test_enflame_runtime_rejects_narrowing_for_any_artifact(monkeypatch):
    # torch-layer CPU->GCU int64 copies truncate in narrowing mode even when
    # the artifact ABI itself only mentions narrower dtypes.
    monkeypatch.setenv(_ENV, "0")
    manifest = {
        "target": _TARGET,
        "metadata": {"buffer_plan": {"buffers": [{"storage": "state", "dtype": "bfloat16"}]}},
    }
    with pytest.raises(RuntimeContractError, match=_ENV):
        EnflameDeviceHal().validate_artifact_storage(manifest, _TARGET)


@pytest.mark.parametrize("value", [None, "1", "true", "2"])
def test_enflame_runtime_accepts_native_64bit_storage(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(_ENV, raising=False)
    else:
        monkeypatch.setenv(_ENV, value)
    assert not gcu_native_64bit_storage_disabled()
    EnflameDeviceHal().validate_artifact_storage({"target": _TARGET}, _TARGET)
    require_gcu_native_64bit_storage()
