# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Lazy access to the runtime composition root."""

from collections.abc import Callable

_load_runtime_host: Callable | None = None


def register_runtime_host_loader(loader: Callable) -> None:
    global _load_runtime_host
    _load_runtime_host = loader


def load_runtime_host():
    if _load_runtime_host is None:
        raise RuntimeError("No default FlagMega runtime host has been registered.")
    return _load_runtime_host()
