# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Registration interfaces for compiler extensions."""

from typing import Any, Protocol


class PipelinePassRegistryProtocol(Protocol):
    def add(self, name: str, stage: str) -> None: ...

    @property
    def passes(self) -> tuple[Any, ...]: ...


class StageRegistryProtocol(Protocol):
    def register(self, stage: Any) -> None: ...
    def get(self, name: str) -> Any: ...
    def names(self) -> tuple[str, ...]: ...
