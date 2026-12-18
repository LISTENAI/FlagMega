# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation services used by core IR."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from flagmega.ir.core.model import Node

OpEvalFn = Callable[["Node", Sequence[Any], Any], Any]


class EvaluateProvider(Protocol):
    @property
    def op_names(self) -> frozenset[str]: ...

    def evaluate(self, node: Node, arguments: Sequence[Any], context: Any) -> Any: ...


class EvaluateDispatcher(Protocol):
    def evaluate_op(self, op_name: str, node: Node, arguments: Sequence[Any], context: Any) -> Any: ...
    def evaluate_fusion(self, fusion: Any, value: Any, context: Any, input_type: Any = None) -> Any: ...
    def evaluate_fused_op(self, definition: type, node: Node, arguments: Sequence[Any], context: Any) -> Any: ...
    def supports_op(self, op_name: str) -> bool: ...
