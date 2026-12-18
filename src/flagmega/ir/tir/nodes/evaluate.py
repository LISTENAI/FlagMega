# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

from flagmega.ir.tir.nodes.base import TIRStmt, TIRValue, tir_node


@tir_node("evaluate")
@dataclass(frozen=True)
class Evaluate(TIRStmt):
    value: TIRValue


__all__ = ["Evaluate"]
