# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

from flagmega.errors import IRSchemaError
from flagmega.ir.tir.nodes.base import TIRStmt, TIRValue, tir_node
from flagmega.ir.tir.nodes.scalar_var import ScalarVar
from flagmega.ir.tir.nodes.sequential import Sequential


@tir_node("let")
@dataclass(frozen=True)
class Let(TIRStmt):
    var: ScalarVar
    value: TIRValue
    body: Sequential

    def __post_init__(self) -> None:
        if self.var.type != self.value.type:
            raise IRSchemaError("TIR Let variable and value types must match.")


__all__ = ["Let"]
