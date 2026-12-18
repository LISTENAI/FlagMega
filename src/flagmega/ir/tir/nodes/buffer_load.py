# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import TensorType
from flagmega.ir.tir.nodes.base import TIRCost, TIRValue, tir_node
from flagmega.ir.tir.nodes.buffer import Buffer
from flagmega.ir.types.dim_expr import Dimension, dim


@tir_node("buffer_load")
@dataclass(frozen=True)
class BufferLoad(TIRValue):
    buffer: Buffer
    indices: tuple[Dimension, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "indices", tuple(dim(value).simplify() for value in self.indices))
        if len(self.indices) != self.buffer.rank:
            raise IRSchemaError("TIR BufferLoad index rank must equal its Buffer rank.")

    @property
    def type(self) -> TensorType:
        return TensorType(self.buffer.elem_type, ())

    @property
    def local_cost(self) -> TIRCost:
        return TIRCost(bytes_read=self.buffer.elem_type.itemsize)


__all__ = ["BufferLoad"]
