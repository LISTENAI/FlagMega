# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

from flagmega.errors import IRSchemaError
from flagmega.ir.tir.nodes.base import TIRNode, tir_node
from flagmega.ir.tir.nodes.buffer import Buffer
from flagmega.ir.tir.nodes.range import Range


@tir_node("buffer_region")
@dataclass(frozen=True)
class BufferRegion(TIRNode):
    buffer: Buffer
    region: tuple[Range, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "region", tuple(self.region))
        if len(self.region) != self.buffer.rank:
            raise IRSchemaError("TIR BufferRegion rank must equal its Buffer rank.")


__all__ = ["BufferRegion"]
