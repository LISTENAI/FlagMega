"""Orthogonal block-quantized matrix multiplication parameters."""

from dataclasses import dataclass, replace
from typing import Literal

from flagmega.codegen.triton.formats import BlockFormatTrait


@dataclass(frozen=True)
class BlockQuantMatmulFamily:
    format_trait: BlockFormatTrait
    arity: int
    q8_source: Literal["inline", "smem_coop", "hoisted_global"]
    transport: Literal["direct", "cp_async", "tma"]
    epilogue: Literal["identity", "silu_mul", "quadrant_gate"]
    tile_n: int
    num_warps: int
    default_maxnreg: int | None

    def build(self, implementation):
        """Attach family metadata while retaining its selected kernel ABI."""
        facts = dict(implementation.facts)
        facts["block_quant_matmul"] = {
            "encoding": self.format_trait.encoding, "arity": self.arity,
            "q8_source": self.q8_source, "transport": self.transport,
            "epilogue": self.epilogue, "tile_n": self.tile_n,
            "num_warps": self.num_warps,
        }
        if self.default_maxnreg is not None:
            facts["default_maxnreg"] = self.default_maxnreg
        return replace(implementation, facts=facts)


def block_quant_matmul_family(format_trait: BlockFormatTrait, arity: int,
                              q8_source: Literal["inline", "smem_coop", "hoisted_global"],
                              transport: Literal["direct", "cp_async", "tma"],
                              epilogue: Literal["identity", "silu_mul", "quadrant_gate"],
                              tile_n: int, num_warps: int,
                              default_maxnreg: int | None = None) -> BlockQuantMatmulFamily:
    if arity not in (1, 2) or tile_n <= 0 or num_warps not in (1, 2, 4, 8, 16, 32):
        raise ValueError("Invalid block matrix multiplication geometry")
    return BlockQuantMatmulFamily(format_trait, arity, q8_source, transport, epilogue,
                                  tile_n, num_warps, default_maxnreg)
