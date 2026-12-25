# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical storage and arithmetic capabilities of block formats."""

from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class BlockFormatTrait:
    encoding: str
    superblock_k: int
    block_bytes: int
    min_word_alignment_bytes: int
    activation_quantization_modes: tuple[str, ...]
    supports_int8_dp4a: bool
    supports_tensor_core_mma: bool

    def row_bytes(self, logical_k: int, *, block_k: int | None = None) -> int:
        width = self.superblock_k if block_k is None else block_k
        if self.encoding == "FP8":
            size = width
        elif width == self.superblock_k:
            size = self.block_bytes
        else:
            raise ValueError(f"{self.encoding} requires blocks of {self.superblock_k} elements")
        if width <= 0 or logical_k <= 0 or logical_k % width:
            raise ValueError("Logical width must contain complete blocks")
        return logical_k // width * size

    def stage_bytes(self, tile_n: int, tile_k: int) -> int:
        if tile_n <= 0:
            raise ValueError("Tile rows must be positive")
        return tile_n * self.row_bytes(tile_k)

    def supports_shape(self, logical_n: int, logical_k: int) -> bool:
        return logical_n > 0 and logical_k > 0 and logical_k % self.superblock_k == 0


BLOCK_FORMAT_TRAITS = MappingProxyType({
    trait.encoding: trait for trait in (
        BlockFormatTrait("IQ4_XS", 256, 136, 8, ("none", "ggml_q8_1_fp32"), True, False),
        # Eight Q4_0 blocks regrouped as 8 FP16 scales and Q4_K-ordered codes.
        BlockFormatTrait("Q4_0X8", 256, 144, 16, ("none", "ggml_q8_1"), True, False),
        BlockFormatTrait("Q4_K", 256, 144, 16, ("none", "ggml_q8_1"), True, False),
        BlockFormatTrait("Q5_K", 256, 176, 16, ("none", "ggml_q8_1_ds4"), True, False),
        BlockFormatTrait("Q6_K", 256, 210, 2, ("none", "ggml_q8_1"), True, False),
        BlockFormatTrait("Q8_0", 32, 34, 2, ("none", "ggml_q8_1"), True, False),
        BlockFormatTrait("FP8", 128, 128, 16, ("none",), False, True),
        BlockFormatTrait("BF16", 1, 2, 2, ("none",), False, True),
        # The older routed packet ABI also supports this packed encoding.
        BlockFormatTrait("IQ3_S", 256, 110, 2, ("none", "ggml_q8_1"), True, False),
    )
})


def get_block_format_trait(encoding: str) -> BlockFormatTrait | None:
    return BLOCK_FORMAT_TRAITS.get(encoding)


def require_block_format_trait(encoding: str) -> BlockFormatTrait:
    trait = get_block_format_trait(encoding)
    if trait is None:
        raise ValueError(f"Unknown block format {encoding!r}")
    return trait


Q5_V4_SPLIT_GEOMETRIES = ((2, 4), (2, 8), (4, 8), (4, 16), (1, 8), (1, 16), (2, 16))


def iq4_schedule_supports_k(parameters, k):
    schedule = parameters.get("iq4_schedule")
    if not schedule:
        return 0 < k <= 4096 and k % 256 == 0 and (not parameters.get("iq4_xs_dp4a_v2") or k == 4096)
    tile, warps = (parameters[name] for name in ("dp4a_tile_n", "dp4a_warps"))
    split_k = max(1, warps // tile)
    if schedule == "fp32_simt":
        return (k == 256 and tile >= 2 * warps) or (512 <= k <= 8192 and k % (512 * split_k) == 0)
    if k < 256 or k % 256 or (split_k > 1 and k % (512 * split_k)):
        return False
    if schedule == "coalesced128":
        return k == 2048 and split_k == 1
    if schedule in ("pipelined_cs", "pipelined_nc"):
        return k == 256 or k % 512 == 0
    return schedule == "v3"


def q5_v4_geometry_supports_k(parameters, k):
    tile, warps = (parameters[name] for name in ("dp4a_tile_n", "dp4a_warps"))
    pairs = k // 512
    # Unsplit row tiles use a compact power-of-two shared allocation.
    return k > 0 and k % (512 * max(1, warps // tile)) == 0 and (
        pairs & (pairs - 1) == 0 or (tile, warps) in Q5_V4_SPLIT_GEOMETRIES
    )
