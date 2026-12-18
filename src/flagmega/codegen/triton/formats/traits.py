# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Block format traits for Triton kernels."""

from flagmega.ir.formats.block_formats import (
    BLOCK_FORMAT_TRAITS,
    BlockFormatTrait,
    get_block_format_trait,
    require_block_format_trait,
)

__all__ = [
    "BLOCK_FORMAT_TRAITS",
    "BlockFormatTrait",
    "get_block_format_trait",
    "require_block_format_trait",
]
