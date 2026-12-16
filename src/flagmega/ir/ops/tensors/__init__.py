# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tensor representation operations."""

from flagmega.ir.ops.tensors.bitcast import Bitcast
from flagmega.ir.ops.tensors.broadcast_to import BroadcastTo
from flagmega.ir.ops.tensors.cast import Cast
from flagmega.ir.ops.tensors.concat import Concat
from flagmega.ir.ops.tensors.encode_u8_as_f16 import EncodeU8AsF16
from flagmega.ir.ops.tensors.gather import Gather
from flagmega.ir.ops.tensors.pack import Pack
from flagmega.ir.ops.tensors.pad import Pad
from flagmega.ir.ops.tensors.permute import Permute
from flagmega.ir.ops.tensors.reshape import Reshape
from flagmega.ir.ops.tensors.slice import Slice
from flagmega.ir.ops.tensors.slice_to_shape import SliceToShape
from flagmega.ir.ops.tensors.top_k import TopK
from flagmega.ir.ops.tensors.unpack import Unpack

__all__ = [
    "Bitcast", "BroadcastTo", "Gather", "Slice", "TopK", "Cast", "Concat", "Pack", "Pad", "Permute", "Reshape",
    "SliceToShape", "Unpack", "EncodeU8AsF16"
]

from . import nvfp4_packing
