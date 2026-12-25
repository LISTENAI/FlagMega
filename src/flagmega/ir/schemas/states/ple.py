# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Persistent PLE (per-layer-embedding) convolution history state."""

from __future__ import annotations

from dataclasses import dataclass

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import RefType, TensorType, tensor_type
from flagmega.ir.types import DType

PLE_STATE_REF_KIND = "qwen4_ple_state"


@dataclass(frozen=True)
class PleStateConfig:
    """One F32 history plane per PLE layer: (layers, history, channels).

    ``history`` holds ``(conv_kernel - 1) * dilation`` rows of the normalized
    PLE values that the dilated depthwise convolution taps; the kernel taps
    read rows ``k * dilation`` and the state shifts by one row per token.
    """

    num_layers: int
    channels: int
    history: int

    def __post_init__(self) -> None:
        for name, value in (("num_layers", self.num_layers), ("channels", self.channels),
                            ("history", self.history)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise IRSchemaError(f"PLE state {name} must be a positive integer.")

    @property
    def ref_type(self) -> RefType:
        return RefType(PLE_STATE_REF_KIND, (("history", self.history_type()),))

    def history_type(self) -> TensorType:
        return tensor_type(DType.FLOAT32, (self.num_layers, self.history, self.channels))


__all__ = ["PLE_STATE_REF_KIND", "PleStateConfig"]