# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Torch backing for the persistent PLE convolution history state."""

from __future__ import annotations

from dataclasses import dataclass, replace

from flagmega.errors import EvaluationError
from flagmega.ir.schemas.states.ple import PleStateConfig as PleStateConfig


@dataclass
class PleState:
    """Torch backing for the PLE history state."""

    history: object
    config: PleStateConfig

    def clone(self) -> PleState:
        return PleState(self.history.clone(), self.config)

    def history_layer(self, layer_id: int = 0):
        self._validate_layer(layer_id)
        return self.history[layer_id]

    def update_history_layer(self, value, layer_id: int = 0) -> None:
        self._validate_layer(layer_id)
        expected = (self.config.history, self.config.channels)
        if tuple(value.shape) != expected:
            raise EvaluationError(f"Logical PLE history layer must have shape {expected}.")
        self.history[layer_id].copy_(value)

    def validate(self) -> None:
        torch = _torch()
        expected = (self.config.num_layers, self.config.history, self.config.channels)
        if tuple(self.history.shape) != expected or self.history.dtype != torch.float32:
            raise EvaluationError(
                f"PLE history state must be F32{expected}, got "
                f"{self.history.dtype}{tuple(self.history.shape)}.")

    def _validate_layer(self, layer_id: int) -> None:
        self.validate()
        if isinstance(layer_id, bool) or layer_id < 0 or layer_id >= self.config.num_layers:
            raise EvaluationError(f"PLE layer id {layer_id!r} is outside [0, {self.config.num_layers}).")

    def __flagmega_ref_slice__(self, index: int, length: int = 1):
        self._validate_layer(index)
        if length <= 0 or index + length > self.config.num_layers:
            raise EvaluationError("PLE reference slice is outside the layer extent.")
        return PleState(self.history[index:index + length], replace(self.config, num_layers=length))


def create_ple_state(config: PleStateConfig, *, device: str = "cpu"):
    torch = _torch()
    return PleState(
        torch.zeros((config.num_layers, config.history, config.channels), dtype=torch.float32, device=device),
        config)


def _torch():
    try:
        import torch
    except ImportError as error:
        raise EvaluationError("PLE state creation requires PyTorch.") from error
    return torch


__all__ = ["PleState", "PleStateConfig", "create_ple_state"]