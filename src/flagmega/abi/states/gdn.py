# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""nncase-compatible physical ABI for persistent Gated DeltaNet state."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from flagmega.abi.states.tensor_pack import pack_physical, unpack_physical
from flagmega.errors import EvaluationError
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig as GatedDeltaNetStateConfig
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateDimKind as GatedDeltaNetStateDimKind
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateKind as GatedDeltaNetStateKind
from flagmega.ir.schemas.states.gdn import _product as _product
from flagmega.ir.schemas.states.gdn import gdn_state_config as gdn_state_config


@dataclass
class GatedDeltaNetState:
    """Physical torch backing; vector lanes are explicit trailing dimensions."""

    convolution: Any
    recurrent: Any
    config: GatedDeltaNetStateConfig

    def clone(self) -> GatedDeltaNetState:
        return GatedDeltaNetState(self.convolution.clone(), self.recurrent.clone(), self.config)

    def convolution_layer(self, layer_id: int = 0):
        self._validate_layer(layer_id)
        return unpack_physical(
            self.convolution[layer_id],
            outer_rank=2,
            lanes=self.config.convolution_lanes,
            axes=(0,),
        )

    def update_convolution_layer(self, value, layer_id: int = 0) -> None:
        self._validate_layer(layer_id)
        expected = (self.config.conv_dim, self.config.conv_kernel_size - 1)
        if tuple(value.shape) != expected:
            raise EvaluationError(f"Logical GDN convolution layer must have shape {expected}.")
        packed = pack_physical(
            value,
            outer_rank=2,
            lanes=self.config.convolution_lanes,
            axes=(0,),
        )
        self.convolution[layer_id].copy_(packed)

    def recurrent_layer(self, layer_id: int = 0):
        self._validate_layer(layer_id)
        value_key = unpack_physical(
            self.recurrent[layer_id],
            outer_rank=3,
            lanes=self.config.recurrent_lanes,
            axes=(2,),
        )
        return value_key.permute(0, 2, 1).contiguous()

    def update_recurrent_layer(self, value, layer_id: int = 0) -> None:
        self._validate_layer(layer_id)
        expected = (self.config.num_value_heads, self.config.key_head_dim, self.config.value_head_dim)
        if tuple(value.shape) != expected:
            raise EvaluationError(f"Logical GDN recurrent layer must have shape {expected}.")
        value_key = value.permute(0, 2, 1).contiguous()
        packed = pack_physical(
            value_key,
            outer_rank=3,
            lanes=self.config.recurrent_lanes,
            axes=(2,),
        )
        self.recurrent[layer_id].copy_(packed)

    def validate(self) -> None:
        torch = _torch()
        expected_convolution = self.config.storage_shape(GatedDeltaNetStateKind.CONVOLUTION)
        expected_recurrent = self.config.storage_shape(GatedDeltaNetStateKind.RECURRENT)
        expected_dtype = getattr(torch, self.config.activation_dtype.value)
        if tuple(self.convolution.shape) != expected_convolution or self.convolution.dtype != expected_dtype:
            raise EvaluationError(
                f"Packed GDN convolution state must be {expected_dtype}{expected_convolution}, got "
                f"{self.convolution.dtype}{tuple(self.convolution.shape)}.")
        if tuple(self.recurrent.shape) != expected_recurrent or self.recurrent.dtype != torch.float32:
            raise EvaluationError(
                f"Packed GDN recurrent state must be F32{expected_recurrent}, got "
                f"{self.recurrent.dtype}{tuple(self.recurrent.shape)}.")

    def _validate_layer(self, layer_id: int) -> None:
        self.validate()
        if isinstance(layer_id, bool) or layer_id < 0 or layer_id >= self.config.num_layers:
            raise EvaluationError(f"GDN layer id {layer_id!r} is outside [0, {self.config.num_layers}).")

    def __flagmega_ref_slice__(self, index: int, length: int = 1):
        self._validate_layer(index)
        if length <= 0 or index + length > self.config.num_layers:
            raise EvaluationError("GDN reference slice is outside the layer extent.")
        if any(layout[0] != GatedDeltaNetStateDimKind.NUM_LAYERS
               for layout in (self.config.convolution_layout, self.config.recurrent_layout)):
            raise EvaluationError("GDN reference slicing requires a leading layer axis.")
        return GatedDeltaNetState(self.convolution[index:index + length], self.recurrent[index:index + length],
                                  replace(self.config, num_layers=length))


def create_gdn_state(config, *, device: str = "cpu", activation_dtype=None) -> GatedDeltaNetState:
    torch = _torch()
    state_config = config if isinstance(config, GatedDeltaNetStateConfig) else gdn_state_config(config)
    activation_dtype = activation_dtype or getattr(torch, state_config.activation_dtype.value)
    if activation_dtype != getattr(torch, state_config.activation_dtype.value):
        raise EvaluationError("GDN convolution storage dtype must match its configuration.")
    convolution = torch.zeros(
        state_config.storage_shape(GatedDeltaNetStateKind.CONVOLUTION),
        dtype=activation_dtype,
        device=device,
    )
    recurrent = torch.zeros(
        state_config.storage_shape(GatedDeltaNetStateKind.RECURRENT),
        dtype=torch.float32,
        device=device,
    )
    return GatedDeltaNetState(convolution, recurrent, state_config)


def _torch():
    try:
        import torch
    except ImportError as error:
        raise EvaluationError("Gated DeltaNet state creation requires PyTorch.") from error
    return torch
