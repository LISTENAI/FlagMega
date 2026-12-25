# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""nncase-compatible physical ABI for persistent Gated DeltaNet state."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from flagmega.abi.states.ragged import query_ranges, validate_slot_batch
from flagmega.abi.states.tensor_pack import pack_physical, unpack_physical
from flagmega.errors import EvaluationError
from flagmega.ir.schemas.states.gdn import GDN_UPDATES_REF as GDN_UPDATES_REF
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

    state_slots: Any = None
    query_start_loc: Any = None

    def bind_batch(self, *, state_slots, query_start_loc) -> GatedDeltaNetState:
        if not self.config.is_ragged:
            raise EvaluationError("Binding GDN batches requires a ragged state configuration.")
        state = replace(self, state_slots=state_slots, query_start_loc=query_start_loc)
        state.validate()
        return state

    def tensor_fields(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name, _ in self.config.ref_type.fields}

    def sequence_ranges(self, tokens):
        self.validate()
        ranges = query_ranges(self.query_start_loc, self.state_slots.numel(), tokens)
        return tuple(zip(self.state_slots.tolist(), ranges, strict=True))

    def slot_view(self, slot: int):
        if not self.config.is_ragged or type(slot) is not int or not 0 <= slot < self.config.max_state_slots:
            raise EvaluationError("GDN slot is outside the state pool.")
        config = replace(self.config, max_state_slots=None, max_num_seqs=None, num_seqs=None)
        return GatedDeltaNetState(self.convolution[:, slot], self.recurrent[:, slot], config)

    def clone(self) -> GatedDeltaNetState:
        return replace(self, **{name: tensor.clone() if tensor is not None else None
                                for name, tensor in self.tensor_fields().items()})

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

        if self.config.is_ragged:
            if (self.convolution.device != self.recurrent.device
                    or not self.convolution.is_contiguous() or not self.recurrent.is_contiguous()):
                raise EvaluationError("GDN state pools must be contiguous on the same device.")
            validate_slot_batch(self, self.convolution)

    def _validate_layer(self, layer_id: int) -> None:
        if self.config.is_ragged:
            raise EvaluationError("Access a ragged GDN layer through its state slot.")
        self.validate()
        if isinstance(layer_id, bool) or layer_id < 0 or layer_id >= self.config.num_layers:
            raise EvaluationError(f"GDN layer id {layer_id!r} is outside [0, {self.config.num_layers}).")

    def __flagmega_ref_slice__(self, index: int, length: int = 1):
        self.validate()
        if type(index) is not int or index < 0 or length <= 0 or index + length > self.config.num_layers:
            raise EvaluationError("GDN reference slice is outside the layer extent.")
        if any(layout[0] != GatedDeltaNetStateDimKind.NUM_LAYERS
               for layout in (self.config.convolution_layout, self.config.recurrent_layout)):
            raise EvaluationError("GDN reference slicing requires a leading layer axis.")
        return replace(self, convolution=self.convolution[index:index + length],
                       recurrent=self.recurrent[index:index + length], config=replace(self.config, num_layers=length))


@dataclass
class GatedDeltaNetUpdates:
    """Per-token recurrent updates which the state does not contain yet.

    ``recurrent`` is [layers, tokens, value heads, record]; a record holds the normalized key, the
    value, beta, the decay factor, 1 while the token is kept, and one unused float. A verify step
    applies the kept leading tokens to the state, then leaves its own tokens here, so rejecting a
    token only clears its flag.
    """

    recurrent: Any

    def pending(self, layer_id: int, key_dim: int) -> list:
        """(key, value, beta, decay) of every kept token of a layer, oldest first."""
        result = []
        for record in self.recurrent[layer_id]:
            if not bool(record[0, -2]):
                break
            result.append((record[:, :key_dim], record[:, key_dim:-4], record[:, -4], record[:, -3]))
        return result

    def store(self, layer_id: int, updates) -> None:
        torch = _torch()
        if len(updates) > self.recurrent.shape[1]:
            raise EvaluationError("GDN updates exceed their token capacity.")
        for token, (key, value, beta, decay) in enumerate(updates):
            gates = torch.stack((beta, decay, torch.ones_like(beta), torch.zeros_like(beta)), dim=-1)
            self.recurrent[layer_id, token].copy_(torch.cat((key, value, gates), dim=-1))
        self.keep(len(updates), slice(layer_id, layer_id + 1))

    def keep(self, tokens: int, layers=slice(None)) -> None:
        """Drop every token from ``tokens`` on."""
        if tokens < 0:
            raise EvaluationError(f"GDN updates keep count must be non-negative, got {tokens}.")
        if tokens < self.recurrent.shape[1]:
            self.recurrent[layers, tokens, :, -2] = 0

    def __flagmega_ref_slice__(self, index: int, length: int = 1):
        if index < 0 or length <= 0 or index + length > self.recurrent.shape[0]:
            raise EvaluationError("GDN updates slice is outside the layer extent.")
        return GatedDeltaNetUpdates(self.recurrent[index:index + length])


def advance_recurrent_state(state, key, value, beta, decay):
    """One token's update of a logical [value heads, key, value] state."""
    state = state * decay.reshape(-1, 1, 1)
    recalled = (state * key.unsqueeze(-1)).sum(dim=1)
    return state + key.unsqueeze(-1) * ((value - recalled) * beta.unsqueeze(-1)).unsqueeze(1)


def materialize_gdn_updates(recurrent, updates: GatedDeltaNetUpdates) -> None:
    """Apply the kept updates to packed [layers, value heads, value, key / lanes, lanes] storage."""
    key_dim = recurrent.shape[-2] * recurrent.shape[-1]
    for layer_id, packed in enumerate(recurrent):
        pending = updates.pending(layer_id, key_dim)
        if not pending:
            continue
        state = packed.flatten(-2).permute(0, 2, 1).contiguous()
        for update in pending:
            state = advance_recurrent_state(state, *update)
        packed.copy_(state.permute(0, 2, 1).reshape(packed.shape))
    updates.keep(0)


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
