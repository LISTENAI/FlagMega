# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Persistent state object for decode-time KDA layers.

KDA state is deliberately kept as a first-class object, like GDN state and
paged attention state.  The compiler ABI may expose one pair of tensors per
layer, but callers should not have to manage those individual buffers.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from flagmega.abi.states.ragged import validate_slot_batch
from flagmega.errors import EvaluationError
from flagmega.ir.schemas.states.kda import KdaStateConfig as KdaStateConfig
from flagmega.ir.types import DType


@dataclass
class KdaState:
    """Stacked backing storage with layer-id based accessors.

    ``convolution`` and ``recurrent`` have a leading state-layer axis.  The
    layer ids need not be contiguous model layer numbers; this is important
    for models that interleave KDA and MLA blocks.
    """

    convolution: Any
    recurrent: Any
    config: KdaStateConfig

    state_slots: Any = None
    query_start_loc: Any = None

    def bind_batch(self, *, state_slots, query_start_loc) -> KdaState:
        if not self.config.is_ragged:
            raise EvaluationError("Binding KDA batches requires a ragged state configuration.")
        state = replace(self, state_slots=state_slots, query_start_loc=query_start_loc)
        state.validate()
        return state

    def tensor_fields(self):
        fields = {"convolution": self.convolution, "recurrent": self.recurrent}
        if self.config.is_ragged:
            fields.update(state_slots=self.state_slots, query_start_loc=self.query_start_loc)
        return fields

    def slot_view(self, slot: int) -> KdaState:
        if not self.config.is_ragged or type(slot) is not int or not 0 <= slot < self.config.max_state_slots:
            raise EvaluationError("KDA slot is outside the state pool.")
        config = replace(self.config, max_state_slots=None, max_num_seqs=None, num_seqs=None)
        return KdaState(self.convolution[:, slot], self.recurrent[:, slot], config)

    def clone(self) -> KdaState:
        return replace(self, **{name: tensor.clone() if tensor is not None else None
                                for name, tensor in self.tensor_fields().items()})

    def _index(self, layer_id: object) -> int:
        if self.config.is_ragged:
            raise EvaluationError("Access a ragged KDA layer through its state slot.")
        try:
            return self.config.layer_ids.index(layer_id)
        except ValueError as error:
            raise EvaluationError(f"KDA layer id {layer_id!r} is not in the state contract.") from error

    def convolution_layer(self, layer_id: object):
        self.validate()
        return self.convolution[self._index(layer_id)]

    def recurrent_layer(self, layer_id: object):
        self.validate()
        return self.recurrent[self._index(layer_id)]

    def update_convolution_layer(self, value, layer_id: object) -> None:
        self.validate()
        expected = self.config.convolution_shape
        if tuple(value.shape) != expected:
            raise EvaluationError(f"KDA convolution state must have shape {expected}.")
        self.convolution[self._index(layer_id)].copy_(value)

    def update_recurrent_layer(self, value, layer_id: object) -> None:
        self.validate()
        expected = self.config.recurrent_shape
        if tuple(value.shape) != expected:
            raise EvaluationError(f"KDA recurrent state must have shape {expected}.")
        self.recurrent[self._index(layer_id)].copy_(value)

    def validate(self) -> None:
        torch = _torch()
        expected_convolution = (*self.config.pool_prefix, *self.config.convolution_shape)
        expected_recurrent = (*self.config.pool_prefix, *self.config.recurrent_shape)
        if tuple(self.convolution.shape) != expected_convolution:
            raise EvaluationError(
                f"KDA convolution state must have shape {expected_convolution}, got {tuple(self.convolution.shape)}.")
        if tuple(self.recurrent.shape) != expected_recurrent:
            raise EvaluationError(
                f"KDA recurrent state must have shape {expected_recurrent}, got {tuple(self.recurrent.shape)}.")
        expected_dtypes = (
            ("convolution", self.convolution, _torch_dtype(torch, self.config.convolution_type.dtype)),
            ("recurrent", self.recurrent, _torch_dtype(torch, self.config.recurrent_type.dtype)),
        )
        for name, value, dtype in expected_dtypes:
            if value.dtype != dtype:
                raise EvaluationError(f"KDA {name} state must use dtype {dtype}, got {value.dtype}.")

        if self.config.is_ragged:
            if (self.convolution.device != self.recurrent.device
                    or not self.convolution.is_contiguous() or not self.recurrent.is_contiguous()):
                raise EvaluationError("KDA state pools must be contiguous on the same device.")
            validate_slot_batch(self, self.convolution)


def create_kda_state(
    config: KdaStateConfig,
    *,
    device: str = "cpu",
) -> KdaState:
    torch = _torch()
    return KdaState(
        torch.zeros(
            (*config.pool_prefix, *config.convolution_shape),
            dtype=_torch_dtype(torch, config.convolution_type.dtype),
            device=device,
        ),
        torch.zeros(
            (*config.pool_prefix, *config.recurrent_shape),
            dtype=_torch_dtype(torch, config.recurrent_type.dtype),
            device=device,
        ),
        config,
    )


def _torch_dtype(torch, dtype: DType):
    return {
        DType.BFLOAT16: torch.bfloat16,
        DType.FLOAT16: torch.float16,
        DType.FLOAT32: torch.float32,
    }.get(dtype) or (_raise_dtype(dtype))


def _raise_dtype(dtype):
    raise EvaluationError(f"KDA state dtype {dtype!r} is not supported by the runtime state object.")


def _torch():
    try:
        import torch
    except ImportError as error:
        raise EvaluationError("KDA state creation requires PyTorch.") from error
    return torch
