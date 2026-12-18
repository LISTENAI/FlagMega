# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Persistent state object for decode-time KDA layers.

KDA state is deliberately kept as a first-class object, like GDN state and
paged attention state.  The compiler ABI may expose one pair of tensors per
layer, but callers should not have to manage those individual buffers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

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

    def clone(self) -> KdaState:
        return KdaState(self.convolution.clone(), self.recurrent.clone(), self.config)

    def _index(self, layer_id: object) -> int:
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
        expected_convolution = (len(self.config.layer_ids), *self.config.convolution_shape)
        expected_recurrent = (len(self.config.layer_ids), *self.config.recurrent_shape)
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


def create_kda_state(
    config: KdaStateConfig,
    *,
    device: str = "cpu",
) -> KdaState:
    torch = _torch()
    return KdaState(
        torch.zeros(
            (len(config.layer_ids), *config.convolution_shape),
            dtype=_torch_dtype(torch, config.convolution_type.dtype),
            device=device,
        ),
        torch.zeros(
            (len(config.layer_ids), *config.recurrent_shape),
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
