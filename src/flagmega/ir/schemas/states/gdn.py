# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""nncase-compatible physical ABI for persistent Gated DeltaNet state."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import RefType, TensorType, tensor_type
from flagmega.ir.schemas.states.ragged import batch_axis, field_shape, slot_metadata
from flagmega.ir.schemas.states.speculative_verify import GDN_TRACE_LAYOUT, split_verify_trace
from flagmega.ir.types import DType, VectorType
from flagmega.ir.types.dim_expr import Dimension

GDN_STATE_REF_KIND = "qwen3_5_gated_delta_net_state"
GDN_UPDATES_REF = "gated_delta_net_updates"


class GatedDeltaNetStateKind(str, Enum):
    CONVOLUTION = "convolution"
    RECURRENT = "recurrent"


class GatedDeltaNetStateDimKind(str, Enum):
    NUM_LAYERS = "num_layers"
    CONV_CHANNELS = "conv_channels"
    CONV_HISTORY = "conv_history"
    NUM_VALUE_HEADS = "num_value_heads"
    KEY_HEAD_DIM = "key_head_dim"
    VALUE_HEAD_DIM = "value_head_dim"


GDN_ACTIVATION_DTYPES = frozenset({DType.BFLOAT16, DType.FLOAT16, DType.FLOAT32})


@dataclass(frozen=True)
class GatedDeltaNetStateConfig:
    """Logical layout and trailing-lane storage contract copied from nncase."""

    num_layers: int
    num_key_heads: int
    num_value_heads: int
    key_head_dim: int
    value_head_dim: int
    conv_kernel_size: int
    hidden_size: int
    activation_dtype: DType = DType.BFLOAT16
    activation_lanes: tuple[int, ...] = (8,)
    convolution_layout: tuple[GatedDeltaNetStateDimKind, ...] = (
        GatedDeltaNetStateDimKind.NUM_LAYERS,
        GatedDeltaNetStateDimKind.CONV_CHANNELS,
        GatedDeltaNetStateDimKind.CONV_HISTORY,
    )
    convolution_vectorized_axes: tuple[GatedDeltaNetStateDimKind, ...] = (
        GatedDeltaNetStateDimKind.CONV_CHANNELS,
    )
    convolution_lanes: tuple[int, ...] = (8,)
    recurrent_layout: tuple[GatedDeltaNetStateDimKind, ...] = (
        GatedDeltaNetStateDimKind.NUM_LAYERS,
        GatedDeltaNetStateDimKind.NUM_VALUE_HEADS,
        GatedDeltaNetStateDimKind.VALUE_HEAD_DIM,
        GatedDeltaNetStateDimKind.KEY_HEAD_DIM,
    )
    recurrent_vectorized_axes: tuple[GatedDeltaNetStateDimKind, ...] = (
        GatedDeltaNetStateDimKind.KEY_HEAD_DIM,
    )
    recurrent_lanes: tuple[int, ...] = (4,)

    max_state_slots: int | None = None
    max_num_seqs: int | None = None
    num_seqs: Dimension | None = None

    @property
    def is_ragged(self) -> bool:
        return self.max_state_slots is not None

    def __post_init__(self) -> None:
        integer_fields = (
            self.num_layers,
            self.num_key_heads,
            self.num_value_heads,
            self.key_head_dim,
            self.value_head_dim,
            self.conv_kernel_size,
            self.hidden_size,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in integer_fields):
            raise IRSchemaError("GDN state dimensions must be positive integers.")
        if self.conv_kernel_size < 2:
            raise IRSchemaError("GDN convolution kernel size must be at least two.")
        if self.num_value_heads % self.num_key_heads:
            raise IRSchemaError("GDN value heads must be divisible by key heads.")
        object.__setattr__(self, "activation_dtype", DType(self.activation_dtype))
        if self.activation_dtype not in GDN_ACTIVATION_DTYPES:
            raise IRSchemaError("GDN convolution state requires BF16, FP16 or FP32 activations.")
        self._validate_layout(
            GatedDeltaNetStateKind.CONVOLUTION,
            self.convolution_layout,
            (
                GatedDeltaNetStateDimKind.NUM_LAYERS,
                GatedDeltaNetStateDimKind.CONV_CHANNELS,
                GatedDeltaNetStateDimKind.CONV_HISTORY,
            ),
            self.convolution_vectorized_axes,
            self.convolution_lanes,
        )
        self._validate_layout(
            GatedDeltaNetStateKind.RECURRENT,
            self.recurrent_layout,
            (
                GatedDeltaNetStateDimKind.NUM_LAYERS,
                GatedDeltaNetStateDimKind.NUM_VALUE_HEADS,
                GatedDeltaNetStateDimKind.KEY_HEAD_DIM,
                GatedDeltaNetStateDimKind.VALUE_HEAD_DIM,
            ),
            self.recurrent_vectorized_axes,
            self.recurrent_lanes,
        )
        if not self.activation_lanes or any(lane <= 1 for lane in self.activation_lanes):
            raise IRSchemaError("GDN activation lanes must be greater than one.")
        if self.hidden_size % _product(self.activation_lanes):
            raise IRSchemaError("GDN hidden size is not divisible by activation lanes.")

        if self.is_ragged:
            seqs = batch_axis("num_seqs", self.max_num_seqs, self.num_seqs)
            if type(self.max_state_slots) is not int or self.max_state_slots < seqs.maximum:
                raise IRSchemaError("GDN slot pool must accommodate the maximum active sequence count.")
            for name in ("convolution_layout", "recurrent_layout", "convolution_vectorized_axes",
                         "recurrent_vectorized_axes"):
                if getattr(self, name) != getattr(type(self), name):
                    raise IRSchemaError("Ragged GDN requires the canonical packed state layout.")
            if len(self.convolution_lanes) != 1 or len(self.recurrent_lanes) != 1:
                raise IRSchemaError("Ragged GDN requires one vector axis per pool.")
            object.__setattr__(self, "num_seqs", seqs)
        elif self.max_num_seqs is not None or self.num_seqs is not None:
            raise IRSchemaError("Ragged GDN requires a state slot pool.")

    @property
    def conv_dim(self) -> int:
        return (2 * self.num_key_heads * self.key_head_dim) + self.num_value_heads * self.value_head_dim

    def dimension(self, axis: GatedDeltaNetStateDimKind) -> int:
        return {
            GatedDeltaNetStateDimKind.NUM_LAYERS: self.num_layers,
            GatedDeltaNetStateDimKind.CONV_CHANNELS: self.conv_dim,
            GatedDeltaNetStateDimKind.CONV_HISTORY: self.conv_kernel_size - 1,
            GatedDeltaNetStateDimKind.NUM_VALUE_HEADS: self.num_value_heads,
            GatedDeltaNetStateDimKind.KEY_HEAD_DIM: self.key_head_dim,
            GatedDeltaNetStateDimKind.VALUE_HEAD_DIM: self.value_head_dim,
        }[axis]

    def logical_tensor_type(self, kind: GatedDeltaNetStateKind) -> TensorType:
        layout, vectorized_axes, lanes = self._parts(kind)
        shape = [self.dimension(axis) for axis in layout]
        for axis, lane in zip(vectorized_axes, lanes, strict=True):
            shape[layout.index(axis)] //= lane
        dtype = self.activation_dtype if kind == GatedDeltaNetStateKind.CONVOLUTION else DType.FLOAT32
        if self.is_ragged:
            shape.insert(1, self.max_state_slots)
        return tensor_type(VectorType(dtype, lanes), shape)

    def storage_shape(self, kind: GatedDeltaNetStateKind) -> tuple[int, ...]:
        value_type = self.logical_tensor_type(kind)
        assert isinstance(value_type.dtype, VectorType)
        return (
            *(dimension.fixed_value for dimension in value_type.shape),
            *value_type.dtype.lanes,
        )

    @property
    def ref_type(self) -> RefType:
        return RefType(
            GDN_STATE_REF_KIND,
            (
                ("convolution", self.logical_tensor_type(GatedDeltaNetStateKind.CONVOLUTION)),
                ("recurrent", self.logical_tensor_type(GatedDeltaNetStateKind.RECURRENT)),
                *(slot_metadata(self.num_seqs) if self.is_ragged else ()),
            ),
            (("hidden_size", (self.hidden_size,)), ("activation_lanes", self.activation_lanes))
            if self.is_ragged else (),
        )

    def updates_type(self, capacity: int) -> RefType:
        """The updates a verify step leaves for the next one."""
        record = self.key_head_dim + self.value_head_dim + 4
        return RefType(GDN_UPDATES_REF, (
            ("recurrent", tensor_type("float32", (self.num_layers, capacity, self.num_value_heads, record))),))

    def _parts(self, kind: GatedDeltaNetStateKind):
        if kind == GatedDeltaNetStateKind.CONVOLUTION:
            return self.convolution_layout, self.convolution_vectorized_axes, self.convolution_lanes
        if kind == GatedDeltaNetStateKind.RECURRENT:
            return self.recurrent_layout, self.recurrent_vectorized_axes, self.recurrent_lanes
        raise ValueError(f"Unknown GDN state kind {kind!r}.")

    def _validate_layout(self, kind, layout, required, vectorized_axes, lanes) -> None:
        if len(layout) != len(required) or set(layout) != set(required):
            raise IRSchemaError(f"GDN {kind.value} layout must contain each semantic axis exactly once.")
        if len(vectorized_axes) != len(lanes) or len(set(vectorized_axes)) != len(vectorized_axes):
            raise IRSchemaError(f"GDN {kind.value} vectorized axes and lanes are inconsistent.")
        if any(axis not in layout for axis in vectorized_axes):
            raise IRSchemaError(f"GDN {kind.value} vectorized axis is not present in its layout.")
        if not lanes or any(isinstance(lane, bool) or lane <= 1 for lane in lanes):
            raise IRSchemaError(f"GDN {kind.value} packed lanes must be greater than one.")
        for axis, lane in zip(vectorized_axes, lanes, strict=True):
            if self.dimension(axis) % lane:
                raise IRSchemaError(
                    f"GDN {kind.value} axis {axis.value} extent {self.dimension(axis)} is not divisible by {lane}.")


def gdn_state_config(config) -> GatedDeltaNetStateConfig:
    return GatedDeltaNetStateConfig(
        num_layers=int(config.num_hidden_layers),
        num_key_heads=int(config.num_key_heads),
        num_value_heads=int(config.num_value_heads),
        key_head_dim=int(config.key_head_dim),
        value_head_dim=int(config.value_head_dim),
        conv_kernel_size=int(config.conv_kernel_size),
        hidden_size=int(config.hidden_size),
    )


def _product(values) -> int:
    result = 1
    for value in values:
        result *= value
    return result


def is_ragged_gdn_type(value_type) -> bool:
    return (isinstance(value_type, RefType) and value_type.name == GDN_STATE_REF_KIND
            and "state_slots" in dict(value_type.fields))


def is_singleton_ragged_gdn(value_type, token_dimension: Dimension) -> bool:
    return (is_ragged_gdn_type(value_type) and token_dimension.value == 1
            and dict(value_type.fields)["state_slots"].shape[0].value == 1)


def gdn_state_config_from_type(value_type, *, hidden_size: int | None = None) -> GatedDeltaNetStateConfig:
    if not isinstance(value_type, RefType) or value_type.name != GDN_STATE_REF_KIND:
        raise IRSchemaError("Expected a configured GDN state reference.")
    fields = dict(value_type.fields)
    convolution, recurrent = fields.get("convolution"), fields.get("recurrent")
    ragged = is_ragged_gdn_type(value_type)
    if any(not isinstance(field, TensorType) or not isinstance(field.dtype, VectorType)
           or any(not axis.is_fixed for axis in field.shape) for field in (convolution, recurrent)):
        raise IRSchemaError("GDN state requires static packed convolution and recurrent pools.")
    if convolution.rank != 3 + ragged or recurrent.rank != 4 + ragged:
        raise IRSchemaError("GDN state pools have incompatible ranks.")
    layers = convolution.shape[0].fixed_value
    value_type, _ = split_verify_trace(value_type, GDN_TRACE_LAYOUT, sliced=layers == 1)
    conv_channels, history = (axis.fixed_value for axis in convolution.shape[-2:])
    heads, value_dim, key_dim = (axis.fixed_value for axis in recurrent.shape[-3:])
    channels = conv_channels * _product(convolution.dtype.lanes)
    key_dim *= _product(recurrent.dtype.lanes)
    remainder = channels - heads * value_dim
    if key_dim <= 0 or remainder <= 0 or remainder % (2 * key_dim):
        raise IRSchemaError("GDN state cannot recover an integral key head count.")
    options = {}
    if ragged:
        seqs, = field_shape(fields, "state_slots", DType.INT32, 1)
        parameters = dict(value_type.parameters)
        hidden, = parameters.get("hidden_size", (None,))
        hidden_size = hidden
        options = dict(
            max_state_slots=convolution.shape[1].fixed_value, max_num_seqs=seqs.maximum, num_seqs=seqs,
            activation_lanes=parameters.get("activation_lanes", ()),
        )
    config = GatedDeltaNetStateConfig(layers, remainder // (2 * key_dim), heads, key_dim, value_dim,
                                      history + 1, hidden_size,
                                      activation_dtype=convolution.dtype.elem_type,
                                      convolution_lanes=convolution.dtype.lanes,
                                      recurrent_lanes=recurrent.dtype.lanes, **options)
    if config.ref_type != value_type:
        raise IRSchemaError("GDN state reference fields do not match its encoded configuration.")
    return config
