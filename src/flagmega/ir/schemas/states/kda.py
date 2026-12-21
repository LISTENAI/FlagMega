# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Persistent state object for decode-time KDA layers.

KDA state is deliberately kept as a first-class object, like GDN state and
paged attention state.  The compiler ABI may expose one pair of tensors per
layer, but callers should not have to manage those individual buffers.
"""

from __future__ import annotations

from dataclasses import dataclass

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DistributedType, RefType, TensorType, tensor_type
from flagmega.ir.schemas.states.ragged import batch_axis, field_shape, slot_metadata
from flagmega.ir.types import DType, VectorType
from flagmega.ir.types.dim_expr import Dimension


@dataclass(frozen=True)
class KdaStateConfig:
    """Physical tensor contract for a collection of homogeneous KDA layers."""

    layer_ids: tuple[object, ...]
    convolution_type: TensorType
    recurrent_type: TensorType
    # Physical tensors alone cannot distinguish two equal-sized head shards.
    # Keep their logical ownership and, after device loading, their chip.
    logical_types: tuple[TensorType | DistributedType, TensorType | DistributedType] | None = None
    chip_index: int | None = None

    max_state_slots: int | None = None
    max_num_seqs: int | None = None
    num_seqs: Dimension | None = None

    def __post_init__(self) -> None:
        if not self.layer_ids or len(set(self.layer_ids)) != len(self.layer_ids):
            raise IRSchemaError("KDA state requires a non-empty set of unique layer ids.")
        for name, value in (("convolution", self.convolution_type), ("recurrent", self.recurrent_type)):
            if not isinstance(value, TensorType) or isinstance(value.dtype, VectorType):
                raise IRSchemaError(f"KDA {name} state must be an ordinary tensor type.")
            if any(not dimension.is_fixed or dimension.fixed_value <= 0 for dimension in value.shape):
                raise IRSchemaError(f"KDA {name} state must have a fixed positive shape.")
        if self.logical_types is not None:
            if not isinstance(self.logical_types, tuple) or len(self.logical_types) != 2:
                raise IRSchemaError("KDA state logical_types must contain convolution and recurrent tensor types.")
            for logical, physical in zip(self.logical_types, (self.convolution_type, self.recurrent_type), strict=True):
                tensor = logical.tensor if isinstance(logical, DistributedType) else logical
                if not isinstance(tensor, TensorType) or tensor.dtype != physical.dtype:
                    raise IRSchemaError("KDA logical and physical state dtypes must match.")
                if isinstance(logical, DistributedType) and (
                    logical.partial is not None or logical.exclusive is not None
                ):
                    raise IRSchemaError("KDA persistent state must be materialized and non-exclusive.")
        if self.chip_index is not None:
            if self.logical_types is None or type(self.chip_index) is not int or self.chip_index < 0:
                raise IRSchemaError("KDA state chip_index requires explicit ownership and a non-negative integer.")
            placements = {value.placement for value in self.logical_types if isinstance(value, DistributedType)}
            if len(placements) != 1:
                raise IRSchemaError("KDA chip ownership requires one shared placement.")
            placement, = placements
            chips = placement.physical_level_size("c") * placement.physical_level_size("d")
            if self.chip_index >= chips:
                raise IRSchemaError("KDA state chip_index is outside its placement.")

        if self.is_ragged:
            seqs = batch_axis("num_seqs", self.max_num_seqs, self.num_seqs)
            if type(self.max_state_slots) is not int or self.max_state_slots < seqs.maximum:
                raise IRSchemaError("KDA slot pool must accommodate the maximum active sequence count.")
            if any(type(layer) is not int or layer < 0 for layer in self.layer_ids):
                raise IRSchemaError("Ragged KDA requires non-negative integer layer ids.")
            object.__setattr__(self, "num_seqs", seqs)
        elif self.max_num_seqs is not None or self.num_seqs is not None:
            raise IRSchemaError("Ragged KDA requires a state slot pool.")

    @property
    def is_ragged(self):
        return self.max_state_slots is not None

    @property
    def pool_prefix(self):
        return (len(self.layer_ids), *((self.max_state_slots,) if self.is_ragged else ()))

    @property
    def ref_type(self):
        fields = tuple(
            (name, tensor_type(value.dtype, (*self.pool_prefix, *value.shape), layout=value.layout))
            for name, value in (("convolution", self.convolution_type), ("recurrent", self.recurrent_type))
        )
        if self.is_ragged:
            fields += slot_metadata(self.num_seqs)
        parameters = [("layer_ids", self.layer_ids)]
        if self.logical_types is not None:
            parameters.extend(zip(("logical_convolution", "logical_recurrent"), self.logical_types, strict=True))
        if self.chip_index is not None:
            parameters.append(("chip_index", (self.chip_index,)))
        return RefType("kda_state", fields, tuple(parameters))

    @property
    def convolution_shape(self) -> tuple[int, ...]:
        return tuple(dimension.fixed_value for dimension in self.convolution_type.shape)

    @property
    def recurrent_shape(self) -> tuple[int, ...]:
        return tuple(dimension.fixed_value for dimension in self.recurrent_type.shape)


def kda_state_config_from_type(value_type) -> KdaStateConfig:
    if not isinstance(value_type, RefType) or value_type.name != "kda_state":
        raise IRSchemaError("Expected a configured KDA state reference.")
    fields = dict(value_type.fields)
    parameters = dict(value_type.parameters)
    ids = parameters.get("layer_ids", ())
    logical_types = None
    if "logical_convolution" in parameters or "logical_recurrent" in parameters:
        logical_types = (parameters.get("logical_convolution"), parameters.get("logical_recurrent"))
    chip_index, = parameters.get("chip_index", (None,))
    ragged = "state_slots" in fields
    prefix = 2 if ragged else 1
    values = tuple(fields.get(name) for name in ("convolution", "recurrent"))
    if any(not isinstance(value, TensorType) or value.rank <= prefix or
           any(not axis.is_fixed for axis in value.shape[:prefix]) for value in values):
        raise IRSchemaError("KDA state requires static layer and slot axes.")
    options = {}
    if ragged:
        seqs, = field_shape(fields, "state_slots", DType.INT32, 1)
        options = dict(max_state_slots=values[0].shape[1].fixed_value, max_num_seqs=seqs.maximum, num_seqs=seqs)
    convolution, recurrent = (
        tensor_type(value.dtype, value.shape[prefix:], layout=value.layout) for value in values
    )
    config = KdaStateConfig(ids, convolution, recurrent, logical_types=logical_types, chip_index=chip_index, **options)
    if config.ref_type != value_type:
        raise IRSchemaError("KDA state reference fields do not match its encoded configuration.")
    return config
