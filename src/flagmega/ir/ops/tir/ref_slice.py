# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Non-owning leading-axis slices of a reference's tensor fields."""


from dataclasses import replace

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DType, TensorType, tensor_type
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    ParameterKind,
    attribute_parameter,
    input_parameter,
    op_definition,
)
from flagmega.ir.types.type_pattern import has_dtype, has_rank, is_ref, is_tensor


@op_definition("tir.ref_slice", namespace="tir", functional_name="ref_slice", display_name="T.RefSlice")
class RefSlice(OpDefinition):
    """Alias each field's [index:index+length] without reading field data.

    Runtime callers must satisfy 0 <= index <= extent-length. The field
    extents agree, so one bounded scalar defines every field's MemSpan.
    Nothing about a model, field names, or a state-update kernel is encoded.
    """
    value = input_parameter(is_ref(), parameter_kind=ParameterKind.ATTRIBUTE, memory_effect="none")
    index = input_parameter(is_tensor() & has_rank(0) & has_dtype(DType.INT32), parameter_kind=ParameterKind.ATTRIBUTE)
    length = attribute_parameter(default=1)
    passthrough_fields = attribute_parameter(default=())

    @classmethod
    def normalize_attrs(cls, attrs):
        attrs = super().normalize_attrs(attrs)
        length = attrs["length"]
        if isinstance(length, bool) or not isinstance(length, int) or length <= 0:
            raise IRSchemaError("RefSlice length must be a positive integer.")
        fields = tuple(attrs["passthrough_fields"])
        if any(not isinstance(name, str) or not name for name in fields) or len(set(fields)) != len(fields):
            raise IRSchemaError("RefSlice passthrough fields must be unique names.")
        return {**attrs, "passthrough_fields": fields}

    @classmethod
    def ir_attrs(cls, attrs):
        return {name: value for name, value in attrs.items() if name != "passthrough_fields" or value}

    @classmethod
    def infer_type(cls, inputs, attrs):
        source = cls.value.type_of(inputs)
        if not source.fields:
            raise IRSchemaError("RefSlice requires tensor fields, not an opaque reference.")
        length = attrs["length"]
        passthrough = set(attrs.get("passthrough_fields", ()))
        names = {name for name, _ in source.fields}
        if not passthrough < names:
            raise IRSchemaError("RefSlice requires a nonempty set of sliced fields and known passthrough fields.")
        extent = None
        fields = []
        for name, field in source.fields:
            if name in passthrough:
                fields.append((name, field))
                continue
            if not isinstance(field, TensorType) or field.rank == 0 or not field.shape[0].is_fixed:
                raise IRSchemaError("RefSlice fields require a static leading tensor extent.")
            size = field.shape[0].fixed_value
            if size < length or (extent is not None and size != extent):
                raise IRSchemaError("RefSlice fields require equal leading extents large enough for length.")
            extent = size
            fields.append((name, tensor_type(field.dtype, (length, *field.shape[1:]), layout=field.layout)))
        index = cls.index.read(inputs)
        if index.op in {"builtin.scalar_const", "tir.scalar_const"
                        } and not 0 <= index.attrs["value"] <= extent - length:
            raise IRSchemaError("RefSlice index is outside the reference extent.")
        return replace(source, fields=tuple(fields))

    @classmethod
    def cost(cls, node):
        return OpCost(flops=0, bytes_read=0, bytes_written=0, notes=("non-owning-reference-view", ))
