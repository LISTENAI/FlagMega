# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind one declared shape-bucket specialization before target lowering.

FlagMega imports a bucketed input extent (today ``tokens``) as a symbolic
``DimVar`` carrying the declared ``[minimum, maximum]`` range.  nncase's
ShapeBucket compiles one static specialization per segment of such a range and
dispatches at runtime on the actual extent.  This pass is that specialization
step: it substitutes every symbolic dimension with the segment's upper bound,
so every later pass (vectorization, packing, AutoDistributed, Bufferize, TIR
selection and codegen) sees the fixed geometry it already requires.

The declaration lives in the imported module's metadata and mirrors
``nncase.ShapeBucketOptions``.  The selected specialization is recorded in
``shape_bucket_binding`` so a checkpoint or artifact states which bucket it
targets.  A module with no declaration and no symbolic dimension is returned
unchanged (the existing static import path).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from flagmega.errors import IRSchemaError
from flagmega.ir import (
    CallableType,
    DistributedType,
    IRModule,
    RefType,
    TensorType,
    TupleType,
    substitute_dim,
)
from flagmega.ir.schemas.shape_bucket import (
    BINDING_KEY,
    BINDING_SCHEMA,
    DECLARATION_KEY,
    DECLARATION_SCHEMA,
    ShapeBucketSegment,
    _segment_index,
    bucket_index_for,
    compute_segment_list,
    module_dimension_symbols,
    parse_shape_bucket,
    shape_bucket_bindings,
    shape_bucket_declaration,
    shape_bucket_segments,
)


def _bind_value_type(value_type, bindings: Mapping[str, int]):
    if isinstance(value_type, TensorType):
        shape = tuple(substitute_dim(dimension, bindings) for dimension in value_type.shape)
        return value_type if shape == value_type.shape else replace(value_type, shape=shape)
    if isinstance(value_type, DistributedType):
        tensor = _bind_value_type(value_type.tensor, bindings)
        return value_type if tensor is value_type.tensor else replace(value_type, tensor=tensor)
    if isinstance(value_type, TupleType):
        fields = tuple(_bind_value_type(value, bindings)
                       for value in value_type.fields)
        return value_type if fields == value_type.fields else replace(value_type, fields=fields)
    if isinstance(value_type, CallableType):
        return_type = _bind_value_type(value_type.return_type, bindings)
        parameters = tuple(_bind_value_type(value, bindings)
                           for value in value_type.parameters)
        if return_type == value_type.return_type and parameters == value_type.parameters:
            return value_type
        return replace(value_type, return_type=return_type, parameters=parameters)
    if isinstance(value_type, RefType):
        fields = tuple((name, _bind_value_type(value, bindings))
                       for name, value in value_type.fields)
        return value_type if fields == value_type.fields else replace(value_type, fields=fields)
    return value_type


def bind_shape_buckets(
    module: IRModule,
    *,
    segment: int | None = None,
) -> IRModule:
    """Substitute the selected bucket's values into every symbolic dimension.

    A module without a declaration and without symbolic dimensions is returned
    unchanged, so the static ``seq_len=1`` import path is byte-identical.  A
    module with symbolic dimensions but no declaration is an error: nothing
    declares which specialization to compile.
    """

    declaration = shape_bucket_declaration(module)
    if declaration is None:
        missing = module_dimension_symbols(module)
        if missing:
            raise IRSchemaError(
                "Symbolic dimensions "
                f"{list(missing)} have no shape-bucket declaration; add a "
                f"{DECLARATION_KEY!r} metadata entry before compilation.")
        return module
    if not declaration["enable"]:
        return module
    segments = shape_bucket_segments(declaration)
    index = _segment_index(declaration, segments, segment)
    selected = segments[index]
    bindings = dict(selected.bindings)

    missing = tuple(symbol for symbol in module_dimension_symbols(module) if symbol not in bindings)
    if missing:
        raise IRSchemaError(
            f"Shape-bucket declaration does not bind symbolic dimensions {list(missing)}; "
            f"add them to range_info or fix_var_map.")

    previous_binding = module.metadata.get(BINDING_KEY)
    if previous_binding is not None:
        previous_values = dict(previous_binding.get("bindings", {}))
        if not module_dimension_symbols(module):
            if previous_values == bindings:
                # Idempotent re-entry of the same specialization.
                return module
            raise IRSchemaError(
                "Module is already specialized to shape bucket "
                f"{previous_values} and its dimensions are fixed; it cannot be "
                f"re-specialized to {bindings}.")

    nodes = []
    changed = False
    for node in module.nodes:
        value_type = _bind_value_type(node.type, bindings)
        if value_type is node.type:
            nodes.append(node)
        else:
            attrs = node.attrs
            if node.op == "tensors.broadcast_to":
                tensor = value_type.tensor if isinstance(value_type, DistributedType) else value_type
                shape = tuple(extent.fixed_value if extent.is_fixed else extent for extent in tensor.shape)
                attrs = {**attrs, "shape": shape}
            nodes.append(replace(node, type=value_type, attrs=attrs))
            changed = True
    if changed:
        module = replace(module, nodes=tuple(nodes))

    previous = module.metadata.get(BINDING_KEY)
    binding = {
        "schema": BINDING_SCHEMA,
        "segment": index,
        "segments": [value.upper for value in segments],
        "range_info": {name: list(bounds) for name, bounds in declaration["range_info"].items()},
        "fix_var_map": dict(declaration["fix_var_map"]),
        "bindings": bindings,
        "tokens_per_call": bindings.get("tokens"),
    }
    metadata = {**dict(module.metadata), BINDING_KEY: binding}
    if bindings.get("tokens") is not None and "tokens_per_call" in metadata:
        # The imported model uses the conventional token-count key; an
        # artifact must never claim the unbound range after specialization.
        metadata["tokens_per_call"] = bindings["tokens"]
    if previous == binding and metadata.get("tokens_per_call") == module.metadata.get("tokens_per_call"):
        return module
    return replace(module, metadata=metadata)


__all__ = [
    "BINDING_KEY",
    "BINDING_SCHEMA",
    "DECLARATION_KEY",
    "DECLARATION_SCHEMA",
    "ShapeBucketSegment",
    "bind_shape_buckets",
    "bucket_index_for",
    "compute_segment_list",
    "module_dimension_symbols",
    "parse_shape_bucket",
    "shape_bucket_bindings",
    "shape_bucket_declaration",
    "shape_bucket_segments",
]
