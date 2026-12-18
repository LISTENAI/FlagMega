# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shape-bucket declarations and readonly specialization metadata."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from flagmega.errors import IRSchemaError
from flagmega.ir import (
    CallableType,
    Dimension,
    DimVar,
    DistributedType,
    IRModule,
    RefType,
    TensorType,
    TupleType,
)

DECLARATION_SCHEMA: Final[str] = "flagmega.shape-bucket/v1"
BINDING_SCHEMA: Final[str] = "flagmega.shape-bucket-binding/v1"
DECLARATION_KEY = "shape_bucket"
BINDING_KEY = "shape_bucket_binding"


@dataclass(frozen=True)
class ShapeBucketSegment:
    """One compiled specialization of every ranged variable."""

    index: int
    lower: int
    upper: int
    bindings: Mapping[str, int]


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise IRSchemaError(f"Shape-bucket {name} must be a positive integer, got {value!r}.")
    return value


def compute_segment_list(segments_count: int, minimum: int, maximum: int) -> tuple[int, ...]:
    """Port nncase ``ShapeBucketHelper.ComputeSegmentList``.

    ``size = (max - min) // count`` and the first ``count - 1`` inclusive upper
    bounds are ``min + i * size``; the last bound is always ``max``.  Segment
    ``i`` therefore covers ``(bound[i - 1], bound[i]]`` and segment 0 also owns
    the declared minimum, which matches nncase's per-segment compilation.
    """

    count = _positive_int(segments_count, "segments_count")
    low = _positive_int(minimum, "range minimum")
    high = _positive_int(maximum, "range maximum")
    if high < low:
        raise IRSchemaError(
            f"Shape-bucket range minimum {low} exceeds its maximum {high}.")
    size = (high - low) // count
    return tuple([low + index * size for index in range(count - 1)] + [high])


def parse_shape_bucket(data: object) -> dict[str, object]:
    """Validate and canonicalize one ``shape_bucket`` declaration."""

    if not isinstance(data, Mapping):
        raise IRSchemaError("Shape-bucket declaration must be a mapping.")
    schema = data.get("schema", DECLARATION_SCHEMA)
    if schema != DECLARATION_SCHEMA:
        raise IRSchemaError(
            f"Unsupported shape-bucket schema {schema!r}; expected {DECLARATION_SCHEMA!r}.")
    enable = data.get("enable", True)
    if not isinstance(enable, bool):
        raise IRSchemaError("Shape-bucket enable must be boolean.")
    ranges = data.get("range_info", {})
    if not isinstance(ranges, Mapping):
        raise IRSchemaError("Shape-bucket range_info must be a mapping of variable names.")
    canonical_ranges: dict[str, tuple[int, int]] = {}
    for name, bounds in ranges.items():
        if not isinstance(name, str) or not name:
            raise IRSchemaError("Shape-bucket range_info keys must be non-empty variable names.")
        if (not isinstance(bounds, Sequence) or isinstance(bounds, (str, bytes))
                or len(bounds) != 2):
            raise IRSchemaError(
                f"Shape-bucket range for {name!r} must contain exactly two bounds.")
        low = _positive_int(bounds[0], "range minimum")
        high = _positive_int(bounds[1], "range maximum")
        if high < low:
            raise IRSchemaError(
                f"Shape-bucket range minimum {low} exceeds its maximum {high} for {name!r}.")
        canonical_ranges[name] = (low, high)
    segments_count = data.get("segments_count", 2)
    if isinstance(segments_count, bool) or not isinstance(segments_count, int) or segments_count < 1:
        raise IRSchemaError("Shape-bucket segments_count must be a positive integer.")
    if enable and segments_count < 2:
        # nncase ShapeBucketRegister.CheckShapeBucketOptions.
        raise IRSchemaError("Shape-bucket segments_count must be at least two when enabled.")
    fixes = data.get("fix_var_map", {})
    if not isinstance(fixes, Mapping):
        raise IRSchemaError("Shape-bucket fix_var_map must be a mapping of variable names.")
    canonical_fixes: dict[str, int] = {}
    for name, value in fixes.items():
        if not isinstance(name, str) or not name:
            raise IRSchemaError("Shape-bucket fix_var_map keys must be non-empty variable names.")
        canonical_fixes[name] = _positive_int(value, f"fix value for {name!r}")
    result: dict[str, object] = {
        "schema": DECLARATION_SCHEMA,
        "enable": enable,
        "range_info": canonical_ranges,
        "segments_count": segments_count,
        "fix_var_map": canonical_fixes,
    }
    segment = data.get("segment")
    if segment is not None:
        if isinstance(segment, bool) or not isinstance(segment, int) or segment < 0:
            raise IRSchemaError("Shape-bucket segment must be a non-negative integer.")
        result["segment"] = segment
    return result


def shape_bucket_declaration(module: IRModule) -> dict[str, object] | None:
    """Return the validated declaration of ``module``, if it has one."""

    data = module.metadata.get(DECLARATION_KEY)
    if data is None:
        return None
    return parse_shape_bucket(data)


def shape_bucket_segments(declaration: Mapping[str, object]) -> tuple[ShapeBucketSegment, ...]:
    """Return every specialization declared by one parsed declaration.

    Every ranged variable is compiled at the same segment index, as nncase
    does.  ``lower``/``upper`` report the envelope of that segment for dispatch
    purposes; the authoritative per-variable values are ``bindings``.
    """

    parsed = parse_shape_bucket(declaration)
    count = int(parsed["segments_count"])
    ranges = parsed["range_info"]
    fixes = parsed["fix_var_map"]
    # All ranged variables are segmented over the same number of segments but
    # may have different bounds; segment i is the i-th upper bound of each.
    bounds = {name: compute_segment_list(count, low, high) for name, (low, high) in ranges.items()}
    segments = []
    for index in range(count):
        bindings = {name: values[index] for name, values in bounds.items()}
        # A variable named in both maps is fixed for every specialization;
        # nncase treats fix_var_map as the practical value of a dynamic dim.
        bindings.update(fixes)
        if ranges:
            lower = min(low for low, _ in ranges.values()) if index == 0 else min(
                # Segment i starts just after the previous segment's bound.
                values[index - 1] + 1 for values in bounds.values())
            upper = max(values[index] for values in bounds.values())
        else:
            lower = upper = 1
        segments.append(ShapeBucketSegment(index, lower, upper, bindings))
    return tuple(segments)


def shape_bucket_bindings(
    module: IRModule,
    *,
    segment: int | None = None,
) -> dict[str, int] | None:
    """Return the bindings the selected specialization applies, or ``None``."""

    declaration = shape_bucket_declaration(module)
    if declaration is None or not declaration["enable"]:
        return None
    segments = shape_bucket_segments(declaration)
    index = _segment_index(declaration, segments, segment)
    return dict(segments[index].bindings)


def bucket_index_for(
    segments: Sequence[ShapeBucketSegment],
    *,
    value: int,
) -> int:
    """Return the bucket a runtime extent dispatches to.

    The dispatch rule is the nncase one: choose the first segment whose
    inclusive upper bound covers ``value``; segment 0 owns the declared
    minimum and values outside every declared range are runtime errors.
    """

    if not segments:
        raise IRSchemaError("Shape-bucket dispatch requires at least one segment.")
    low = min(segment.lower for segment in segments)
    high = max(segment.upper for segment in segments)
    if value < low:
        raise IRSchemaError(f"Extent {value} is below the declared minimum {low}.")
    if value > high:
        raise IRSchemaError(f"Extent {value} is above the declared maximum {high}.")
    for segment in segments:
        if value <= segment.upper:
            return segment.index
    raise IRSchemaError(f"Extent {value} does not fit any declared shape-bucket segment.")


def _segment_index(
    declaration: Mapping[str, object],
    segments: Sequence[ShapeBucketSegment],
    segment: int | None,
) -> int:
    if segment is None:
        segment = declaration.get("segment")
    if segment is None:
        # The largest bucket is the default specialization: it covers the
        # complete declared range's upper bound and is the geometry a single
        # static artifact most often targets.
        segment = len(segments) - 1
    if isinstance(segment, bool) or not isinstance(segment, int) or not 0 <= segment < len(segments):
        raise IRSchemaError(
            f"Shape-bucket segment {segment!r} is outside the declared range "
            f"0..{len(segments) - 1}.")
    return int(segment)


def _dimension_symbols(value_type, result: set[str]) -> None:
    if isinstance(value_type, TensorType):
        for dimension in value_type.shape:
            _dimension_symbols(dimension, result)
        return
    if isinstance(value_type, DistributedType):
        _dimension_symbols(value_type.tensor, result)
        return
    if isinstance(value_type, TupleType):
        for field in value_type.fields:
            _dimension_symbols(field, result)
        return
    if isinstance(value_type, CallableType):
        _dimension_symbols(value_type.return_type, result)
        for parameter in value_type.parameters:
            _dimension_symbols(parameter, result)
        return
    if isinstance(value_type, RefType):
        for _, field in value_type.fields:
            _dimension_symbols(field, result)
        return
    if isinstance(value_type, DimVar):
        result.add(value_type.symbol)
        return
    if isinstance(value_type, Dimension) and not value_type.is_fixed:
        for operand in getattr(value_type, "operands", ()):
            _dimension_symbols(operand, result)


def module_dimension_symbols(module: IRModule) -> tuple[str, ...]:
    """Every symbolic dimension symbol carried by a graph node type."""

    symbols: set[str] = set()
    for node in module.nodes:
        _dimension_symbols(node.type, symbols)
    return tuple(sorted(symbols))


__all__ = [
    "BINDING_KEY",
    "BINDING_SCHEMA",
    "DECLARATION_KEY",
    "DECLARATION_SCHEMA",
    "ShapeBucketSegment",
    "bucket_index_for",
    "compute_segment_list",
    "module_dimension_symbols",
    "parse_shape_bucket",
    "shape_bucket_bindings",
    "shape_bucket_declaration",
    "shape_bucket_segments",
]
