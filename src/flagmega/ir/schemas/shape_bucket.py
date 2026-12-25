# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shape-bucket declarations, interval dispatch, and specialization metadata."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from flagmega.errors import IRSchemaError
from flagmega.ir import (
    CallableType,
    DimCompare,
    DistributedType,
    IRModule,
    LogicalNot,
    LogicalOp,
    RefType,
    TensorType,
    TupleType,
)
from flagmega.ir.types.dim_cost import interval_cost_point
from flagmega.ir.types.dim_expr import Dimension, iter_dim_vars

DECLARATION_SCHEMA: Final[str] = "flagmega.shape-bucket/v1"
DECLARATION_SCHEMA_V2: Final[str] = "flagmega.shape-bucket/v2"
BINDING_SCHEMA: Final[str] = "flagmega.shape-bucket-binding/v1"
REFINEMENT_SCHEMA: Final[str] = "flagmega.shape-bucket-refinement/v2"
DECLARATION_KEY = "shape_bucket"
BINDING_KEY = "shape_bucket_binding"
SPECULATIVE_VERIFY_ROLE = "speculative_verify"
MAX_CUDA_GRAPH_TOKENS = 64
_COST_POINT_POLICIES = ("geomean", "upper", "midpoint")


@dataclass(frozen=True)
class ShapeBucketSegment:
    """One compiled specialization of every ranged variable."""

    index: int
    lower: int
    upper: int
    bindings: Mapping[str, int]


@dataclass(frozen=True)
class ShapeBucketSpec:
    """One bucket's inclusive symbolic ranges and fixed bindings."""

    index: int
    id: str
    ranges: Mapping[str, tuple[int, int]]
    fix_var_map: Mapping[str, int]
    execution_mode: str | None = None
    role: str | None = None

    @property
    def is_static_point(self) -> bool:
        return all(low == high for low, high in self.ranges.values())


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
    if schema not in (DECLARATION_SCHEMA, DECLARATION_SCHEMA_V2):
        raise IRSchemaError(
            f"Unsupported shape-bucket schema {schema!r}; expected "
            f"{DECLARATION_SCHEMA!r} or {DECLARATION_SCHEMA_V2!r}.")
    enable = data.get("enable", True if schema == DECLARATION_SCHEMA else None)
    if not isinstance(enable, bool):
        raise IRSchemaError("Shape-bucket enable must be boolean.")
    if schema == DECLARATION_SCHEMA_V2:
        return _parse_interval_declaration(data, enable)
    return _parse_segment_declaration(data, enable)


def _parse_ranges(ranges: object, key: str) -> dict[str, tuple[int, int]]:
    if not isinstance(ranges, Mapping):
        raise IRSchemaError(f"Shape-bucket {key} must be a mapping of variable names.")
    result = {}
    for name, bounds in ranges.items():
        if not isinstance(name, str) or not name:
            raise IRSchemaError(f"Shape-bucket {key} keys must be non-empty variable names.")
        if (not isinstance(bounds, Sequence) or isinstance(bounds, (str, bytes))
                or len(bounds) != 2):
            raise IRSchemaError(
                f"Shape-bucket range for {name!r} must contain exactly two bounds.")
        result[name] = _parse_bounds(name, bounds[0], bounds[1])
    return result


def _parse_bounds(name: str, minimum: object, maximum: object) -> tuple[int, int]:
    low = _positive_int(minimum, "range minimum")
    high = _positive_int(maximum, "range maximum")
    if high < low:
        raise IRSchemaError(
            f"Shape-bucket range minimum {low} exceeds its maximum {high} for {name!r}.")
    return low, high


def _parse_fixes(fixes: object) -> dict[str, int]:
    if not isinstance(fixes, Mapping):
        raise IRSchemaError("Shape-bucket fix_var_map must be a mapping of variable names.")
    result = {}
    for name, value in fixes.items():
        if not isinstance(name, str) or not name:
            raise IRSchemaError("Shape-bucket fix_var_map keys must be non-empty variable names.")
        result[name] = _positive_int(value, f"fix value for {name!r}")
    return result


def _parse_segment_declaration(data: Mapping[str, object], enable: bool) -> dict[str, object]:
    ranges = _parse_ranges(data.get("range_info", {}), "range_info")
    segments_count = data.get("segments_count", 2)
    if isinstance(segments_count, bool) or not isinstance(segments_count, int) or segments_count < 1:
        raise IRSchemaError("Shape-bucket segments_count must be a positive integer.")
    if enable and segments_count < 2:
        # nncase ShapeBucketRegister.CheckShapeBucketOptions.
        raise IRSchemaError("Shape-bucket segments_count must be at least two when enabled.")
    result: dict[str, object] = {
        "schema": DECLARATION_SCHEMA,
        "enable": enable,
        "range_info": ranges,
        "segments_count": segments_count,
        "fix_var_map": _parse_fixes(data.get("fix_var_map", {})),
    }
    segment = data.get("segment")
    if segment is not None:
        if isinstance(segment, bool) or not isinstance(segment, int) or segment < 0:
            raise IRSchemaError("Shape-bucket segment must be a non-negative integer.")
        result["segment"] = segment
    return result


def _parse_variables(variables: object) -> dict[str, dict[str, int]]:
    if not isinstance(variables, Mapping):
        raise IRSchemaError("Shape-bucket variables must be a mapping of variable names.")
    result = {}
    for name, bounds in variables.items():
        if not isinstance(name, str) or not name:
            raise IRSchemaError("Shape-bucket variables keys must be non-empty variable names.")
        if not isinstance(bounds, Mapping) or "min" not in bounds or "max" not in bounds:
            raise IRSchemaError(f"Shape-bucket variable {name!r} requires min and max bounds.")
        low, high = _parse_bounds(name, bounds["min"], bounds["max"])
        result[name] = {"min": low, "max": high}
    return result


def _parse_interval_bucket(
    data: object, variables: Mapping[str, Mapping[str, int]] | None,
) -> dict[str, object]:
    if not isinstance(data, Mapping):
        raise IRSchemaError("Each shape-bucket entry must be a mapping.")
    bucket_id = data.get("id")
    if not isinstance(bucket_id, str) or not bucket_id:
        raise IRSchemaError("Shape-bucket id must be a non-empty string.")
    ranges = _parse_ranges(data.get("ranges"), "ranges")
    if variables is not None:
        for name, (low, high) in ranges.items():
            if name not in variables:
                raise IRSchemaError(f"Shape-bucket {bucket_id!r} uses undeclared variable {name!r}.")
            bounds = variables[name]
            if low < bounds["min"] or high > bounds["max"]:
                raise IRSchemaError(
                    f"Shape-bucket {bucket_id!r} range for {name!r} is outside its declared bounds.")
    result: dict[str, object] = {"id": bucket_id, "ranges": ranges}
    for field in ("execution_mode", "role"):
        value = data.get(field)
        if value is not None:
            if not isinstance(value, str) or not value:
                raise IRSchemaError(f"Shape-bucket {field} must be a non-empty string.")
            result[field] = value
    return result


def _parse_interval_declaration(data: Mapping[str, object], enable: bool) -> dict[str, object]:
    variables = _parse_variables(data["variables"]) if "variables" in data else None
    buckets = data.get("buckets")
    if not isinstance(buckets, Sequence) or isinstance(buckets, (str, bytes)) or not buckets:
        raise IRSchemaError("Shape-bucket buckets must be a non-empty sequence.")
    parsed_buckets = tuple(_parse_interval_bucket(bucket, variables) for bucket in buckets)
    fixes = _parse_fixes(data.get("fix_var_map", {}))
    for bucket in parsed_buckets:
        dynamic = {name: high for name, (low, high) in bucket["ranges"].items()
                   if low != high and name not in fixes}
        if bucket.get("execution_mode") == "cuda_graph" and dynamic and (
                dynamic.keys() != {"tokens"} or dynamic["tokens"] > MAX_CUDA_GRAPH_TOKENS):
            raise IRSchemaError("Dynamic CUDA Graph buckets require a single tokens axis bounded by 64.")
    ids = tuple(bucket["id"] for bucket in parsed_buckets)
    if len(set(ids)) != len(ids):
        raise IRSchemaError("Shape-bucket ids must be unique.")
    policy = data.get("cost_point_policy", "geomean")
    _validate_cost_policy(policy)
    result = {
        "schema": DECLARATION_SCHEMA_V2,
        "enable": enable,
        "fix_var_map": fixes,
        "cost_point_policy": policy,
        "buckets": parsed_buckets,
    }
    if variables is not None:
        result["variables"] = variables
    bucket = data.get("bucket")
    if bucket is not None:
        _bucket_spec_index(ids, bucket)
        result["bucket"] = bucket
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
    if parsed["schema"] != DECLARATION_SCHEMA:
        raise IRSchemaError("Shape-bucket segments require a v1 declaration.")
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


def shape_bucket_specs(declaration: Mapping[str, object]) -> tuple[ShapeBucketSpec, ...]:
    """Return inclusive per-variable intervals in declaration order."""

    parsed = parse_shape_bucket(declaration)
    fixes = parsed["fix_var_map"]
    if parsed["schema"] == DECLARATION_SCHEMA_V2:
        return tuple(
            ShapeBucketSpec(index, bucket["id"], bucket["ranges"], fixes,
                            bucket.get("execution_mode"), bucket.get("role"))
            for index, bucket in enumerate(parsed["buckets"])
        )
    count = int(parsed["segments_count"])
    bounds = {
        name: compute_segment_list(count, low, high)
        for name, (low, high) in parsed["range_info"].items()
    }
    return tuple(
        ShapeBucketSpec(index, f"segment_{index}", {
            name: (values[index - 1] + 1 if index else parsed["range_info"][name][0], values[index])
            for name, values in bounds.items()
        }, fixes)
        for index in range(count)
    )


def _bucket_spec_index(ids: Sequence[str], bucket: int | str | None) -> int:
    if bucket is None:
        return len(ids) - 1
    if isinstance(bucket, str):
        if bucket not in ids:
            raise IRSchemaError(f"Unknown shape-bucket id {bucket!r}.")
        return ids.index(bucket)
    if isinstance(bucket, bool) or not isinstance(bucket, int) or not 0 <= bucket < len(ids):
        raise IRSchemaError(f"Shape-bucket index {bucket!r} is outside the declared range 0..{len(ids) - 1}.")
    return bucket


def _validate_cost_policy(policy: object) -> None:
    if policy not in _COST_POINT_POLICIES:
        raise IRSchemaError(f"Unknown shape-bucket cost_point_policy {policy!r}; expected {_COST_POINT_POLICIES}.")


def bucket_cost_bindings(spec: ShapeBucketSpec, *, policy: str = "geomean") -> dict[str, int]:
    """Choose a representative point for cost estimation."""

    _validate_cost_policy(policy)
    costs = {}
    for name, (low, high) in spec.ranges.items():
        if policy == "upper":
            costs[name] = high
        elif policy == "midpoint":
            costs[name] = (low + high) // 2
        else:
            costs[name] = interval_cost_point(low, high)
    costs.update(spec.fix_var_map)
    return costs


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
    segments: Sequence[ShapeBucketSegment] | Sequence[ShapeBucketSpec],
    value: int | Mapping[str, int] | None = None,
    *,
    values: Mapping[str, int] | None = None,
) -> int:
    """Return the first bucket that contains the given runtime dimensions."""

    if not segments:
        raise IRSchemaError("Shape-bucket dispatch requires at least one segment.")
    if (value is None) == (values is None):
        raise IRSchemaError("Shape-bucket dispatch requires either value or values.")
    if isinstance(value, Mapping):
        values, value = value, None
    if isinstance(segments[0], ShapeBucketSpec):
        return _interval_index_for(segments, value, values)
    if values is not None:
        raise IRSchemaError("Shape-bucket segment dispatch requires a single integer value.")
    return _legacy_index_for(segments, value)


def _interval_index_for(
    specs: Sequence[ShapeBucketSpec], value: int | None, values: Mapping[str, int] | None,
) -> int:
    primary = tuple(spec for spec in specs if spec.role != SPECULATIVE_VERIFY_ROLE)
    specs = tuple(
        spec for spec in specs
        if spec.role != SPECULATIVE_VERIFY_ROLE or not spec.is_static_point or not any(
            other.ranges.keys() == spec.ranges.keys()
            and all(low <= spec.ranges[name][0] <= high for name, (low, high) in other.ranges.items())
            for other in primary
        )
    )
    if values is None:
        names = {name for spec in specs for name in spec.ranges}
        if len(names) != 1:
            raise IRSchemaError("Shape-bucket dispatch requires named values for multiple dimensions.")
        values = {next(iter(names)): value}
    for spec in specs:
        missing = spec.ranges.keys() - values.keys()
        if missing:
            raise IRSchemaError(f"Missing shape-bucket dispatch values for {sorted(missing)}.")
        if all(low <= values[name] <= high for name, (low, high) in spec.ranges.items()):
            return spec.index
    raise IRSchemaError(f"Dimensions {dict(values)} are out of range for the declared shape buckets.")


def _legacy_index_for(segments: Sequence[ShapeBucketSegment], value: int) -> int:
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


def _dimension_variables(value: object):
    if isinstance(value, Dimension):
        yield from iter_dim_vars(value)
    elif isinstance(value, TensorType):
        yield from _dimension_variables(value.shape)
    elif isinstance(value, DistributedType):
        yield from _dimension_variables(value.tensor)
    elif isinstance(value, (TupleType, RefType)):
        yield from _dimension_variables(value.fields)
    elif isinstance(value, CallableType):
        yield from _dimension_variables(value.return_type)
        yield from _dimension_variables(value.parameters)
    elif isinstance(value, DimCompare):
        yield from _dimension_variables((value.lhs, value.rhs))
    elif isinstance(value, LogicalNot):
        yield from _dimension_variables(value.operand)
    elif isinstance(value, LogicalOp):
        yield from _dimension_variables(value.operands)
    elif isinstance(value, Mapping):
        for field in value.values():
            yield from _dimension_variables(field)
    elif isinstance(value, (tuple, list)):
        for field in value:
            yield from _dimension_variables(field)


def module_dimension_variables(module: IRModule):
    for node in module.nodes:
        yield from _dimension_variables(node.type)
        yield from _dimension_variables(node.attrs)


def module_dimension_symbols(module: IRModule) -> tuple[str, ...]:
    """Every symbolic dimension name carried by graph node types and attributes."""

    return tuple(sorted({variable.symbol for variable in module_dimension_variables(module)}))


__all__ = [
    "BINDING_KEY",
    "BINDING_SCHEMA",
    "DECLARATION_KEY",
    "DECLARATION_SCHEMA",
    "DECLARATION_SCHEMA_V2",
    "REFINEMENT_SCHEMA",
    "SPECULATIVE_VERIFY_ROLE",
    "ShapeBucketSegment",
    "ShapeBucketSpec",
    "bucket_cost_bindings",
    "bucket_index_for",
    "compute_segment_list",
    "module_dimension_symbols",
    "parse_shape_bucket",
    "shape_bucket_bindings",
    "shape_bucket_declaration",
    "shape_bucket_segments",
    "shape_bucket_specs",
]
