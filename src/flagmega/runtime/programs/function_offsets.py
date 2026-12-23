# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate and own the immutable data for compact kernel-function calls."""

from collections.abc import Mapping

from flagmega.errors import ArtifactError


def validate_function_offset_tables(raw, *, existing_names):
    if not isinstance(raw, (tuple, list)):
        raise ArtifactError("Function offset tables must be a sequence.")
    names = set(existing_names)
    specs = []
    for spec in raw:
        if not isinstance(spec, Mapping):
            raise ArtifactError("Function offset table specs must be mappings.")
        name = spec.get("name")
        values = spec.get("values")
        if (not isinstance(name, str) or not name.isidentifier() or name in names
                or spec.get("dtype") != "int64" or not isinstance(values, (tuple, list))
                or not values or any(type(value) is not int or not -(2**63) <= value < 2**63
                                     for value in values)):
            raise ArtifactError("Invalid function offset table name, dtype or signed-i64 payload.")
        entry = {"name": name, "dtype": "int64", "values": tuple(values)}
        if "linear_strides" in spec or "linear_symbol" in spec:
            symbol = spec.get("linear_symbol")
            strides = spec.get("linear_strides")
            if (not isinstance(symbol, str) or not symbol.isidentifier()
                    or not isinstance(strides, (tuple, list)) or len(strides) != len(values)
                    or any(type(value) is not int or not -(2**63) <= value < 2**63
                           for value in strides)):
                raise ArtifactError("Invalid affine function offset table symbol or signed-i64 strides.")
            entry["linear_symbol"] = symbol
            entry["linear_strides"] = tuple(strides)
        names.add(name)
        specs.append(entry)
    return tuple(specs)


def materialize_function_offset_tables(torch, specs, *, device):
    """Create tables before registering any FlagCX symmetric window.

    These tensors are static launch arguments, owned by the loaded module and
    its prepared kernel. For symbolic affine workspace pools, the runtime
    updates the table contents in place for the active dimension before launch
    without changing its device pointer.
    """
    return tuple(torch.tensor(spec["values"], dtype=torch.int64, device=device) for spec in specs)


def materialize_function_offset_affine(torch, specs, *, device):
    """Materialize immutable (base, stride, symbol) triples for affine offset tables."""
    result = []
    for spec in specs:
        if "linear_strides" in spec:
            result.append((
                torch.tensor(spec["values"], dtype=torch.int64, device=device),
                torch.tensor(spec["linear_strides"], dtype=torch.int64, device=device),
                spec["linear_symbol"],
            ))
        else:
            result.append(None)
    return tuple(result)


def verify_function_offset_source(kernel, specs, *, existing_names):
    """Bind launch metadata to the literal in the verified generated source.

    The artifact's existing source digest covers this literal. Comparing the
    validated payload also detects manifest changes without hashing weights
    or introducing another integrity mechanism.
    """
    if getattr(kernel, "is_direct_cubin_proxy", False):
        from flagmega.runtime.backends.triton.precompiled_cubins import canonical_function_offset_sha256

        expected_sha = getattr(kernel, "function_offset_tables_sha256", "")
        if not expected_sha or expected_sha != canonical_function_offset_sha256(specs):
            raise ArtifactError("Function offset tables do not match the verified precompiled cubin manifest.")
        return
    function = getattr(kernel, "fn", kernel)
    raw = getattr(function, "__globals__", {}).get("FLAGMEGA_FUNCTION_OFFSET_TABLES", ())
    source_specs = validate_function_offset_tables(raw, existing_names=existing_names)
    if source_specs != specs:
        raise ArtifactError("Function offset tables do not match the verified generated source.")
