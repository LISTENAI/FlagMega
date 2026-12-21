# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for tir operators."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.errors import EvaluationError


def evaluate_buffer_subspan(cls, node, arguments, context):
    value = cls.value.read(arguments)
    slices = tuple(
        slice(start, start + size) for start, size in zip(node.attrs["offsets"], node.attrs["shape"], strict=False)
    )
    return value[slices]


def evaluate_buffer_view(cls, node, arguments, context):
    return cls.value.read(arguments)


def evaluate_ref_slice(cls, node, arguments, context):
    value = cls.value.read(arguments)
    index = int(cls.index.read(arguments).item())
    length = int(node.attrs["length"])
    method = getattr(value, "__flagmega_ref_slice__", None)
    if method is not None:
        return method(index, length)
    if isinstance(value, Mapping):
        passthrough = frozenset(node.attrs.get("passthrough_fields", ()))
        if any(not 0 <= index <= field.shape[0] - length for name, field in value.items() if name not in passthrough):
            raise EvaluationError("RefSlice index is outside the reference extent.")
        return {name: field if name in passthrough else field[index:index + length] for name, field in value.items()}
    raise EvaluationError("Reference backing must implement __flagmega_ref_slice__ or expose a field mapping.")


HANDLERS = {
    "tir.buffer_subspan": evaluate_buffer_subspan,
    "tir.buffer_view": evaluate_buffer_view,
    "tir.ref_slice": evaluate_ref_slice,
}
