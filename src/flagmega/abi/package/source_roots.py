# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Source-only pointer roots derived from physical runtime pools.

The execution package continues to describe byte pools. A source backend may
derive typed roots over those pools when its compiler requires typed pointer
arguments. This module carries the generic signature and nested-call mechanics
while each backend owns how its roots are collected and materialized.
"""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.errors import CodegenError


def annotate_source_binding(binding: dict[str, object], views) -> None:
    """Attach derived roots to a source-only binding copy."""
    pool_storages = {str(pool["storage"]) for pool in binding.get("pools", ())}
    local_views = tuple(view for view in views if str(view["storage"]) in pool_storages)
    by_pair = {(str(view["storage"]), str(view["dtype"])): view for view in local_views}

    def visit(value) -> None:
        if isinstance(value, dict):
            pair = (str(value.get("storage", "")), str(value.get("scalar_dtype", "")))
            if value.get("pooled") is True and pair in by_pair:
                value["source_root_argument"] = str(by_pair[pair]["name"])
            for item in value.values():
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    visit(binding.get("call_abi", {}))
    typed_storages = {str(view["storage"]) for view in local_views}
    omitted_pool_names = {
        str(pool["name"])
        for pool in binding.get("pools", ())
        if str(pool["storage"]) in typed_storages
    }
    binding["source_root_views"] = list(local_views)
    binding["source_signature"] = [
        *(str(name) for name in binding["signature"] if str(name) not in omitted_pool_names),
        *(str(view["name"]) for view in local_views),
    ]


def source_signature(binding: Mapping[str, object]) -> tuple[str, ...]:
    return tuple(str(value) for value in binding.get("source_signature", binding["signature"]))


def source_root_call_binding(
    caller_binding: Mapping[str, object], view: Mapping[str, object], call_event: Mapping[str, object],
) -> dict[str, object]:
    """Bind a callee derived root to the caller's physical pool frame."""
    pair = (str(view["storage"]), str(view["dtype"]))
    caller_view = next(
        (item for item in caller_binding.get("source_root_views", ())
         if (str(item["storage"]), str(item["dtype"])) == pair),
        None,
    )
    if caller_view is None:
        raise CodegenError(f"Caller has no source root for {pair[0]}/{pair[1]}.")
    frame = next(
        (item for item in call_event.get("memory_pools", ()) if str(item["memory_space"]) == pair[0]),
        None,
    )
    offset = 0 if frame is None else int(frame["offset"])
    linear = None if frame is None else frame.get("offset_linear")
    stride = 0 if linear is None else int(linear["stride_bytes"])
    itemsize = int(view["itemsize"])
    if itemsize <= 0 or offset % itemsize or stride % itemsize:
        raise CodegenError(
            f"Source root frame {pair[0]}/{pair[1]} offset/stride {offset}/{stride} is not element aligned."
        )
    return {
        "kind": "pointer",
        "source": str(caller_view["name"]),
        "dtype": pair[1],
        "byte_offset": offset,
        "scope_stride_bytes": 0,
        **({
            "linear_source": f"dim_{linear['symbol']}",
            "linear_stride_bytes": stride,
        } if linear else {}),
    }


def source_root_call_expression(
    caller_binding: Mapping[str, object], view: Mapping[str, object], call_event: Mapping[str, object],
) -> str:
    """Emit a typed pointer expression for a nested source call."""
    pointer = source_root_call_binding(caller_binding, view, call_event)
    itemsize = int(view["itemsize"])
    root = str(pointer["source"])
    terms = [str(int(pointer["byte_offset"]) // itemsize)] if pointer["byte_offset"] else []
    if pointer.get("linear_stride_bytes"):
        terms.append(
            f"tl.cast({pointer['linear_source']}, tl.int64) * "
            f"{int(pointer['linear_stride_bytes']) // itemsize}"
        )
    return f"({root} + {' + '.join(terms)})" if terms else root


__all__ = [
    "annotate_source_binding",
    "source_root_call_binding",
    "source_root_call_expression",
    "source_signature",
]
