# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Typed aliases for ListenAI byte pools.

ListenAI's TritonExt-to-NPU lowering requires pointer element types to be
known at the kernel boundary. This module keeps the runtime allocation ABI in
bytes while exposing dtype-specific tensor views as Triton pointer roots.
"""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.errors import CodegenError

_POOL_STORAGES = frozenset({"rdata", "workspace"})
_DTYPE_ITEMSIZE = {
    "bfloat16": 2,
    "float32": 4,
    "int32": 4,
}


def typed_pool_argument_name(storage: str, dtype: str) -> str:
    """Return the generated root name for one typed pool view."""
    if storage not in _POOL_STORAGES or dtype not in _DTYPE_ITEMSIZE:
        raise CodegenError(f"Unsupported ListenAI typed pool view {storage}/{dtype}.")
    return f"_flagmega_listenai_{storage}_{dtype}"


def collect_typed_pool_views(bindings: Mapping[str, Mapping[str, object]]) -> tuple[dict[str, object], ...]:
    """Collect dtype aliases required by the reachable runtime bindings."""
    pools = {}
    for binding in bindings.values():
        for pool in binding.get("pools", ()):
            if isinstance(pool, Mapping):
                pools.setdefault(str(pool["storage"]), pool)
    pairs: set[tuple[str, str]] = set()

    def visit(value) -> None:
        if isinstance(value, Mapping):
            if (
                value.get("storage") in _POOL_STORAGES
                and value.get("pooled") is True
                and isinstance(value.get("scalar_dtype"), str)
            ):
                storage, dtype = str(value["storage"]), str(value["scalar_dtype"])
                if dtype not in _DTYPE_ITEMSIZE:
                    raise CodegenError(f"ListenAI pooled buffer uses unsupported dtype {dtype!r}.")
                if storage in pools:
                    pairs.add((storage, dtype))
            for item in value.values():
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    for binding in bindings.values():
        visit(binding.get("call_abi", {}))
    return tuple(
        {
            "name": typed_pool_argument_name(storage, dtype),
            "storage": storage,
            "pool_name": str(pools[storage]["name"]),
            "dtype": dtype,
            "itemsize": _DTYPE_ITEMSIZE[dtype],
            "nbytes": int(pools[storage]["nbytes"]),
        }
        for storage, dtype in sorted(pairs)
    )


def annotate_runtime_binding(
    binding: dict[str, object],
    views: tuple[dict[str, object], ...],
) -> None:
    """Attach typed roots to source-generation ABI copies.

    The serialized runtime binding keeps its existing argument and pool
    signature. The source signature is recorded separately so artifact
    validation can account for the extra derived roots explicitly.
    """
    pool_storages = {str(pool["storage"]) for pool in binding.get("pools", ())}
    local_views = tuple(view for view in views if view["storage"] in pool_storages)
    by_pair = {(view["storage"], view["dtype"]): view for view in local_views}

    def visit(value) -> None:
        if isinstance(value, dict):
            pair = (value.get("storage"), value.get("scalar_dtype"))
            if value.get("pooled") is True and pair in by_pair:
                value["listenai_typed_pool_argument"] = by_pair[pair]["name"]
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(binding.get("call_abi", {}))
    typed_storages = {str(view["storage"]) for view in local_views}
    typed_pool_names = {
        str(pool["name"])
        for pool in binding.get("pools", ())
        if str(pool["storage"]) in typed_storages
    }
    binding["listenai_typed_pool_views"] = list(local_views)
    binding["listenai_source_signature"] = [
        *(str(name) for name in binding["signature"] if str(name) not in typed_pool_names),
        *(str(view["name"]) for view in local_views),
    ]


def source_signature(binding: Mapping[str, object]) -> tuple[str, ...]:
    """Return the source-only signature, including ListenAI typed roots."""
    return tuple(str(value) for value in binding.get("listenai_source_signature", binding["signature"]))


def materialize_pool_views(torch, pool_values: Mapping[str, object], views) -> tuple[object, ...]:
    """Create zero-copy framework tensor views over runtime byte pools."""
    torch_dtypes = {
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "int32": torch.int32,
    }
    result = []
    for view in views:
        storage = str(view["storage"])
        pool_name = str(view.get("pool_name", storage))
        dtype = str(view["dtype"])
        itemsize = _DTYPE_ITEMSIZE.get(dtype)
        if itemsize is None or dtype not in torch_dtypes:
            raise CodegenError(f"Unsupported ListenAI typed pool dtype {dtype!r}.")
        try:
            pool = pool_values[pool_name]
        except KeyError as error:
            raise CodegenError(f"ListenAI typed view has no physical pool {storage!r}.") from error
        required = int(view["nbytes"])
        if (
            not isinstance(pool, torch.Tensor)
            or pool.dtype != torch.uint8
            or pool.ndim != 1
            or not pool.is_contiguous()
            or required < 0
            or required % itemsize
            or pool.numel() < required
        ):
            raise CodegenError(f"ListenAI typed view for {storage}/{dtype} has an invalid byte pool.")
        alias = pool[:required].view(torch_dtypes[dtype])
        if alias.data_ptr() != pool.data_ptr():
            raise CodegenError(f"ListenAI typed view for {storage}/{dtype} copied its pool storage.")
        result.append(alias)
    return tuple(result)


def typed_view_call_binding(
    caller_binding: Mapping[str, object],
    view: Mapping[str, object],
    call_event: Mapping[str, object],
) -> dict[str, object]:
    """Bind a callee typed root to the caller's matching pool frame."""
    pair = (str(view["storage"]), str(view["dtype"]))
    caller_view = next(
        (item for item in caller_binding.get("listenai_typed_pool_views", ())
         if (str(item["storage"]), str(item["dtype"])) == pair),
        None,
    )
    if caller_view is None:
        raise CodegenError(f"Caller has no ListenAI typed pool root for {pair[0]}/{pair[1]}.")
    frame = next(
        (item for item in call_event.get("memory_pools", ()) if str(item["memory_space"]) == pair[0]),
        None,
    )
    offset = 0 if frame is None else int(frame["offset"])
    linear = None if frame is None else frame.get("offset_linear")
    stride = 0 if linear is None else int(linear["stride_bytes"])
    itemsize = int(view["itemsize"])
    if offset % itemsize or stride % itemsize:
        raise CodegenError(
            f"ListenAI {pair[0]}/{pair[1]} frame offset/stride {offset}/{stride} is not element aligned."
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


def typed_view_call_expression(
    caller_binding: Mapping[str, object],
    view: Mapping[str, object],
    call_event: Mapping[str, object],
) -> str:
    """Emit a typed pool-root expression for a nested function call."""
    pointer = typed_view_call_binding(caller_binding, view, call_event)
    root = str(pointer["source"])
    itemsize = int(view["itemsize"])
    offset = int(pointer["byte_offset"]) // itemsize
    terms = [str(offset)] if offset else []
    if pointer.get("linear_stride_bytes"):
        terms.append(
            f"tl.cast({pointer['linear_source']}, tl.int64) * "
            f"{int(pointer['linear_stride_bytes']) // itemsize}"
        )
    return f"({root} + {' + '.join(terms)})" if terms else root


__all__ = [
    "annotate_runtime_binding",
    "collect_typed_pool_views",
    "materialize_pool_views",
    "source_signature",
    "typed_pool_argument_name",
    "typed_view_call_binding",
    "typed_view_call_expression",
]
