# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Typed aliases for ListenAI byte pools."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.errors import CodegenError

_POOL_STORAGES = frozenset({"rdata", "workspace"})
_DTYPE_ITEMSIZE = {"bfloat16": 2, "float32": 4, "int32": 4}


def _argument_name(storage: str, dtype: str) -> str:
    if storage not in _POOL_STORAGES or dtype not in _DTYPE_ITEMSIZE:
        raise CodegenError(f"Unsupported ListenAI source root {storage}/{dtype}.")
    return f"_flagmega_listenai_{storage}_{dtype}"


def collect_source_roots(bindings: Mapping[str, Mapping[str, object]]) -> tuple[dict[str, object], ...]:
    """Collect the typed pointer roots required by reachable runtime bindings."""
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
            "name": _argument_name(storage, dtype),
            "storage": storage,
            "pool_name": str(pools[storage]["name"]),
            "dtype": dtype,
            "itemsize": _DTYPE_ITEMSIZE[dtype],
            "nbytes": int(pools[storage]["nbytes"]),
        }
        for storage, dtype in sorted(pairs)
    )


def materialize_source_roots(torch, pool_values: Mapping[str, object], views) -> tuple[object, ...]:
    """Create zero-copy framework tensor views over the physical byte pools."""
    torch_dtypes = {"bfloat16": torch.bfloat16, "float32": torch.float32, "int32": torch.int32}
    result = []
    for view in views:
        storage = str(view["storage"])
        pool_name = str(view["pool_name"])
        dtype = str(view["dtype"])
        itemsize = _DTYPE_ITEMSIZE.get(dtype)
        try:
            pool = pool_values[pool_name]
        except KeyError as error:
            raise CodegenError(f"ListenAI source root has no physical pool {storage!r}.") from error
        required = int(view["nbytes"])
        if (
            itemsize is None
            or dtype not in torch_dtypes
            or not isinstance(pool, torch.Tensor)
            or pool.dtype != torch.uint8
            or pool.ndim != 1
            or not pool.is_contiguous()
            or required < 0
            or required % itemsize
            or pool.numel() < required
        ):
            raise CodegenError(f"ListenAI source root for {storage}/{dtype} has an invalid byte pool.")
        alias = pool[:required].view(torch_dtypes[dtype])
        if alias.data_ptr() != pool.data_ptr():
            raise CodegenError(f"ListenAI source root for {storage}/{dtype} copied its pool storage.")
        result.append(alias)
    return tuple(result)


__all__ = ["collect_source_roots", "materialize_source_roots"]
