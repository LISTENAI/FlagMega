# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Typed aliases for ListenAI byte pools."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.errors import CodegenError

_POOL_STORAGES = frozenset({"rdata", "workspace"})
_DTYPE_ITEMSIZE = {"float16": 2, "bfloat16": 2, "float32": 4, "int32": 4}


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


def materialize_source_roots(
    torch,
    pool_values: Mapping[str, object],
    views,
    *,
    device_runtime=None,
    device_allocations=None,
    device_storages=frozenset(),
    device_stats=None,
) -> tuple[object, ...]:
    """Create source roots over the physical byte pools.

    The normal path returns zero-copy CPU tensor views.  ListenAI's simulator
    path may provide a runtime and an allocation cache for read-only pools.
    Those pools are copied to one device allocation and each typed root is a
    non-owning ``DeviceBuffer`` alias.  The optional arguments keep this
    staging policy private to the ListenAI HAL and preserve the existing
    tensor-view contract for callers without a runtime.
    """
    torch_dtypes = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "int32": torch.int32,
    }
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
        if device_runtime is not None and storage in device_storages:
            try:
                from third_party.listenai.runtime import DeviceBuffer
            except ImportError as error:
                raise CodegenError("ListenAI DeviceBuffer runtime is unavailable.") from error
            if device_allocations is None:
                raise CodegenError("ListenAI device source roots require an allocation cache.")
            # Stage the whole byte pool exactly once per runtime; every typed
            # root becomes a non-owning view over that one allocation.  The
            # view must carry the root's element dtype: a raw uint8 pool would
            # make Triton specialize the argument as ``*uint8`` and lower
            # ``root + N`` as an N-byte offset, while the generated kernel
            # indexes N elements.  The typed descriptor keeps the same address
            # (one owner, one transfer) and lets the simulator see the real
            # element width.
            key = (id(device_runtime), storage, pool.data_ptr(), required)
            base = device_allocations.get(key)
            live = getattr(device_runtime, "_buffers", {}).get(getattr(base, "address", None))
            if not isinstance(base, DeviceBuffer) or live is not base:
                base = device_runtime.from_torch(pool)
                device_allocations[key] = base
                if device_stats is not None and storage == "rdata":
                    device_stats["h2d_calls"] = device_stats.get("h2d_calls", 0) + 1
                    device_stats["h2d_bytes"] = device_stats.get("h2d_bytes", 0) + pool.numel()
            elif device_stats is not None and storage == "rdata":
                device_stats["cache_hits"] = device_stats.get("cache_hits", 0) + 1
            result.append(device_runtime.alias_view(base, torch_dtypes[dtype]))
            continue
        alias = pool[:required].view(torch_dtypes[dtype])
        if alias.data_ptr() != pool.data_ptr():
            raise CodegenError(f"ListenAI source root for {storage}/{dtype} copied its pool storage.")
        result.append(alias)
    return tuple(result)


__all__ = ["collect_source_roots", "materialize_source_roots"]
