# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_local_scalar_offset,
    emit_logical_coordinate,
)
from flagmega.codegen.triton.renderers.common import _buffer, _local_domain, _next_power_of_two, _pointer, _static_shape
from flagmega.codegen.triton.renderers.distributed.boxing import (
    _canonical_writer_active,
    _chip_local_owner_group,
    _mesh_coordinate,
)
from flagmega.errors import CodegenError


def _greedy_sample_call(raw) -> dict[str, object]:
    logits = _buffer(raw, "inputs", "logits")
    result = _buffer(raw, "outputs", "result")
    partial_max = _buffer(raw, "workspaces", "partial_max")
    partial_index = _buffer(raw, "workspaces", "partial_index")
    logits_abi = logits["abi"]
    if raw["variant"] == "sm120_two_pass":
        batch, vocab = _static_shape(logits_abi, "logical_shape")
        tile = int(raw["parameters"]["vocab_tile"])
        partials = (vocab + tile - 1) // tile
        result_abi = result["abi"]
        if (not 1 <= batch <= 6
                or _static_shape(logits_abi, "local_capacity_shape") != (batch, vocab)
                or tuple(logits_abi["scalar_storage_strides"]) != (vocab, 1)
                or logits_abi["owner_count"] != 1 or result_abi["owner_count"] != 1
                or _static_shape(result_abi, "local_capacity_shape") != (batch,)
                or tuple(result_abi["scalar_storage_strides"]) != (1,)
                or any(_static_shape(b["abi"], "local_capacity_shape") != (batch, partials)
                       or tuple(b["abi"]["scalar_storage_strides"]) != (partials, 1)
                       for b in (partial_max, partial_index))):
            raise CodegenError("Ordinary greedy sampling requires complete contiguous logits and workspaces.")
        return dict(logits=_pointer(logits), result=_pointer(result), partial_max=_pointer(partial_max),
                    partial_index=_pointer(partial_index), vocab_size=vocab, tile=tile, partials=partials,
                    batch=batch, finalize_tile=_next_power_of_two(partials))
    local_shape = _static_shape(logits_abi, "local_capacity_shape")
    coordinates = ("batch_local", "vocab_offsets")
    output_domain = _local_domain(result["abi"], "result_batch")
    distributed = logits_abi.get("distributed_type")
    hierarchy = tuple(distributed["placement"]["hierarchy"]) if isinstance(distributed, Mapping) else ()
    vocab_split_axes = set()
    if isinstance(distributed, Mapping):
        policies = distributed.get("axis_policies", ())
        vocab_policy = policies[1] if len(policies) > 1 else {}
        if vocab_policy.get("kind") == "split":
            for stage in vocab_policy.get("stages", ()):
                vocab_split_axes.update(int(axis) for axis in stage.get("hierarchy_axes", ()))
    levels = (
        str(distributed.get("placement", {}).get("hierarchy_levels", ""))
        if isinstance(distributed, Mapping) else ""
    ) or "b" * len(hierarchy)
    if any(levels[axis] in {"c", "d"} for axis in vocab_split_axes):
        raise CodegenError(
            "Greedy distributed_argmax cannot reduce a logits split across "
            "device/node placement axes without a remote partial reduction."
        )
    partial_owner_index, partial_owner_count = _chip_local_owner_group(
        logits_abi, prod(hierarchy, start=1),
    )
    single_owner = raw["parameters"].get("single_owner", False)
    if single_owner and partial_owner_count != 1:
        raise CodegenError("Local argmax requires all logits in one CTA owner.")
    block_axes = tuple(axis for axis, level in enumerate(levels) if level not in {"c", "d"})
    owner_coordinates = tuple(
        f"((greedy_owners // {prod(hierarchy[inner] for inner in block_axes if inner > axis)}) % {extent})"
        if axis in block_axes else _mesh_coordinate(axis, len(hierarchy))
        for axis, extent in enumerate(hierarchy)
    )
    return {
        "single_owner": single_owner,
        "logits": _pointer(logits),
        "result": _pointer(result),
        "partial_max": _pointer(partial_max),
        "partial_index": _pointer(partial_index),
        "partial_owner_count": partial_owner_count,
        "partial_owner_index": partial_owner_index,
        "local_capacity": local_shape[-1],
        "batch_capacity": local_shape[0],
        "active": " & ".join(
            f"(({coordinate}) < ({emit_active_extent(logits_abi, axis)}))"
            for axis, coordinate in enumerate(coordinates)
        ),
        "logical_index": emit_logical_coordinate(logits_abi, 1, coordinates),
        "logits_offset": emit_local_scalar_offset(
            logits_abi, coordinates
        ),
        "partial_batch_logical": emit_logical_coordinate(
            logits_abi, 0, ("partial_batch", "0"), shard_coordinates=owner_coordinates or None,
        ),
        "result_capacity": output_domain["capacity"],
        "result_active": output_domain["active"],
        "result_logical_batch": output_domain["logical_coordinates"][0],
        "result_offset": emit_local_scalar_offset(result["abi"], output_domain["local_coordinates"]),
        "result_writer": _canonical_writer_active(result["abi"]),
        "vocab_size": _static_shape(logits_abi, "logical_shape")[-1],
        "tile": int(raw["parameters"]["vocab_tile"]),
    }
