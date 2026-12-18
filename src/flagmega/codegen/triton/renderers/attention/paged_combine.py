# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Paged combine."""

from __future__ import annotations

from flagmega.codegen.triton.layout.physical_access import (
    emit_local_scalar_offset,
    emit_storage_pointer,
)
from flagmega.codegen.triton.renderers.attention.layout import (
    _attention_result_access as _attention_result_access,
)
from flagmega.codegen.triton.renderers.attention.layout import (
    _attention_scalar_domain as _attention_scalar_domain,
)
from flagmega.codegen.triton.renderers.attention.paged_partial import (
    _compact_context_shards as _compact_context_shards,
)
from flagmega.codegen.triton.renderers.common import (
    _buffer,
    _mesh_coordinates,
    _next_power_of_two,
    _pointer,
    _static_shape,
    _triton_dtype,
)
from flagmega.codegen.triton.renderers.distributed.boxing import (
    _canonical_writer_active,
    _invert_split_axis,
    _linear_owner_expression,
    _single_partial_hierarchy_axis,
)
from flagmega.errors import CodegenError


def _paged_attention_combine_call(raw) -> dict[str, object]:
    partial_max = _buffer(raw, "inputs", "max_state")
    partial_sum = _buffer(raw, "inputs", "sum_state")
    partial_accumulator = _buffer(raw, "inputs", "acc_state")
    result = _buffer(raw, "outputs", "result")
    max_abi = partial_max["abi"]
    result_abi = result["abi"]
    attrs = raw.get("semantic_attrs", {})
    layout = tuple(str(value) for value in attrs["layout"])
    head_axis = layout.index("head")
    dim_axis = layout.index("dim")
    domain = _attention_scalar_domain(
        result_abi, layout, "attention_output_offsets"
    )
    shape = _static_shape(result_abi, "logical_shape")
    lane_count = int(result_abi.get("scalar_lane_count", 1))
    split_axis = int(attrs["split_hierarchy_axis"])
    partial_axis = _single_partial_hierarchy_axis(max_abi)
    if split_axis != partial_axis:
        raise CodegenError(
            "Paged-attention combine ABI disagrees with its split axis."
        )
    def state_access(abi, statistics, output_domain=domain, part="attention_part"):
        # The state may shard heads differently from the result, so derive its
        # owner and local index from the element's logical coordinates.
        hierarchy = tuple(int(v) for v in abi["distributed_type"]["placement"]["hierarchy"])
        owners = list(_mesh_coordinates(len(hierarchy)))
        owners[partial_axis] = part
        local = []
        for kind, extent, policy in zip(
            layout, _static_shape(abi, "logical_shape"),
            abi["distributed_type"]["axis_policies"], strict=True,
        ):
            coordinate = "0" if statistics and kind == "dim" else str(output_domain["global_by_kind"][kind])
            coordinate, axis_owners = _invert_split_axis(coordinate, str(extent), policy, hierarchy)
            local.append(coordinate)
            for axis, value in axis_owners:
                if axis != partial_axis:
                    owners[axis] = value
        return tuple(local), _linear_owner_expression(owners, hierarchy)

    # Each state resolves its own owner: max/sum have a unit dim extent, while a
    # dim-sharded accumulator element can live on a different owner.
    max_coordinates, owner = state_access(max_abi, True)
    sum_coordinates, sum_owner = state_access(partial_sum["abi"], True)
    accumulator_coordinates, accumulator_owner = state_access(partial_accumulator["abi"], False)
    writer_active = _canonical_writer_active(result_abi)
    portable_tile = int(raw["parameters"]["elements_per_program"])
    tile = portable_tile
    if domain["capacity"] >= 128:
        tile = max(tile, min(256, _next_power_of_two(domain["capacity"])))
    call = {
        "partial_max": emit_storage_pointer(
            max_abi, str(partial_max["runtime_argument"])
        ),
        "partial_sum": emit_storage_pointer(
            partial_sum["abi"], str(partial_sum["runtime_argument"])
        ),
        "partial_accumulator": emit_storage_pointer(
            partial_accumulator["abi"],
            str(partial_accumulator["runtime_argument"]),
        ),
        "partial_owner": owner,
        "partial_sum_owner": sum_owner,
        "partial_accumulator_owner": accumulator_owner,
        "partial_max_owner_stride": int(
            max_abi["component_stride_scalar_elements"]
        ),
        "partial_sum_owner_stride": int(
            partial_sum["abi"]["component_stride_scalar_elements"]
        ),
        "partial_accumulator_owner_stride": int(
            partial_accumulator["abi"]["component_stride_scalar_elements"]
        ),
        "partial_max_offset": emit_local_scalar_offset(
            max_abi, max_coordinates
        ),
        "partial_sum_offset": emit_local_scalar_offset(
            partial_sum["abi"], sum_coordinates
        ),
        "partial_accumulator_offset": emit_local_scalar_offset(
            partial_accumulator["abi"], accumulator_coordinates
        ),
        "result": _pointer(result),
        "output_dtype": _triton_dtype(str(result_abi["scalar_dtype"])),
        "num_query_heads": shape[head_axis],
        "head_dim": shape[dim_axis] * lane_count,
        "context_shards": int(attrs["split_count"]),
        "local_capacity": domain["capacity"],
        "active": domain["active"],
        "writer_active": writer_active,
        "head": domain["global_by_kind"]["head"],
        "dimension": domain["global_by_kind"]["dim"],
        "result_offset": domain["offset"],
        "tile": tile,
        "portable_tile": portable_tile,
    }
    if shape[layout.index("seq")] == 1 and "attention_output_offsets" not in writer_active:
        mode_domain = _attention_scalar_domain(result_abi, layout, "0")
        mode_coordinates, mode_owner = state_access(partial_sum["abi"], True, mode_domain, "0")
        call.update({
            "partial_sum_mode_owner": mode_owner,
            "partial_sum_mode_offset": emit_local_scalar_offset(partial_sum["abi"], mode_coordinates),
            "partial_sum_mode_active": mode_domain["active"],
            "compact_context_shards": _compact_context_shards(int(attrs["split_count"])),
        })
    return call


def _paged_attention_gated_combine_call(raw) -> dict[str, object]:
    result = _paged_attention_combine_call(raw)
    gate = _buffer(raw, "inputs", "gate")
    output = _buffer(raw, "outputs", "result")
    layout = tuple(raw["semantic_attrs"]["layout"])
    domain = _attention_scalar_domain(output["abi"], layout, "attention_output_offsets")
    gate_offset, _ = _attention_result_access(gate["abi"], layout, domain)
    return {**result, "gate": _pointer(gate), "gate_offset": gate_offset,
            "output_dtype": _triton_dtype(str(output["abi"]["scalar_dtype"]))}
