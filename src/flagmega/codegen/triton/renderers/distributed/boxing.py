# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Distributed call rendering for bufferized Triton."""

from __future__ import annotations

from collections.abc import (
    Mapping,
    Sequence,
)
from math import prod

from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_global_scalar_offset,
    emit_local_scalar_offset,
    emit_logical_coordinate,
    emit_owner_base,
    emit_remote_storage_pointer,
    emit_storage_pointer,
)
from flagmega.codegen.triton.renderers.common import (
    _bounded_vector_tile,
    _flattened_buffers,
    _mesh_coordinates,
    _pointer,
    _scalar_expression,
    _static_shape,
    _triton_dtype,
    _unflattened_coordinates,
)
from flagmega.errors import CodegenError
from flagmega.ir import (
    block_owner_axes,
    boxing_crossing_chip_axes,
    is_local_shard_subview,
    type_from_data,
)


def _boxing_call(raw) -> dict[str, object]:
    from flagmega.codegen.triton.layout.fusion import decode_fusion_attrs, emit_body, raw_semantics
    from flagmega.ir.fusion.op_fusion import has_ops

    sources = _flattened_buffers(raw, "inputs")
    results = _flattened_buffers(raw, "outputs")
    transitions = tuple(
        str(value) for value in raw["parameters"].get("leaf_transitions", ())
    )
    if len(sources) != len(results) or len(sources) != len(transitions):
        raise CodegenError(
            "TIR Boxing leaf transitions must match its flattened input/output "
            f"buffers: {len(transitions)} != {len(sources)} != {len(results)}."
        )
    base_type = None
    attrs = decode_fusion_attrs(raw["semantic_attrs"])
    if has_ops(attrs):
        attrs, base, _ = raw_semantics(raw)
        base_type = base.type
        if len(sources) != 1:
            raise CodegenError("Numeric Boxing PostOps require one tensor leaf.")
    leaves = tuple(
        _boxing_leaf(source, result, transition, raw, target_type=base_type)
        for source, result, transition in zip(
            sources, results, transitions, strict=True
        )
    )
    if base_type is not None:
        body, = attrs["post_ops"]
        for leaf in leaves:
            if leaf["reduction"]:
                raise CodegenError("Numeric Boxing PostOps cannot cross a partial reduction.")
            source = leaf["source"] if leaf.get("source_is_scalar") else "boxing_value"
            lines, value = emit_body(body, source, "_fm_boxing_post")
            leaf.update(fusion_post_lines=lines, fusion_post_value=value)
    # Preserve the convenient scalar-leaf descriptor fields used by existing
    # diagnostics while making tuple leaves first-class for source emission.
    return {**(leaves[0] if len(leaves) == 1 else {}), "leaves": leaves}


def _boxing_leaf(source, result, transition: str, raw, *, target_type=None) -> dict[str, object]:
    source_abi = source["abi"]
    result_abi = result["abi"]
    if transition not in {
        "identity", "tensor_load", "tensor_store", "gather_reduce_scatter",
    }:
        raise CodegenError(f"TIR Boxing has unknown leaf transition {transition!r}.")
    if _has_partial(result_abi):
        raise CodegenError(
            "TIR Boxing cannot create a partial value from a materialized source."
        )
    source_lanes = int(source_abi["scalar_lane_count"])
    result_lanes = int(result_abi["scalar_lane_count"])
    if (
        source_lanes != result_lanes
        or tuple(source_abi.get("scalar_lane_shape", ()))
        != tuple(result_abi.get("scalar_lane_shape", ()))
    ):
        raise CodegenError("TIR Boxing source/result vector lanes must match.")
    source_is_scalar = str(source_abi.get("storage")) == "scalar"
    result_is_scalar = str(result_abi.get("storage")) == "scalar"
    if source_is_scalar or result_is_scalar:
        if (
            not source_is_scalar
            or result_is_scalar
            or transition != "tensor_load"
            or source_lanes != 1
            or _static_shape(source_abi, "logical_shape")
            or _static_shape(result_abi, "logical_shape")
        ):
            raise CodegenError(
                "Scalar Boxing only supports tensor_load from one rank-zero "
                "runtime/compile-time value into a materialized rank-zero tensor."
            )
        result_offset = (
            emit_global_scalar_offset(result_abi, ())
            if str(result_abi.get("coordinate_space")) == "canonical_global"
            else emit_local_scalar_offset(result_abi, ())
        )
        return {
            "transition": transition,
            "reduction": False,
            "mode": "scalar_load",
            "source_is_scalar": True,
            "source": _scalar_expression(source),
            "result": _pointer(result),
            "capacity": 1,
            "source_offset": "0",
            "result_offset": result_offset,
            "active": "True",
            "writer_active": _canonical_writer_active(result_abi),
            "tile": 1,
        }
    if _has_partial(source_abi):
        return _partial_boxing_leaf(
            source, result, transition, raw, lane_count=source_lanes
        )
    source_space = str(source_abi["coordinate_space"])
    result_space = str(result_abi["coordinate_space"])
    crossing = _boxing_leaf_crossing_chip_axes(source_abi, result_abi, target_type=target_type)
    mode, iteration_abi, logical_abi = _boxing_iteration_domain(
        crossing, result_space, result_abi, source_space, transition, source_abi, target_type, source
    )
    local_shape = _static_shape(iteration_abi, "local_capacity_shape")
    scalar_capacity = prod(local_shape, start=1) * source_lanes
    physical_flat = (
        "boxing_offsets"
        if source_lanes == 1
        else f"((boxing_offsets) // {source_lanes})"
    )
    lane_coordinate = (
        None
        if source_lanes == 1
        else f"((boxing_offsets) % {source_lanes})"
    )
    local_coordinates = _unflattened_coordinates(local_shape, physical_flat)
    active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(iteration_abi, axis)}))"
        for axis, coordinate in enumerate(local_coordinates)
    ) or "True"
    logical_coordinates = tuple(
        emit_logical_coordinate(logical_abi, axis, local_coordinates)
        for axis in range(len(local_shape))
    )
    remote = (
        _cross_chip_boxing_source(
            source_abi, crossing, mode=mode,
            logical_coordinates=logical_coordinates,
            lane_coordinate=lane_coordinate,
        )
        if crossing else {}
    )
    source_pointer = _pointer(source)
    if crossing:
        remote["remote_local_base"] = emit_storage_pointer(
            source_abi, str(source["runtime_argument"])
        )
        source_offset = remote["remote_source_offset"]
    elif mode == "local_gather":
        source_offset = _owner_local_operand_offset(source_abi, logical_coordinates, lane_coordinate)
    elif mode == "chip_gather":
        from flagmega.codegen.triton.layout.cooperative_access import chip_peer_pointer
        source_coordinates, owner_coordinates, _ = _source_owner_coordinates(source_abi, logical_coordinates)
        source_pointer = chip_peer_pointer(source, owner_coordinates, owner="Boxing chip gather")
        source_offset = emit_local_scalar_offset(source_abi, source_coordinates,
            lane_coordinate=lane_coordinate, shard_coordinates=owner_coordinates)
    elif mode in {"scatter", "local_copy"}:
        source_offset = emit_local_scalar_offset(
            source_abi, local_coordinates, lane_coordinate=lane_coordinate
        )
    else:
        source_offset = emit_global_scalar_offset(
            source_abi, logical_coordinates, lane_coordinate=lane_coordinate
        )
    if mode in {"gather", "local_copy", "local_gather", "chip_gather"}:
        result_offset = emit_local_scalar_offset(
            result_abi, local_coordinates, lane_coordinate=lane_coordinate
        )
    else:
        result_offset = emit_global_scalar_offset(
            result_abi, logical_coordinates, lane_coordinate=lane_coordinate
        )
    return {
        "transition": transition,
        "reduction": False,
        "mode": mode,
        "source": source_pointer,
        "result": _pointer(result),
        "capacity": scalar_capacity,
        "source_offset": source_offset,
        "result_offset": result_offset,
        "active": active,
        **remote,
        "writer_active": (
            _canonical_writer_active(result_abi, iteration_abi=iteration_abi)
            if result_space == "canonical_global"
            else "True"
        ),
        "tile": _bounded_vector_tile(
            raw["parameters"]["tile"], scalar_capacity, name="Boxing tile"
        ),
    }


def _boxing_iteration_domain(
    crossing, result_space, result_abi, source_space, transition, source_abi, target_type, source
):
    if crossing:
        # A source-domain scatter only visits this chip's own elements. Each
        # private destination instance needs the complete destination region,
        # so peer reads must invert the source map from destination coordinates.
        mode = "canonical_copy" if result_space == "canonical_global" else "gather"
        iteration_abi = result_abi
        logical_abi = result_abi
    elif result_space == "canonical_global" and (
        source_space in {"local", "parent_shard_local"}
        or (transition == "tensor_store" and result_abi.get("memory_sharing_scope") == "chip")
    ):
        # Publication into shared canonical storage visits the source's
        # semantic shard. A private allocation may have canonical addresses
        # without holding current values outside that shard; iterating the
        # destination would publish stale values from other CTAs' regions.
        mode = "scatter"
        iteration_abi = source_abi
        logical_abi = source_abi
    elif source_space == "canonical_global" and result_space == "local":
        mode = "gather"
        iteration_abi = result_abi
        logical_abi = result_abi
    elif source_space == "canonical_global" and result_space == "canonical_global":
        mode = "canonical_copy"
        iteration_abi = result_abi
        logical_abi = result_abi
    elif _boxing_is_local_narrowing(source_abi, result_abi, target_type=target_type):
        mode = "local_gather"
        iteration_abi = result_abi
        logical_abi = result_abi
    elif (source_abi.get("storage_kind") in {"compact_per_owner", "compact_per_chip"}
          and source_abi.get("memory_sharing_scope") == "chip"
          and result_space == "local"):
        from flagmega.codegen.triton.layout.cooperative_access import require_chip_shared
        require_chip_shared(source, "value", owner="Boxing chip gather")
        mode = "chip_gather"
        iteration_abi = result_abi
        logical_abi = result_abi
    else:
        source_mapping = tuple(source_abi["logical_coordinate_expressions"])
        result_mapping = tuple(result_abi["logical_coordinate_expressions"])
        if (
            source_mapping != result_mapping
            or tuple(source_abi["local_capacity_shape"])
            != tuple(result_abi["local_capacity_shape"])
        ):
            raise CodegenError(
                "Compact-to-compact Boxing with different owner maps requires "
                "an explicit routed transfer lowering."
            )
        mode = "local_copy"
        iteration_abi = source_abi
        logical_abi = source_abi
    return mode, iteration_abi, logical_abi


def _boxing_is_local_narrowing(source_abi, result_abi, *, target_type=None):
    """Prove containment before inverting a compact source's owner map."""
    types = []
    for abi in (source_abi, result_abi):
        if abi.get("coordinate_space") not in {"local", "parent_shard_local"}:
            return False
        data = abi.get("distributed_type")
        if not isinstance(data, Mapping) or data.get("kind") != "distributed":
            return False
        types.append(type_from_data(data))
    return is_local_shard_subview(types[0], target_type or types[1])


_REMOTE_PEER_VARIABLE = "boxing_peer"


def _boxing_leaf_crossing_chip_axes(source_abi, result_abi, *, target_type=None) -> tuple[int, ...]:
    """Chip axes whose peer instances one leaf must read, from its ABIs.

    Every chip owns a private instance of a distributed buffer at identical
    pool offsets, so a leaf whose destination region is not contained in the
    same chip's source region has to address the peers explicitly.
    """

    source = source_abi.get("distributed_type")
    if not isinstance(source, Mapping) or source.get("kind") != "distributed":
        return ()
    source_type = type_from_data(source)
    result = result_abi.get("distributed_type")
    result_type = (
        type_from_data(result)
        if isinstance(result, Mapping) and result.get("kind") == "distributed"
        # Boxing preserves the logical tensor, so a plain destination is the
        # source's logical type: it is materialized whole on every chip.
        else source_type.tensor
    )
    return boxing_crossing_chip_axes(source_type, target_type or result_type)


def _placement_abi(abi: Mapping[str, object]) -> tuple[tuple[int, ...], str]:
    distributed = abi.get("distributed_type")
    placement = (
        None if not isinstance(distributed, Mapping) else distributed.get("placement")
    )
    if not isinstance(placement, Mapping):
        raise CodegenError("Cross-chip Boxing source has no placement ABI.")
    hierarchy = tuple(int(value) for value in placement.get("hierarchy", ()))
    levels = str(placement.get("hierarchy_levels", ""))
    if not hierarchy or len(levels) != len(hierarchy):
        raise CodegenError("Cross-chip Boxing placement ABI is incomplete.")
    return hierarchy, levels


def _group_member_coordinates(
    hierarchy: tuple[int, ...], axes: tuple[int, ...], member: str
) -> tuple[str, ...]:
    """Decompose a dense group ordinal into per-axis placement coordinates."""

    coordinates: dict[int, str] = {}
    remaining = f"({member})"
    for position, axis in enumerate(reversed(axes)):
        extent = hierarchy[axis]
        is_most_major = position == len(axes) - 1
        coordinates[axis] = (
            remaining if is_most_major else f"(({remaining}) % {extent})"
        )
        if not is_most_major:
            remaining = f"(({remaining}) // {extent})"
    return tuple(coordinates[axis] for axis in axes)


def _replicated_owner_coordinates(
    hierarchy: tuple[int, ...], levels: str
) -> list[str]:
    """Owner coordinates for axes that do not distinguish source components.

    A block axis' owners share one chip instance, so any of their components
    holds the replicated value.  A chip/node axis does not: owner ``0``'s
    component only exists inside chip ``0``'s instance, so a replicated chip
    axis must keep this chip's own coordinate.
    """

    mesh = _mesh_coordinates(len(hierarchy))
    return [
        mesh[axis] if levels[axis] in {"c", "d"} else "0"
        for axis in range(len(hierarchy))
    ]


def _source_owner_coordinates(
    abi,
    logical_coordinates,
    *,
    group_coordinates: Mapping[int, str] | None = None,
):
    """Invert a value's owner map into local and owner-coordinate expressions.

    ``group_coordinates`` pins the axes whose owner a reduction group selects
    explicitly: a partial axis' component is chosen by the group member, not by
    the logical coordinate, so the caller's expression replaces this chip's own
    coordinate on those axes.
    """

    distributed = abi["distributed_type"]
    hierarchy, levels = _placement_abi(abi)
    owner_coordinates = _replicated_owner_coordinates(hierarchy, levels)
    for axis, coordinate in (group_coordinates or {}).items():
        if axis < 0 or axis >= len(hierarchy):
            raise CodegenError("Owner group axis is outside its placement.")
        owner_coordinates[axis] = coordinate
    exclusive = distributed.get("exclusive")
    if isinstance(exclusive, Mapping):
        # An E value exists only on its selected owner, so a reader outside
        # that owner group addresses the owner's coordinates, not its own.
        axes = tuple(int(value) for value in exclusive.get("axes", ()))
        owners = exclusive.get("owner_coordinates")
        owners = (0,) * len(axes) if owners is None else tuple(int(value) for value in owners)
        if not axes or len(axes) != len(owners) or any(
            axis < 0 or axis >= len(hierarchy) for axis in axes
        ):
            raise CodegenError("Cross-chip Boxing source has invalid E owner axes.")
        for axis, owner in zip(axes, owners, strict=True):
            owner_coordinates[axis] = str(owner)
    coordinates = []
    for coordinate, extent, policy in zip(
        logical_coordinates, _static_shape(abi, "logical_shape"),
        distributed["axis_policies"], strict=True,
    ):
        local, owners = _invert_split_axis(coordinate, str(extent), policy, hierarchy)
        coordinates.append(local)
        for axis, owner in owners:
            owner_coordinates[axis] = owner
    return tuple(coordinates), owner_coordinates, hierarchy


def _device_rank_expression(
    hierarchy: tuple[int, ...], levels: str, owner_coordinates
) -> tuple[str, int]:
    """Linearize chip coordinates into one owner's FlagCX device rank.

    ``_mesh_context`` derives every ``c`` coordinate from that rank with these
    strides, so this expression inverts the generated ``shard_coord``
    definitions and keeps both sides of the ABI in agreement.
    """

    axes = [
        axis
        for axis, level in enumerate(levels)
        if level == "c" and hierarchy[axis] > 1
    ]
    terms = []
    for position, axis in enumerate(axes):
        stride = prod((hierarchy[other] for other in axes[position + 1:]), start=1)
        coordinate = owner_coordinates[axis]
        terms.append(
            f"({coordinate})" if stride == 1 else f"({coordinate}) * {stride}"
        )
    extent = prod((hierarchy[axis] for axis in axes), start=1)
    return (" + ".join(terms) if terms else "0"), extent


def _cross_chip_remote_source(
    source_abi: Mapping[str, object],
    crossing: tuple[int, ...],
    *,
    peer_expression: str,
    peer_count: int,
    window_byte_offset: str = "boxing_source_byte_offset",
) -> dict[str, object]:
    """Describe the peer-instance read one crossing leaf has to perform."""

    _, levels = _placement_abi(source_abi)
    node_axes = tuple(axis for axis in crossing if levels[axis] == "d")
    if node_axes:
        raise CodegenError(
            "A Boxing that reads a peer node's instance requires an inter-node "
            f"transfer; placement axes {node_axes} are node level."
        )
    if peer_count <= 1:
        raise CodegenError(
            "A cross-chip Boxing requires a chip axis with several owners."
        )
    return {
        "remote_source": emit_remote_storage_pointer(
            source_abi, peer=peer_expression,
            window_byte_offset=window_byte_offset,
        ),
        "remote_peers": peer_count,
        "remote_value_type": _triton_dtype(str(source_abi["scalar_dtype"])),
        # The peer instances are addressed inside one FlagCX symmetric window,
        # so the runtime has to register this pool as that window.
        "remote_window_pool": str(source_abi.get("memory_space")),
    }


def _split_hierarchy_axes(distributed: Mapping[str, object]) -> set[int]:
    """Placement axes whose owners hold different elements of a value."""

    return {
        int(axis)
        for policy in distributed.get("axis_policies", ())
        if isinstance(policy, Mapping) and policy.get("kind") == "split"
        for stage in policy.get("stages", ())
        for axis in stage.get("hierarchy_axes", ())
    }


def _split_stage_map(
    distributed: Mapping[str, object],
) -> dict[int, tuple[int, object]]:
    """Map each split placement axis to its tensor axis and distribution."""

    result: dict[int, tuple[int, object]] = {}
    for tensor_axis, policy in enumerate(distributed.get("axis_policies", ())):
        if not isinstance(policy, Mapping) or policy.get("kind") != "split":
            continue
        for stage in policy.get("stages", ()):
            if not isinstance(stage, Mapping):
                continue
            distribution = stage.get("distribution")
            key = (
                None
                if not isinstance(distribution, Mapping)
                else tuple(sorted(distribution.items(), key=lambda item: item[0]))
            )
            for axis in stage.get("hierarchy_axes", ()):
                result[int(axis)] = (tensor_axis, key)
    return result


def _relayouts_destination_owners(
    source_abi: Mapping[str, object],
    result_abi: Mapping[str, object],
) -> bool:
    """Whether the destination's split owner map differs from the source's.

    A block axis the destination splits names one writer per owner: that owner
    holds those elements and every later reader addresses them through the same
    map.  A source-domain sweep instead assigns elements to blocks by the
    *source's* map, so on such an axis it elects the wrong writer -- either a
    block that owned those elements before the relayout, or (when the axis is
    in the reduction group) a single elected block standing in for owners the
    destination still distinguishes.  Both leave each block reading elements a
    peer wrote, while the hazard analysis reads the declared destination type,
    sees one consistent owner map, and proves a block-local hazard that needs
    no chip rendezvous.

    An axis the destination leaves broadcast is not affected: every owner there
    holds every element, so the elected writer is a valid one.
    """

    source_distribution = source_abi.get("distributed_type")
    result_distribution = result_abi.get("distributed_type")
    if not isinstance(source_distribution, Mapping) or not isinstance(
        result_distribution, Mapping
    ):
        return False
    if source_distribution.get("placement") != result_distribution.get("placement"):
        return False
    try:
        hierarchy, levels = _placement_abi(source_abi)
    except CodegenError:
        return False
    source_stages = _split_stage_map(source_distribution)
    result_stages = _split_stage_map(result_distribution)
    return any(
        axis in result_stages and source_stages.get(axis) != result_stages[axis]
        for axis in range(len(hierarchy))
        if levels[axis] == "b" and hierarchy[axis] > 1
    )


def _partial_group_axis_split(
    hierarchy: tuple[int, ...], levels: str, axes: tuple[int, ...]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Separate a reduction group into peer-chip axes and same-chip axes."""

    chip = tuple(
        axis
        for axis in axes
        if levels[axis] in {"c", "d"} and hierarchy[axis] > 1
    )
    return chip, tuple(axis for axis in axes if axis not in set(chip))


def _element_selected_chip_axes(
    source_abi: Mapping[str, object],
    crossing: tuple[int, ...],
    *,
    axes: tuple[int, ...],
) -> tuple[int, ...]:
    """Crossing chip axes the reduction group does not contain.

    A crossing chip axis inside the group makes every peer contribute to the
    same destination element, so the leaf still enumerates its destination by
    enumerating its own source region.  An axis outside the group instead picks
    one source chip per destination element, and then this chip's source region
    names only its own share of that destination: the leaf has to iterate the
    destination domain.  Which domain is iterated is decided before the leaf's
    offsets are built, so the two kinds are told apart here.
    """

    if not crossing:
        return ()
    hierarchy, levels = _placement_abi(source_abi)
    group = set(_partial_group_axis_split(hierarchy, levels, axes)[0])
    return tuple(axis for axis in crossing if axis not in group)


def _element_selected_partial_source(
    source_abi: Mapping[str, object],
    crossing: tuple[int, ...],
    *,
    axes: tuple[int, ...],
    routed: bool,
    logical_coordinates,
    peer_variable: str = _REMOTE_PEER_VARIABLE,
    window_byte_offset: str = "boxing_source_byte_offset",
) -> tuple[dict[str, object], tuple[int, ...], None]:
    """Remote descriptor of a partial leaf whose peers hold distinct elements.

    When no member of the reduction group lives on a peer chip, the crossing
    axes split the source instead: one destination element is a reduction over
    a single chip's components, and which chip that is follows from the
    element's logical coordinate.  The peer loop therefore visits each chip once
    and a per-element predicate keeps the elements it owns, while the group is
    reduced inside that peer's instance exactly as a chip-local leaf reduces its
    own.  The component index stays the caller's routed decomposition: only the
    pool the group is read from changes.
    """

    hierarchy, levels = _placement_abi(source_abi)
    split = _split_hierarchy_axes(source_abi["distributed_type"])
    unselected = tuple(axis for axis in crossing if axis not in split)
    if unselected:
        raise CodegenError(
            "A partial Boxing that reads peer chips must either reduce those "
            f"peers or split its source over them, but placement axes "
            f"{unselected} do neither."
        )
    if not routed:
        raise CodegenError(
            "A partial Boxing whose source chip varies per element must iterate "
            "its destination domain to reach every element of it."
        )
    _, owner_coordinates, _ = _source_owner_coordinates(
        source_abi, logical_coordinates
    )
    rank, extent = _device_rank_expression(hierarchy, levels, owner_coordinates)
    return (
        {
            # Each element selects its own source chip, so the peer loop visits
            # every chip and a mask keeps the elements this iteration owns.  A
            # peer holding none of them contributes the reduction's neutral,
            # which is the identity of the combine, so the sweep is exact.
            "remote_owner": rank,
            **_cross_chip_remote_source(
                source_abi, crossing,
                peer_expression=peer_variable, peer_count=extent,
                window_byte_offset=window_byte_offset,
            ),
        },
        # The whole group is reduced inside the selected peer's instance.
        axes,
        None,
    )


def _cross_chip_partial_source(
    source_abi: Mapping[str, object],
    crossing: tuple[int, ...],
    *,
    axes: tuple[int, ...],
    routed: bool,
    logical_coordinates,
    member_variable: str,
    peer_variable: str = _REMOTE_PEER_VARIABLE,
    window_byte_offset: str = "boxing_source_byte_offset",
) -> tuple[dict[str, object], tuple[int, ...], tuple[str, str] | None]:
    """Remote descriptor, same-chip group axes, and (base, member) owner offsets.

    A partial value's components are one per placement owner, but only the
    owners of one chip are materialized inside that chip's instance.  When the
    reduction group itself spans chips, the reduction runs as a scalar loop over
    the group's chip members - one peer instance per iteration - with the
    group's remaining (block) owners reduced inside each instance as before.
    When it does not, the crossing axes select one peer per destination element
    instead; a ``None`` offset pair asks the caller for its own owner
    decomposition. The base follows each output element; only the member
    varies along the reduction axis. They must not share one vector index:
    broadcasting a value-dependent owner onto the reduction axis creates
    a value-by-value cross product instead of one address per group member.
    """

    hierarchy, levels = _placement_abi(source_abi)
    chip_axes, local_axes = _partial_group_axis_split(hierarchy, levels, axes)
    if not chip_axes:
        return _element_selected_partial_source(
            source_abi, crossing, axes=axes, routed=routed,
            logical_coordinates=logical_coordinates,
            peer_variable=peer_variable, window_byte_offset=window_byte_offset,
        )
    outside = tuple(axis for axis in crossing if axis not in set(chip_axes))
    if outside:
        raise CodegenError(
            "A partial Boxing that reads peer chips must select its peers from "
            f"its reduction group, but placement axes {outside} "
            "cross chips outside it."
        )
    element_selected = tuple(
        axis
        for axis in sorted(_split_hierarchy_axes(source_abi["distributed_type"]))
        if levels[axis] == "c" and hierarchy[axis] > 1 and axis not in set(chip_axes)
    )
    if element_selected:
        # ``shard_id`` is a scalar, so one loop iteration reads one peer for
        # every element of the tile. A split chip axis outside the group would
        # need a different peer per element while reducing, which is a separate
        # lowering rather than a variation of this loop.
        raise CodegenError(
            "A partial Boxing cannot reduce peer chips while placement axes "
            f"{element_selected} select a source chip per element."
        )
    chip_coordinates = dict(
        zip(
            chip_axes,
            _group_member_coordinates(hierarchy, chip_axes, peer_variable),
            strict=True,
        )
    )
    if routed:
        # A routed destination selects the source owner per logical element, so
        # its split axes come from the inversion rather than from this chip.
        _, owner_coordinates, _ = _source_owner_coordinates(
            source_abi, logical_coordinates, group_coordinates=chip_coordinates,
        )
    else:
        # A matching map reduces this chip's own region: every axis outside the
        # group keeps the reader's own coordinate.
        owner_coordinates = list(_mesh_coordinates(len(hierarchy)))
        for axis, coordinate in chip_coordinates.items():
            owner_coordinates[axis] = coordinate
    # Only chip axes choose the instance, so the rank is complete before the
    # group's in-instance owners are substituted.
    rank, _ = _device_rank_expression(hierarchy, levels, owner_coordinates)
    if any(
        coordinate in rank
        for coordinate in _mesh_coordinates(len(hierarchy))
    ):
        # A chip axis outside the group keeps this reader's own coordinate, so
        # the rank is a runtime i64 mesh value and needs the i32 shard-id
        # narrowing. A rank built only from the unrolled peer ordinal stays a
        # Python integer, which selects the compile-time shard-id lowering.
        rank = f"({rank}).to(tl.int32)"
    member_coordinates = ["0"] * len(hierarchy)
    for axis, coordinate in zip(
        local_axes,
        _group_member_coordinates(hierarchy, local_axes, member_variable),
        strict=True,
    ):
        owner_coordinates[axis] = "0"
        member_coordinates[axis] = coordinate
    component_base = _physical_component_owner(source_abi, owner_coordinates, hierarchy)
    component_member = (
        _physical_component_owner(source_abi, member_coordinates, hierarchy)
        if local_axes else member_variable
    )
    return (
        _cross_chip_remote_source(
            source_abi, crossing,
            peer_expression=rank,
            peer_count=prod((hierarchy[axis] for axis in chip_axes), start=1),
            window_byte_offset=window_byte_offset,
        ),
        local_axes,
        (component_base, component_member),
    )


def _cross_chip_boxing_source(
    source_abi: Mapping[str, object],
    crossing: tuple[int, ...],
    *,
    mode: str,
    logical_coordinates,
    lane_coordinate: str | None,
) -> dict[str, object]:
    """Remote-read descriptor and source offset for a non-reduction leaf."""

    if mode not in {"gather", "canonical_copy"}:
        raise CodegenError(
            "A Boxing leaf that reads peer chips must iterate its destination "
            f"domain, but mode {mode!r} iterates its source."
        )
    storage_kind = str(source_abi.get("storage_kind"))
    if storage_kind not in {
        "canonical_global", "compact_local", "compact_per_owner", "compact_per_chip",
    }:
        raise CodegenError(
            "A cross-chip Boxing source has unsupported storage kind "
            f"{storage_kind!r}."
        )
    local_coordinates, owner_coordinates, hierarchy = _source_owner_coordinates(
        source_abi, logical_coordinates
    )
    if str(source_abi.get("coordinate_space")) == "canonical_global":
        # Canonical storage keeps every logical element at the same offset on
        # every chip, so the peer's instance needs no coordinate inversion.
        offset = emit_global_scalar_offset(
            source_abi, logical_coordinates, lane_coordinate=lane_coordinate
        )
    else:
        offset = emit_local_scalar_offset(
            source_abi, local_coordinates, lane_coordinate=lane_coordinate,
            shard_coordinates=owner_coordinates,
        )
        if storage_kind in {"compact_per_owner", "compact_per_chip"}:
            if storage_kind == "compact_per_chip":
                storage_type = type_from_data(
                    source_abi.get("distributed_backing_type") or source_abi["distributed_type"]
                )
                axes = block_owner_axes(storage_type)
                owner = (_linear_owner_expression(
                    [owner_coordinates[axis] for axis in axes],
                    tuple(hierarchy[axis] for axis in axes),
                ) if axes else "0")
            else:
                owner = _linear_owner_expression(owner_coordinates, hierarchy)
            # The peer pointer addresses the table base. Select the physical
            # component belonging to this element before its dense local offset.
            base = emit_owner_base(source_abi, "0", owner_index=owner)
            offset = f"({base} + ({offset}))"
    _, levels = _placement_abi(source_abi)
    rank, extent = _device_rank_expression(hierarchy, levels, owner_coordinates)
    return {
        "remote_source_offset": offset,
        # Each element selects its own source chip, so the peer loop visits
        # every chip and a mask keeps the elements this iteration owns.
        "remote_owner": rank,
        **_cross_chip_remote_source(
            source_abi, crossing,
            peer_expression=_REMOTE_PEER_VARIABLE, peer_count=extent,
        ),
    }


def _partial_boxing_leaf(
    source,
    result,
    transition: str,
    raw,
    *,
    lane_count: int,
) -> dict[str, object]:
    from flagmega.codegen.triton.kernels.distributed.distributed_boxing.reduction import (
        partial_reduction_context,
    )

    source_abi = source["abi"]
    result_abi = result["abi"]
    if transition != "gather_reduce_scatter":
        raise CodegenError(
            "A partial Boxing source requires gather_reduce_scatter."
        )
    if str(source_abi.get("storage_kind")) not in {"compact_per_owner", "compact_per_chip"}:
        raise CodegenError(
            "Partial Boxing requires one compact source component per owner."
        )
    # A plain tensor also exposes the complete logical address space, even
    # though its distributed-storage enum is compact_local. Physical sharing
    # distinguishes one chip-wide tensor from a private full-shaped replica.
    canonical_result = str(result_abi.get("storage_kind")) == "canonical_global" or (
        result_abi.get("distributed_type") is None
        and result_abi.get("coordinate_space") == "canonical_global"
        and result_abi.get("memory_sharing_scope") == "chip"
    )
    routed = False
    if not canonical_result:
        # A private destination needs the reduced value on every owner, not
        # just the unique writer used for shared canonical storage. Matching
        # logical maps permit the same source-group reduction directly into
        # its local (or parent-backed local) destination coordinates.
        source_distribution = source_abi.get("distributed_type") or {}
        result_distribution = result_abi.get("distributed_type") or {}
        matching_placement = (
            not result_distribution
            or source_distribution.get("placement") == result_distribution.get("placement")
        )
        matching_map = all(
            tuple(source_abi[key]) == tuple(result_abi[key])
            for key in (
                "local_capacity_shape", "logical_coordinate_expressions", "active_shape_expressions",
            )
        )
        if (
            str(result_abi.get("coordinate_space")) not in {"local", "parent_shard_local", "canonical_global"}
            or not matching_placement
        ):
            raise CodegenError(
                "Partial Boxing requires a destination on the source placement."
            )
        routed = not matching_map
    elif _relayouts_destination_owners(source_abi, result_abi):
        # Addressing shared canonical storage by logical coordinate makes a
        # source-domain sweep write every byte of the destination, so the bytes
        # look complete.  But the sweep writes them under the *source's* owner
        # map, so a destination axis the source splits differently gets its
        # elements from the wrong block.  Every later reader addresses the
        # destination's map, and the hazard analysis -- reading the declared
        # destination type -- proves a block-local hazard, so no chip
        # rendezvous separates them.  Enumerating the destination keeps each
        # block the writer of its own shard, which is what the result type
        # promises its readers.
        routed = True
    if raw.get("facts", {}).get("require_cooperative_remote_reduce", False):
        if not canonical_result or result_abi.get("memory_sharing_scope") != "chip":
            raise CodegenError("Cooperative peer reduction requires a chip-shared canonical result.")
        # The selected implementation assigns disjoint destination tiles to
        # CTAs, independently of the source's split owners. Derive peer and
        # component addresses from those destination coordinates; changing
        # only the loop stride would keep the executing CTA's source shard.
        routed = True
    owner_stride = int(source_abi.get("component_stride_scalar_elements", 0))
    if owner_stride <= 0:
        raise CodegenError("Partial Boxing source has no owner component stride.")
    distributed = source_abi.get("distributed_type")
    assert isinstance(distributed, Mapping)
    partial = distributed.get("partial")
    assert isinstance(partial, Mapping)
    axes = tuple(int(value) for value in partial.get("axes", ()))
    placement = distributed.get("placement")
    if not isinstance(placement, Mapping):
        raise CodegenError("Partial Boxing source has no placement ABI.")
    hierarchy = tuple(int(value) for value in placement.get("hierarchy", ()))
    if source_abi.get("storage_kind") == "compact_per_chip" and any(
        str(placement.get("hierarchy_levels", ""))[axis] == "b" for axis in axes
    ):
        raise CodegenError("Chip-compact partial Boxing requires chip-only partial axes.")
    crossing = _boxing_leaf_crossing_chip_axes(source_abi, result_abi)
    # A crossing chip axis outside the reduction group makes this chip's source
    # region cover only its own share of the destination, so enumerating that
    # region would leave the peers' elements unwritten.  Which domain the leaf
    # iterates decides every offset below it, so it is settled before them.
    routed = routed or bool(
        _element_selected_chip_axes(source_abi, crossing, axes=axes)
    )
    iteration_abi = result_abi if routed else source_abi
    local_shape = _static_shape(iteration_abi, "local_capacity_shape")
    scalar_capacity = prod(local_shape, start=1) * lane_count
    physical_flat = (
        "boxing_offsets"
        if lane_count == 1
        else f"((boxing_offsets) // {lane_count})"
    )
    lane_coordinate = (
        None
        if lane_count == 1
        else f"((boxing_offsets) % {lane_count})"
    )
    local_coordinates = _unflattened_coordinates(local_shape, physical_flat)
    logical_coordinates = tuple(
        emit_logical_coordinate(iteration_abi, axis, local_coordinates)
        for axis in range(len(local_shape))
    )
    active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(iteration_abi, axis)}))"
        for axis, coordinate in enumerate(local_coordinates)
    ) or "True"
    remote: dict[str, object] = {}
    group_axes = axes
    partial_owner: str | None = None
    partial_owner_base: str | None = None
    if crossing:
        # The group's chip members live in peer instances of this pool, so they
        # are visited one peer at a time and only the remaining owners stay in
        # the in-instance owner vector.
        remote, group_axes, owner_offsets = _cross_chip_partial_source(
            source_abi, crossing, axes=axes, routed=routed,
            logical_coordinates=logical_coordinates,
            member_variable="boxing_partial_member",
        )
        remote["remote_local_base"] = emit_storage_pointer(
            source_abi, str(source["runtime_argument"])
        )
        if owner_offsets is not None:
            partial_owner_base, partial_owner = owner_offsets
    if routed:
        # The destination owns the iteration domain. Each logical element
        # selects its source shard; only partial axes form the reduction group.
        source_coordinates, source_owner = _compact_source_coordinates(
            source_abi, logical_coordinates
        )
        source_offset = emit_local_scalar_offset(
            source_abi, source_coordinates, lane_coordinate=lane_coordinate,
        )
        if partial_owner is None:
            # The element's own owner fixes every axis outside the group, and
            # the group's ordinal fixes the rest, so the two sum to the source
            # component. A remote peer keeps the same decomposition: the peer
            # only changes which instance of the pool it is read from.
            source_offset = f"(({source_owner}) * {owner_stride} + ({source_offset}))"
            partial_owner = _group_owner_expression_for_axes(
                source_abi, axes, "boxing_partial_member",
                preserved_coordinates=tuple("0" for _ in hierarchy),
            )
    else:
        source_offset = emit_local_scalar_offset(
            source_abi, local_coordinates, lane_coordinate=lane_coordinate,
        )
        if partial_owner is None:
            partial_owner = _partial_group_owner_expression_for_axes(
                source_abi, axes, "boxing_partial_member"
            )
    if partial_owner_base is not None:
        # This offset varies with the destination value, so it belongs beside
        # its local element offset, on the load's value axis. The independent
        # partial_owner vector remains on its reduction axis.
        source_offset = f"(({partial_owner_base}) * {owner_stride} + ({source_offset}))"
    owner_count = prod((hierarchy[axis] for axis in group_axes), start=1)
    placement_owner_count = prod(hierarchy, start=1)
    value_tile = _bounded_vector_tile(
        raw["parameters"]["tile"], scalar_capacity, name="Partial Boxing tile"
    )
    # Share the implementation's scalar tile budget across value and owner
    # dimensions. Small local tensors use otherwise idle lanes to reduce
    # owners in parallel; wide tensors do not grow an unbounded 2-D tile.
    owner_tile = _bounded_vector_tile(
        int(raw["parameters"]["tile"]) // value_tile,
        owner_count,
        name="Partial Boxing owner tile",
    )
    return {
        "transition": transition,
        "reduction": True,
        **partial_reduction_context(
            str(partial.get("reduce_op")), str(source_abi["scalar_dtype"]),
        ),
        "source": emit_storage_pointer(
            source_abi, str(source["runtime_argument"])
        ),
        "result": _pointer(result),
        "capacity": scalar_capacity,
        "source_offset": source_offset,
        "result_offset": (
            emit_global_scalar_offset(
                result_abi, logical_coordinates, lane_coordinate=lane_coordinate,
            )
            if canonical_result else emit_local_scalar_offset(
                result_abi, local_coordinates, lane_coordinate=lane_coordinate,
            )
        ),
        "active": active,
        **remote,
        # Writer election follows the domain the leaf enumerates.  A
        # source-domain sweep assigns elements by the source's owner map, so
        # the source's replica axes name the redundant writers.  A routed leaf
        # enumerates the destination, so the destination's own map does: its
        # split axes each keep one writer per owner, including axes the
        # reduction folded away on the source side.
        "writer_active": (
            _reduced_destination_writer_active(
                result_abi if routed else source_abi
            )
            if canonical_result else "True"
        ),
        "partial_owner_count": owner_count,
        "partial_owner_tile": owner_tile,
        "placement_owner_count": placement_owner_count,
        "partial_owner": partial_owner,
        "owner_stride": owner_stride,
        "tile": value_tile,
        "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
    }


def _has_partial(abi: Mapping[str, object]) -> bool:
    distributed = abi.get("distributed_type")
    return isinstance(distributed, Mapping) and distributed.get("partial") is not None


def _chip_local_owner_group(abi: Mapping[str, object], owner_count: int) -> tuple[str, int]:
    """Dense CTA ordinal in one device's allocation, not the logical mesh.

    Removing c/d coordinates explicitly also handles interleaved rank and
    block axes. A modulo of the flattened logical owner is not equivalent.
    Callers must establish that their reduction does not span device ranks.
    """
    distributed = abi.get("distributed_type")
    if not isinstance(distributed, Mapping):
        return "shard_index", owner_count
    placement = distributed.get("placement", {})
    hierarchy = tuple(int(value) for value in placement.get("hierarchy", ()))
    levels = str(placement.get("hierarchy_levels", "")) or "b" * len(hierarchy)
    if len(levels) != len(hierarchy):
        raise CodegenError("Chip-local owner group has inconsistent placement levels.")
    axes = tuple(axis for axis, level in enumerate(levels) if level not in {"c", "d"})
    if not axes:
        return "0", 1
    return _mesh_group_member_expression_for_axes(abi, axes)


def _invert_split_policy(
    coordinate: str,
    parent_extent: str,
    policy,
    hierarchy: tuple[int, ...],
) -> str:
    return _invert_split_axis(coordinate, parent_extent, policy, hierarchy)[0]


def _invert_split_axis(coordinate, parent_extent, policy, hierarchy):
    """Invert staged splits into a local coordinate and mesh coordinates."""
    if not isinstance(policy, Mapping):
        raise CodegenError("Serialized axis policy must be a mapping.")
    if str(policy.get("kind")) != "split":
        return coordinate, ()
    stages = policy.get("stages")
    if not isinstance(stages, (tuple, list)) or not stages:
        raise CodegenError("Serialized split policy requires stages.")
    local = coordinate
    extent = parent_extent
    owners = []
    for stage in stages:
        if not isinstance(stage, Mapping):
            raise CodegenError("Serialized split stage must be a mapping.")
        axes = tuple(int(value) for value in stage.get("hierarchy_axes", ()))
        if (
            not axes
            or any(axis < 0 or axis >= len(hierarchy) for axis in axes)
        ):
            raise CodegenError(
                "Operand split axes must belong to the placement."
            )
        count = prod(hierarchy[axis] for axis in axes)
        if count <= 0:
            raise CodegenError("Operand split owner count must be positive.")
        distribution = stage.get("distribution")
        if not isinstance(distribution, Mapping):
            raise CodegenError("Serialized split stage has no distribution.")
        kind = str(distribution.get("kind"))
        if kind == "contiguous":
            granularity = distribution.get("granularity")
            if granularity is not None:
                capacity = _serialized_fixed_dimension(granularity)
            else:
                try:
                    static_extent = int(extent)
                except (ValueError, TypeError):
                    # Tensor extents and the staged active-extent clamps are
                    # nonnegative. Express ceil division in that domain so
                    # both backends retain identical integer semantics.
                    capacity = f"((({extent}) + {count - 1}) // {count})"
                else:
                    if static_extent < 0:
                        raise CodegenError("Operand split extent must be nonnegative.")
                    capacity = str((static_extent + count - 1) // count)
            owner = f"(({local}) // ({capacity}))"
            local = f"(({local}) % ({capacity}))"
            extent = (
                f"tl.maximum(0, tl.minimum(({capacity}), "
                f"({extent}) - ({owner}) * ({capacity})))"
            )
        elif kind == "block_cyclic":
            block = int(distribution.get("block_size", 0))
            if block <= 0:
                raise CodegenError("Block-cyclic split requires a block size.")
            cycle = count * block
            owner = f"((({local}) // {block}) % {count})"
            local = f"((({local}) // {cycle}) * {block} + ({local}) % {block})"
            extent = (
                f"((({extent}) // {cycle}) * {block} + "
                f"tl.minimum(tl.maximum(({extent}) % {cycle} - "
                f"({owner}) * {block}, 0), {block}))"
            )
        else:
            raise CodegenError(f"Unsupported split distribution {kind!r}.")
        stage_coordinates = _unflattened_coordinates(
            tuple(hierarchy[axis] for axis in axes), owner
        )
        owners.extend(zip(axes, stage_coordinates, strict=True))
    return local, tuple(owners)


def _compact_source_coordinates(abi, logical_coordinates):
    coordinates, owner_coordinates, hierarchy = _source_owner_coordinates(
        abi, logical_coordinates
    )
    return coordinates, _linear_owner_expression(owner_coordinates, hierarchy)


def _physical_component_owner(abi, coordinates, hierarchy):
    """Project logical owners onto the components actually in this pool image."""
    if abi.get("storage_kind") == "compact_per_chip":
        storage = type_from_data(abi.get("distributed_backing_type") or abi["distributed_type"])
        axes = block_owner_axes(storage)
        return (_linear_owner_expression([coordinates[axis] for axis in axes],
                                         tuple(hierarchy[axis] for axis in axes)) if axes else "0")
    return _linear_owner_expression(coordinates, hierarchy)


def _serialized_fixed_dimension(value) -> str:
    if isinstance(value, Mapping) and value.get("kind") == "fixed":
        fixed = int(value.get("value", 0))
    elif isinstance(value, int) and not isinstance(value, bool):
        fixed = value
    else:
        raise CodegenError(
            "Triton contiguous granularity must be statically fixed."
        )
    if fixed <= 0:
        raise CodegenError("Triton split granularity must be positive.")
    return str(fixed)


def _single_partial_hierarchy_axis(abi: Mapping[str, object]) -> int:
    distributed = abi.get("distributed_type")
    if not isinstance(distributed, Mapping):
        raise CodegenError("Partial-state buffer has no DistributedType ABI.")
    partial = distributed.get("partial")
    if not isinstance(partial, Mapping):
        raise CodegenError("Partial-state buffer has no partial SBP contract.")
    axes = tuple(int(value) for value in partial.get("axes", ()))
    if len(axes) != 1:
        raise CodegenError(
            "Paged attention requires exactly one partial hierarchy axis."
        )
    return axes[0]


def _mesh_rank(abi: Mapping[str, object]) -> int:
    distributed = abi.get("distributed_type")
    if not isinstance(distributed, Mapping):
        raise CodegenError("Distributed buffer has no DistributedType ABI.")
    placement = distributed.get("placement")
    if not isinstance(placement, Mapping):
        raise CodegenError("Distributed buffer has no placement ABI.")
    hierarchy = placement.get("hierarchy")
    if not isinstance(hierarchy, (tuple, list)) or not hierarchy:
        raise CodegenError("Distributed buffer placement is empty.")
    return len(hierarchy)


def _mesh_coordinate(axis: int, rank: int) -> str:
    coordinates = _mesh_coordinates(rank)
    if axis < 0 or axis >= rank:
        raise CodegenError("Hierarchy axis is outside its placement.")
    return coordinates[axis]


def _exclusive_participation_active(raw: Mapping[str, object]) -> str:
    """Return the owners required by a call's physical memory accesses.

    A canonical input in chip-wide memory can be read by every local block,
    including when only one block writes that value. Private inputs and
    exclusive outputs still restrict ordinary calls. A call containing an internal
    grid rendezvous instead needs every block of each participating chip;
    its buffer domains and writer masks still enforce exclusive data access.
    Chip/node exclusivity remains valid because a grid barrier is chip-local.
    """

    exclusive = None
    placement = None
    for section in ("inputs", "outputs", "workspaces"):
        for parameter in raw.get(section, ()):
            for binding in parameter.get("buffers", ()):
                abi = binding.get("abi", {})
                distributed = abi.get("distributed_type")
                if not isinstance(distributed, Mapping):
                    continue
                candidate = distributed.get("exclusive")
                if isinstance(candidate, Mapping):
                    candidate_placement = distributed.get("placement")
                    if section == "inputs" and abi.get("storage_kind") == "canonical_global":
                        if not isinstance(candidate_placement, Mapping):
                            raise CodegenError("E call has no placement ABI.")
                        hierarchy = tuple(candidate_placement.get("hierarchy", ()))
                        levels = str(candidate_placement.get("hierarchy_levels", "")) or "b" * len(hierarchy)
                        axes = tuple(int(axis) for axis in candidate.get("axes", ()))
                        owners = candidate.get("owner_coordinates")
                        owners = (0,) * len(axes) if owners is None else tuple(owners)
                        if len(levels) != len(hierarchy) or len(axes) != len(owners) or any(
                            axis < 0 or axis >= len(hierarchy) for axis in axes
                        ):
                            raise CodegenError("E call has invalid owner axes or placement levels.")
                        selected = tuple((axis, owner) for axis, owner in zip(axes, owners, strict=True)
                                         if levels[axis] != "b")
                        if not selected:
                            continue
                        candidate = {**candidate, "axes": tuple(axis for axis, _ in selected),
                                     "owner_coordinates": tuple(owner for _, owner in selected)}
                    if exclusive is None:
                        exclusive = candidate
                        placement = candidate_placement
                    elif exclusive != candidate:
                        raise CodegenError("One kernel call cannot mix different E owner predicates.")
    if exclusive is None:
        return "True"
    if not isinstance(placement, Mapping):
        raise CodegenError("E call has no placement ABI.")
    hierarchy = tuple(int(value) for value in placement.get("hierarchy", ()))
    axes = tuple(int(value) for value in exclusive.get("axes", ()))
    owners = exclusive.get("owner_coordinates")
    if owners is None:
        owners = (0,) * len(axes)
    owners = tuple(int(value) for value in owners)
    if not axes or len(axes) != len(owners) or any(axis < 0 or axis >= len(hierarchy) for axis in axes):
        raise CodegenError("E call has invalid owner axes.")
    selected = tuple(zip(axes, owners, strict=True))
    if raw.get("facts", {}).get("internal_grid_barriers", 0):
        levels = str(placement.get("hierarchy_levels", "")) or "b" * len(hierarchy)
        if len(levels) != len(hierarchy):
            raise CodegenError("E call has inconsistent placement levels.")
        selected = tuple((axis, owner) for axis, owner in selected if levels[axis] in {"c", "d"})
    return " & ".join(
        f"({_mesh_coordinate(axis, len(hierarchy))} == {owner})"
        for axis, owner in selected
    ) or "True"


def _partial_group_owner_expression(
    abi: Mapping[str, object], member: str
) -> str:
    distributed = abi["distributed_type"]
    assert isinstance(distributed, Mapping)
    placement = distributed.get("placement")
    if not isinstance(placement, Mapping):
        raise CodegenError("Partial-state buffer has no placement ABI.")
    hierarchy = tuple(int(value) for value in placement.get("hierarchy", ()))
    if not hierarchy:
        raise CodegenError("Partial-state buffer placement is empty.")
    axis = _single_partial_hierarchy_axis(abi)
    if axis >= len(hierarchy):
        raise CodegenError("Partial hierarchy axis is outside its placement.")
    coordinates = list(_mesh_coordinates(len(hierarchy)))
    coordinates[axis] = member
    if len(hierarchy) == 2:
        if axis == 0:
            return f"(({member}) * {hierarchy[1]} + (shard_x))"
        return f"(shard_y * {hierarchy[1]} + ({member}))"
    return _linear_owner_expression(coordinates, hierarchy)


def _partial_group_owner_expression_for_axes(
    abi: Mapping[str, object],
    axes: tuple[int, ...],
    member: str,
) -> str:
    distributed = abi.get("distributed_type")
    if not isinstance(distributed, Mapping):
        raise CodegenError("Partial buffer has no DistributedType ABI.")
    partial = distributed.get("partial")
    actual_axes = (
        ()
        if not isinstance(partial, Mapping)
        else tuple(int(value) for value in partial.get("axes", ()))
    )
    if actual_axes != axes:
        raise CodegenError(
            "Partial buffer axes disagree with the selected collective contract."
        )
    placement = distributed.get("placement")
    if not isinstance(placement, Mapping):
        raise CodegenError("Partial buffer has no placement ABI.")
    hierarchy = tuple(int(value) for value in placement.get("hierarchy", ()))
    if not hierarchy:
        raise CodegenError("Partial-group owner placement is empty.")
    if (
        not axes
        or tuple(sorted(set(axes))) != axes
        or any(axis < 0 or axis >= len(hierarchy) for axis in axes)
    ):
        raise CodegenError(
            "Partial-group owner axes must be sorted, unique, and inside the placement."
        )
    return _group_owner_expression_for_axes(abi, axes, member)


def _group_owner_expression_for_axes(
    abi: Mapping[str, object],
    axes: tuple[int, ...],
    member: str,
    *,
    preserved_coordinates: tuple[str, ...] | None = None,
    allow_empty: bool = False,
) -> str:
    """Map a dense group member to a placement owner, preserving other axes.

    With ``allow_empty`` the reduction group may span no axes (every placement
    axis preserved): the member is unused and the expression resolves to this
    CTA's own owner, so the degenerate one-element reduction reads its own
    partial.
    """

    distributed = abi.get("distributed_type")
    if not isinstance(distributed, Mapping):
        raise CodegenError("Owner group buffer has no DistributedType ABI.")
    placement = distributed.get("placement")
    if not isinstance(placement, Mapping):
        raise CodegenError("Owner group buffer has no placement ABI.")
    hierarchy = tuple(int(value) for value in placement.get("hierarchy", ()))
    if not axes:
        if not allow_empty:
            raise CodegenError(
                "Owner group axes must be sorted, unique, and inside the placement."
            )
        # No axis is reduced (all preserved): the one-element reduction group
        # reads this CTA's own partial. Broadcast the constant self-owner over
        # the (masked) reduction lane so the gather load keeps a block pointer
        # that matches its block mask -- every lane resolves to the same valid
        # self address and only lane 0 survives the mask.
        self_owner = _linear_owner_expression(
            list(preserved_coordinates or _mesh_coordinates(len(hierarchy))),
            hierarchy,
        )
        return f"({self_owner} + 0 * ({member}))"
    if tuple(sorted(set(axes))) != axes or any(
        axis < 0 or axis >= len(hierarchy) for axis in axes
    ):
        raise CodegenError(
            "Owner group axes must be sorted, unique, and inside the placement."
        )
    if axes == tuple(range(len(hierarchy))):
        return f"({member})"
    if len(hierarchy) == 2 and preserved_coordinates is None:
        if axes == (0,):
            return f"(({member}) * {hierarchy[1]} + shard_x)"
        if axes == (1,):
            return f"(shard_y * {hierarchy[1]} + ({member}))"
    coordinates = list(
        _mesh_coordinates(len(hierarchy))
        if preserved_coordinates is None else preserved_coordinates
    )
    remaining = f"({member})"
    for position, axis in enumerate(reversed(axes)):
        extent = hierarchy[axis]
        is_most_major = position == len(axes) - 1
        coordinates[axis] = (
            remaining if is_most_major else f"(({remaining}) % {extent})"
        )
        if not is_most_major:
            remaining = f"(({remaining}) // {extent})"
    return _linear_owner_expression(coordinates, hierarchy)


def _mesh_group_member_expression_for_axes(
    abi: Mapping[str, object], axes: tuple[int, ...]
) -> tuple[str, int]:
    """Return this CTA's dense ordinal within selected placement axes."""

    distributed = abi.get("distributed_type")
    placement = (
        None if not isinstance(distributed, Mapping) else distributed.get("placement")
    )
    if not isinstance(placement, Mapping):
        raise CodegenError("Mesh group member has no placement ABI.")
    hierarchy = tuple(int(value) for value in placement.get("hierarchy", ()))
    if (
        not axes
        or tuple(sorted(set(axes))) != axes
        or any(axis < 0 or axis >= len(hierarchy) for axis in axes)
    ):
        raise CodegenError(
            "Mesh group axes must be sorted, unique, and inside the placement."
        )
    count = prod((hierarchy[axis] for axis in axes), start=1)
    if axes == tuple(range(len(hierarchy))):
        return "(shard_index)", count
    coordinates = _mesh_coordinates(len(hierarchy))
    expression = f"({coordinates[axes[0]]})"
    for axis in axes[1:]:
        expression = f"({expression} * {hierarchy[axis]} + {coordinates[axis]})"
    return expression, count


def _linear_owner_expression(
    coordinates: list[str], hierarchy: tuple[int, ...]
) -> str:
    if len(coordinates) != len(hierarchy) or not hierarchy:
        raise CodegenError("Owner coordinates do not match the placement hierarchy.")
    if len(hierarchy) == 1:
        return f"({coordinates[0]})"
    expression = f"({coordinates[0]})"
    for coordinate, extent in zip(coordinates[1:], hierarchy[1:], strict=True):
        expression = f"({expression} * {extent} + ({coordinate}))"
    return expression


def _tensor_output_writer_active(abi: Mapping[str, object]) -> str:
    """Publish a pure tensor output once per physical allocation/shard.

    Reference updates instead use their semantic head/page/slot domains; a
    canonical reference address alone does not describe the subset updated.
    """
    if (abi.get("memory_sharing_scope") != "block" and abi.get("distributed_type") is None
            and abi.get("coordinate_space") == "canonical_global"):
        # An unsplit plain tensor still has one shared physical allocation
        # when called from a cooperative entry. Local entries bind zero.
        return "(block_index == 0)"
    return _canonical_writer_active(abi)


def _canonical_writer_active(abi: Mapping[str, object], *, iteration_abi=None) -> str:
    # Canonical is an addressing convention. A block-private allocation must
    # be populated by every CTA, including replicas of a logical owner.
    # Keep domain-based writer election for a genuinely shared destination.
    if abi.get("memory_sharing_scope") == "block":
        return "True"
    if str(abi.get("storage_kind")) not in {"canonical_global", "compact_per_chip"}:
        return "True"
    return _chip_local_unique_writer_active(abi if iteration_abi is None else iteration_abi)


def _reduced_destination_writer_active(source_abi: Mapping[str, object]) -> str:
    """Elect writers for a destination this leaf has already reduced.

    Unlike :func:`_chip_local_unique_writer_active`, which must keep a partial
    chip axis as a writer because a partial is not a replica, this leaf stores
    the reduced value: the chip axes it did not split now hold identical copies
    and each of them owns a private instance of the destination pool, so every
    one of them has to publish into its own instance.
    """

    distributed = source_abi.get("distributed_type")
    if not isinstance(distributed, Mapping):
        return "True"
    placement = distributed.get("placement", {})
    levels = str(placement.get("hierarchy_levels", ""))
    split = {
        int(axis)
        for policy in distributed.get("axis_policies", ())
        if policy.get("kind") == "split"
        for stage in policy.get("stages", ())
        for axis in stage.get("hierarchy_axes", ())
    }
    # Unlike a materialized source, a reduced value carries no partial, so its
    # chip axes are replicas of the stored value no matter whether the
    # reduction or a broadcast made them so.
    replicas = tuple(
        axis
        for axis, level in enumerate(levels)
        if level in {"c", "d"} and axis not in split
    )
    return _distributed_unique_writer_active(
        source_abi, allow_redundant_axes=replicas
    )


def _chip_local_unique_writer_active(abi: Mapping[str, object]) -> str:
    """Elect writers per allocation, preserving distinct logical shards."""
    distributed = abi.get("distributed_type")
    if not isinstance(distributed, Mapping):
        return "True"
    placement = distributed.get("placement", {})
    levels = str(placement.get("hierarchy_levels", ""))
    used = {
        int(axis)
        for policy in distributed.get("axis_policies", ())
        if policy.get("kind") == "split"
        for stage in policy.get("stages", ())
        for axis in stage.get("hierarchy_axes", ())
    }
    # Chip-local allocations do not alias between device ranks. Every rank
    # must populate its own image, including its distinct Sum-partial value.
    # Peer reduction happens later; writer election must not discard peers'
    # contributions before they reach that collective.
    replicas = tuple(axis for axis, level in enumerate(levels) if level in {"c", "d"} and axis not in used)
    return _distributed_unique_writer_active(abi, allow_redundant_axes=replicas)


def _distributed_unique_writer_active(
    abi: Mapping[str, object], *, writer_ordinal: int = 0,
    allow_redundant_axes: tuple[int, ...] = (),
) -> str:
    """Elect one writer among the axes that hold redundant copies of a value.

    ``allow_redundant_axes`` names axes whose owners all publish the same value
    and may therefore write it concurrently.
    """

    if writer_ordinal < 0:
        raise CodegenError("Distributed writer ordinal must be non-negative.")
    distributed = abi.get("distributed_type")
    if not isinstance(distributed, Mapping):
        return "True"
    placement = distributed.get("placement")
    if not isinstance(placement, Mapping):
        raise CodegenError("Canonical distributed buffer has no placement ABI.")
    hierarchy = tuple(int(value) for value in placement.get("hierarchy", ()))
    if not hierarchy:
        raise CodegenError("Triton canonical writer placement is empty.")
    used: set[int] = set()
    for policy in distributed.get("axis_policies", ()):
        if not isinstance(policy, Mapping) or policy.get("kind") != "split":
            continue
        stages = policy.get("stages")
        if not isinstance(stages, (tuple, list)) or not stages:
            raise CodegenError(
                "Serialized split policy requires a non-empty stages sequence."
            )
        for stage in stages:
            if not isinstance(stage, Mapping):
                raise CodegenError("Serialized split stage must be a mapping.")
            axes = stage.get("hierarchy_axes")
            if not isinstance(axes, (tuple, list)) or not axes:
                raise CodegenError(
                    "Serialized split stage requires hierarchy_axes."
                )
            for value in axes:
                axis = int(value)
                if axis < 0 or axis >= len(hierarchy):
                    raise CodegenError(
                        "Serialized split stage hierarchy axis is outside its placement."
                    )
                used.add(axis)
    allowed = set(int(axis) for axis in allow_redundant_axes)
    if any(axis < 0 or axis >= len(hierarchy) for axis in allowed) or allowed & used:
        raise CodegenError(
            "Allowed redundant writer axes must be unused placement axes."
        )
    unused_axes = [
        axis
        for axis in range(len(hierarchy))
        if axis not in used and axis not in allowed
    ]
    redundant_owner_count = prod(hierarchy[axis] for axis in unused_axes)
    ordinal = writer_ordinal % redundant_owner_count
    selected_coordinates: dict[int, int] = {}
    for axis in reversed(unused_axes):
        selected_coordinates[axis] = ordinal % hierarchy[axis]
        ordinal //= hierarchy[axis]
    # A constant coordinate on a redundant axis makes every value's owner set
    # contain the mesh's low corner, so values that split *different* axes of
    # one mesh elect intersecting owners: a value split on the last axis takes
    # row 0 while a value split on the first takes column 0, and both claim
    # block 0.  Each role still has exactly one writer per shard, so this is a
    # work-placement defect rather than a store-ownership one, but it
    # concentrates several roles onto one block while peers of the same launch
    # own nothing and idle.
    #
    # Offsetting the elected coordinate by the value's own split ordinal keeps
    # one owner per shard and the same owner count while walking that owner
    # across the redundant axis.  The walk alone is not enough: two values whose
    # split and redundant axes are swapped would walk the *same* diagonal and
    # collide along all of it.  Biasing each walk by the value's own split
    # orientation separates them.  Both terms are rendered mesh-coordinate
    # expressions over the value's own ABI, so this needs no knowledge of the
    # other values in the call and changes no address derivation.
    split_axes = sorted(used)
    orientation_bias = (split_axes[0] + 1) if split_axes else 0
    conditions = []
    for axis in unused_axes:
        coordinate = _mesh_coordinate(axis, len(hierarchy))
        extent = hierarchy[axis]
        selected = (selected_coordinates[axis] + orientation_bias) % extent
        if extent <= 1 or not split_axes:
            conditions.append(f"({coordinate} == {selected_coordinates[axis]})")
            continue
        offset = _distributed_split_ordinal(hierarchy, split_axes)
        conditions.append(
            f"({coordinate} == ({selected} + {offset}) % {extent})"
        )
    return " & ".join(conditions) if conditions else "True"


def _distributed_split_ordinal(
    hierarchy: tuple[int, ...], split_axes: Sequence[int]
) -> str:
    """Render the row-major ordinal of a value's own split coordinates.

    This is the shard identity the value is elected *for*.  Using it to offset
    the elected coordinate on a redundant axis spreads one value's owners
    across that axis instead of pinning all of them to one coordinate.
    """

    coordinates = _mesh_coordinates(len(hierarchy))
    expression = coordinates[split_axes[0]]
    for axis in split_axes[1:]:
        expression = f"({expression} * {hierarchy[axis]} + {coordinates[axis]})"
    return expression


def _distributed_unique_writer_index(
    abi: Mapping[str, object],
    *, allow_redundant_axes: tuple[int, ...] = (),
) -> tuple[str, int]:
    """Return the compact ordinal and count of unique distributed writers.

    Split hierarchy axes identify distinct logical shards.  Broadcast axes are
    redundant physical owners and are fixed by
    :func:`_distributed_unique_writer_active`.  Compacting the former axes
    gives collective workspaces one entry per value shard rather than one
    sparse entry per placement owner.  This is the Python equivalent of
    nncase's owner-local statistics layout and is independent of mesh rank or
    concrete extents.
    """

    distributed = abi.get("distributed_type")
    if not isinstance(distributed, Mapping):
        return "0", 1
    placement = distributed.get("placement")
    if not isinstance(placement, Mapping):
        raise CodegenError("Distributed writer index has no placement ABI.")
    hierarchy = tuple(int(value) for value in placement.get("hierarchy", ()))
    if not hierarchy:
        raise CodegenError("Distributed writer index placement is empty.")
    used: set[int] = set()
    for policy in distributed.get("axis_policies", ()):
        if not isinstance(policy, Mapping) or policy.get("kind") != "split":
            continue
        stages = policy.get("stages")
        if not isinstance(stages, (tuple, list)) or not stages:
            raise CodegenError(
                "Serialized split policy requires a non-empty stages sequence."
            )
        for stage in stages:
            if not isinstance(stage, Mapping):
                raise CodegenError("Serialized split stage must be a mapping.")
            axes = stage.get("hierarchy_axes")
            if not isinstance(axes, (tuple, list)) or not axes:
                raise CodegenError(
                    "Serialized split stage requires hierarchy_axes."
                )
            for value in axes:
                axis = int(value)
                if axis < 0 or axis >= len(hierarchy):
                    raise CodegenError(
                        "Serialized split stage hierarchy axis is outside its placement."
                    )
                used.add(axis)
    allowed = set(allow_redundant_axes)
    if any(axis < 0 or axis >= len(hierarchy) for axis in allowed) or allowed & used:
        raise CodegenError(
            "Allowed redundant writer axes must be unused placement axes."
        )
    ordered_axes = tuple(sorted(used | allowed))
    if not ordered_axes:
        return "0", 1
    coordinates = _mesh_coordinates(len(hierarchy))
    expression = f"({coordinates[ordered_axes[0]]})"
    count = hierarchy[ordered_axes[0]]
    for axis in ordered_axes[1:]:
        expression = f"({expression} * {hierarchy[axis]} + ({coordinates[axis]}))"
        count *= hierarchy[axis]
    return expression, count


def _owner_local_operand_offset(abi, coordinates, lane=None):
    """Address a proven owner-local global coordinate in either storage ABI."""
    if str(abi.get("coordinate_space")) == "canonical_global":
        return emit_global_scalar_offset(abi, coordinates, lane_coordinate=lane)
    distributed = abi.get("distributed_type")
    if isinstance(distributed, Mapping):
        hierarchy = tuple(distributed["placement"]["hierarchy"])
        coordinates = tuple(_invert_split_policy(
            str(coordinate), str(extent), policy, hierarchy,
        ) for coordinate, extent, policy in zip(
            coordinates, _static_shape(abi, "logical_shape"),
            distributed["axis_policies"], strict=True,
        ))
    return emit_local_scalar_offset(abi, coordinates, lane_coordinate=lane)
