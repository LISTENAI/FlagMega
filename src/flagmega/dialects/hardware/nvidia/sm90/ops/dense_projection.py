# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical admission checks shared by dense projection policies."""

from math import prod

from flagmega.errors import IRSchemaError
from flagmega.ir import DistributedType, Node, TensorType, VectorType, logical_type
from flagmega.ir.ops.tensors.k_major import parse_k_major_layout
from flagmega.ir.types.distributed_type import SBPBroadCast, SBPSplit, local_shape


def _supports_local_rows(implementation, value_type):
    shape = local_shape(value_type) if isinstance(value_type, DistributedType) else logical_type(value_type).shape
    if not shape or any(dimension.minimum is None or dimension.maximum is None for dimension in shape[:-1]):
        return False
    if implementation.contract.get("supports_local_row_loop", False):
        return True
    return (all(d.is_fixed for d in shape[:-1])
            and (prod(d.fixed_value for d in shape[:-1]) == 1
                 or implementation.contract.get("supports_local_row_tile", False)))

def supports_descriptor_weight_storage(implementation, value_type) -> bool:
    """Reject a single tensor map over a weight this chip does not fully hold.

    A single map spans the canonical tensor, so its base address must be
    canonical global: selecting it obliges every chip to store a whole copy of
    the weight. When the weight is split across chips that copy is pure
    replication, and for a large model it is the difference between fitting in
    device memory and not. A descriptor table reads the same weight from
    chip-local storage, so the single form is not applicable here.

    The chip count comes from the weight's own placement rather than the
    module's launch contract: `_finalize_tir_package` installs that contract
    long after candidates are proposed, so `launch_chip_count` answers 1 here
    and would make this test vacuous on exactly the multi-chip launches it
    exists to constrain.
    """

    if (
        not implementation.facts.get("host_tensor_descriptor")
        or implementation.parameters.get("descriptor_kind") == "table"
        or not isinstance(value_type, DistributedType)
    ):
        return True
    placement = value_type.placement
    chip_count = placement.physical_level_size("c") * placement.physical_level_size("d")
    if chip_count <= 1:
        return True
    return not _is_chip_split(value_type)

def _is_chip_split(value_type: DistributedType) -> bool:
    """Check whether any chip placement axis splits the tensor.

    This mirrors the bufferizer's own chip-split test, so candidate
    applicability and the storage kind it later derives cannot disagree.
    """

    chip_axes = {
        axis
        for axis, level in enumerate(value_type.placement.hierarchy_levels)
        if level in {"c", "d"}
    }
    return any(
        isinstance(policy, SBPSplit)
        and any(
            axis in chip_axes
            for stage in policy.stages
            for axis in stage.hierarchy_axes
        )
        for policy in value_type.axis_policies
    )

def _supports_reduction_order(implementation, attrs):
    from flagmega.ir.ops.math.matmul import SPLIT_K4_REDUCTION_ORDER

    order = attrs.get("reduction_order", "relaxed")
    split_k4 = implementation.facts.get("split_k4_ordered_mma_accumulation", False)
    split_mode = implementation.parameters.get("accumulation_mode") == "split_k4_mma"
    if split_k4 or split_mode:
        return (order == SPLIT_K4_REDUCTION_ORDER
                and split_k4 is True and split_mode
                and not implementation.facts.get("ordered_mma_accumulation", False)
                and implementation.parameters.get("accumulation_splits", 1) == 1)
    if order == "relaxed":
        return True
    return (order == "mma_k16"
            and implementation.facts.get("ordered_mma_accumulation", False)
            and implementation.parameters.get("accumulation_splits", 1) == 1)


def _supports_packed_contiguous_descriptor_tiles(
    node: Node,
    module,
    *,
    block_k,
    tile_n,
    allow_output_tail=False,
) -> bool:
    """Prove dual packed weights expose the same affine TMA tile contract."""

    if (
        node.op != "nn.packed_dense_matmul_glu"
        or not isinstance(block_k, int)
        or isinstance(block_k, bool)
        or not isinstance(tile_n, int)
        or isinstance(tile_n, bool)
        or block_k <= 0
        or tile_n <= 0
        or len(node.inputs) < 3
    ):
        return False
    values = tuple(module.node_map[value].type for value in node.inputs[:3])
    source, gate, up = values
    result = node.type
    try:
        n_lane, k_lane, mesh_interleaved = parse_k_major_layout(
            str(node.attrs.get("packed_layout", ""))
        )
    except IRSchemaError:
        return False
    source_type = logical_type(source)
    result_type = logical_type(result)
    weight_types = tuple(logical_type(value) for value in (gate, up))
    if (
        mesh_interleaved
        or not isinstance(source_type, TensorType)
        or not isinstance(result_type, TensorType)
        or any(
            not _is_k_major_weight(value, n_lane=n_lane, k_lane=k_lane)
            for value in weight_types
        )
    ):
        return False
    for value, value_type in zip((gate, up), weight_types, strict=True):
        assert isinstance(value_type, TensorType)
        if not all(
            _axis_has_contiguous_local_order(value, axis)
            for axis in range(value_type.rank)
        ):
            return False
    if not (
        _axis_has_contiguous_local_order(source, source_type.rank - 1)
        and _axis_has_contiguous_local_order(result, result_type.rank - 1)
    ):
        return False
    local_k = _local_scalar_last_axis_extent(source)
    local_n = _local_scalar_last_axis_extent(result)
    return (
        local_k is not None
        and local_n is not None
        and local_k >= block_k
        and local_n > 0
        and local_k % block_k == 0
        and (allow_output_tail or (local_n >= tile_n and local_n % tile_n == 0))
    )

def _is_k_major_weight(value, *, n_lane: int, k_lane: int) -> bool:
    if not isinstance(value, TensorType):
        return False
    if isinstance(value.dtype, VectorType):
        return (
            value.rank == 2
            and bool(value.dtype.lanes)
            and value.dtype.lanes[0] == n_lane
            and value.dtype.lane_count == n_lane * k_lane
        )
    return (
        value.rank == 4
        and value.shape[-2].is_fixed
        and value.shape[-1].is_fixed
        and value.shape[-2].fixed_value * value.shape[-1].fixed_value
        == n_lane * k_lane
    )

def _axis_has_contiguous_local_order(value, axis: int) -> bool:
    if not isinstance(value, DistributedType):
        return True
    policy = value.axis_policies[axis]
    return isinstance(policy, SBPBroadCast) or (
        isinstance(policy, SBPSplit) and policy.is_contiguous
    )

def _local_scalar_last_axis_extent(value) -> int | None:
    value_type = logical_type(value)
    if not isinstance(value_type, TensorType):
        return None
    shape = local_shape(value) if isinstance(value, DistributedType) else value_type.shape
    if not shape or not shape[-1].is_fixed:
        return None
    lane_count = (
        value_type.dtype.lane_count
        if isinstance(value_type.dtype, VectorType)
        else 1
    )
    return shape[-1].fixed_value * lane_count

def dense_glu_implementation_applicable(node, module, implementation):
    """Shared physical tile proof; callers provide the declared GLU input type."""
    source_type = module.node_map[node.inputs[0]].type
    reduction_extent = _local_scalar_last_axis_extent(source_type)
    weights = tuple(module.node_map[value].type for value in node.inputs[1:3])
    if not implementation.supports_projection_dtypes(source_type, weights, (node.type,)):
        return False
    if implementation.transfer_pipeline and not _supports_local_rows(implementation, source_type):
        return False
    if not _supports_reduction_order(implementation, node.attrs):
        return False
    if implementation.parameters.get("descriptor_kind") == "table" and any(
        not isinstance(module.node_map[value].type, DistributedType)
        for value in node.inputs[1:3]
    ):
        return False
    # The GLU family pins both of its weights canonical, so a single
    # tensor map over either one obliges every chip to hold that whole
    # weight.  Same rule the plain dense_matmul provider applies.
    if any(
        not supports_descriptor_weight_storage(
            implementation, module.node_map[value].type
        )
        for value in node.inputs[1:3]
    ):
        return False
    block_k = implementation.parameters.get("block_k")
    tile_n = implementation.parameters.get("tile_n")
    required_reduction_extent = implementation.contract.get(
        "required_local_reduction_extent"
    )
    if (
        required_reduction_extent is not None
        and reduction_extent != required_reduction_extent
    ):
        return False
    lhs_stage_extent = implementation.parameters.get("lhs_stage_extent")
    pipeline = implementation.transfer_pipeline
    if lhs_stage_extent is not None and pipeline is not None and pipeline.consumer_shared_workspace_indices:
        lhs_workspace = implementation.shared_workspaces[pipeline.consumer_shared_workspace_indices[0]]
        if logical_type(source_type).dtype != lhs_workspace.type.dtype:
            return False
    if lhs_stage_extent is not None and (
        reduction_extent is None
        or not isinstance(lhs_stage_extent, int)
        or isinstance(lhs_stage_extent, bool)
        or lhs_stage_extent < reduction_extent
        or lhs_stage_extent & (lhs_stage_extent - 1)
    ):
        return False
    if implementation.contract.get("requires_full_reduction_tiles", False) and (
        reduction_extent is None
        or not isinstance(block_k, int)
        or reduction_extent % block_k
    ):
        return False
    return (
        not implementation.contract.get(
            "requires_contiguous_local_tiles", False
        )
        or _supports_packed_contiguous_descriptor_tiles(
            node,
            module,
            block_k=block_k,
            tile_n=tile_n,
            allow_output_tail=implementation.contract.get("supports_masked_output_tiles", False),
        )
    )


def supports_rms_partial_placement(partial_type, consumer_placement):
    placement = partial_type.placement
    return set(placement.hierarchy_levels) == {'b'} and (
        partial_type.partial.axes == tuple(range(placement.rank)) or placement == consumer_placement
    )
