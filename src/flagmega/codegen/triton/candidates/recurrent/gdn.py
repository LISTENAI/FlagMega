# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from math import prod

from flagmega.codegen.triton.candidates.core import TritonCandidateContext, TritonCandidateProposal, _proposal
from flagmega.errors import CodegenError
from flagmega.ir import DistributedType, DType, Node, RefType, TensorType, VectorType
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.distributed_type import SBPSplit, is_fully_sharded_across_placement


class GdnCandidateProvider:
    op_names = frozenset({
        "nn.gdn_convolution",
        "nn.gdn_recurrent_core",
    })

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        family = {
            "nn.gdn_convolution": "gdn_convolution",
            "nn.gdn_recurrent_core": "gdn_recurrent",
        }[node.op]
        from . import gdn_head_cta
        if family == "gdn_recurrent" and node.metadata.get(gdn_head_cta.OPT_IN) is True:
            implementation = context.implementation_model.implementation(gdn_head_cta.SM120_IMPLEMENTATION.id)
            if implementation is None or not gdn_head_cta.applicable(node, context):
                raise CodegenError("Whole-head GDN CTAs require the strict SM120 decode-one recurrence ABI.",
                                   node_id=node.id)
            return _proposal((context.configure_implementation(implementation),))
        candidates = []
        for implementation in context.implementations(family, node=node):
            if implementation.id == gdn_head_cta.SM120_IMPLEMENTATION.id or not _gdn_applicable(
                node, context, implementation
            ):
                continue
            if implementation.parameters.get("gdn_q4_gates"):
                if not _gdn_q4_gates_applicable(node, context):
                    continue
                params = {}
                if implementation.parameters.get("gdn_split_v"):
                    params = _gdn_split_v_parameters(node, context, implementation)
                    if params is None:
                        continue
                candidates.append(context.configure_implementation(implementation, semantic_parameters=params))
            else:
                candidates.append(_configure_gdn(implementation, node, context))
        if not candidates:
            return None
        candidates = tuple(candidates)
        default = context.choose_default(family, candidates, node=node)
        if node.attrs.get("preprojected_gates"):
            from flagmega.codegen.triton.catalogs.recurrent.gdn import SM90_PHASED_V5

            if any(candidate.id == SM90_PHASED_V5.id for candidate in candidates):
                default = SM90_PHASED_V5.id
        return _proposal(candidates, default)


def _gdn_q4_gates_applicable(node, context):
    tokens, _ = node.type.fields[0].tensor.shape
    width = tensor_of(context.module.node_map[node.inputs[3]].type).shape[-1]
    # Sixteen Q4_0 blocks provide a complete 32-byte row after transposition
    # in the int16 unified buffer.
    return (tokens.fixed_value == 1 and width.is_fixed and width.fixed_value >= 16 * 32
            and node.attrs.get("b_weight_encoding") == node.attrs.get("a_weight_encoding") == "Q4_0")


def _gdn_split_v_parameters(node, context, implementation):
    from flagmega.codegen.triton.implementation import ascend_gdn_v_split_geometry

    cores = context.target.capability.vector_core_num
    geometry = ascend_gdn_v_split_geometry(
        node.attrs["num_value_heads"], node.attrs["value_head_dim"], cores,
    )
    if geometry is None or geometry[-1] > implementation.parameters["tile_state"][1]:
        return None
    splits, _, _, tile = geometry
    return {"gdn_v_splits": splits, "gdn_split_tile": tile, "gdn_vector_cores": cores}

def _configure_gdn(implementation, node, context):
    from flagmega.codegen.triton.catalogs.recurrent.gdn import SM90_WHOLE_HEAD_IMPLEMENTATIONS, sm90_value_tile

    if implementation not in SM90_WHOLE_HEAD_IMPLEMENTATIONS:
        return context.configure_implementation(implementation)
    attrs = node.attrs
    value_heads, value_dim = attrs["num_value_heads"], attrs["value_head_dim"]
    tile = sm90_value_tile(implementation, value_dim)
    params = {"tile_state": (attrs["key_head_dim"], tile)}
    if implementation.facts.get("phased_whole_head"):
        params["prep_grid"] = (1 if attrs.get("preprojected_gates") else 2) * value_heads + 2 * attrs["num_key_heads"]
    return context.configure_implementation(
        implementation, semantic_parameters=params, facts={"tasks_per_owner": value_heads * (value_dim // tile)},
    )


def _gdn_applicable(node, context, implementation):
    from flagmega.codegen.triton.candidates.recurrent.platforms.nvidia.sm120 import gdn as gdn_sm120
    from flagmega.codegen.triton.catalogs.recurrent.gdn import (
        SM90_PHASED_V5,
        SM90_WHOLE_HEAD_IMPLEMENTATIONS,
        matches_sm90_direct_kernel,
    )

    if (node.attrs.get("preprojected_gates")
            and implementation.id != SM90_PHASED_V5.id
            and (implementation.variant != "persistent" or implementation.contract.get("scalar_head_gates"))):
        return False

    if implementation.variant in gdn_sm120.VARIANTS:
        return gdn_sm120.applicable(node, context, implementation.variant)

    if implementation.family == "gdn_convolution" and implementation.variant == "contiguous":
        return _contiguous_gdn_applicable(node, context, implementation.parameters["tile_channels"])

    if implementation in SM90_WHOLE_HEAD_IMPLEMENTATIONS:
        if context.codegen_backend != "triton" or not matches_sm90_direct_kernel(node, context.module, implementation):
            return False
        output = node.type.fields[0]
        return (isinstance(output, DistributedType) and output.partial is None and output.exclusive is None
                and output.placement.hierarchy == (1,) and output.placement.hierarchy_levels == "b")
    if implementation.contract.get("scalar_head_gates"):
        from .gdn_head_gates import applicable
        return applicable(node, context)
    if implementation.variant == "contiguous":
        output = node.type.fields[0]
        key_dim = int(node.attrs["key_head_dim"])
        value_dim = int(node.attrs["value_head_dim"])
        key_tile, value_tile = implementation.parameters["tile_state"]
        stages = implementation.parameters["num_stages"]
        capability = context.target.capability
        # Budget the staged state loads, one FP32 state tile, and the
        # persistent head vectors. Leave room for projection temporaries.
        key_block = 1 << (key_dim - 1).bit_length()
        value_block = 1 << (value_dim - 1).bit_length()
        state_bytes = 4 * (min(value_tile, value_block) * key_block * (stages + 1) + 8 * value_block)
        return (
            context.codegen_backend == "triton"
            and getattr(capability, "package_profile", None) == "ascend-c220"
            and isinstance(output, DistributedType) and output.partial is None and output.exclusive is None
            and output.placement.hierarchy == (1,) and output.placement.hierarchy_levels == "b"
            and output.tensor.rank == 2 and all(dim.is_fixed for dim in output.tensor.shape)
            and int(node.attrs["num_value_heads"]) > 1
            and key_dim <= key_tile and key_dim % 4 == 0
            and state_bytes + 16 * 1024 <= capability.max_shared_memory_bytes
            # CANN's automatic multibuffering is opt-in for this recurrence.
            and (stages == 1 or context.module.metadata.get("gdn_recurrent_autobuffer") is True)
        )
    if (
        (node.op == "nn.gdn_recurrent_core" and node.attrs.get("b_weight_encoding") is not None)
        and (implementation.variant not in ("persistent", "contiguous"))
    ):
        return False
    if (node.op == "nn.gdn_recurrent_core"
            and int(node.attrs["key_head_dim"]) > implementation.parameters["tile_state"][0]):
        return False
    if not implementation.contract.get("owner_row_state_snapshot"):
        return True
    output = node.type.fields[0]
    if (not isinstance(output, DistributedType) or output.partial is not None or output.exclusive is not None
            or not is_fully_sharded_across_placement(output) or not isinstance(output.tensor.dtype, DType)
            or output.tensor.dtype.value != implementation.contract["required_activation_dtype"]
            or not output.tensor.shape[0].is_fixed or output.tensor.shape[0].fixed_value != 1):
        return False
    if context.module.node_map[node.inputs[2]].type != output:
        return False
    for index in (1, 2, 3, 4, 5):
        tensor = tensor_of(context.module.node_map[node.inputs[index]].type)
        if (not isinstance(tensor.dtype, DType)
                or tensor.dtype.value != implementation.contract["required_activation_dtype"]):
            return False
    key_dim = int(node.attrs["key_head_dim"])
    if key_dim <= 0 or key_dim % 4:
        return False
    state = context.module.node_map[node.inputs[0]].type
    partition = implementation.transfer_pipeline.channels[0].inplace_partition
    _, leaf = partition.source_leaf(state)
    shape = leaf.shape
    return (isinstance(leaf, TensorType) and leaf.dtype == VectorType(DType.FLOAT32, (4, )) and len(shape) == 4
            and all(value.is_fixed for value in shape) and tuple(value.fixed_value for value in shape)
            == (1, int(node.attrs["num_value_heads"]), int(node.attrs["value_head_dim"]), key_dim // 4))


def _contiguous_gdn_applicable(node, context, tile):
    if (context.codegen_backend not in (None, "triton") or context.module.metadata.get("mtp_state_snapshots")
            or tile < 8 or tile % 8 or tile & (tile - 1)):
        return False
    qkv, state, weight = (context.module.node_map[value].type for value in node.inputs[:3])
    convolution = dict(state.fields).get("convolution") if isinstance(state, RefType) else None
    if (not isinstance(convolution, TensorType) or convolution.rank != 3
            or not isinstance(convolution.dtype, VectorType) or convolution.dtype.lanes != (8,)
            or tensor_of(qkv).rank != 2 or tensor_of(weight).rank not in (2, 3)):
        return False
    output = node.type.fields[0]
    channels = tensor_of(output).shape[1]
    if not channels.is_fixed or channels.fixed_value % 8:
        return False
    if isinstance(output, DistributedType):
        split = output.axis_policies[1]
        if isinstance(split, SBPSplit):
            shards = prod(output.placement.hierarchy[axis] for axis in split.hierarchy_axes)
            if shards > 1:
                if not split.is_contiguous or channels.fixed_value % (8 * shards):
                    return False
                # Explicit widths can introduce partial groups even when the
                # evenly divided logical shape would have no tails.
                extent = channels.fixed_value
                for stage in split.stages:
                    extent //= prod(output.placement.hierarchy[axis] for axis in stage.hierarchy_axes)
                    granularity = stage.distribution.granularity
                    if granularity is not None and granularity.value != extent:
                        return False
    return True
