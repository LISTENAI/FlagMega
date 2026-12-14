# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations
from flagmega.errors import CodegenError
from flagmega.ir import DistributedType, DType, Node, TensorType, VectorType
from flagmega.ir.distributed_inference import tensor_of
from flagmega.ir.distributed_type import is_fully_sharded_across_placement
from flagmega.codegen.triton.candidates.core import TritonCandidateContext, TritonCandidateProposal
from flagmega.codegen.triton.candidates.core import _proposal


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
        candidates = tuple(
            _configure_gdn(implementation, node, context)
            for implementation in context.implementations(family, node=node)
            if implementation.id != gdn_head_cta.SM120_IMPLEMENTATION.id
            and _gdn_applicable(node, context, implementation)
        )
        if not candidates:
            return None
        return _proposal(candidates, context.choose_default(family, candidates, node=node))


def _configure_gdn(implementation, node, context):
    from flagmega.targets.nvidia.ops.recurrent.gdn import SM90_WHOLE_HEAD_IMPLEMENTATIONS, sm90_value_tile

    if implementation not in SM90_WHOLE_HEAD_IMPLEMENTATIONS:
        return context.configure_implementation(implementation)
    attrs = node.attrs
    value_heads, value_dim = attrs["num_value_heads"], attrs["value_head_dim"]
    tile = sm90_value_tile(implementation, value_dim)
    params = {"tile_state": (attrs["key_head_dim"], tile)}
    if implementation.facts.get("phased_whole_head"):
        params["prep_grid"] = 2 * value_heads + 2 * attrs["num_key_heads"]
    return context.configure_implementation(
        implementation, semantic_parameters=params, facts={"tasks_per_owner": value_heads * (value_dim // tile)},
    )


def _gdn_applicable(node, context, implementation):
    from . import gdn_sm120
    if implementation.variant in gdn_sm120.VARIANTS:
        return gdn_sm120.applicable(node, context, implementation.variant)

    from flagmega.targets.nvidia.ops.recurrent.gdn import SM90_WHOLE_HEAD_IMPLEMENTATIONS, matches_sm90_direct_kernel

    if implementation in SM90_WHOLE_HEAD_IMPLEMENTATIONS:
        if context.codegen_backend != "triton" or not matches_sm90_direct_kernel(node, context.module, implementation):
            return False
        output = node.type.fields[0]
        return (isinstance(output, DistributedType) and output.partial is None and output.exclusive is None
                and output.placement.hierarchy == (1,) and output.placement.hierarchy_levels == "b")
    if implementation.contract.get("scalar_head_gates"):
        from .gdn_head_gates import applicable
        return applicable(node, context)
    if node.op == "nn.gdn_recurrent_core" and node.attrs.get("b_weight_encoding") is not None:
        # The native packed projection helper is implemented by the persistent
        # recurrent kernel; the state-pipeline variant still assumes dense rows.
        if implementation.variant != "persistent":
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
