# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from math import prod

from flagmega.codegen.triton.candidates.core import (
    TritonCandidateContext,
    TritonCandidateProposal,
    _proposal,
    propose_ragged,
)
from flagmega.codegen.triton.layout.single_owner import corex_g32_diagnostic, corex_gdn_recipe
from flagmega.errors import CodegenError
from flagmega.ir import DistributedType, DType, Node, RefType, TensorType, VectorType
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, ExecutionMeshKind, effective_execution_mesh
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.schemas.states.gdn import gdn_state_config_from_type, is_ragged_gdn_type, is_singleton_ragged_gdn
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
        state_type = context.module.node_map[node.inputs[1 if family == "gdn_convolution" else 0]].type
        if corex_g32_diagnostic(context) and len(node.inputs) == (3 if family == "gdn_convolution" else 9):
            impl = context.implementation_model.implementation(f"tir.{family}.corex_tiles")
            recipe = corex_gdn_recipe(family, node.type.fields[0], state_type, node.attrs)
            if impl is not None and recipe is not None:
                return _proposal((context.configure_implementation(
                    impl, semantic_parameters={"task_mapping": recipe.to_data()},
                ),))
        ragged = is_ragged_gdn_type(state_type)
        singleton = is_singleton_ragged_gdn(state_type, tensor_of(node.type.fields[0]).shape[0])
        if effective_execution_mesh(context.module, node) == ExecutionMesh.dynamic():
            prefill = context.implementations(family, node=node, mode="prefill")
            prefill = tuple(impl for impl in prefill
                            if impl.variant != "sm120_token_scan" or _supports_fp32_scan(node, context.module))
            prefill = _verify_prefill_candidates(node, context, family, prefill)
            if prefill and (work := prefill[0].prefill_task_work(node, context.module)):
                return _propose_sm120_prefill(node, context, family, prefill, work)
        if ragged and (not singleton or len(node.inputs) in (4, 10)
                       or context.module.metadata.get("pinned_readonly")):
            config = gdn_state_config_from_type(state_type)
            if family == "gdn_convolution":
                channels_per_cta = 64
                tiles = (config.conv_dim + channels_per_cta - 1) // channels_per_cta
                return propose_ragged(node, context, "ragged_gdn_convolution", config.num_seqs * tiles)
            return propose_ragged(node, context, "ragged_gdn_recurrent", config.num_seqs * config.num_value_heads)
        from . import gdn_head_cta
        if family == "gdn_recurrent" and node.metadata.get(gdn_head_cta.OPT_IN) is True:
            implementation = context.implementation_model.implementation(gdn_head_cta.SM120_IMPLEMENTATION.id)
            if implementation is None or not gdn_head_cta.applicable(node, context):
                raise CodegenError("Whole-head GDN CTAs require the strict SM120 decode-one recurrence ABI.",
                                   node_id=node.id)
            return _proposal((context.configure_implementation(implementation),))
        return self._persistent_candidates(node, context, family, ragged)

    @staticmethod
    def _persistent_candidates(node, context, family, ragged):
        from . import gdn_head_cta

        candidates = []
        for implementation in context.implementations(family, node=node):
            if implementation.parameters.get("corex_gdn_tiles"):
                continue
            if ragged and (implementation.variant != "persistent" or implementation.contract.get("scalar_head_gates")):
                continue
            if implementation.contract.get("mode") == "prefill":
                continue
            if implementation.id == gdn_head_cta.SM120_IMPLEMENTATION.id or not _gdn_applicable(
                node, context, implementation
            ):
                continue
            if implementation.variant in ("sequence", "prefill_tiles"):
                candidates.append(_configure_amd_gdn_prefill(implementation, node, context))
                continue
            if implementation.parameters.get("gdn_q4_gates"):
                candidate = _configure_gdn_q4_gates(node, context, implementation)
                if candidate is not None:
                    candidates.append(candidate)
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


def _verify_prefill_candidates(node, context, family, prefill):
    from flagmega.ir.schemas.states.speculative_verify import is_transactional_verify

    if family != "gdn_recurrent" or not is_transactional_verify(context.module.metadata):
        return prefill
    candidates = tuple(impl for impl in prefill if impl.variant == "sm120_token_scan")
    if not candidates:
        raise CodegenError("The transactional GDN path requires the FP32 token scan.", node_id=node.id)
    return candidates


def _supports_fp32_scan(node, module):
    if len(node.inputs) != 9 or node.attrs.get("round_core") or node.attrs.get("round_normalized_qk"):
        return False
    return all(tensor_of(module.node_map[value].type).dtype == DType.FLOAT32 for value in node.inputs[1:])


def _propose_sm120_prefill(node, context, family, implementations, work):
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
    from flagmega.ir.schemas.states.speculative_verify import is_transactional_verify
    from flagmega.ir.types.dim_expr import ceil_div

    tokens = tensor_of(node.type.fields[0]).shape[0]
    if family != "gdn_recurrent":
        parameters = {}
        tasks = work[0]
        if not is_transactional_verify(context.module.metadata):
            if not tokens.is_fixed and tokens.maximum >= 8192:
                parameters["conv_inplace"] = True
            else:
                parameters["conv_parallel_rows"] = 32
                tasks *= ceil_div(tokens, parameters["conv_parallel_rows"])
        return propose_ragged(
            node, context, family, tasks, tile=work[1], implementations=implementations,
            semantic_parameters=parameters,
        )
    mapping = {"task_mapping": TaskLaunchRecipe(work[0], work[1], "ordinary").to_data()}
    chunk_recipe = TaskLaunchRecipe(ceil_div(tokens, 32) * 32, 1, "ordinary")
    wy = {"wy_chunk_recipe": chunk_recipe.to_data(), "wy_shared_qk": True}
    if (not tokens.is_fixed and tokens.maximum >= 8192
            and not is_transactional_verify(context.module.metadata)):
        wy.update(wy_subchunk_tokens=1024, wy_rows=tokens.to_data(), wy_dedup_prepare=True)
    return _proposal(tuple(context.configure_implementation(
        impl, semantic_parameters=mapping | (wy if impl.variant == "sm120_chunked_wy" else {}),
    ) for impl in implementations))


def gdn_prefill_work(node, module):
    convolution = node.op == "nn.gdn_convolution"
    state = module.node_map[node.inputs[int(convolution)]].type
    _, width = tensor_of(node.type.fields[0]).shape
    if (is_ragged_gdn_type(state) or len(node.inputs) != (3 if convolution else 9)):
        return None
    attrs = node.attrs
    fields = dict(state.fields)
    if convolution:
        if (width.fixed_value != 8192 or attrs["conv_kernel_size"] != 4
                or tuple(d.fixed_value for d in fields["convolution"].shape[-2:]) != (1024, 3)
                or fields["convolution"].dtype != VectorType(DType.FLOAT32, (8,))):
            return None
        work = 8192 // 64
    else:
        if (width.fixed_value != 4096 or tuple(d.fixed_value for d in fields["recurrent"].shape[-3:]) != (32, 128, 32)
                or fields["recurrent"].dtype != VectorType(DType.FLOAT32, (4,))
                or attrs.get("phase_plan") is not None
                or attrs.get("gate_math_mode", "accurate") != "accurate"
                or not all(attrs.get(key) == value for key, value in {
                    "num_key_heads": 16, "num_value_heads": 32, "key_head_dim": 128,
                    "value_head_dim": 128, "qk_norm_mode": "add", "output_gate": "sigmoid",
                    "norm_math_mode": "accurate", "preprojected_gates": True,
                }.items())):
            return None
        work = 32
    return work, 1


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


def _gdn_sequence_rows(node, context):
    output = node.type.fields[0]
    tensor = output.tensor if isinstance(output, DistributedType) else output
    if not all(dim.is_fixed for dim in tensor.shape) or tensor.rank != 2:
        return None
    return tensor.shape[0].fixed_value


def _configure_gdn_q4_gates(node, context, implementation):
    if not _gdn_q4_gates_applicable(node, context):
        return None
    params = {}
    if implementation.parameters.get("gdn_split_v"):
        params = _gdn_split_v_parameters(node, context, implementation)
        if params is None:
            return None
    return context.configure_implementation(implementation, semantic_parameters=params)


def _configure_amd_gdn_prefill(implementation, node, context):
    if implementation.variant == "sequence":
        heads = int(node.attrs["num_value_heads"])
        return context.configure_implementation(implementation, semantic_parameters={
            "task_mapping": TaskLaunchRecipe(heads, 1, "ordinary").to_data()})
    rows, channels = (dim.fixed_value for dim in tensor_of(node.type.fields[0]).shape)
    tile = implementation.parameters
    return context.configure_implementation(implementation, semantic_parameters={
        "task_mapping": TaskLaunchRecipe(
            -(-rows // tile["tile_tokens"]) * (channels // tile["tile_channels"]), tile["warps_per_cta"],
            "ordinary").to_data()})


def _amd_gdn_prefill_applicable(node, context, implementation) -> bool | None:
    is_gfx1151 = getattr(context.target, "codegen_architecture", None) == "gfx1151"
    if node.op == "nn.gdn_convolution":
        mesh = effective_execution_mesh(context.module, node)
        out_shape = tensor_of(node.type.fields[0]).shape
        tile = implementation.parameters
        tile_stride = int(tile.get("tile_channels", 32)) * int(tile.get("warps_per_cta", 8))
        tiles = (
            mesh is not None
            and mesh.kind is ExecutionMeshKind.DYNAMIC
            and is_gfx1151
            and not node.attrs.get("token_states")
            and not node.attrs.get("round_products")
            and not node.attrs.get("round_before_activation")
            and len(out_shape) == 2
            and all(dim.is_fixed for dim in out_shape)
            and out_shape[0].fixed_value >= int(node.attrs.get("conv_kernel_size", 2))
            and out_shape[1].fixed_value > 0
            and out_shape[1].fixed_value % tile_stride == 0
        )
        if tiles or implementation.variant == "prefill_tiles":
            return tiles and implementation.variant == "prefill_tiles"
    if node.op == "nn.gdn_recurrent_core":
        rows = _gdn_sequence_rows(node, context)
        output = tensor_of(node.type.fields[0])
        attrs = node.attrs
        prefill = (
            rows is not None
            and rows >= 16
            and node.metadata.get("kernel_program_kind") == "ordinary"
            and output.dtype == DType.FLOAT32
            and bool(attrs.get("preprojected_gates"))
            and not attrs.get("deferred_updates")
            and attrs.get("b_weight_encoding") is None
            and attrs.get("a_weight_encoding") is None
            and int(attrs.get("key_head_dim", 0)) == 128
            and int(attrs.get("value_head_dim", 0)) == 128
        )
        if implementation.variant == "sequence":
            return prefill and is_gfx1151
        if prefill and is_gfx1151:
            return False
    return None


def _gdn_applicable(node, context, implementation):
    from flagmega.codegen.triton.candidates.recurrent.platforms.nvidia.sm120 import gdn as gdn_sm120
    from flagmega.codegen.triton.catalogs.recurrent.gdn import (
        SM90_PHASED_V5,
        SM90_WHOLE_HEAD_IMPLEMENTATIONS,
        matches_sm90_direct_kernel,
    )

    amd_prefill = _amd_gdn_prefill_applicable(node, context, implementation)
    if amd_prefill is not None:
        return amd_prefill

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
