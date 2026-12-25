# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM90 selected-kernel workspace ABI policy."""

from dataclasses import replace
from math import prod

from flagmega.abi.programs.routed_experts import GROUPED_FAMILY, grouped_workspace_shapes
from flagmega.ir import (
    Candidate,
    DistributedType,
    DType,
    IRModule,
    Node,
    TupleType,
    ceil_div,
    local_tensor_type,
    tensor_type,
)
from flagmega.ir.ops.nn.sampling.greedy_sample import GreedySample
from flagmega.ir.types.distributed_inference import tensor_of


def attach_workspace_requirements(
    node: Node,
    candidates: tuple[Candidate, ...],
    module: IRModule,
    *,
    mesh_hierarchy: tuple[int, ...],
    topology=None,
) -> tuple[Candidate, ...]:
    """Make internal scratch explicit before candidate selection is frozen."""

    result = []
    for candidate in candidates:
        requirements = _requirements(node, candidate, module, mesh_hierarchy, topology)
        result.append(
            replace(candidate, parameters={
                **dict(candidate.parameters),
                "workspaces": requirements,
            })
            if requirements else candidate
        )
    return tuple(result)


def _requirements(node, candidate, module, mesh_hierarchy, topology):
    family = str(candidate.parameters.get("family", ""))
    variant = str(candidate.parameters.get("variant", ""))
    mesh_size = prod(mesh_hierarchy)
    values = []

    def workspace(
        name, dtype, shape, alignment=256, *, lifetime="invocation"
    ):
        values.append({
            "name": name,
            "type": tensor_type(dtype, shape),
            "memory_space": "workspace",
            "alignment": alignment,
            "lifetime": lifetime,
        })

    if family == GROUPED_FAMILY:
        _, _, _, offsets, ids, _, hidden = (tensor_of(module.node_map[value].type) for value in node.inputs)
        shapes = grouped_workspace_shapes(ids.shape[0], ids.shape[1].fixed_value,
                                          offsets.shape[1].fixed_value, hidden.shape[1].fixed_value,
                                          node.attrs["intermediate_dim"])
        for name, (dtype, shape) in shapes.items():
            workspace(name, dtype, shape)

    _reserve_attention_workspaces(family, variant, module, node, topology, candidate, workspace)

    if family == "mhc_pre" and variant in {"cooperative_stream_fma", "cooperative_contiguous_tf32"}:
        streams = tensor_of(module.node_map[node.inputs[0]].type)
        hc = streams.shape[1].fixed_value
        splits = int(node.attrs.get("projection_splits", 1))
        # Coefficient and square partials are indexed by logical split. The
        # last hc entries publish pre coefficients for the collapse phase.
        workspace("projection_partials", DType.FLOAT32,
                  (streams.shape[0], (hc * (hc + 2) + 1) * splits + hc))

    _reserve_wgmma_workspaces(family, variant, module, node, workspace)

    _reserve_block_scaled_workspaces(family, variant, node, module, workspace)
    _reserve_recurrent_workspaces(family, node, module, workspace, variant, candidate)

    if family == "dense_matmul" and candidate.parameters.get("epilogue") == "cast_logits_argmax":
        workspace("partial_max", DType.FLOAT32, (1, mesh_size), 128)
        workspace("partial_index", DType.INT32, (1, mesh_size), 128)

    if family == "sm90_pdl_gemv":
        from flagmega.codegen.triton.catalogs.matmul.platforms.nvidia.sm90.pdl_gemv import sm90_pdl_gemv_workspaces

        result = node.type.fields[0] if isinstance(node.type, TupleType) else node.type
        n = tensor_of(result).shape[-1].fixed_value
        return sm90_pdl_gemv_workspaces(variant, n, candidate.parameters, topology)

    if family == "greedy_sample" and variant in ("distributed_argmax", "sm120_two_pass"):
        logits = module.node_map[GreedySample.logits.read(node.inputs)].type
        local = local_tensor_type(logits) if isinstance(logits, DistributedType) else logits
        owners = mesh_size
        if variant == "sm120_two_pass":
            tile = candidate.parameters["vocab_tile"]
            owners = (local.shape[1].fixed_value + tile - 1) // tile
        elif "ascend_greedy_cores" in candidate.parameters:
            from flagmega.codegen.triton.programs.kernel_programs import greedy_sample_strided_workers

            owners = greedy_sample_strided_workers(
                local.shape[1].fixed_value, candidate.parameters["vocab_tile"],
                candidate.parameters["ascend_greedy_cores"],
            )
        workspace("partial_max", DType.FLOAT32, (local.shape[0], owners), 128)
        workspace("partial_index", DType.INT32, (local.shape[0], owners), 128)

    if family == "gather_reduce_add_norm_stats":
        if not isinstance(node.type, TupleType) or len(node.type.fields) != 2:
            return ()
        value = tensor_of(node.type.fields[0])
        workspace("collective", value.dtype, value.shape)
        # One RMS partial per (mesh owner, owner-local PARTIAL-input row). The
        # partials kernel writes `shard_index * local_rows + row`, where local_rows
        # is the partial INPUT's local row count (token-replicated, so it spans
        # the token axis). The statistics OUTPUT may be token-sharded to a single
        # row per owner, so sizing by the output would undersize the workspace --
        # size by the input. M==1 (decode) keeps the flat (mesh_size,) layout.
        partial_type = module.node_map[node.inputs[0]].type
        local_partial = (
            local_tensor_type(partial_type)
            if isinstance(partial_type, DistributedType)
            else partial_type
        )
        from math import prod as _prod
        local_rows = _prod(dim.maximum for dim in local_partial.shape[:-1])
        partials_shape = (mesh_size,) if local_rows == 1 else (mesh_size, local_rows)
        workspace("norm_stats_partials", DType.FLOAT32, partials_shape, 128)

    if family == "gather_reduce_add_norm_apply":
        components = 2 if bool(node.attrs.get("use_mean", False)) else 1
        collective_owner_count = int(
            candidate.parameters.get("owner_count", mesh_size)
        )
        # One (components, owner) statistics slab per owner-local outer (token)
        # row. The outer rows are the dimensions BEFORE the normalization axis;
        # the suffix shape[axis:] is reduced into a single statistic. M==1
        # (decode) keeps the flat single-row layout; M>1 (prefill) prepends the
        # row axis so each token reduces its own independent RMS. The renderer
        # iterates the FINER of the partial-input / value-output local domains
        # (by scalar capacity) and indexes the workspace by THAT domain's outer
        # rows; equal total capacity need not mean equal row count, so size from
        # the selected domain, not the output, or the store overruns the buffer.
        value_type = node.type.fields[0] if isinstance(node.type, TupleType) else node.type
        partial_type = module.node_map[node.inputs[0]].type
        local_value = (
            local_tensor_type(value_type)
            if isinstance(value_type, DistributedType)
            else value_type
        )
        local_partial = (
            local_tensor_type(partial_type)
            if isinstance(partial_type, DistributedType)
            else partial_type
        )
        partial_capacity = prod((dim.fixed_value for dim in local_partial.shape), start=1)
        value_capacity = prod((dim.fixed_value for dim in local_value.shape), start=1)
        domain_local = local_partial if partial_capacity <= value_capacity else local_value
        axis = int(node.attrs.get("axis", 0))
        axis = axis + len(domain_local.shape) if axis < 0 else axis
        local_rows = prod(
            (dim.fixed_value for dim in domain_local.shape[:axis]), start=1
        )
        partials_shape = (
            (components, collective_owner_count)
            if local_rows == 1
            else (local_rows, components, collective_owner_count)
        )
        workspace("norm_stats_partials", DType.FLOAT32, partials_shape, 128)

    if family == "add_norm_stats" and variant == "rms":
        # One RMS partial per (outer row, block owner): the dimensions before
        # the normalized axis are independent per-token statistics. A single
        # outer row keeps the flat (mesh_size,) layout.
        value = tensor_of(node.type.fields[0]) if isinstance(node.type, TupleType) else None
        outer_rows = 1
        if value is not None:
            axis = int(node.attrs.get("axis", -1))
            axis = axis + len(value.shape) if axis < 0 else axis
            if value.shape[:axis]:
                outer_rows = prod(dim.fixed_value for dim in value.shape[:axis])
        partials_shape = (mesh_size,) if outer_rows == 1 else (outer_rows, mesh_size)
        workspace("norm_stats_partials", DType.FLOAT32, partials_shape, 128)

    if (
        node.op == 'ftt.matmul_norm_stats'
        and family == "dense_matmul"
        and candidate.parameters.get("distribution_schedule", {}).get("kind")
        == "reduction_split"
    ):
        if not isinstance(node.type, TupleType) or len(node.type.fields) != 2:
            return ()
        value = tensor_of(node.type.fields[0])
        workspace(
            "matmul_partial",
            value.dtype,
            (mesh_size, *value.shape),
        )
        workspace("norm_stats_partials", DType.FLOAT32, (mesh_size,), 128)

    return tuple(values)


def _reserve_attention_workspaces(family, variant, module, node, topology, candidate, workspace):
    if family == "paged_attention_split" and variant == "ordinary_split_kv":
        from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type

        query = tensor_of(module.node_map[node.inputs[0]].type)
        config = paged_attention_state_config_from_type(module.node_map[node.inputs[1]].type)
        layout = node.attrs["layout"]
        heads = query.shape[layout.index("head")].fixed_value
        # Keep CTA coverage near one chip wave and bound empty short-context
        # shards. The split points themselves use the actual context length.
        slots = max(1, min(8, (topology.sm_count + heads - 1) // heads,
                           config.max_sequence_length // candidate.parameters["token_tile"]))
        stats = (heads, slots)
        workspace("partial_max", DType.FLOAT32, stats)
        workspace("partial_sum", DType.FLOAT32, stats)
        workspace("partial_acc", DType.FLOAT32, (*stats, config.head_dim))

    if family == "dsa_paged_attention" and variant == "gqa_split_kv":
        from flagmega.codegen.triton.catalogs.attention.dsa_paged_attention import (
            dsa_decode_extents,
            dsa_decode_geometry,
        )

        inputs = tuple(module.node_map[value].type for value in node.inputs)
        geometry = dsa_decode_geometry(node.attrs, inputs, candidate.parameters, topology)
        extents = dsa_decode_extents(node.attrs, inputs)
        stats = (extents["num_query_heads"], geometry.num_splits)
        workspace("partial_max", DType.FLOAT32, stats)
        workspace("partial_sum", DType.FLOAT32, stats)
        workspace("partial_acc", DType.FLOAT32, (*stats, extents["head_dim"]))

    if family == "dsa_paged_attention" and variant == "bi_v150_decode_phased":
        query = tensor_of(module.node_map[node.inputs[0]].type)
        topk = tensor_of(module.node_map[node.inputs[1]].type)
        layout = tuple(node.attrs["layout"])
        heads = query.shape[layout.index("head")].fixed_value
        lanes = getattr(query.dtype, "lane_count", 1)
        head_dim = query.shape[layout.index("dim")].fixed_value * lanes
        topk_width = topk.shape[-1].fixed_value
        token_tile = int(candidate.parameters["token_tile"])
        num_tiles = (topk_width + token_tile - 1) // token_tile
        workspace("scores", DType.FLOAT32, (heads, topk_width))
        workspace("slot_base", DType.INT64, (topk_width,))
        workspace("softmax_stats", DType.FLOAT32, (heads, 2))
        workspace("tile_acc", DType.FLOAT32, (heads, num_tiles, head_dim))

    if family == "dsa_paged_attention" and variant == "sm120_paged_flash":
        from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type

        query = tensor_of(module.node_map[node.inputs[0]].type)
        config = paged_attention_state_config_from_type(module.node_map[node.inputs[2]].type)
        max_tokens = query.shape[0].maximum
        if config.max_sequence_length > 2048 and max_tokens is not None and max_tokens > 1:
            n_tiles = ceil_div(query.shape[0], 4)
            workspace("union_blocks", DType.INT32, (n_tiles, 2048))
            workspace("union_masks", DType.UINT8, (n_tiles, 2048))
            workspace("union_counts", DType.INT32, (n_tiles,))


def _reserve_wgmma_workspaces(family, variant, module, node, workspace):
    if family == "sparse_experts_gate_up" and variant == "cooperative_wgmma":
        from flagmega.codegen.triton.renderers.moe.cooperative_geometry import cooperative_gate_geometry
        from flagmega.ir.ops.core import get_definition

        geometry = cooperative_gate_geometry({
            parameter.name: module.node_map[node.inputs[index]].type
            for index, parameter in enumerate(get_definition(node.op).input_parameters)
        }, node.type)
        if geometry is None:
            raise ValueError("Cooperative FP8 expert workspace requires a proven chip owner domain.")
        workspace("projection_partials", DType.FLOAT32, geometry.partial_shape)
        workspace("activation_scales", DType.FLOAT32, geometry.scale_shape)

    if family == "sparse_experts_gate_up" and variant == "complete_k_wgmma":
        from flagmega.codegen.triton.renderers.moe.cooperative_geometry import cooperative_gate_geometry
        from flagmega.ir.ops.core import get_definition

        geometry = cooperative_gate_geometry({
            parameter.name: module.node_map[node.inputs[index]].type
            for index, parameter in enumerate(get_definition(node.op).input_parameters)
        }, node.type)
        if geometry is None:
            raise ValueError("Complete-K experts require a proven chip owner domain.")
        workspace("quantized_activations", DType.FLOAT8_E4M3FN,
                  (geometry.tokens, geometry.chip_routes, geometry.reduction))
        workspace("activation_scales", DType.FLOAT32, geometry.scale_shape)

    if family == "matmul_glu" and variant == "cooperative_wgmma":
        from flagmega.codegen.triton.renderers.quantized.block_fp8.matmul_glu_geometry import cooperative_glu_geometry
        from flagmega.ir.ops.core import get_definition

        geometry = cooperative_glu_geometry({
            parameter.name: module.node_map[node.inputs[index]].type
            for index, parameter in enumerate(get_definition(node.op).input_parameters)
        }, node.type, node.attrs)
        if geometry is None:
            raise ValueError("Cooperative FP8 GLU requires matching complete chip owner domains.")
        workspace("gate_partials", DType.FLOAT32, geometry.partial_shape)
        workspace("up_partials", DType.FLOAT32, geometry.partial_shape)
        workspace("activation_scales", DType.FLOAT32, geometry.scale_shape)

    if family == "block_fp8" and variant == "cooperative_wgmma":
        from flagmega.codegen.triton.renderers.quantized.block_fp8.geometry import cooperative_block_geometry

        geometry = cooperative_block_geometry(dict(zip(
            ("value", "weight", "weight_scale"),
            (module.node_map[value].type for value in node.inputs), strict=True,
        )), node.type, node.attrs)
        if geometry is None:
            raise ValueError("Cooperative FP8 projection requires a proven complete chip owner domain.")
        workspace("projection_partials", DType.FLOAT32, geometry.partial_shape)
        workspace("activation_scales", DType.FLOAT32, geometry.scale_shape)


def _reserve_block_scaled_workspaces(family, variant, node, module, workspace):
    if family == "block_fp8" and variant in ("prefill_mma", "hc8_mma"):
        activation = tensor_of(module.node_map[node.inputs[0]].type)
        packed = tensor_of(module.node_map[node.inputs[1]].type)
        workspace("dense_value", DType.BFLOAT16, (activation.shape[0], activation.shape[1]))
        workspace("dense_weight", DType.BFLOAT16, (packed.shape[0], activation.shape[1]))

    if family == "block_fp8" and node.attrs.get("int8_plane_screen"):
        n = tensor_of(node.type).shape[-1].fixed_value
        tile = 8
        lower = -(-n // tile)
        workspace("screen_upper", DType.FLOAT32, (n,))
        workspace("screen_lower", DType.FLOAT32, (lower,))
        workspace("screen_max", DType.FLOAT32, (-(-lower // 1024),))
        workspace("screen_threshold", DType.FLOAT32, (1,))
        workspace("screen_candidates", DType.INT32, (n,))
        workspace("screen_count", DType.INT32, (1,))
        if module.metadata.get("sm120_decode_tuning") == "seeded":
            workspace("screen_final_candidates", DType.INT32, (n,))
            workspace("screen_final_count", DType.INT32, (1,))


def _reserve_recurrent_workspaces(family, node, module, workspace, variant, candidate):
    if family == "gdn_fused_q8":
        from flagmega.codegen.triton.candidates.recurrent.gdn_fused_q8 import geometry_for_node, workspaces_for

        geometry = geometry_for_node(node, module)
        for name, (dtype, shape) in workspaces_for(
            geometry.rows, geometry.conv_channels, geometry.num_value_heads, geometry.value_dim
        ).items():
            workspace(name, dtype, shape, 128 if name == "core_scratch" else 16)

    if family == "gdn_recurrent" and variant == "sm120_chunked_wy":
        shape = tensor_of(node.type.fields[0]).shape
        workspace("core_scratch", DType.FLOAT32, (shape[0], shape[1].fixed_value), 128)
        chunks = ceil_div(shape[0], 32)
        workspace("wy_scratch", DType.FLOAT16, (chunks, 32, 32, 336), 128)
    elif family == "gdn_recurrent" and variant in {"whole_head_sm90_phased_v4", "whole_head_sm90_phased_v5"}:
        from flagmega.codegen.triton.catalogs.recurrent.gdn import sm90_head_geometry, sm90_phased_scratch_for

        for name, (dtype, shape) in sm90_phased_scratch_for(**sm90_head_geometry(node.attrs)).items():
            workspace(name, dtype, shape, 128)
    elif family == "gdn_recurrent" and variant not in ("whole_head_sm90_direct32", "contiguous", "sm120_token_scan"):
        from flagmega.codegen.triton.candidates.recurrent.platforms.nvidia.sm120.gdn import RECURRENT
        if variant == RECURRENT:
            workspace("normalized_qkv", DType.FLOAT32, (10240,))
            workspace("beta", DType.FLOAT32, (48,))
            workspace("gate", DType.FLOAT32, (48,))
        # Each owner computes its dense local value slice, while RMS
        # normalization is over a complete value head. nncase materializes
        # this as the recurrent core scratch buffer; making it a caller-owned
        # PrimFunction workspace gives the inter-owner barrier a real ABI.
        workspace(
            "core_scratch",
            DType.FLOAT32,
            (
                int(node.attrs["num_value_heads"]),
                int(node.attrs["value_head_dim"]),
            ),
            128,
        )

        if (
            variant == "whole_head_sm90_direct128"
            or variant.endswith("_v3")
            and variant.startswith("whole_head_sm90_direct")
        ):
            heads = node.attrs["num_value_heads"]
            slices = node.attrs["value_head_dim"] // candidate.parameters["tile_state"][1]
            partials = slices if variant == "whole_head_sm90_direct128" else slices * candidate.parameters["num_warps"]
            workspace("partial_ss", DType.FLOAT32, (heads, partials), 128)
            workspace("head_arrival_counter", DType.INT32, (heads,), 128, lifetime="persistent_zeroed")


__all__ = ["attach_workspace_requirements"]
