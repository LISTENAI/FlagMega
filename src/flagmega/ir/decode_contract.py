# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Decode geometry contracts used at import and target selection."""

from __future__ import annotations

from collections.abc import Mapping

def supports_sm120_ordinary_decode(metadata: Mapping[str, object]) -> bool:
    """Identify imported decode geometries eligible for SM120 ordinary programs."""
    tokens = metadata.get("tokens_per_call")
    if type(tokens) is not int or tokens not in range(1, 7):
        return False
    scope, mode = metadata.get("scope"), metadata.get("mode")
    if not ((scope, mode) == ("text-decoder", "decode-1")
            or (scope == "mtp-draft" and mode in ("mtp-1", "mtp-kv-sync"))):
        return False
    hidden = metadata.get("hidden_size")
    return type(hidden) is int and hidden > 0 and hidden % 256 == 0


__all__ = ["supports_sm120_ordinary_decode", "supports_sm90_pdl_ordinary_decode"]


def supports_sm90_pdl_ordinary_decode(module, target) -> bool:
    """Select single-device, batch-one BF16 decode for Hopper PDL."""
    from flagmega.ir.model import DType, TensorType, logical_type
    from flagmega.ir.ops.nn.attention._paged_attention_state import paged_attention_state_config_from_type
    from flagmega.passes.auto_distributed.independent_task_domain import ordinary_paged_attention_supported

    metadata = module.metadata
    placements = getattr(getattr(target, "options", None), "placements", ())
    if (getattr(getattr(target, "capability", None), "supports_pdl", False) is not True
            or getattr(target, "codegen_architecture", None) != "sm90"
            or getattr(target, "_explicit_placement", False)
            or getattr(target, "codegen_backend", None) not in (None, "triton")
            or metadata.get("kernel_program_partition") or not placements
            or any(p.physical_level_size("c") * p.physical_level_size("d") != 1 for p in placements)
            or metadata.get("mode") != "decode-1"
            or type(metadata.get("tokens_per_call")) is not int or metadata["tokens_per_call"] != 1
            or metadata.get("kernel_program_kind") not in (None, "ordinary")
            or metadata.get("layer") is not None):
        return False

    blocked = {"math.block_scaled_matmul", "nn.gdn_recurrent_core", "nn.kda_recurrent_core",
               "nn.gated_delta_state_step", "nn.dsa_paged_attention", "nn.dsa_paged_attention_gated",
               "nn.rms_norm_rope"}
    opted_in = metadata.get("sm90_pdl_ordinary_decode") is True
    fused = {"nn.rms_qkv_proj", "nn.rope_kv_cache_gqa_decode"}
    ops = {node.op for node in module.nodes}
    if (ops & blocked or not (opted_in or ops & (fused | {"nn.embedding", "nn.greedy_sample"}))
            or any(node.metadata.get("kernel_program_kind") == "persistent"
                   or not opted_in and node.metadata.get("execution_mesh") is not None
                   for node in module.nodes if node.op.startswith(("math.", "nn.", "ftt.", "tensors.")))):
        return False

    attention = [node for node in module.nodes if node.op == "nn.paged_attention"]

    def supports_attention(node):
        if not ordinary_paged_attention_supported(node, module):
            return False
        state = logical_type(module.node_map[node.inputs[1]].type)
        cache = paged_attention_state_config_from_type(state)
        return (cache.lanes == 8 and cache.cache_dtype == DType.BFLOAT16
                and (opted_in or cache.head_dim >= 64))

    if any(not supports_attention(node) for node in attention):
        return False
    if opted_in or ops & fused:
        return all(_supports_sm90_pre_rotated(node, module.node_map)
                   for node in module.nodes if node.op == "nn.rope_kv_cache_gqa_decode")
    if not attention or not ops & {"nn.rms_norm", "nn.norm_apply"}:
        return False

    def has_dtype(value, dtype):
        tensor = logical_type(module.node_map[value].type)
        return isinstance(tensor, TensorType) and tensor.dtype == dtype

    def bf16_projection(node):
        if (node.attrs["output_data_type"] != DType.BFLOAT16.value
                or not all(has_dtype(value, DType.BFLOAT16) for value in node.inputs[:4])):
            return False
        hidden = logical_type(module.node_map[node.inputs[0]].type).shape[-1].fixed_value
        if hidden is None or hidden < 512 or hidden % 256:
            return False
        weights = [module.node_map[value] for value in node.inputs[1:4]]
        return all(weight.op == "tensors.permute" and tuple(weight.attrs["axes"]) == (1, 0)
                   and has_dtype(weight.inputs[0], DType.BFLOAT16) for weight in weights)

    if not (any(bf16_projection(node) for node in module.nodes if node.op == "nn.qkv_parallel_linear")
            and any(all(has_dtype(value, DType.FLOAT32) for value in node.inputs[1:])
                    for node in module.nodes if node.op == "nn.rope")):
        return False
    from flagmega.passes.graph.attention.form_sm90_pdl_frontend import form_sm90_pdl_frontend

    formed = form_sm90_pdl_frontend(module)
    formed_ops = {node.op for node in formed.nodes}
    if not fused <= formed_ops or "nn.paged_attention" in formed_ops:
        return False

    def direct_qkv_input(value, index):
        source = formed.node_map[value]
        while source.op == "tensors.reshape":
            source = formed.node_map[source.inputs[0]]
        if source.op != "builtin.get_item" or source.attrs["index"] != index:
            return None
        projection = formed.node_map[source.inputs[0]]
        return projection.id if projection.op == "nn.rms_qkv_proj" else None

    # Automatic PDL selection assumes the attention immediately consumes the
    # three projections. Extra per-head transforms use their usual schedule.
    for node in formed.nodes:
        if node.op == "nn.rope_kv_cache_gqa_decode":
            if formed.node_map[node.inputs[1]].op == "builtin.none":
                if not _supports_sm90_pre_rotated(node, formed.node_map):
                    return False
                continue
            projections = [direct_qkv_input(value, index) for index, value in enumerate(node.inputs[:3])]
            if projections[0] is None or len(set(projections)) != 1:
                return False
    return True


def _supports_sm90_pre_rotated(node, nodes):
    missing = tuple(nodes[value].op == "builtin.none" for value in node.inputs[1:5])
    if not any(missing):
        return True
    if not all(missing):
        return False
    query, state = (nodes[node.inputs[index]] for index in (0, 5))
    if (query.op != "builtin.get_item" or state.op != "builtin.get_item"
            or query.attrs["index"] != 0 or state.attrs["index"] != 1 or query.inputs != state.inputs):
        return False
    projection = nodes[query.inputs[0]]
    return (projection.op == "nn.rms_qkv_proj" and len(projection.inputs) == 9
            and projection.inputs[8] == node.inputs[6])
