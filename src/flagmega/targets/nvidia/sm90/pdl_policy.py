# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA SM90 ordinary decode eligibility."""

from dataclasses import replace

from flagmega.ir.schemas.decode_geometry import is_exact_single_token
from flagmega.passes.distributed.search.independent_task_domain import lower_ordinary_decode
from flagmega.targets.ftt.triton_policies import FttExecutionDomainPolicy


def supports_sm90_pdl_ordinary_decode(module, target) -> bool:
    """Select single-device, batch-one BF16 decode for Hopper PDL."""
    from flagmega.ir.core.model import DType, TensorType, logical_type
    from flagmega.ir.schemas.paged_attention_layout import ordinary_paged_attention_supported
    from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type

    metadata = module.metadata
    placements = getattr(getattr(target, "options", None), "placements", ())
    if (getattr(getattr(target, "capability", None), "supports_pdl", False) is not True
            or getattr(target, "codegen_architecture", None) != "sm90"
            or getattr(target, "_explicit_placement", False)
            or getattr(target, "codegen_backend", None) not in (None, "triton")
            or metadata.get("kernel_program_partition") or not placements
            or any(p.physical_level_size("c") * p.physical_level_size("d") != 1 for p in placements)
            or not is_exact_single_token(module)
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

    indices = [module.node_map[value] for value in module.function_map[module.entry].parameters
               if module.node_map[value].attrs.get("name") == "logits_indices"]
    if any(logical_type(node.type).shape[0].minimum != 1 or logical_type(node.type).shape[0].maximum != 1
           for node in indices):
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
    from flagmega.targets.nvidia.sm90.passes.form_pdl_frontend import form_sm90_pdl_frontend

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
    return _supports_phased_sm90_projections(formed, direct_qkv_input)


def _supports_phased_sm90_projections(formed, direct_qkv_input):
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



class Sm90PdlExecutionDomainPolicy(FttExecutionDomainPolicy):
    def supports_ordinary_decode(self, module):
        return True

    def prepare_ordinary_decode_graph(self, module):
        from flagmega.targets.nvidia.sm90.passes.form_pdl_backend import form_sm90_pdl_backend
        from flagmega.targets.nvidia.sm90.passes.form_pdl_frontend import form_sm90_pdl_frontend

        if not module.metadata.get("sm90_pdl_ordinary_decode"):
            module = form_sm90_pdl_backend(form_sm90_pdl_frontend(module), force=True)
        had_ordinary_decode = bool(module.metadata.get("single_gpu_ordinary_decode"))
        module = lower_ordinary_decode(module, admit=self.supports_ordinary_decode)
        if not had_ordinary_decode and module.metadata.get("single_gpu_ordinary_decode"):
            module = replace(module, metadata={**module.metadata, "sm90_pdl_ordinary_decode": True})
        return module
