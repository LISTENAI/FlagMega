# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target-independent semantic TIR proposals for decomposed attention ops."""

from __future__ import annotations

from math import prod

from flagmega.codegen.triton.candidates.core import (
    TritonCandidateContext,
    TritonCandidateProposal,
    propose_ragged,
)
from flagmega.codegen.triton.layout.single_owner import corex_dsa_decode_recipe, corex_g32_diagnostic
from flagmega.ir import Candidate, DType, Node, RefType
from flagmega.ir.schemas.execution_mesh import (
    ExecutionMesh,
    ExecutionMeshKind,
    effective_execution_mesh,
    node_execution_mesh,
)
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.schemas.states.paged_attention import is_ragged_paged_type, paged_attention_state_config_from_type
from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T, is_transactional_verify
from flagmega.ir.types.dim_expr import is_bounded_rows
from flagmega.ir.types.distributed_inference import tensor_of


class AttentionPrimitiveSemanticTIRCandidateProvider:
    """Keep attention decomposition semantic until microkernel selection.

    The graph has already been schema-checked by each operation definition.
    This provider intentionally contributes no physical schedule parameters;
    targets may implement the same semantic operations with different kernel
    families without changing importer, rewrite, or pass behavior.
    """

    op_names = frozenset({
        "nn.rotary_embedding",
        "nn.paged_attention",
        "nn.rope",
        "nn.update_paged_attention_kv_cache",
        "nn.update_paged_attention_kv_cache_pair",
        "nn.qsa_indexer",
        "nn.ple_gate",
        "nn.ple_short_conv",
        "nn.ple_grouped_gate",
        "nn.ple_gated_norm",
        "nn.dsa_indexer",
        "nn.dsa_paged_attention",
        "nn.dsa_paged_attention_gated",
        "nn.rms_norm_rope",
        "ftt.vectorized_rope"})

    def _propose_dynamic_attention(
        self,
        node: Node,
        context: TritonCandidateContext,
    ) -> TritonCandidateProposal | None:
        if node.op in {"nn.ple_short_conv", "nn.ple_grouped_gate", "nn.ple_gated_norm"}:
            mesh = effective_execution_mesh(context.module, node)
            if mesh is not None and mesh.kind is ExecutionMeshKind.DYNAMIC:
                family = node.op.split(".", 1)[1]
                candidates = tuple(
                    context.configure_implementation(impl, semantic_parameters={
                        "task_mapping": ple_task_recipe(
                            family, context.module.node_map[node.inputs[0]].type, impl.parameters,
                        ).to_data(),
                    })
                    for impl in context.implementations(family, mode="decode")
                    if impl.facts.get("independent_ple_tasks")
                )
                if candidates:
                    return TritonCandidateProposal(candidates, context.choose_default(family, candidates, node=node))
        if getattr(context.target, "codegen_platform", None) != "amd":
            return None
        if node.op in {"nn.rope", "ftt.vectorized_rope"}:
            mesh = node_execution_mesh(node)  # set by the prefill task marking
            if mesh is not None and mesh.kind is ExecutionMeshKind.DYNAMIC:
                result = tensor_of(node.type)
                if all(dim.is_fixed for dim in result.shape):
                    elements = prod(dim.fixed_value for dim in result.shape) * getattr(result.dtype, "lane_count", 1)
                    candidates = tuple(
                        context.configure_implementation(impl, semantic_parameters={
                            "task_mapping": TaskLaunchRecipe(elements, 4096, "ordinary").to_data()})
                        for impl in context.implementations("rope", mode="decode"))
                    if candidates:
                        return TritonCandidateProposal(candidates, candidates[0].id)
        if (
            node.op == "nn.dsa_paged_attention"
            and getattr(context.target, "codegen_architecture", None) == "gfx1151"
            and context.module.metadata.get("floating_point_contract") != "strict"
        ):
            mesh = effective_execution_mesh(context.module, node)
            if mesh is not None and mesh.kind is ExecutionMeshKind.DYNAMIC:
                query = tensor_of(context.module.node_map[node.inputs[0]].type)
                state = context.module.node_map[node.inputs[2]].type
                cache = (
                    tensor_of(next(value for _, value in state.fields))
                    if hasattr(state, "fields") and not hasattr(state, "shape")
                    else tensor_of(state)
                )
                query_dim = (
                    query.shape[-1].fixed_value * getattr(query.dtype, "lane_count", 1)
                    if query.shape[-1].is_fixed
                    else None
                )
                if (
                    getattr(cache.dtype, "elem_type", cache.dtype) == DType.FLOAT16
                    and query.shape[0].is_fixed
                    and query.shape[0].fixed_value >= 16
                    and query_dim is not None
                    and query_dim % 32 == 0
                    and cache.shape[-2].is_fixed
                ):
                    rows, kv_heads = query.shape[0].fixed_value, cache.shape[-2].fixed_value
                    candidates = tuple(
                        context.configure_implementation(impl, semantic_parameters={
                            "task_mapping": TaskLaunchRecipe(
                                rows * kv_heads, int(impl.parameters["rows_per_cta"]), "ordinary").to_data()})
                        for impl in context.implementations("dsa_paged_attention", mode="decode")
                        if impl.variant == "prefill_rows")
                    if candidates:
                        return TritonCandidateProposal(candidates, candidates[0].id)
        return None

    def propose(
        self,
        node: Node,
        context: TritonCandidateContext | None,
    ) -> TritonCandidateProposal | None:
        if node.op not in self.op_names:
            return None
        if context is not None and (prefill := _propose_sm120_prefill(node, context)) is not None:
            return prefill
        if context is not None and node.op == "nn.rotary_embedding":
            source = context.module.node_map[node.inputs[1]].type
            if not isinstance(source, RefType):
                return propose_ragged(node, context, "rotary_positions", tensor_of(source).shape[0])
        if context is not None and node.op in {"nn.paged_attention", "nn.update_paged_attention_kv_cache",
                       "nn.update_paged_attention_kv_cache_pair"}:
            state = context.module.node_map[node.inputs[1]].type
            if is_ragged_paged_type(state):
                if node.op == "nn.paged_attention":
                    query = tensor_of(context.module.node_map[node.inputs[0]].type)
                    heads = query.shape[node.attrs["layout"].index("head")].fixed_value
                    return propose_ragged(node, context, "ragged_paged_attention", query.shape[0] * heads)
                return propose_ragged(node, context, "ragged_kv_update", dict(state.fields)["slot_mapping"].shape[0])
        if node.op == "nn.paged_attention":
            return None
        if context is not None and (dynamic := self._propose_dynamic_attention(node, context)) is not None:
            return dynamic
        whole_head = node_execution_mesh(node) == ExecutionMesh.fixed((1,), axes=("b",))
        if whole_head and node.op in {"nn.dsa_paged_attention", "nn.dsa_paged_attention_gated", "nn.rms_norm_rope"}:
            family = "rms_norm_rope" if node.op == "nn.rms_norm_rope" else "dsa_paged_attention"
            implementations = context.implementations(family, mode="decode")
            optimized = tuple(impl for impl in implementations if impl.matches_whole_head_domain(node, context.module))
            if optimized:
                allowed = optimized
                if node.op == "nn.dsa_paged_attention":
                    allowed += tuple(
                        impl
                        for impl in implementations
                        if not impl.facts.get("whole_head_cta") and not impl.facts.get("phased_dsa_corex")
                        and impl.variant not in ("prefill_rows", "query_norm_rope")
                    )
                candidates = tuple(context.configure_implementation(impl) for impl in allowed)
                return TritonCandidateProposal(candidates, context.choose_default(family, candidates, node=node))
        parameters = {}
        if context is not None and node.op == "nn.dsa_paged_attention" and corex_g32_diagnostic(context):
            recipe = _corex_dsa_decode_work(node, context.module)
            if recipe is not None:
                phased = tuple(
                    impl
                    for impl in context.implementations(
                        "dsa_paged_attention", node=node, mode="decode", corex_g32_decode=True
                    )
                    if impl.facts.get("phased_dsa_corex")
                )
                if phased:
                    candidates = tuple(context.configure_implementation(impl) for impl in phased)
                    return TritonCandidateProposal(candidates, candidates[0].id)
                parameters = {"corex_decode_heads": True, "task_mapping": recipe.to_data()}
        candidate = Candidate(f"semantic.{node.op}", parameters, {})
        return TritonCandidateProposal(
            (candidate,), candidate.id, selection_kind="semantic_tir"
        )


_PREFILL_FAMILIES = {
    "nn.rotary_embedding": "rotary_embedding",
    "nn.rms_norm_rope": "rms_norm_rope",
    "nn.update_paged_attention_kv_cache": "update_paged_attention_kv_cache",
    "nn.update_paged_attention_kv_cache_pair": "update_paged_attention_kv_cache_pair",
    "nn.qsa_indexer": "qsa_indexer",
    "nn.dsa_paged_attention_gated": "dsa_paged_attention",
    "nn.dsa_paged_attention": "dsa_paged_attention",
}


def _propose_sm120_prefill(node, context):
    family = _PREFILL_FAMILIES.get(node.op)
    if (family is not None and effective_execution_mesh(context.module, node) == ExecutionMesh.dynamic()
            and (prefill := context.implementations(family, node=node, mode="prefill"))
            and (work := prefill[0].prefill_task_work(node, context.module))):
        params = {}
        if (family in ("qsa_indexer", "update_paged_attention_kv_cache", "update_paged_attention_kv_cache_pair")
                and is_transactional_verify(context.module.metadata)
                and is_bounded_rows(
                    tensor_of(context.module.node_map[node.inputs[0]].type).shape[0], max_rows=MAX_SMALL_T,
                )):
            params["verify_parallel_rows"] = True
        if family == "dsa_paged_attention":
            tokens = tensor_of(context.module.node_map[node.inputs[0]].type).shape[0]
            config = paged_attention_state_config_from_type(context.module.node_map[node.inputs[2]].type)
            if config.max_sequence_length > 2048:
                if is_transactional_verify(context.module.metadata) and is_bounded_rows(tokens, max_rows=MAX_SMALL_T):
                    params.update(sparse_num_stages=1, verify_query_rows=True, verify_kv_splits=8)
                elif tokens.maximum >= 256:
                    params.update(dense_query_tile=8, sparse_num_stages=2)
                    if config.cache_dtype.value == "uint8" and config.max_sequence_length > 32768:
                        params.update(prefill_pair_start=8192, prefill_query_start=32768,
                                      prefill_pair_overflow_fallback=True, prefill_quad_cap=1024)
        return propose_ragged(node, context, family, work[0], tile=work[1], implementations=prefill,
                              semantic_parameters=params)
    return None


def _corex_dsa_decode_work(node, module):
    query, topk, state, _ = (module.node_map[value].type for value in node.inputs)
    recipe = corex_dsa_decode_recipe(query, topk, node.type, node.attrs)
    if recipe is None or not isinstance(state, RefType) or is_ragged_paged_type(state):
        return None
    config = paged_attention_state_config_from_type(state)
    if ((config.cache_dtype, config.block_size, config.num_kv_heads, config.head_dim, config.lanes)
            == (DType.BFLOAT16, 256, 2, 256, 8) and config.pooled_ratio is None):
        return recipe
    return None


def _dsa_paged_attention_work(node, module, inputs, shape, tokens, config, attrs, *, corex):
    topk = tensor_of(inputs[1])
    lanes = getattr(tensor_of(inputs[0]).dtype, "lane_count", 1)
    if corex:
        if (node.op != "nn.dsa_paged_attention" or config.head_dim not in (64, 128, 256)
                or shape[-1].fixed_value * lanes != config.head_dim or topk.shape[0] != tokens
                or attrs.get("index_traversal", "slots") != "slots"):
            return None
        return tokens * shape[1].fixed_value
    if ((config.num_kv_heads, config.head_dim) != (2, 256) or shape[1].fixed_value != 16
            or shape[-1].fixed_value * lanes != 256 or topk.shape[0] != tokens
            or topk.shape[1].fixed_value != 2051
            or not attrs.get("prefix_topk") or attrs.get("index_traversal", "slots") != "slots"):
        return None
    from flagmega.ir.types.dim_expr import ceil_div

    if (config.max_sequence_length > 2048 and is_transactional_verify(module.metadata)
            and is_bounded_rows(tokens, max_rows=MAX_SMALL_T)):
        return tokens * 2
    return ceil_div(tokens, 4) * 2 if config.max_sequence_length > 2048 else ceil_div(tokens, 64) * 16


def _qsa_indexer_work(shape, tokens, config, attrs, *, corex):
    if corex:
        # The unpooled kernel indexes one rank workspace per query row.
        ratio, budget = attrs["compress_ratio"], attrs["token_budget"]
        if (config.num_kv_heads != 1 or shape[1].fixed_value not in (2, 4)
                or config.head_dim not in (64, 128) or ratio not in (2, 4)
                or budget % ratio or not ratio <= budget <= 2048
                or config.max_sequence_length // ratio > 8192):
            return None
        return tokens
    if ((config.num_kv_heads, config.head_dim) != (1, 128)
            or shape[1].fixed_value != 4 or attrs["compress_ratio"] != 4
            or attrs["token_budget"] != 2048):
        return None
    return tokens


def attention_prefill_work(node, module, *, corex=False):
    family = _PREFILL_FAMILIES[node.op]
    inputs = tuple(module.node_map[i].type for i in node.inputs)
    shape = tensor_of(inputs[0]).shape
    attrs = node.attrs
    if attrs.get("layout", ("seq", "head", "dim")) != ("seq", "head", "dim"):
        return None
    tokens = shape[0]

    if family == "rms_norm_rope":
        heads = shape[-2].fixed_value
        return None if heads is None else (tokens * heads, 1)
    state = inputs[2 if family == "dsa_paged_attention" else 1]
    if not isinstance(state, RefType) or is_ragged_paged_type(state):
        return None
    config = paged_attention_state_config_from_type(state)
    if config.cache_dtype not in (DType.BFLOAT16, DType.UINT8) or config.block_size != 256:
        return None
    if corex and (config.cache_dtype != DType.BFLOAT16 or config.pooled_ratio is not None):
        return None
    if (config.pooled_ratio == 4 and is_transactional_verify(module.metadata)
            and family in ("qsa_indexer", "update_paged_attention_kv_cache")):
        if is_bounded_rows(tokens, max_rows=MAX_SMALL_T):
            return (2 if family == "qsa_indexer" else tokens), 1
        return 1, 1
    if family == "rotary_embedding":
        return tokens * (attrs["head_dim"] // (2 if attrs.get("compact") else 1)), 128
    if family == "dsa_paged_attention":
        work = _dsa_paged_attention_work(node, module, inputs, shape, tokens, config, attrs, corex=corex)
    elif family == "qsa_indexer":
        work = _qsa_indexer_work(shape, tokens, config, attrs, corex=corex)
    else:
        work = tokens
    return None if work is None else (work, 1)


def ple_task_recipe(family, first_input_type, parameters):
    shape = tuple(dim.fixed_value for dim in tensor_of(first_input_type).shape)
    if family == "ple_short_conv":
        return TaskLaunchRecipe(shape[-1], parameters["channel_tile"], "ordinary")
    return TaskLaunchRecipe(shape[0] * shape[1], 1, "ordinary")


__all__ = ["AttentionPrimitiveSemanticTIRCandidateProvider"]
