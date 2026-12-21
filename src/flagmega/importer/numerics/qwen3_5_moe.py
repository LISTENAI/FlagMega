# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pinned vLLM prefill/decode boundaries for the Qwen3.5 hybrid MoE frontend.

The source contract is vLLM ae10e855a, BF16, TP1, Inductor level 3,
custom_ops=['none'] and text-only fused QK norm/RoPE. GDN decode uses the
native recurrent path; prefill exposes the FlashInfer CP block stages and
512-token chunk transfers. A profile declares source semantics; full-model numerical acceptance remains a separate
device test, not a consequence of this metadata.
"""

from dataclasses import replace
from math import prod

from flagmega.errors import ImporterError
from flagmega.importer.numerics import VLLM_AE10_INDUCTOR_LEVEL3
from flagmega.importer.numerics.gdn_prefill import emit_gdn_prefill
from flagmega.importer.numerics.partitioned_projection import (
    ordered_projection_parts,
    qwen35_native_projection_parts,
)
from flagmega.importer.numerics.rotary_cache import native_rope_inverse_frequencies
from flagmega.ir import DType, RefType, TupleType, tensor_type, verify_module
from flagmega.ir.core.builder import make_node
from flagmega.ir.core.model import remove_unused_nodes
from flagmega.ir.ops.nn.moe.sparse_experts import SparseExperts
from flagmega.ir.ops.nn.recurrent.gdn_recurrent_core import GatedDeltaNetRecurrentCore
from flagmega.ir.schemas.constant_recipe import require_constants_open
from flagmega.ir.schemas.states.gdn import gdn_state_config_from_type, is_ragged_gdn_type
from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type
from flagmega.ir.types.distributed_inference import tensor_of


def apply_qwen35_moe_vllm_profile(module):
    if module.stage != "imported":
        raise ImporterError("The Qwen3.5 vLLM numerical contract requires imported IR.")
    legacy_prefill = bool(set(module.function_map) & {"prefill_linear", "prefill_attention"})
    decoder_prefix = "prefill" if legacy_prefill else "decode"
    if module.metadata.get("numerical_contract") == VLLM_AE10_INDUCTOR_LEVEL3:
        return verify_module(module)
    if module.metadata.get("numerical_contract", "nncase") not in {"default", "nncase"}:
        raise ImporterError("Select the Qwen3.5 numerical contract from a fresh nncase import.")
    decoder_names = set(module.function_map) & {decoder_prefix + "_linear", decoder_prefix + "_attention"}
    if not decoder_names:
        raise ImporterError("The Qwen3.5 numerical contract requires reusable decoder functions.")
    original = module.node_map
    recurrent_states = tuple(
        original[GatedDeltaNetRecurrentCore.state.read(node.inputs)].type
        for node in module.nodes if node.op == GatedDeltaNetRecurrentCore.op_name
    )
    # The explicit block scan spans the whole token axis. A single state slot
    # guarantees that no block can straddle two sequences.
    chunk_scan = legacy_prefill or bool(recurrent_states) and all(
        is_ragged_gdn_type(state) and gdn_state_config_from_type(state).max_state_slots == 1
        for state in recurrent_states
    )
    phase = "prefill" if chunk_scan else "decode"
    hidden_parameters = {module.function_map[name].parameters[0] for name in decoder_names}
    # These are the reusable attention function's cos/sin parameters. Their
    # storage dtype carries the source's table rounding across the call ABI.
    rotary_parameters = {name for node in module.nodes if node.op == "nn.rope"
                         for name in node.inputs[1:] if original[name].op == "builtin.var"}
    qk_stats = {original[name + suffix].inputs[1] for name in decoder_names if name.endswith("_attention")
                for suffix in ("_q_norm", "_k_norm")}
    qk_norms = {name + suffix for name in decoder_names if name.endswith("_attention")
                for suffix in ("_q_norm", "_k_norm")}
    shared_gate_ids, shared_expert_ids = _verify_qwen35_shared_expert_topology(decoder_names, original)
    nodes, mapped = [], {}

    def emit(op, name, inputs=(), attrs=None, metadata=None):
        if op == "math.matmul" and inputs and all(value.type.dtype == DType.BFLOAT16 for value in inputs):
            attrs = {**(attrs or {}), "reduction_order": "mma_k16"}
        value = make_node(name, op, inputs, attrs=attrs,
                          metadata={**(metadata or {}), "numerical_contract": VLLM_AE10_INDUCTOR_LEVEL3})
        nodes.append(value)
        return value

    def cast(value, dtype, name):
        return value if value.type.dtype == dtype else emit("tensors.cast", name, (value, ),
            {"dtype": dtype.value, "rounding_contract": "preserve"})

    def wide(value, name):
        return cast(value, DType.FLOAT32, name)

    for source in module.nodes:
        inputs = tuple(mapped[name] for name in source.inputs)
        rewritten = (
            _rewrite_qwen35_state_and_attention(
                source,
                inputs,
                hidden_parameters,
                rotary_parameters,
                decoder_names,
                wide,
                emit,
                chunk_scan,
                cast,
                qk_stats,
                module,
                qk_norms,
            )
            or _rewrite_qwen35_routing(source, inputs, decoder_names, emit)
            or _rewrite_qwen35_expert_projections(source, inputs, emit, wide, cast, shared_expert_ids)
            or _rewrite_qwen35_residual(source, inputs, decoder_names, emit, wide, cast, shared_gate_ids)
        )
        if rewritten is None:
            result = emit(source.op, source.id, inputs, source.attrs, source.metadata)
        else:
            result, publish = rewritten
            if not publish:
                mapped[source.id] = result
                continue
        if not nodes or nodes[-1] is not result:
            nodes.append(result)
        mapped[source.id] = result
    result = verify_module(
        replace(
            module, nodes=tuple(nodes), metadata={
                **module.metadata, "numerical_contract": VLLM_AE10_INDUCTOR_LEVEL3, "numerical_profile_reference": {
                    "vllm": "ae10e855abf4ff5e24e2088aef16029ee1cb7de8", "phase": phase, "compile_mode": 3,
                    "custom_ops": ("none", ), "tensor_parallel_size": 1
                }
            }))
    # Staged routing owns the old TopK normalization recipe. Remove its
    # unused sum/broadcast nodes so they cannot escape their callee scope.
    require_constants_open(result, "DataflowRewriter")
    return verify_module(remove_unused_nodes(result))


def _verify_qwen35_shared_expert_topology(decoder_names, original):
    shared_gate_ids, shared_expert_ids = set(), set()
    for name in decoder_names:
        for suffix, op in (("_input_norm", "nn.norm_apply"), ("_attention_residual", "math.add"),
                           ("_moe_output", "math.add"), ("_output", "math.add")):
            if name + suffix not in original or original[name + suffix].op != op:
                raise ImporterError(f"Unexpected Qwen3.5 decoder topology at {name + suffix!r}.")
        scaled = original[original[name + "_moe_output"].inputs[1]]
        if scaled.op == SparseExperts.op_name:
            shared_expert_ids.add(scaled.id)
            gate = original[SparseExperts.router_expert_weights.read(scaled.inputs)]
        else:
            broadcast = original[scaled.inputs[1]] if scaled.op == "math.mul" else None
            gate = (
                original[broadcast.inputs[0]]
                if broadcast is not None and broadcast.op == "tensors.broadcast_to"
                else None
            )
        if gate is None or gate.op != "math.sigmoid":
            raise ImporterError(f"Unexpected Qwen3.5 shared-expert gate topology in {name!r}.")
        shared_gate_ids.add(gate.id)
    return shared_gate_ids, shared_expert_ids


def _rewrite_qwen35_state_and_attention(
    source,
    inputs,
    hidden_parameters,
    rotary_parameters,
    decoder_names,
    wide,
    emit,
    chunk_scan,
    cast,
    qk_stats,
    module,
    qk_norms,
):
    if source.id in hidden_parameters:
        result = replace(source, type=tensor_type(DType.FLOAT32, source.type.shape))
        return result, True
    if source.id in rotary_parameters:
        result = replace(source, type=tensor_type(DType.BFLOAT16, source.type.shape))
        return result, True
    if source.op == "builtin.call" and source.attrs.get("callee") in decoder_names:
        hidden = wide(inputs[0], source.id + ".wide_hidden")
        result = replace(source, inputs=(hidden.id, *(value.id for value in inputs[1:])), type=TupleType(
            (hidden.type, source.type.fields[1])))
        return result, True
    if source.op == "nn.gdn_convolution":
        result = emit(
            source.op, source.id, inputs, {
                **source.attrs, "round_products": True, "round_before_activation": False, "accumulation_order":
                "chronological"
            }, source.metadata)
        return result, True
    if source.op == "nn.gdn_recurrent_core":
        if chunk_scan:
            result = emit_gdn_prefill(source, inputs, emit)
            return result, False
        operands = list(inputs)
        parameter = GatedDeltaNetRecurrentCore.norm_weight
        operands[parameter.input_index] = cast(parameter.read(inputs), DType.BFLOAT16,
                                               source.id + ".norm_weight_bf16")
        result = emit(
            source.op, source.id, tuple(operands), {
                **source.attrs, "qk_norm_mode": "add", "qk_norm_epsilon": 1e-6, "round_normalized_qk": False,
                "round_beta": True, "round_core": True, "gate_math_mode": "fast", "norm_math_mode": "accurate"
            }, source.metadata)
        return result, True
    if source.op == "nn.rotary_embedding":
        frequencies = native_rope_inverse_frequencies(source.attrs["head_dim"], source.attrs["theta"])
        position_source = inputs[1].type
        capacity = (paged_attention_state_config_from_type(position_source).max_sequence_length
                    if isinstance(position_source, RefType) else module.metadata["max_sequence_length"])
        cache = emit("nn.rotary_cache_table", source.id + ".cache", attrs={
            "positions": capacity,
            "inverse_frequencies": frequencies,
            "attention_scaling": source.attrs.get("attention_scaling", 1.), "output_dtype": "bfloat16"})
        result = emit(source.op, source.id, (*inputs, cache),
                      {**source.attrs, "output_dtype": "bfloat16", "math_mode": "accurate",
                       "inverse_frequencies": frequencies}, source.metadata)
        return result, True
    if source.id in qk_stats:
        value_type = tensor_of(module.node_map[source.inputs[0]].type)
        suffix = value_type.shape[int(source.attrs["axis"]) % value_type.rank:]
        capacity = prod(d.fixed_value for d in suffix) * prod(getattr(value_type.dtype, "lanes", ()))
        tree_group = min(32, 1 << (max((capacity + 1) // 2, 1) - 1).bit_length())
        result = emit(source.op, source.id, inputs,
                      {**source.attrs, "reduction_group_size": 2, "reduction_order": "tree",
                       "reduction_tree_group_size": tree_group}, source.metadata)
        return result, True
    if source.op == "nn.norm_stats":
        input_rms = not source.inputs[0].endswith("_attention_residual")
        value_type = tensor_of(module.node_map[source.inputs[0]].type)
        suffix = value_type.shape[int(source.attrs["axis"]) % value_type.rank:]
        capacity = prod(d.fixed_value for d in suffix) * prod(getattr(value_type.dtype, "lanes", ()))
        tree_count = (min(capacity, 1024) if input_rms else capacity) // 8
        tree_group = min(32, 1 << (max(tree_count, 1) - 1).bit_length())
        result = emit(source.op, source.id, inputs,
                      {**source.attrs, "reduction_group_size": 8, "reduction_tree_group_size": tree_group,
                       **({"reduction_order": "tile_fma", "reduction_block_size": 1024,
                           "reduction_block_traversal": "reverse"}
                          if input_rms else {"reduction_order": "group_fma", "reduction_group_seed_index": 1})},
                      source.metadata)
        return result, True
    if source.op == "nn.norm_apply" and source.id not in qk_norms:
        result = emit(source.op, source.id, inputs,
                      {**source.attrs, "math_mode": "accurate"}, source.metadata)
        return result, True
    if source.op == "nn.qkv_parallel_linear":
        result = emit(source.op, source.id, inputs,
                      {**source.attrs, "reduction_order": "mma_k16"}, source.metadata)
        return result, True
    if source.op == "nn.paged_attention":
        result = emit(source.op, source.id, inputs,
                      {**source.attrs, "probability_rounding": "online_bf16",
                       "softmax_block_size": 80, "softmax_traversal": "reverse"}, source.metadata)
        return result, True
    return None


def _rewrite_qwen35_routing(source, inputs, decoder_names, emit):
    if source.id in {name + "_router_softmax" for name in decoder_names}:
        # The following routing op owns scoring and normalization,
        # including their native FP32 rounding order.
        result = inputs[0]
        return result, False
    if source.id in {name + "_router_top_k" for name in decoder_names}:
        bias = emit("builtin.none", source.id + ".bias")
        result = emit("nn.staged_routing", source.id, (inputs[0], bias), {
            "k": source.attrs["k"], "axis": source.attrs["axis"],
            "index_dtype": source.attrs["index_dtype"], "scoring": "softmax",
            "normalize": True, "scaling": 1., "arithmetic": "exp_grouped_reciprocal",
        }, source.metadata)
        return result, True
    if source.id in {name + "_router_weights" for name in decoder_names}:
        result = emit("tensors.reshape", source.id, (inputs[0],),
                      {"shape": tuple(dim.fixed_value if dim.is_fixed else dim for dim in source.type.shape)},
                      source.metadata)
        return result, True
    return None


def _rewrite_qwen35_expert_projections(source, inputs, emit, wide, cast, shared_expert_ids):
    if (source.op == "math.matmul" and source.attrs.get("transpose_b") is True
          and not source.attrs.get("transpose_a") and qwen35_native_projection_parts(*inputs) == 2):
        result = ordered_projection_parts(*inputs, emit, name=source.id, parts=2)
        if source.type.dtype == DType.FLOAT32:
            result = wide(result, source.id + ".wide")
        return result, True
    if source.op == "math.matmul" and source.attrs.get("output_data_type") == "float32":
        # Only the explicit compatibility profile restores the source's
        # BF16 projection store before FP32 router/logits consumers.
        projected = emit(source.op, source.id + ".projection_bf16", inputs,
                         {**source.attrs, "output_data_type": "bfloat16"}, source.metadata)
        result = wide(projected, source.id)
        return result, True
    if source.op == "math.matmul" and source.type.dtype == DType.BFLOAT16:
        # Native linear projections publish BF16 before their consumers.
        # Declare that boundary so a private FP32 cast cannot request the
        # relaxed FoldMatMulCast rewrite's unrounded FP32 projection.
        result = emit(source.op, source.id, inputs,
                      {**source.attrs, "output_data_type": "bfloat16"}, source.metadata)
        return result, True
    if source.op == "nn.dense_matmul_glu":
        gate = emit("math.matmul", source.id + ".gate", inputs[:2], {"transpose_b": True})
        up = emit("math.matmul", source.id + ".up", (inputs[0], inputs[2]), {"transpose_b": True})
        activated = emit("math.silu", source.id + ".silu", (wide(gate, source.id + ".gate_wide"), ))
        product = emit("math.mul", source.id + ".product", (activated, wide(up, source.id + ".up_wide")))
        result = cast(product, DType.BFLOAT16, source.id)
        return result, True
    if source.op == "nn.sparse_experts":
        shared = source.id in shared_expert_ids
        result = emit(
            source.op,
            source.id,
            inputs,
            {
                **source.attrs,
                "round_projections": True,
                "round_activation": not shared,
                "round_down_projection": shared,
                "round_weighted_output": True,
                "intermediate_dtype": "bfloat16",
                "output_dtype": "bfloat16",
                "reduction_order": "mma_k16",
            }, source.metadata)
        return result, True
    return None


def _rewrite_qwen35_residual(source, inputs, decoder_names, emit, wide, cast, shared_gate_ids):
    if source.id in {name + "_attention_residual" for name in decoder_names}:
        residual = wide(cast(inputs[0], DType.BFLOAT16, source.id + ".residual_bf16"), source.id + ".residual_wide")
        result = emit("math.add", source.id, (residual, wide(inputs[1], source.id + ".projection_wide")))
        return result, True
    if source.id in {name + suffix for name in decoder_names for suffix in ("_moe_output", "_output")}:
        # The pinned Inductor kernel elides the source's intermediate
        # BF16 casts across shared+routed and consecutive residual adds.
        result = emit(
            "math.add", source.id,
            tuple(wide(value, source.id + f".operand_{index}_wide") for index, value in enumerate(inputs)))
        return result, True
    if source.op == "math.sigmoid" and source.id not in shared_gate_ids:
        # Only the attention gate is inside the surrounding Inductor
        # graph. The shared-expert gate runs eagerly inside the opaque
        # MoE custom op and must retain its BF16 sigmoid result store.
        result = emit(source.op, source.id, (wide(inputs[0], source.id + ".input_wide"), ))
        return result, True
    if source.op == "math.mul" and any(value.type.dtype == DType.FLOAT32 for value in inputs):
        product = emit(
            source.op, source.id + ".wide",
            tuple(wide(value, source.id + f".operand_{index}_wide") for index, value in enumerate(inputs)),
            source.attrs)
        result = cast(product, source.type.dtype, source.id)
        return result, True
    if not source.inputs:
        result = source
        return result, True
    return None
