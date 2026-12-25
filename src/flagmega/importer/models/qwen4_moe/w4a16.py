# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 W4A16 G32. Both paths retain the same packed Q4_0 banks."""

from flagmega.errors import ImporterError
from flagmega.ir import DType, F, tensor_type

from .decoder import linear


def check_banks(checkpoint, prefix, layers, ple_layers):
    if checkpoint.tensor_info(prefix + "embed_tokens.weight").dtype != DType.BFLOAT16:
        raise ImporterError("Qwen4 W4A16 requires BF16 token embeddings.")
    for layer in ple_layers:
        if checkpoint.tensor_info(f"{prefix}layers.{layer}.ple.ple_embedding.weight").dtype != DType.BFLOAT16:
            raise ImporterError("Qwen4 W4A16 requires BF16 PLE.")
    for layer in layers:
        for part in ("gate", "up", "down"):
            for path in (f"experts.{part}_proj", f"shared_expert.{part}_proj.weight"):
                key = f"{prefix}layers.{layer}.mlp.{path}"
                if checkpoint.tensor_info(key).quant_type != "Q4_0":
                    raise ImporterError(f"Expected G32 Q4_0 bank for {key}.")


def _apply(value, ids, scores, gate, up, down):
    # Q4_0 stores the actual scale inline in each 18-byte group.
    units = F.builtin.splat_const(tensor_type("float32", (gate.type.shape[0], 1)), 1.)
    attrs = dict(weight_encoding="Q4_0", activation_quantization="none", weight_block_k=32)
    x = F.nn.sparse_experts_dispatch(value, ids)
    mid = F.nn.sparse_experts_gate_up(x, ids, units, gate, units, units, up, units,
                                     output_dtype="bfloat16", round_projections=True,
                                     round_activation=True, **attrs)
    out = F.nn.sparse_experts_down(mid, ids, units, down, units, round_projection=True, **attrs)
    return F.nn.sparse_experts_combine(out, scores, output_dtype="bfloat16")


def routed_g32(value, weights, config, *, prefix):
    logits = linear(value, weights["mlp.gate.weight"], output_dtype="float32", name=f"{prefix}_router_logits")
    scores, ids = F.tensors.get_items(F.tensors.top_k(F.nn.softmax(logits, axis=-1),
                                                     k=config.num_experts_per_tok), 0, 1)
    total = F.math.reduce_sum(scores, axes=(-1,), keep_dims=True)
    scores = F.math.div(scores, F.tensors.broadcast_to(total, shape=scores.type.shape))
    parts = ("gate", "up", "down")
    routed = _apply(value, ids, scores, *(weights[f"mlp.experts.{p}_proj"] for p in parts))
    # One shared-expert score per row. A scalar dot avoids padding the
    # singleton output channel to a vector before the BF16 projection.
    weight = F.tensors.cast(weights["mlp.shared_expert_gate.weight"], "bfloat16")
    row = F.tensors.broadcast_to(F.tensors.cast(weight, "float32"), shape=value.type.shape)
    products = F.math.mul(F.tensors.cast(value, "float32"), row)
    shared = F.math.sigmoid(F.math.reduce_sum(products, axes=(-1,), keep_dims=True))
    shared_ids = F.tensors.get_item(F.tensors.top_k(shared, k=1), 1)
    banks = []
    for part in parts:
        weight = weights[f"mlp.shared_expert.{part}_proj.weight"]
        banks.append(F.tensors.reshape(weight, (1, *weight.type.shape)))
    return F.math.add(routed, _apply(value, shared_ids, shared, *banks), name=f"{prefix}_moe_output")
