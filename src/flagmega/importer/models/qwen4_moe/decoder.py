# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Qwen4 decoder dataflow, including HC, PLE, GDN, QSA and MoE."""

from flagmega.importer.models.qwen3_5.decoder import linear as dense_linear
from flagmega.importer.models.qwen3_5.decoder import rms_norm
from flagmega.ir import DType, F, tensor_type
from flagmega.ir.formats.block_scaled import GGML_Q8_1_WEIGHTS
from flagmega.ir.formats.quantized import block_elements

INT8_BLOCK_K = 128

#: Token rows from which a projection is a prefill GEMM rather than a GEMV per row.
PREFILL_MIN_TOKENS = 16


def _fixed_tokens(value) -> int | None:
    dim = value.type.shape[0]
    return dim.fixed_value if dim.is_fixed else None


def int8_block_k(codes, scales):
    width = codes.type.shape[1].fixed_value
    groups = scales.type.shape[1].fixed_value
    return width // groups if width % groups == 0 and width // groups in (32, 128) else INT8_BLOCK_K


def linear(value, weight, *, name=None, output_dtype=None, paired_swiglu=False, float_activation=False,
           matrix_cores=True):
    if isinstance(weight, tuple):
        codes, scales = weight
        nvfp4 = scales.type.dtype == DType.UINT8
        return F.math.block_scaled_matmul(value, codes, scales, weight_block_n=1,
                                          weight_block_k=16 if nvfp4 else int8_block_k(codes, scales),
                                          weight_encoding="NVFP4" if nvfp4 else None,
                                          activation_quantization="none", output_data_type=output_dtype, name=name)
    encoding = weight.metadata.get("gguf_encoding")
    if encoding is None:
        if weight.metadata.get("bf16_weight_fp32_gemv"):
            if value.type.shape[0].value != 1:
                value = F.tensors.cast(value, DType.FLOAT32)
            return F.nn.fp32_router_logits(value, weight, name=name)
        if value.type.dtype != weight.type.dtype:
            weight = F.tensors.cast(weight, value.type.dtype)
        fixed = _fixed_tokens(value)
        if value.type.dtype == DType.FLOAT32 and fixed is not None:
            rows, width = (dim.fixed_value for dim in weight.type.shape)
            if fixed == 1:
                operands = F.tensors.broadcast_to(value, shape=(rows, width))
                products = F.math.mul(operands, weight)
                dots = F.math.reduce_sum(products, axes=(-1,), keep_dims=False)
                return F.tensors.reshape(dots, (1, rows), name=name)
            if fixed >= PREFILL_MIN_TOKENS and rows == 1:
                # A one-row weight over a prefill chunk: each token's dot product is a row reduction.
                operands = F.tensors.broadcast_to(F.tensors.cast(weight, "float32"), shape=(fixed, width))
                return F.math.reduce_sum(F.math.mul(value, operands), axes=(-1,), keep_dims=True, name=name)
            if fixed >= PREFILL_MIN_TOKENS:
                # A prefill chunk is one matrix product; short steps keep the per-row form decode uses.
                return F.math.matmul(value, weight, transpose_b=True, output_data_type="float32", name=name)
            operands = F.tensors.broadcast_to(F.tensors.reshape(value, (fixed, 1, width)), shape=(fixed, rows, width))
            products = F.math.mul(operands, F.tensors.broadcast_to(weight, shape=(fixed, rows, width)))
            return F.math.reduce_sum(products, axes=(-1,), keep_dims=False, name=name)
        return dense_linear(value, weight, name=name, output_dtype=output_dtype)
    n, k = weight.type.shape[0].fixed_value, value.type.shape[1].fixed_value
    block = block_elements(encoding)
    scale = F.builtin.splat_const(tensor_type("float32", (n, k // block)), 1.0)
    fixed = _fixed_tokens(value)
    if encoding == "Q4_0X8" and matrix_cores and fixed is not None and fixed >= PREFILL_MIN_TOKENS:
        # A prefill chunk multiplies FP16 operands on the matrix cores (see FP16_OPERANDS); the
        # activation is stored in FP16 once, which the FP16 operand rounding leaves unchanged.
        quantization = "fp16_operands"
        if value.type.dtype != DType.FLOAT16:
            output_dtype = output_dtype or value.type.dtype.value
            # A projection of one column tile reads each activation once and rounds it as it loads.
            if not 256 < n <= 272:
                value = F.tensors.cast(value, DType.FLOAT16)
    elif float_activation:
        quantization = "none"
    else:
        quantization = weight.metadata.get("gguf_activation_quantization", _gguf_activation_quantization(encoding))
    return F.math.block_scaled_matmul(value, weight, scale, weight_block_n=1, weight_block_k=block,
                                      weight_encoding=encoding, name=name, output_data_type=output_dtype,
                                      activation_quantization=quantization, paired_swiglu=paired_swiglu)


def _gguf_activation_quantization(encoding, *, default="dynamic_fp8"):
    if encoding == "IQ4_XS":
        return "ggml_q8_1_fp32"
    if encoding == "Q5_K":
        return "ggml_q8_1_ds4"
    return "ggml_q8_1" if encoding in GGML_Q8_1_WEIGHTS else default


def feature_slice(value, start, stop, *, name=None):
    return F.tensors.slice(value, starts=(start,), ends=(stop,), axes=(-1,), name=name)


def weight_rows(weight, start, stop):
    """Rows ``start:stop`` of an encoded weight matrix, which each hold whole blocks."""
    return F.tensors.slice(weight, starts=(start,), ends=(stop,), axes=(0,),
                           metadata={"gguf_encoding": weight.metadata["gguf_encoding"]})


def packed_moe(value, weights, config, *, prefix, routed_bank=False):
    """Select expert matrices by copying packed rows, then run native GEMVs."""
    if routed_bank:
        logits = _router_logits(value, weights, prefix=prefix)
        scores, ids = _routes(logits, config.num_experts_per_tok)
        routed = _routed_bank_moe(value, weights, ids, scores)
        shared = _shared_expert(value, weights, config, prefix=prefix)
        return F.tensors.cast(F.math.add(routed, shared), value.type.dtype, name=f"{prefix}_moe_output")
    tokens = _fixed_tokens(value)
    if tokens is not None and tokens > 1:
        logits = _router_logits(value, weights, prefix=prefix)
        shared = _shared_expert(value, weights, config, prefix=prefix)

        def row(tensor, t):
            return F.tensors.slice(tensor, starts=(t,), ends=(t + 1,), axes=(0,))

        routed = _routed_banks(value, weights, config, logits, prefix=prefix)
        if routed is None:
            routed = F.tensors.concat(*(
                _packed_moe(row(value, t), weights, config, prefix=f"{prefix}_t{t}", logits=row(logits, t),
                            shared=False)
                for t in range(tokens)), axis=0, name=f"{prefix}_routed")
        return F.tensors.cast(F.math.add(routed, shared), value.type.dtype, name=f"{prefix}_moe_output")
    return _packed_moe(value, weights, config, prefix=prefix)


def _routes(logits, count):
    """Top-``count`` experts of each router row and their renormalized weights."""
    rows = logits.type.shape[0]
    probabilities = F.nn.softmax(logits, axis=-1)
    scores, ids = F.tensors.get_items(F.tensors.top_k(probabilities, k=count), 0, 1)
    scores = F.math.div(scores, F.tensors.broadcast_to(F.math.reduce_sum(scores, axes=(-1,), keep_dims=True),
                                                      shape=(rows, count)))
    return scores, ids


def _routed_banks(value, weights, config, logits, *, prefix):
    """Every token's routed experts as one gate/up and one down call, or None when the banks do not fit."""
    from flagmega.ir.ops.nn.moe.group_routes import GroupRoutes
    from flagmega.ir.ops.nn.moe.routed_bank_down import ACTIVATION_QUANTIZATION as DOWN_MODES
    from flagmega.ir.ops.nn.moe.routed_bank_gate_up import ACTIVATION_QUANTIZATION as GATE_MODES

    tokens, count = _fixed_tokens(value), config.num_experts_per_tok
    gate, up, down = (weights[f"mlp.experts.{part}_proj"] for part in ("gate", "up", "down"))
    encoding = gate.metadata.get("gguf_encoding")
    if (tokens is None or value.type.dtype != DType.FLOAT32 or encoding not in GATE_MODES or encoding not in DOWN_MODES
            or any(bank.metadata.get("gguf_encoding") != encoding or bank.type.rank != 3 for bank in (up, down))):
        return None
    scores, ids = _routes(logits, count)
    scores = F.tensors.reshape(scores, (1, tokens * count), name=f"{prefix}_route_weights")
    ids = F.tensors.reshape(ids, (1, tokens * count), name=f"{prefix}_route_ids")
    if encoding == "Q4_0X8" and tokens >= PREFILL_MIN_TOKENS:
        rows = 128 if tokens >= 2048 else 64
        groups = GroupRoutes.construct(ids, experts=gate.type.shape[0].fixed_value, rows=rows,
                                       name=f"{prefix}_route_groups")
        hidden = F.nn.routed_bank_gate_up(F.tensors.cast(value, DType.FLOAT16), groups, gate, up,
                                          weight_encoding=encoding, activation_quantization="fp16_operands",
                                          tokens=tokens, group_rows=rows, name=f"{prefix}_routed_gate_up")
        routed = F.nn.routed_bank_down(hidden, groups, down, scores, weight_encoding=encoding,
                                       activation_quantization="fp16_operands", tokens=tokens, per_route=True,
                                       group_rows=rows, name=f"{prefix}_routed_rows")
        rows_tensor = F.tensors.reshape(routed, (tokens, count, routed.type.shape[-1].value))
        return F.math.reduce_sum(rows_tensor, axes=(1,), keep_dims=False, name=f"{prefix}_routed")
    hidden = F.nn.routed_bank_gate_up(value, ids, gate, up, weight_encoding=encoding,
                                      activation_quantization=GATE_MODES[encoding], tokens=tokens,
                                      name=f"{prefix}_routed_gate_up")
    return F.nn.routed_bank_down(hidden, ids, down, scores, weight_encoding=encoding,
                                 activation_quantization=DOWN_MODES[encoding], tokens=tokens,
                                 name=f"{prefix}_routed")


def _router_logits(value, weights, *, prefix):
    return linear(value, weights["mlp.gate.weight"], output_dtype="float32", name=f"{prefix}_router_logits",
                  float_activation=weights["mlp.gate.weight"].metadata.get("gguf_encoding") == "Q4_0X8")


def _shared_expert(value, weights, config, *, prefix):
    shared_gate_weight = weights["mlp.shared_expert_gate.weight"]
    if shared_gate_weight.type.rank == 1:
        shared_gate_weight = F.tensors.reshape(shared_gate_weight, (1, config.hidden_size))
    shared_gate = F.math.sigmoid(linear(value, shared_gate_weight, output_dtype="float32"))
    return dense_shared_expert(F.tensors.cast(value, "float32"), weights, shared_gate, prefix=prefix)


def _packed_moe(value, weights, config, *, prefix, logits=None, shared=True):
    if logits is None:
        logits = _router_logits(value, weights, prefix=prefix)
    scores, ids = _routes(logits, config.num_experts_per_tok)
    result = _gathered_expert_moe(value, weights, ids, scores, config)
    if not shared:
        return result
    shared_output = _shared_expert(value, weights, config, prefix=prefix)
    return F.tensors.cast(F.math.add(result, shared_output), value.type.dtype, name=f"{prefix}_moe_output")


def _routed_bank_moe(value, weights, ids, scores):
    gate, up, down = (weights[f"mlp.experts.{part}_proj"] for part in ("gate", "up", "down"))
    encoding = gate.metadata["gguf_encoding"]
    if up.metadata["gguf_encoding"] != encoding:
        from flagmega.errors import ImporterError

        raise ImporterError("Qwen4 routed gate and up banks must share a GGUF encoding.")
    gate_mode = gate.metadata.get("gguf_activation_quantization",
                                  _gguf_activation_quantization(encoding, default="none"))
    hidden = F.nn.routed_bank_gate_up(value, ids, gate, up, weight_encoding=encoding,
                                      activation_quantization=gate_mode)
    encoding = down.metadata["gguf_encoding"]
    down_mode = down.metadata.get("gguf_activation_quantization",
                                  _gguf_activation_quantization(encoding, default="none"))
    return F.nn.routed_bank_down(hidden, ids, down, scores, weight_encoding=encoding,
                                 activation_quantization=down_mode)


def _gathered_expert_moe(value, weights, ids, scores, config):
    count = config.num_experts_per_tok
    banks = {}
    for part in ("gate", "up", "down"):
        weight = weights[f"mlp.experts.{part}_proj"]
        experts, rows, row_bytes = (dim.fixed_value for dim in weight.type.shape)
        banks[part] = (F.tensors.reshape(weight, (experts, rows * row_bytes)), (rows, row_bytes), weight.metadata)

    def expert_linear(activation, part, index):
        bank, shape, metadata = banks[part]
        selected = F.nn.embedding(index, bank)
        matrix = F.tensors.reshape(selected, shape, metadata=metadata)
        return linear(activation, matrix, output_dtype="float32")

    routed = []
    for route in range(count):
        index = F.tensors.reshape(feature_slice(ids, route, route + 1), (1,))
        gate = F.math.silu(expert_linear(value, "gate", index))
        up = expert_linear(value, "up", index)
        down = expert_linear(F.math.mul(gate, up), "down", index)
        score = F.tensors.broadcast_to(feature_slice(scores, route, route + 1), shape=(1, config.hidden_size))
        routed.append(F.math.mul(down, score))
    result = routed[0]
    for contribution in routed[1:]:
        result = F.math.add(result, contribution)
    return result


def nvfp4_route_plan(value, router, config, bank, roots, layer, *, fp32_router=False):
    layout = bank.nvfp4
    tokens = value.type.shape[0]
    grouped = not tokens.is_fixed or tokens.fixed_value > 1
    if fp32_router and grouped and router.type.dtype == DType.BFLOAT16:
        logits = F.nn.fp32_router_logits(F.tensors.cast(value, DType.FLOAT32), router)
    elif grouped:
        dtype = DType.FLOAT32 if fp32_router else value.type.dtype
        logits = dense_linear(F.tensors.cast(value, dtype), F.tensors.cast(router, dtype), output_dtype="float32")
    elif fp32_router:
        if router.type.dtype not in (DType.BFLOAT16, DType.FLOAT32):
            router = F.tensors.cast(router, DType.FLOAT32)
        logits = F.nn.fp32_router_logits(value, router)
    else:
        logits = linear(value, router, output_dtype="float32")
    probabilities = F.nn.softmax(logits, axis=-1)
    scores, ids = F.tensors.get_items(
        F.tensors.top_k(probabilities, k=config.num_experts_per_tok, index_dtype="int32"), 0, 1)
    scores = F.math.div(scores, F.tensors.broadcast_to(F.math.reduce_sum(scores, axes=(-1,), keep_dims=True),
                                                      shape=(tokens if grouped else 1, layout.top_k)))
    resident, cold, descriptors, offsets = (roots[name] for name in
                                            ("resident_base", "cold_mapped_base", "layer_desc", "expert_offsets"))
    if grouped:
        return (resident, cold, descriptors, offsets, ids), scores
    stage = F.nn.routed_experts_gather(
        cold, descriptors, offsets, ids, layer_id=layer, stage_slot_bytes=layout.slot_bytes,
        hidden_dim=layout.hidden_dim, intermediate_dim=layout.intermediate_dim,
        gate_weight_encoding="NVFP4", down_weight_encoding="NVFP4",
    )
    return (resident, stage, descriptors, offsets, ids), scores


def nvfp4_route_apply(value, plan, layout, layer, *, preactivated=False):
    common, scores = plan
    tokens = value.type.shape[0]
    if not tokens.is_fixed or tokens.fixed_value > 1:
        layer_binding = {"layer_id": layer} if isinstance(layer, int) else {"layer_index": layer}
        return F.nn.routed_experts_nvfp4_grouped(
            *common, scores, F.tensors.cast(value, "float32"),
            intermediate_dim=layout.intermediate_dim, preactivated=preactivated, **layer_binding,
        )
    gate_up = F.nn.routed_experts_nvfp4_gate_up(
        *common, F.tensors.cast(value, "float32"), layer_id=layer, intermediate_dim=layout.intermediate_dim,
        preactivated=preactivated,
    )
    down = F.nn.routed_experts_nvfp4_down(*common, gate_up, layer_id=layer, hidden_dim=layout.hidden_dim)
    return F.nn.routed_experts_combine(down, scores)


def dense_shared_expert(value, weights, shared_gate, *, prefix):
    if "mlp.shared_expert.gate_up_proj.weight" in weights:
        weight = weights["mlp.shared_expert.gate_up_proj.weight"]
        name = f"{prefix}_shared_gate_up"
        if value.type.dtype == DType.FLOAT32 and isinstance(weight, tuple) and weight[1].type.dtype == DType.FLOAT16:
            activated = F.math.block_scaled_matmul(
                value, *weight, weight_block_n=1, weight_block_k=int8_block_k(*weight),
                activation_quantization="none", paired_swiglu=True, name=name)
        elif not isinstance(weight, tuple) and weight.metadata.get("gguf_encoding") == "Q6_K":
            activated = linear(value, weight, name=name, paired_swiglu=True)
        else:
            gate_up = linear(value, weight, name=name)
            width = gate_up.type.shape[-1].fixed_value // 2
            activated = F.math.mul(F.math.silu(feature_slice(gate_up, 0, width)), feature_slice(gate_up, width, None))
    else:
        gate = F.math.silu(linear(value, weights["mlp.shared_expert.gate_proj.weight"]))
        up = linear(value, weights["mlp.shared_expert.up_proj.weight"])
        activated = F.math.mul(gate, up)
    down = linear(activated, weights["mlp.shared_expert.down_proj.weight"])
    shape = tuple(dim.fixed_value if dim.is_fixed else dim for dim in down.type.shape)
    broadcast = F.tensors.broadcast_to(shared_gate, shape=shape)
    return F.math.mul(down, broadcast,
                      name=f"{prefix}_shared_experts")


def scaled(value, factor):
    shape = value.type.shape
    if all(dim.is_fixed for dim in shape):
        scale = F.builtin.splat_const(value.type, factor)
    else:
        const = F.builtin.splat_const(tensor_type(value.type.dtype, (1,) * len(shape)), factor)
        scale = F.tensors.broadcast_to(const, shape=shape, metadata={"defer_constant_materialization": True})
    return F.math.mul(value, scale)


def grouped_norm(value, weight, config, *, name):
    return _grouped_norm(value, weight, config.hc_count, config.hidden_size, config.epsilon, name=name)


def _grouped_norm(value, weight, count, hidden, epsilon, *, name):
    tokens = value.type.shape[0]
    groups = (tokens, count, hidden)
    value = F.tensors.reshape(value, groups)
    stats = F.nn.norm_stats(value, axis=-1, use_mean=False)
    suffix = tensor_type("float32", (hidden,))
    normalized = F.nn.norm_apply(value, stats, F.builtin.splat_const(suffix, 1.0),
                                 F.builtin.splat_const(suffix, 0.0), axis=-1, epsilon=epsilon,
                                 use_mean=False, round_before_scale=False, output_dtype="float32")
    affine = F.tensors.cast(F.tensors.reshape(weight, (1, count, hidden)), "float32")
    scale = F.math.add(affine, F.builtin.splat_const(affine.type, 1.0))
    if tokens.value != 1:
        scale = F.tensors.broadcast_to(scale, shape=groups, metadata={"defer_constant_materialization": True})
    return F.tensors.cast(F.math.mul(normalized, scale), value.type.dtype, name=name)


def hyper_mix(streams, weights, config, *, inject, prefix, name=None, use_hc_pre=False):
    def w(key):
        return weights[f"{prefix}.{key}.weight"]
    merged = weights.get(f"{prefix}.input_mix_weight_down_inject.weight")
    args = (streams, w("hc_norm"), w("input_mix_weight_down") if merged is None else merged,
            w("input_mix_weight_up"), w("block_inject_weight") if inject and merged is None else None)
    attrs = dict(hc_count=config.hc_count, epsilon=config.epsilon, stream_scale=1 / config.hc_count,
                 mix_product_cast_dtype="float32", collapsed_dtype=streams.type.dtype.value, injection_scale=2)
    name = name or prefix
    if use_hc_pre:
        pre = F.nn.qwen4_hc_pre(*args, **attrs, name=name)
        return F.tensors.get_items(pre, 0, 1, name_prefix=name) if inject else (pre, None)
    return hyper_mix_primitives(*args, **attrs, name=name,
                                down_rows=config.hc_lowrank if merged is not None else None)


def hyper_mix_primitives(streams, norm_weight, down_weight, up_weight, injection_weight, *,
                         hc_count, epsilon, stream_scale, mix_product_cast_dtype, collapsed_dtype,
                         injection_scale, name, down_rows=None):
    """Build the original primitive dataflow from the Qwen4 HC attributes."""
    width = streams.type.shape[-1].fixed_value
    hidden = width // hc_count
    norm = _grouped_norm(streams, norm_weight, hc_count, hidden, epsilon, name=f"{name}_norm")
    tokens = streams.type.shape[0]
    flat = F.tensors.reshape(norm, (tokens, width))
    down = linear(flat, down_weight, name=f"{name}_down")
    injection = None
    if down_rows is not None:
        down, injection = feature_slice(down, 0, down_rows), feature_slice(down, down_rows, None)
    down = F.math.silu(scaled(down, stream_scale))
    gate = F.math.sigmoid(linear(down, up_weight, name=f"{name}_up"))
    gate = F.tensors.reshape(gate, (tokens, hc_count, hidden))
    weighted = F.tensors.cast(F.math.mul(norm, gate), mix_product_cast_dtype)
    mixed = F.math.reduce_sum(weighted, axes=(1,), keep_dims=False)
    mixed = F.tensors.cast(scaled(mixed, stream_scale), collapsed_dtype, name=f"{name}_mixed")
    if injection_weight is not None:
        injection = linear(flat, injection_weight, name=f"{name}_inject_projection")
    if injection is None:
        return mixed, None
    return mixed, scaled(F.math.sigmoid(scaled(injection, stream_scale)), injection_scale)


def hyper_inject(streams, output, injection, config, *, round_residual_product=False):
    tokens = streams.type.shape[0]
    if streams.type.dtype == DType.FLOAT32:
        width = config.hidden_size
        contributions = tuple(
            F.math.mul(output, F.tensors.broadcast_to(feature_slice(injection, i, i + 1), shape=(tokens, width)))
            for i in range(config.hc_count)
        )
        metadata = {"round_residual_product": True} if round_residual_product else None
        return F.math.add(streams, F.tensors.concat(*contributions, axis=-1), metadata=metadata)
    shape = (tokens, config.hc_count, config.hidden_size)
    injection = F.tensors.broadcast_to(F.tensors.reshape(injection, (tokens, config.hc_count, 1)), shape=shape)
    output = F.tensors.reshape(F.tensors.concat(*((output,) * config.hc_count), axis=-1), shape)
    return F.math.add(streams, F.tensors.reshape(F.math.mul(injection, output), (tokens, config.hc_width)))


def linear_attention(value, state, layer_id, weights, config, *, prefix, value_head_order="grouped",
                     packed_projection_q8_1=False, token_states=(), updates=None, kept=None):
    """In a verify step, ``token_states`` receive the convolution state after each token but the last and
    ``updates`` the recurrent updates, which the next step applies. A prefill chunk may end in padding:
    ``kept`` is the last rows of real tokens and a gate offset that keeps padding out of the state."""
    def w(key):
        return weights[f"linear_attn.{key}"]
    fixed = _fixed_tokens(value)
    view = F.nn.gated_delta_net_state_slice(state, layer_id, name=f"{prefix}_state_view")
    token_views = tuple(F.nn.gated_delta_net_state_slice(item, layer_id, name=f"{prefix}_token_state_{t}_view")
                        for t, item in enumerate(token_states))
    fused_gates = "linear_attn.in_proj_qkvzba.weight" in weights
    if fused_gates:
        qkvzba = linear(value, w("in_proj_qkvzba.weight"), name=f"{prefix}_qkvzba")
        z_end = config.conv_dim + config.value_dim
        b_end = z_end + config.num_value_heads
        qkv = feature_slice(qkvzba, 0, config.conv_dim)
        z = feature_slice(qkvzba, config.conv_dim, z_end)
        b_gate, a_gate = feature_slice(qkvzba, z_end, b_end), feature_slice(qkvzba, b_end, None)
    elif ("linear_attn.in_proj_qkvz.weight" in weights and fixed is not None and fixed > 1
          and w("in_proj_qkvz.weight").metadata.get("gguf_encoding")):
        joint = w("in_proj_qkvz.weight")
        qkv = linear(value, weight_rows(joint, 0, config.conv_dim), name=f"{prefix}_qkv")
        z = linear(value, weight_rows(joint, config.conv_dim, joint.type.shape[0].fixed_value), name=f"{prefix}_z")
    elif "linear_attn.in_proj_qkvz.weight" in weights:
        qkvz = linear(value, w("in_proj_qkvz.weight"), name=f"{prefix}_qkvz")
        qkv, z = feature_slice(qkvz, 0, config.conv_dim), feature_slice(qkvz, config.conv_dim, None)
    else:
        qkv = linear(value, w("in_proj_qkv.weight"), name=f"{prefix}_qkv")
        z = linear(value, w("in_proj_z.weight"), name=f"{prefix}_z")
    convolution = F.nn.gated_delta_net_convolution(
        qkv, view, F.tensors.cast(w("conv1d.weight"), qkv.type.dtype), token_states=token_views,
        conv_kernel_size=config.conv_kernel_size,
        round_products=False, round_before_activation=False, name=f"{prefix}_convolution",
        accumulation_order="chronological" if packed_projection_q8_1 else "current_first")
    convolved, view = F.tensors.get_items(convolution, 0, 1, name_prefix=f"{prefix}_conv")
    if kept is not None:
        last = kept[0].type.shape[0].fixed_value
        rows = F.tensors.slice(kept[0], starts=(last - config.conv_kernel_size + 1,), ends=(last,), axes=(0,))
        tail = F.nn.gated_delta_net_convolution(
            F.nn.embedding(rows, qkv, name=f"{prefix}_kept_qkv"), view,
            F.tensors.cast(w("conv1d.weight"), qkv.type.dtype), conv_kernel_size=config.conv_kernel_size,
            round_products=False, round_before_activation=False, name=f"{prefix}_kept_convolution",
            accumulation_order="chronological" if packed_projection_q8_1 else "current_first")
        view = F.tensors.get_item(tail, 1, name=f"{prefix}_kept_state")
    preprojected = fused_gates
    if "linear_attn.in_proj_ba.weight" in weights:
        ba = linear(value, w("in_proj_ba.weight"), name=f"{prefix}_gate_projection")
        b_gate = feature_slice(ba, 0, config.num_value_heads)
        a_gate = feature_slice(ba, config.num_value_heads, None)
        preprojected = True
    elif not fused_gates:
        b_weight, a_weight = w("in_proj_b.weight"), w("in_proj_a.weight")
        preprojected = isinstance(b_weight, tuple) or b_weight.metadata.get("bf16_weight_fp32_gemv", False)
        if (packed_projection_q8_1 and not preprojected and value.type.dtype == DType.FLOAT32
                and fixed is not None and fixed >= PREFILL_MIN_TOKENS
                and all(item.type.dtype == DType.FLOAT32 and not item.metadata.get("gguf_encoding")
                        for item in (b_weight, a_weight))):
            preprojected = True
        preprojected = preprojected or kept is not None
        if preprojected:
            b_gate = linear(value, b_weight, name=f"{prefix}_beta_projection")
            a_gate = linear(value, a_weight, name=f"{prefix}_decay_projection")
        else:
            b_gate, a_gate = b_weight, a_weight
    if kept is not None:
        b_gate, a_gate = (F.math.add(gate, F.tensors.cast(kept[1], gate.type.dtype)) for gate in (b_gate, a_gate))
    a_log, dt_bias, norm_weight = (w("A_log"), w("dt_bias"), w("norm.weight"))
    if value.type.dtype == DType.FLOAT32:
        a_log, dt_bias, norm_weight = (
            F.tensors.cast(item, DType.FLOAT32) for item in (a_log, dt_bias, norm_weight)
        )
    recurrent = F.nn.gated_delta_net_recurrent_core(
        view, convolved, z, value, b_gate, a_gate,
        a_log, dt_bias, norm_weight,
        state_out=None if updates is None else F.nn.gated_delta_net_state_slice(
            updates, layer_id, name=f"{prefix}_updates_view"),
        deferred_updates=updates is not None, num_key_heads=config.num_key_heads,
        num_value_heads=config.num_value_heads, key_head_dim=config.key_head_dim,
        value_head_dim=config.value_head_dim, epsilon=config.epsilon, qk_norm_mode="add",
        packed_projection_q8_1=packed_projection_q8_1 and not preprojected, round_beta=not packed_projection_q8_1,
        qk_norm_epsilon=1e-6, output_gate="sigmoid", norm_math_mode="accurate", value_head_order=value_head_order,
        b_weight_encoding=None if preprojected else b_gate.metadata.get("gguf_encoding"),
        a_weight_encoding=None if preprojected else a_gate.metadata.get("gguf_encoding"),
        preprojected_gates=preprojected, name=f"{prefix}_recurrent")
    return linear(F.tensors.get_item(recurrent, 0), w("out_proj.weight"), name=f"{prefix}_attention_output")


def full_attention(value, paged, index_cache, layer_id, advance, cosine, sine, weights, config, *, prefix,
                   cache_dtype=DType.BFLOAT16, contiguous_query_gate=False, bf16_norm_boundaries=False,
                   qsa_query_block=1):
    def w(key):
        return weights[f"self_attn.{key}"]
    tokens = value.type.shape[0]
    d = config.head_dim
    merged_index = "self_attn.qkv_index_proj.weight" in weights
    merged = merged_index or "self_attn.qkv_proj.weight" in weights
    if merged:
        projection = "qkv_index_proj" if merged_index else "qkv_proj"
        qkv_index = linear(value, w(f"{projection}.weight"), name=f"{prefix}_{projection.removesuffix('_proj')}")
        query_end = 2 * config.query_size
        key_end = query_end + config.num_key_value_heads * d
        value_end = key_end + config.num_key_value_heads * d
    if contiguous_query_gate:
        query = feature_slice(qkv_index, 0, config.query_size)
        gate = feature_slice(qkv_index, config.query_size, query_end)
    elif "self_attn.gate_proj.weight" not in weights:
        qg = (feature_slice(qkv_index, 0, query_end) if merged else
              linear(value, w("q_proj.weight"), name=f"{prefix}_qg"))
        qg = F.tensors.reshape(qg, (tokens, config.num_attention_heads, 2, d))
        query, gate = (F.tensors.slice(qg, starts=(i,), ends=(i + 1,), axes=(2,)) for i in range(2))
    else:
        query = linear(value, w("q_proj.weight"), name=f"{prefix}_query")
        gate = linear(value, w("gate_proj.weight"), name=f"{prefix}_gate")
    query, gate = (F.tensors.reshape(x, (tokens, config.num_attention_heads, d)) for x in (query, gate))
    kv_shape = (tokens, config.num_key_value_heads, d)
    key = F.tensors.reshape(feature_slice(qkv_index, query_end, key_end) if merged else
                            linear(value, w("k_proj.weight"), name=f"{prefix}_key"), kv_shape)
    val = F.tensors.reshape(feature_slice(qkv_index, key_end, value_end) if merged else
                            linear(value, w("v_proj.weight"), name=f"{prefix}_value"), kv_shape)
    index_dim = config.indexer_head_dim
    if merged_index or "self_attn.indexer.index_qk_proj.weight" in weights:
        qk = (feature_slice(qkv_index, value_end, None) if merged_index else
              linear(value, w("indexer.index_qk_proj.weight"), name=f"{prefix}_index_qk"))
        split = config.indexer_n_heads * index_dim
        index_query = feature_slice(qk, 0, split)
        raw_key = feature_slice(qk, split, None)
    else:
        index_query = linear(value, w("indexer.q_proj.weight"), name=f"{prefix}_index_query")
        raw_key = linear(value, w("indexer.k_proj.weight"), name=f"{prefix}_raw_key")
    index_query = F.tensors.reshape(index_query, (tokens, config.indexer_n_heads, index_dim))
    raw_key = F.tensors.reshape(raw_key, (tokens, 1, index_dim))
    def norm_rotate(x, weight_name, output_dtype, *, lanes=()):
        name = f"{prefix}_{weight_name.removesuffix('.weight')}"
        if x.type.dtype == DType.FLOAT32:
            norm_dtype = "bfloat16" if bf16_norm_boundaries else "float32"
            return F.nn.rms_norm_rope(
                x, w(weight_name), cosine, sine, epsilon=config.epsilon, weight_bias=1.0,
                rotary_dim=config.rotary_dim, norm_dtype=norm_dtype, output_dtype=output_dtype,
                input_round_dtype=norm_dtype if bf16_norm_boundaries else None,
                output_lanes=lanes, name=name)
        normalized = rms_norm(x, w(weight_name), config.epsilon, name=name, output_dtype=x.type.dtype)
        rotated = F.nn.rope(normalized, cosine, sine, rotary_dim=config.rotary_dim)
        result = rotated if rotated.type.dtype == output_dtype else F.tensors.cast(rotated, output_dtype)
        return F.tensors.pack(result, lanes[0], axis=-1) if lanes else result

    layout = ("seq", "head", "dim")
    index_cache = F.nn.update_paged_attention_kv_cache(
        F.tensors.pack(raw_key, 8, axis=-1), index_cache, layer_id, advance, cache_kind="key", layout=layout)
    indices = F.nn.qsa_indexer(
        norm_rotate(index_query, "indexer.q_layernorm.weight", DType.BFLOAT16),
        index_cache, layer_id, as_bf16(w("indexer.k_layernorm.weight")),
        compress_ratio=config.indexer_compress_ratio, token_budget=config.indexer_budget,
        rotary_dim=config.rotary_dim, theta=config.rope_theta, epsilon=config.epsilon,
        **({"query_block": qsa_query_block} if qsa_query_block != 1 else {}), name=f"{prefix}_qsa_indices")

    query = norm_rotate(query, "q_norm.weight", value.type.dtype, lanes=(8,))
    key_dtype = DType.BFLOAT16 if cache_dtype == DType.UINT8 else cache_dtype
    key = norm_rotate(key, "k_norm.weight", key_dtype, lanes=(8,))
    val = F.tensors.pack(val, 8, axis=-1)
    no_advance = F.builtin.scalar_const(tensor_type("bool", ()), False)
    paged = F.nn.update_paged_attention_kv_cache(key, paged, layer_id, no_advance, cache_kind="key", layout=layout)
    paged = F.nn.update_paged_attention_kv_cache(val, paged, layer_id, advance, cache_kind="value", layout=layout)
    attention_attrs = dict(scale=d**-0.5, layout=layout, hidden_size=config.query_size, name=f"{prefix}_attention")
    fixed = _fixed_tokens(value)
    if fixed is None and value.type.dtype == DType.FLOAT32:
        gated = F.nn.dsa_paged_attention_gated(query, indices, paged, layer_id, gate,
                                               prefix_topk=True, **attention_attrs)
    else:
        attended = F.nn.dsa_paged_attention(query, indices, paged, layer_id, **attention_attrs)
        gated = F.math.mul(F.tensors.unpack(attended, axis=-1), F.math.sigmoid(gate))
    output = linear(F.tensors.reshape(gated, (tokens, config.query_size)), w("o_proj.weight"),
                    name=f"{prefix}_attention_output")
    return output, paged, index_cache


def ple(streams, embedding, history, weights, config, *, prefix, kept_rows=None, return_steps=False):
    def w(key):
        return weights[f"ple.{key}.weight"]
    tokens = streams.type.shape[0]
    output_dtype = streams.type.dtype.value if streams.type.dtype != embedding.type.dtype else None
    key = grouped_norm(linear(embedding, w("key_proj"), output_dtype=output_dtype),
                       w("norm_key"), config, name=f"{prefix}_key")
    query = grouped_norm(streams, w("norm_query"), config, name=f"{prefix}_query")
    value = linear(embedding, w("value_proj"), name=f"{prefix}_value", output_dtype=output_dtype)
    dot = F.math.reduce_sum(F.tensors.cast(F.math.mul(key, query), "float32"), axes=(-1,), keep_dims=False)
    gate = F.nn.ple_gate(scaled(F.tensors.cast(dot, streams.type.dtype), config.hidden_size**-0.5))
    shape = (tokens, config.hc_count, config.hidden_size)
    gate = F.tensors.broadcast_to(F.tensors.reshape(gate, (tokens, config.hc_count, 1)), shape=shape)
    value = F.tensors.reshape(F.tensors.concat(*((value,) * config.hc_count), axis=-1), shape)
    raw = F.tensors.reshape(F.math.mul(gate, value), (tokens, config.hc_width))
    normalized = grouped_norm(raw, w("norm_conv"), config, name=f"{prefix}_conv_norm")
    normalized = F.tensors.reshape(normalized, (tokens, config.hc_width))
    convolution = F.nn.ple_short_conv(normalized, history, F.tensors.cast(w("conv1d"), streams.type.dtype),
                                     dilation=config.ngram_size,
                                     name=f"{prefix}_short_conv")
    convolved, updated = F.tensors.get_items(convolution, 0, 1, name_prefix=f"{prefix}_conv")
    injected = F.math.add(streams, F.math.add(raw, convolved), name=f"{prefix}_injected")
    if kept_rows is not None:
        rows, last = history.type.shape[0].fixed_value, kept_rows.type.shape[0].fixed_value
        kept_rows = F.tensors.slice(kept_rows, starts=(last - rows,), ends=(last,), axes=(0,))
        updated = F.nn.embedding(kept_rows, normalized, name=f"{prefix}_kept_history")
    if not return_steps:
        return injected, updated
    fixed = _fixed_tokens(streams)
    if fixed is None or fixed == 1 or fixed >= PREFILL_MIN_TOKENS:
        return injected, updated, None
    rows = history.type.shape[0].fixed_value
    window = F.tensors.concat(history, normalized, axis=0)
    steps = F.tensors.concat(*(F.tensors.slice(window, starts=(t + 1,), ends=(t + 1 + rows,), axes=(0,))
                               for t in range(fixed - 1)), axis=0, name=f"{prefix}_history_steps")
    return injected, updated, steps


def as_bf16(value):
    return value if value.type.dtype == DType.BFLOAT16 else F.tensors.cast(value, "bfloat16")
