# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Batch-one gated attention with Q/K RMS normalization and paged state."""

from math import isfinite

from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import all_broadcast, tensor_of
from flagmega.ir.memory_effect import MemoryEffect
from flagmega.ir.model import DType, DistributedType, TupleType, effect, tensor_type
from flagmega.ir.ops.core import OpCost, OpDefinition, ParameterKind, attribute_parameter, input_parameter, op_definition
from flagmega.ir.type_pattern import has_dtype, has_rank, is_ref, is_tensor

from ._paged_attention_state import _scalar_bool, _scalar_int, paged_attention_state_config_from_type
from .paged_attention import paged_attention_scalar_value
from .rope import RoPE

def operands_for_rows(rows, *, num_q_heads=24, num_kv_heads=4, head_dim=256, rotary_dim=64):
    return {
        "query": (DType.BFLOAT16, (rows, num_q_heads, head_dim)),
        "gate": (DType.BFLOAT16, (rows, num_q_heads, head_dim)),
        "key": (DType.BFLOAT16, (rows, num_kv_heads, head_dim)),
        "value": (DType.BFLOAT16, (rows, num_kv_heads, head_dim)),
        "query_weight": (DType.FLOAT32, (head_dim,)),
        "key_weight": (DType.FLOAT32, (head_dim,)),
        "cosine": (DType.FLOAT32, (rows, 1, rotary_dim)),
        "sine": (DType.FLOAT32, (rows, 1, rotary_dim)),
    }


def valid_geometry(rows, query_heads, kv_heads, head_dim, rotary_dim, block_size):
    def power_of_two(value, minimum):
        return value >= minimum and value & (value - 1) == 0

    return (
        rows >= 1 and query_heads >= 1 and kv_heads >= 1 and query_heads % kv_heads == 0
        and power_of_two(head_dim, 32) and power_of_two(rotary_dim, 2) and rotary_dim <= head_dim
        and power_of_two(block_size, 16)
    )


OPERANDS = operands_for_rows(1)


@op_definition("nn.gqa_decode_attn", namespace="nn", functional_name="gqa_decode_attn",
               display_name="NN.GQADecodeAttention")
class GqaDecodeAttention(OpDefinition):
    query = input_parameter(is_tensor())
    gate = input_parameter(is_tensor())
    key = input_parameter(is_tensor())
    value = input_parameter(is_tensor())
    query_weight = input_parameter(is_tensor())
    key_weight = input_parameter(is_tensor())
    cosine = input_parameter(is_tensor())
    sine = input_parameter(is_tensor())
    state = input_parameter(is_ref(), parameter_kind=ParameterKind.ATTRIBUTE,
                            memory_effect=MemoryEffect.CHIP_READ_WRITE.partitioned_by_argument(9))
    layer_id = input_parameter(is_tensor() & has_rank(0) & has_dtype(DType.INT32),
                               parameter_kind=ParameterKind.ATTRIBUTE)
    advance_sequence = input_parameter(is_tensor() & has_rank(0) & has_dtype(DType.BOOL),
                                       parameter_kind=ParameterKind.ATTRIBUTE)

    epsilon = attribute_parameter(default=1e-6)
    scale = attribute_parameter(default=None)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        for name in ("epsilon", "scale"):
            value = attrs[name]
            if name == "scale" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
                raise IRSchemaError(f"Fused GQA {name} must be finite and positive.")
            attrs[name] = float(value)
        return attrs

    @classmethod
    def ir_attrs(cls, attrs):
        return {name: value for name, value in attrs.items()
                if not (name == "epsilon" and value == 1e-6 or name == "scale" and value is None)}

    @classmethod
    def infer_type(cls, inputs, attrs):
        query = tensor_of(cls.query.type_of(inputs))
        cosine = tensor_of(cls.cosine.type_of(inputs))
        if query.rank != 3 or cosine.rank != 3 or not all(
            dim.is_fixed for dim in (*query.shape, *cosine.shape)
        ):
            raise IRSchemaError("Fused GQA requires fixed rank-three query and rotary operands.")
        rows, query_heads, head_dim = (dim.fixed_value for dim in query.shape)
        rotary_dim = cosine.shape[-1].fixed_value
        state_type = cls.state.type_of(inputs)
        config = paged_attention_state_config_from_type(state_type)
        if (not valid_geometry(rows, query_heads, config.num_kv_heads, head_dim, rotary_dim, config.block_size)
                or config.head_dim != head_dim or config.cache_dtype != DType.BFLOAT16):
            raise IRSchemaError("Invalid fused GQA head, rotary or paged-cache geometry.")
        operands = operands_for_rows(
            rows, num_q_heads=query_heads, num_kv_heads=config.num_kv_heads,
            head_dim=head_dim, rotary_dim=rotary_dim,
        )
        for node, (dtype, shape) in zip(inputs[:8], operands.values(), strict=True):
            if tensor_of(node.type) != tensor_type(dtype, shape):
                raise IRSchemaError(f"Fused GQA requires {dtype.value} {shape} for {node.id}.")
            if isinstance(node.type, DistributedType) and not all_broadcast(node.type):
                raise IRSchemaError("Fused GQA requires complete chip-local operands.")
        return TupleType((cls.query.type_of(inputs), state_type))

    @classmethod
    def infer_effect(cls, inputs, attrs):
        return effect("read_write", "paged_attention_kv_cache")

    @classmethod
    def evaluate(cls, node, arguments, context):
        query, gate, key, value, q_weight, k_weight, cosine, sine, state, layer, advance = arguments

        epsilon = node.attrs.get("epsilon", 1e-6)
        scale = node.attrs.get("scale") or query.shape[-1] ** -0.5
        rotary_dim = cosine.shape[-1]

        def norm_rope(x, weight):
            wide = x.float()
            norm = (wide * context.torch.rsqrt(wide.square().mean(-1, keepdim=True) + epsilon)
                    * weight).to(x.dtype)
            return RoPE.apply_rotary(norm, cosine, sine, rotary_dim, context.torch)

        query = norm_rope(query, q_weight)
        state.append(norm_rope(key, k_weight), value, layer_id=_scalar_int(layer), advance_sequence=_scalar_bool(advance))
        # Decode-1 keeps its legacy evaluator rounding. Multi-row decode uses FP32 online softmax and PV.
        attended = paged_attention_scalar_value(
            query, tensor_type(DType.BFLOAT16, tuple(query.shape)), state, layer,
            scale=scale, layout=("seq", "head", "dim"), context=context,
            probability_rounding="normalized" if query.shape[0] == 1 else "none",
        )
        return (attended.to(gate.dtype) * gate.float().sigmoid().to(gate.dtype)), state

    @classmethod
    def cost(cls, node):
        return OpCost(notes=("batch-one-fused-paged-gqa",))
