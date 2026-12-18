# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure BF16 decode projections and paged attention with FP32 accumulation."""

from dataclasses import replace
from math import isfinite

from flagmega.errors import EvaluationError, IRSchemaError, IRVerificationError
from flagmega.ir.distributed_inference import all_broadcast, tensor_of
from flagmega.ir.memory_effect import MemoryEffect
from flagmega.ir.model import DType, DistributedType, Node, NoneType, PURE, TupleType, effect, logical_type, tensor_type
from flagmega.ir.ops.core import (
    OpCost, OpCostFactors, OpDefinition, ParameterKind, attribute_parameter, input_parameter, op_definition,
)
from flagmega.ir.type_pattern import has_dtype, has_rank, is_none, is_ref, is_tensor

from ._paged_attention_state import _scalar_bool, _scalar_int, paged_attention_state_config_from_type
from .rope import RoPE


def _shape(value, dtype):
    tensor = tensor_of(value.type)
    if (tensor.dtype != dtype or not all(dim.is_fixed for dim in tensor.shape)
            or isinstance(value.type, DistributedType) and not all_broadcast(value.type)):
        raise IRSchemaError(f"Expected a complete, fixed {dtype.value} operand for {value.id}.")
    return tuple(dim.fixed_value for dim in tensor.shape)


def _positive_float(value, name):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not isfinite(value) or value <= 0:
        raise IRSchemaError(f"{name} must be finite and positive.")
    return float(value)


def _valid_rotary(cosine, sine, width):
    rotary = _shape(cosine, DType.FLOAT32)
    return (rotary[:2] == (1, 1) and 2 <= rotary[-1] <= width and rotary[-1] % 2 == 0
            and _shape(sine, DType.FLOAT32) == rotary)


@op_definition("nn.rms_qkv_proj", namespace="nn", functional_name="rms_qkv_proj",
               display_name="NN.RmsQkvProj")
class RmsQkvProj(OpDefinition):
    hidden = input_parameter(is_tensor() & has_rank(2))
    norm_weight = input_parameter(is_tensor() & has_rank(1))
    q_weight = input_parameter(is_tensor() & has_rank(2))
    k_weight = input_parameter(is_tensor() & has_rank(2))
    v_weight = input_parameter(is_tensor() & has_rank(2))
    cosine = input_parameter(is_tensor() & has_rank(3))
    sine = input_parameter(is_tensor() & has_rank(3))
    state = input_parameter(is_ref(), memory_effect=MemoryEffect.CHIP_READ_WRITE.partitioned_by_argument(8))
    layer_id = input_parameter(is_tensor() & has_rank(0) & has_dtype(DType.INT32),
                               parameter_kind=ParameterKind.ATTRIBUTE)
    epsilon = attribute_parameter(default=1e-5)
    round_before_scale = attribute_parameter(default=True)

    @classmethod
    def split_arguments(cls, arguments, attributes):
        attrs = dict(attributes)
        names = tuple(parameter.name for parameter in cls.input_parameters[5:])
        present = tuple(name for name in names if name in attrs)
        if len(arguments) == 5 and present == names:
            arguments = (*arguments, *(attrs.pop(name) for name in names))
        elif len(arguments) not in (5, 9) or present:
            raise IRSchemaError("RMS QKV requires five operands and optionally all four RoPE/cache operands.")
        if any(not isinstance(argument, Node) for argument in arguments):
            raise IRSchemaError("RMS QKV inputs must be IR nodes.")
        cls.verify_parameter_types(arguments)
        return tuple(arguments), attrs

    @classmethod
    def verify_arity(cls, node):
        if len(node.inputs) not in (5, 9):
            raise IRVerificationError("RMS QKV requires five or nine inputs.", node_id=node.id)

    @classmethod
    def verify_parameter_types(cls, inputs):
        for parameter, node in zip(cls.input_parameters, inputs):
            parameter.require_type(node.type)

    @classmethod
    def python_call(cls, node):
        call = super().python_call(node)
        keywords = {parameter.name: operand for parameter, operand in zip(
            cls.input_parameters[5:], call.positional[5:])}
        return replace(call, positional=call.positional[:5], keywords={**call.keywords, **keywords})

    @classmethod
    def infer_effect(cls, inputs, attrs):
        return PURE if len(inputs) == 5 else effect("read_write", "paged_attention_kv_cache")

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        attrs["epsilon"] = _positive_float(attrs["epsilon"], "RMS epsilon")
        if type(attrs["round_before_scale"]) is not bool:
            raise IRSchemaError("round_before_scale must be a bool.")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        hidden, norm, *weights = inputs[:5]
        rows, width = _shape(hidden, DType.BFLOAT16)
        shapes = [_shape(weight, DType.BFLOAT16) for weight in weights]
        if (rows != 1 or width < 1 or _shape(norm, DType.BFLOAT16) != (width,)
                or any(n < 1 or k != width for n, k in shapes) or shapes[1] != shapes[2]):
            raise IRSchemaError("RMS QKV projection requires batch-one BF16 activations and aligned [N, K] weights.")
        if len(inputs) == 9:
            cosine, sine, state, _ = inputs[5:]
            cache = paged_attention_state_config_from_type(state.type)
            n_q, n_k, _ = (n for n, _ in shapes)
            if (cache.lanes != 8 or cache.cache_dtype != DType.BFLOAT16 or n_q % cache.head_dim
                    or n_k != cache.num_kv_heads * cache.head_dim
                    or not _valid_rotary(cosine, sine, cache.head_dim)):
                raise IRSchemaError("Invalid BF16 projection, RoPE or paged-cache geometry.")
            outputs = (tensor_type(DType.BFLOAT16, (1, n_q // cache.head_dim, cache.head_dim)),)
        else:
            outputs = tuple(tensor_type(DType.BFLOAT16, (rows, n)) for n, _ in shapes)
        if isinstance(hidden.type, DistributedType):
            outputs = tuple(DistributedType(tensor, hidden.type.axis_policies, hidden.type.placement)
                            for tensor in outputs)
        return TupleType((*outputs, state.type) if len(inputs) == 9 else outputs)

    @classmethod
    def evaluate(cls, node, arguments, context):
        hidden, norm, *weights = arguments[:5]
        wide = hidden.float()
        normalized = wide * (wide.square().mean(dim=-1, keepdim=True) + node.attrs["epsilon"]).rsqrt()
        if node.attrs["round_before_scale"]:
            normalized = normalized.to(hidden.dtype).float()
        normalized = (normalized * norm.float()).to(hidden.dtype).float()
        outputs = tuple((normalized @ weight.float().T).to(hidden.dtype) for weight in weights)
        if len(arguments) == 5:
            return outputs
        cosine, sine, state, layer = arguments[5:]
        dim = state.config.head_dim
        query, key, value = (output.reshape(1, -1, dim) for output in outputs)
        rotary = cosine.shape[-1]
        query = RoPE.apply_rotary(query, cosine, sine, rotary, context.torch)
        key = RoPE.apply_rotary(key, cosine, sine, rotary, context.torch)
        state.append(key, value, layer_id=_scalar_int(layer), advance_sequence=False)
        return query, state

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        width = _shape(inputs[0], DType.BFLOAT16)[1]
        q, k, v = (_shape(weight, DType.BFLOAT16)[0] for weight in inputs[2:5])
        outputs = q + k + v
        rotary_ops = 0
        if len(inputs) == 9:
            cache = paged_attention_state_config_from_type(inputs[7].type)
            rotary_ops = 3 * (q + k) // cache.head_dim * _shape(inputs[5], DType.FLOAT32)[-1]
        return OpCostFactors(elementwise_operations=4 * width + 1 + rotary_ops, simt_fma_operations=width * outputs,
                             block_local_memory_load_bytes=2 * width * (outputs + 2),
                             chip_global_memory_store_bytes=2 * outputs)

    @classmethod
    def cost(cls, node):
        return OpCost(notes=("bf16-rms-qkv-projection",))


@op_definition("nn.rope_kv_cache_gqa_decode", namespace="nn", functional_name="rope_kv_cache_gqa_decode",
               display_name="NN.RopeKvCacheGqaDecode")
class RopeKvCacheGqaDecode(OpDefinition):
    query = input_parameter(is_tensor() & has_rank(3))
    key = input_parameter((is_tensor() & has_rank(3)) | is_none())
    value = input_parameter((is_tensor() & has_rank(3)) | is_none())
    cosine = input_parameter((is_tensor() & has_rank(3)) | is_none())
    sine = input_parameter((is_tensor() & has_rank(3)) | is_none())
    state = input_parameter(is_ref(), memory_effect=MemoryEffect.CHIP_READ_WRITE.partitioned_by_argument(6))
    layer_id = input_parameter(is_tensor() & has_rank(0) & has_dtype(DType.INT32),
                               parameter_kind=ParameterKind.ATTRIBUTE)
    advance_sequence = input_parameter(is_tensor() & has_rank(0) & has_dtype(DType.BOOL),
                                       parameter_kind=ParameterKind.ATTRIBUTE)
    scale = attribute_parameter(default=None)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        if attrs["scale"] is not None:
            attrs["scale"] = _positive_float(attrs["scale"], "Attention scale")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        query, key, value, cosine, sine, state, _, _ = inputs
        rows, heads, width = _shape(query, DType.BFLOAT16)
        cache = paged_attention_state_config_from_type(state.type)
        kv_shape = (rows, cache.num_kv_heads, width)
        absent = tuple(isinstance(logical_type(node.type), NoneType) for node in inputs[1:5])
        if (rows != 1 or heads < 1 or heads % cache.num_kv_heads or width != cache.head_dim
                or cache.lanes != 8 or cache.cache_dtype != DType.BFLOAT16 or any(absent) != all(absent)
                or not any(absent) and (_shape(key, DType.BFLOAT16) != kv_shape
                                       or _shape(value, DType.BFLOAT16) != kv_shape
                                       or not _valid_rotary(cosine, sine, width))):
            raise IRSchemaError("Invalid BF16 RoPE, GQA or paged-cache geometry.")
        return TupleType((query.type, state.type))

    @classmethod
    def infer_effect(cls, inputs, attrs):
        return effect("read_write", "paged_attention_kv_cache")

    @classmethod
    def evaluate(cls, node, arguments, context):
        query, key, value, cosine, sine, state, layer, advance = arguments
        layer = _scalar_int(layer)
        if key is None:
            position = state.sequence_length
            state.validate()
            state._validate_layer(layer)
            if position >= state.config.max_sequence_length:
                raise EvaluationError("Paged-attention cache capacity is exhausted.")
            state._validate_page_table(position + 1)
        else:
            rotary = cosine.shape[-1]
            query = RoPE.apply_rotary(query, cosine, sine, rotary, context.torch)
            key = RoPE.apply_rotary(key, cosine, sine, rotary, context.torch)
            position = state.append(key, value, layer_id=layer, advance_sequence=_scalar_bool(advance))
        torch = context.torch
        tokens = torch.arange(position + 1, device=query.device)
        pages = state.block_table[0, tokens // state.config.block_size].long()
        offsets = tokens % state.config.block_size
        cache = state.kv_caches[pages, layer, :, offsets].flatten(-2).float()
        keys, values = cache.unbind(1)
        replication = query.shape[1] // keys.shape[1]
        keys = keys.repeat_interleave(replication, dim=1)
        values = values.repeat_interleave(replication, dim=1)
        scale = node.attrs["scale"] or query.shape[-1] ** -0.5
        scores = torch.einsum("hd,thd->ht", query[0].float(), keys) * scale
        output = torch.einsum("ht,thd->hd", scores.softmax(dim=-1), values)
        if key is None and _scalar_bool(advance):
            state.slot_mapping[0] = position
            state.query_start_loc[0] = 0
            state.query_start_loc[1] = 1
            state.seq_lens[0] = position + 1
        return output.unsqueeze(0).to(query.dtype), state

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        _, heads, width = _shape(inputs[0], DType.BFLOAT16)
        cache = paged_attention_state_config_from_type(inputs[5].type)
        kv_heads = cache.num_kv_heads
        length = cache.max_sequence_length
        pre_rotated = isinstance(logical_type(inputs[1].type), NoneType)
        rotary_ops = 0 if pre_rotated else 3 * (heads + kv_heads) * width
        stores = heads if pre_rotated else heads + 2 * kv_heads
        return OpCostFactors(elementwise_operations=rotary_ops + 5 * heads * length,
                             simt_fma_operations=2 * heads * width * length,
                             block_local_memory_load_bytes=4 * heads * width * length,
                             chip_global_memory_store_bytes=2 * width * stores)

    @classmethod
    def cost(cls, node):
        return OpCost(notes=("bf16-rope-paged-gqa-decode",))
