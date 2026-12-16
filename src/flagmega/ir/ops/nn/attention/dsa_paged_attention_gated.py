# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Sparse paged attention with a pointwise sigmoid gate."""

from flagmega.errors import EvaluationError, IRSchemaError
from flagmega.ir.distributed_inference import tensor_of
from flagmega.ir.memory_effect import MemoryEffect
from flagmega.ir.model import DType, DistributedType
from flagmega.ir.ops.core import ParameterKind, attribute_parameter, input_parameter, op_definition
from flagmega.ir.ops.nn.attention._head_window import head_window_type, head_window_view, normalize_head_window
from flagmega.ir.ops.nn.norm._norm import repack_default_vector, scalar_dtype, unpack_default_vector
from flagmega.ir.ops.nn.attention.dsa_paged_attention import DsaPagedAttention
from flagmega.ir.ops.nn.attention._paged_attention_state import paged_attention_state_config_from_type
from flagmega.ir.ops.nn.attention.rms_norm_rope import scalar_tensor
from flagmega.ir.type_pattern import has_dtype, has_rank, is_ref, is_tensor


@op_definition("nn.dsa_paged_attention_gated", namespace="nn", functional_name="dsa_paged_attention_gated",
               display_name="NN.DSAPagedAttentionGated")
class DsaPagedAttentionGated(DsaPagedAttention):
    q = input_parameter(is_tensor() & has_rank(3))
    topk = input_parameter(is_tensor() & has_rank(2) & has_dtype(DType.INT32))
    state = input_parameter(is_ref(), parameter_kind=ParameterKind.ATTRIBUTE,
                            memory_effect=MemoryEffect.CHIP_READ.partitioned_by_argument(3))
    layer_id = input_parameter(is_tensor() & has_rank(0) & has_dtype(DType.INT32),
                               parameter_kind=ParameterKind.ATTRIBUTE)
    gate = input_parameter(is_tensor())
    scale = attribute_parameter()
    layout = attribute_parameter()
    hidden_size = attribute_parameter()
    lanes = attribute_parameter(default=8)
    probability_rounding = attribute_parameter(default="normalized")
    index_traversal = attribute_parameter(default="slots")
    prefix_topk = attribute_parameter(default=False)
    gate_window = attribute_parameter(default=None)
    numpy_materializable = True

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        attrs["gate_window"] = normalize_head_window(attributes.get("gate_window"))
        return attrs

    @classmethod
    def ir_attrs(cls, attrs):
        return super().ir_attrs({key: value for key, value in attrs.items() if value is not None})

    @classmethod
    def infer_type(cls, inputs, attrs):
        if tuple(attrs["layout"]) != ("seq", "head", "dim"):
            raise IRSchemaError("Gated DSA requires seq/head/dim layout.")
        attention = super().infer_type(inputs, attrs)
        gate = head_window_type(cls.gate.type_of(inputs), attrs.get("gate_window"))
        if scalar_tensor(attention).shape != scalar_tensor(gate).shape or any(
            scalar_dtype(tensor_of(ty).dtype) != DType.FLOAT32 for ty in (attention, gate)
        ):
            raise IRSchemaError("Gated DSA requires FP32 query and gate with matching scalar shapes.")
        if isinstance(gate, DistributedType) != isinstance(attention, DistributedType):
            raise IRSchemaError("Gated DSA requires matching query and gate ownership.")
        if isinstance(gate, DistributedType) and (
            gate.placement != attention.placement or gate.axis_policies != attention.axis_policies
            or gate.partial is not None or gate.exclusive is not None
        ):
            raise IRSchemaError("Gated DSA requires matching complete query and gate ownership.")
        return gate

    @classmethod
    def evaluate(cls, node, arguments, context):
        attention = DsaPagedAttention.infer_type(
            tuple(context.module.node_map[value] for value in node.inputs[:4]), node.attrs)
        attended = DsaPagedAttention.evaluate(node, arguments[:4], context)
        gate = unpack_default_vector(arguments[4], tensor_of(context.module.node_map[node.inputs[4]].type))
        gate = head_window_view(gate, node.attrs.get("gate_window"))
        output = unpack_default_vector(attended, tensor_of(attention)).float() * gate.float().sigmoid()
        return repack_default_vector(output, tensor_of(node.type))

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        np = context.numpy
        query, topk, state, layer, gate = arguments
        config = paged_attention_state_config_from_type(context.types[node.inputs[2]])
        cache = np.asarray(state["kv_caches"])
        if config.cache_dtype == DType.BFLOAT16 and cache.dtype == np.uint16:
            cache = (cache.astype(np.uint32) << 16).view(np.float32)
        cache = cache.astype(np.float32, copy=False).reshape(
            config.num_blocks, config.num_layers, 2, config.block_size, config.num_kv_heads, config.head_dim)
        pages = np.asarray(state["block_table"])[0]
        position = int(np.asarray(state["slot_mapping"])[0])
        query = query.reshape(query.shape[0], query.shape[1], config.head_dim)
        if query.shape[1] % config.num_kv_heads:
            raise EvaluationError("DSA query heads must be divisible by KV heads.")
        groups = query.shape[1] // config.num_kv_heads
        results = []
        for row, q in enumerate(query):
            indices = topk[row]
            indices = indices[(indices >= 0) & (indices <= position + row)]
            if not indices.size:
                raise EvaluationError("DSA top-k selection produced no visible key.")
            page = pages[indices // config.block_size]
            slot = indices % config.block_size
            keys, values = (np.repeat(cache[page, int(np.asarray(layer).item()), part, slot], groups, axis=1)
                            for part in (0, 1))
            scores = np.einsum("hd,thd->ht", q, keys) * np.float32(node.attrs["scale"])
            weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
            weights /= weights.sum(axis=-1, keepdims=True)
            results.append(np.einsum("ht,thd->hd", weights, values))
        # exp(-abs(x)) stays bounded for all finite gate values.
        if node.attrs.get("gate_window") is not None:
            gate = head_window_view(gate, node.attrs["gate_window"])
        magnitude = np.exp(-np.abs(gate))
        sigmoid = np.where(gate >= 0, 1.0, magnitude) / (1.0 + magnitude)
        output = np.stack(results).reshape(gate.shape) * sigmoid
        result_type = tensor_of(node.type)
        return np.ascontiguousarray(output.reshape(
            *(dim.fixed_value for dim in result_type.shape), *getattr(result_type.dtype, "lanes", ())))
