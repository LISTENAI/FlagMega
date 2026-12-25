# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target-independent paged attention over an explicitly updated cache."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from flagmega.errors import IRSchemaError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import DistributedType, DType, Effect, IRType, Node, effect
from flagmega.ir.ops.compute_profile import normalize_compute_profile, verify_complete_f32
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    ParameterKind,
    attribute_parameter,
    input_parameter,
    op_definition,
)
from flagmega.ir.ops.nn.attention.attention_layout import normalize_attention_layout
from flagmega.ir.schemas.states.paged_attention import is_ragged_paged_type, paged_attention_state_config_from_type
from flagmega.ir.types import VectorType
from flagmega.ir.types.distributed_inference import all_broadcast, tensor_of
from flagmega.ir.types.distributed_type import SBPBroadCast
from flagmega.ir.types.type_pattern import has_dtype, has_rank, is_ref, is_tensor


@op_definition(
    "nn.paged_attention",
    namespace="nn",
    functional_name="paged_attention",
    display_name="NN.PagedAttention",
)
class PagedAttention(OpDefinition):
    q = input_parameter(is_tensor() & has_rank(3))
    state = input_parameter(
        is_ref(), parameter_kind=ParameterKind.ATTRIBUTE,
        memory_effect=MemoryEffect.CHIP_READ.partitioned_by_argument(2),
    )
    layer_id = input_parameter(
        is_tensor() & has_rank(0) & has_dtype(DType.INT32),
        parameter_kind=ParameterKind.ATTRIBUTE,
    )
    scale = attribute_parameter()
    layout = attribute_parameter()
    hidden_size = attribute_parameter()
    probability_rounding = attribute_parameter(default="normalized")
    softmax_block_size = attribute_parameter(default=64)
    softmax_traversal = attribute_parameter(default="forward")
    compute_profile = attribute_parameter(default="default")

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        return normalize_paged_attention_attrs(attrs)

    @classmethod
    def ir_attrs(cls, attrs):
        return {key: value for key, value in attrs.items()
                if not (attrs.get("probability_rounding", "normalized") == "normalized"
                        and key in {"probability_rounding", "softmax_block_size", "softmax_traversal"})}

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        return cls._infer_type(inputs, attrs)

    @classmethod
    def _infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object], *, singleton_split=False) -> IRType:
        query_type = cls.q.type_of(inputs)
        query = tensor_of(query_type)
        scalar = query.dtype.elem_type if isinstance(query.dtype, VectorType) else query.dtype
        if attrs.get("probability_rounding", "normalized") == "online_bf16" and scalar != DType.BFLOAT16:
            raise IRSchemaError("PagedAttention online BF16 probabilities require BF16 queries.")
        if attrs.get("probability_rounding", "normalized") == "online_fp16" and scalar not in {
            DType.FLOAT16, DType.FLOAT32,
        }:
            raise IRSchemaError("PagedAttention online FP16 probabilities require FP16 or FP32 queries.")
        layout = tuple(attrs["layout"])
        if attrs.get("compute_profile", "default") != "default":
            verify_complete_f32(query_type, "PagedAttention")
            config = paged_attention_state_config_from_type(cls.state.type_of(inputs))
            tokens = query.shape[layout.index("seq")].value
            rowwise = attrs["compute_profile"] == "ggml_cpu_f16_rowwise_1t_v1"
            if (
                config.cache_dtype != DType.FLOAT16
                or (tokens not in range(2, 9) if rowwise else tokens != 1)
                or query.shape[layout.index("dim")].value != config.head_dim
                or query.shape[layout.index("head")].fixed_value % config.num_kv_heads
            ):
                raise IRSchemaError(
                    "PagedAttention native profile requires its exact F32 query count and compatible F16 KV heads."
                )
        state = cls.state.type_of(inputs)
        if is_ragged_paged_type(state):
            config = paged_attention_state_config_from_type(state)
            if singleton_split and not config.is_singleton_ragged:
                raise IRSchemaError("Ragged split attention requires one sequence and one token.")
            if (not singleton_split and isinstance(query_type, DistributedType) and not all_broadcast(query_type)):
                raise IRSchemaError("Ragged PagedAttention requires each chip to receive the complete query.")
            tokens, heads, width = (query.shape[layout.index(axis)] for axis in ("seq", "head", "dim"))
            lanes = query.dtype.lane_count if isinstance(query.dtype, VectorType) else 1
            if (layout[0] != "seq" or tokens != config.tokens or not heads.is_fixed
                    or heads.fixed_value % config.num_kv_heads
                    or not width.is_fixed or width.fixed_value * lanes != config.head_dim
                    or attrs.get("compute_profile", "default") != "default"):
                raise IRSchemaError(
                    "Ragged PagedAttention requires matching token and head axes and the default compute profile.")
        head_axis = layout.index("head")
        dim_axis = layout.index("dim")
        if (
            query.shape[head_axis].is_fixed
            and query.shape[dim_axis].is_fixed
            and query.shape[head_axis].fixed_value
            * query.shape[dim_axis].fixed_value
            * (query.dtype.lane_count if isinstance(query.dtype, VectorType) else 1)
            != int(attrs["hidden_size"])
        ):
            raise IRSchemaError(
                "PagedAttention query heads/dim do not match hidden_size.")
        if isinstance(query_type, DistributedType):
            if query_type.partial is not None:
                raise IRSchemaError("PagedAttention requires a materialized query.")
            if not isinstance(query_type.axis_policies[dim_axis], SBPBroadCast):
                raise IRSchemaError(
                    "PagedAttention head-dimension axis cannot be split.")
        return query_type

    @classmethod
    def input_memory_effect(cls, parameter, value_type):
        if parameter is cls.state and is_ragged_paged_type(value_type):
            return MemoryEffect.for_fields(
                kv_caches=MemoryEffect.CHIP_READ.partitioned_by_argument(2),
                query_start_loc=MemoryEffect.CHIP_READ,
                seq_lens=MemoryEffect.CHIP_READ,
                block_table=MemoryEffect.CHIP_READ,
            )
        return super().input_memory_effect(parameter, value_type)

    @classmethod
    def infer_effect(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> Effect:
        return effect("read", "paged_attention_kv_cache")

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        return OpCost(notes=("stateful-paged-attention-read",))


def normalize_paged_attention_attrs(
    attributes: Mapping[str, object],
) -> dict[str, object]:
    profile = normalize_compute_profile(
        attributes, "PagedAttention", supported=("ggml_cpu_f16_1t_v1", "ggml_cpu_f16_rowwise_1t_v1")
    )
    scale = float(attributes["scale"])
    hidden_size = attributes["hidden_size"]
    if scale <= 0:
        raise IRSchemaError("PagedAttention scale must be positive.")
    if (
        isinstance(hidden_size, bool)
        or not isinstance(hidden_size, int)
        or hidden_size <= 0
    ):
        raise IRSchemaError("PagedAttention hidden_size must be a positive integer.")
    rounding = attributes.get("probability_rounding", "normalized")
    block = attributes.get("softmax_block_size", 64)
    if rounding not in {"normalized", "online_bf16", "online_fp16"}:
        raise IRSchemaError("PagedAttention probability_rounding must be normalized, online_bf16 or online_fp16.")
    if isinstance(block, bool) or not isinstance(block, int) or block < 16 or block % 16:
        raise IRSchemaError("PagedAttention softmax_block_size must be a positive multiple of 16.")
    traversal = attributes.get("softmax_traversal", "forward")
    if traversal not in {"forward", "reverse"}:
        raise IRSchemaError("PagedAttention softmax_traversal must be forward or reverse.")
    if profile and (rounding != "normalized" or block != 64 or traversal != "forward"):
        raise IRSchemaError("PagedAttention ggml_cpu_f16_1t_v1 does not use GPU softmax overrides.")
    return {
        **profile,
        "scale": scale,
        "layout": normalize_attention_layout(attributes["layout"]),
        "hidden_size": hidden_size,
        **({"probability_rounding": rounding, "softmax_block_size": block, "softmax_traversal": traversal}
           if rounding != "normalized" else {}),
    }


def paged_attention_scalar_value(
    query_value,
    query_type,
    state,
    layer_id_value,
    *,
    scale: float,
    layout: tuple[str, str, str],
    context,
    probability_rounding="normalized",
    softmax_block_size=64,
    softmax_traversal="forward",
):
    from flagmega.ir.ops.core import get_evaluation_helper

    return get_evaluation_helper("paged_attention_scalar_value")(
        query_value,
        query_type,
        state,
        layer_id_value,
        scale=scale,
        layout=layout,
        context=context,
        probability_rounding=probability_rounding,
        softmax_block_size=softmax_block_size,
        softmax_traversal=softmax_traversal,
    )


__all__ = [
    "PagedAttention",
    "normalize_paged_attention_attrs",
    "paged_attention_scalar_value",
]
