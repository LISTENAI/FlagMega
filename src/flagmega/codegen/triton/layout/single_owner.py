# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shape and placement contracts for the single-owner G32 diagnostic."""

from collections.abc import Mapping
from math import prod

from flagmega.abi.package.vectorization import elementwise_work_size
from flagmega.abi.programs import g32_decode
from flagmega.ir import (
    DistributedType,
    DType,
    NoneType,
    Placement,
    RefType,
    TensorType,
    TupleType,
    VectorType,
    is_fully_replicated,
    tensor_type,
)
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.dim_expr import Dimension, DimVar

COREX_OWNER = Placement((1,), "x", "b")
COREX_ELEMENTWISE_SEMANTIC_OPS = frozenset({"math.add", "math.mul", "math.sigmoid", "tensors.cast"})
COREX_ELEMENTWISE_IR_OPS = frozenset({
    "math.add",
    "math.mul",
    "math.sigmoid",
    "tensors.cast",
    "math.vectorized_binary",
    "math.vectorized_unary",
    "ftt.vectorized_cast",
})


def corex_g32_diagnostic(context):
    return (getattr(context.target, "name", None) in ("iluvatar-bi-v150", "iluvatar-mr100")
            and getattr(context.target, "single_cta_diagnostic", False)
            and context.codegen_backend in (None, "triton")
            and context.module.metadata.get("numerical_contract") == g32_decode.REFERENCE
            and len(context.module.metadata.get("imported_layer_indices", ())) == 40)


def corex_complete_view(value):
    return (isinstance(value, DistributedType) and value.placement == COREX_OWNER
            and is_fully_replicated(value))


def corex_token_rows(rows):
    return rows.value == 1 or (
        isinstance(rows, DimVar) and rows.name == "tokens"
        and rows.minimum == 2 and rows.maximum == 2048
    )


def corex_dsa_decode_recipe(query, topk, result, attrs):
    packed_head = tensor_type(VectorType(DType.BFLOAT16, (8,)), (1, 16, 32))
    if (all(corex_complete_view(value) for value in (query, topk, result))
            and query.tensor == result.tensor == packed_head
            and topk.tensor == tensor_type(DType.INT32, (1, 2051))
            and tuple(attrs["layout"]) == ("seq", "head", "dim")
            and attrs.get("probability_rounding", "normalized") == "normalized"
            and attrs.get("index_traversal", "slots") == "slots"):
        return TaskLaunchRecipe(16, 1, "ordinary")
    return None


def corex_gdn_recipe(family, result, state, attrs):
    if not corex_complete_view(result) or not isinstance(state, RefType):
        return None
    result = result.tensor
    fields = dict(state.fields)
    if (fields.keys() != {"convolution", "recurrent"}
            or result.rank != 2 or result.dtype != DType.BFLOAT16
            or not corex_token_rows(result.shape[0])
            or fields["convolution"].dtype != VectorType(DType.BFLOAT16, (8,))
            or fields["recurrent"].dtype != VectorType(DType.FLOAT32, (4,))
            or tuple(axis.value for axis in fields["convolution"].shape) != (1, 1024, 3)
            or tuple(axis.value for axis in fields["recurrent"].shape) != (1, 32, 128, 32)):
        return None
    if family == "gdn_convolution":
        if result.shape[-1].value == 8192 and attrs["conv_kernel_size"] == 4:
            return TaskLaunchRecipe(64, 1, "ordinary")
    elif (result.shape[-1].value == 4096
          and not any(attrs.get(attr) for attr in (
              "preprojected_gates", "b_weight_encoding", "a_weight_encoding", "packed_projection_q8_1", "phase_plan",
          ))
          and all(attrs.get(key) == value for key, value in {
              "num_key_heads": 16, "num_value_heads": 32, "key_head_dim": 128, "value_head_dim": 128,
              "value_head_order": "tiled", "qk_norm_mode": "add", "output_gate": "sigmoid",
              "qk_norm_epsilon": 1e-6, "epsilon": 9.999999974752427e-07, "norm_math_mode": "accurate",
          }.items())
          and attrs.get("gate_math_mode", "accurate") == "accurate"
          and attrs.get("round_beta", True) is True
          and attrs.get("round_normalized_qk", False) is False
          and attrs.get("round_core", False) is False):
        return TaskLaunchRecipe(32, 1, "ordinary")
    return None


def corex_elementwise_recipe(semantic_op, result_type, input_types, contract, tile):
    if (
        semantic_op not in COREX_ELEMENTWISE_SEMANTIC_OPS
        or not isinstance(contract, Mapping)
        or type(tile) is not int
        or tile <= 0
        or not corex_complete_view(result_type)
        or any(
            not corex_complete_view(value)
            if isinstance(value, DistributedType)
            else isinstance(value, TensorType) and value.rank != 0
            for value in input_types
        )
    ):
        return None
    result = result_type.tensor
    if (
        result.rank < 2
        or not corex_token_rows(result.shape[0])
        or not all(axis.is_fixed for axis in result.shape[1:])
    ):
        return None
    if (
        not result.shape[0].is_fixed
        and not isinstance(result.dtype, VectorType)
        and contract.get("kind") == "axes"
        and 0 in contract.get("axes", ())
    ):
        return None
    work = elementwise_work_size(result, contract)
    upper = work.maximum if isinstance(work, Dimension) else work
    if upper is None or upper <= tile:
        return None
    return TaskLaunchRecipe(work, tile, "ordinary")


def corex_slice_recipe(op, source_type, result_type, tile):
    if (
        op != "tensors.slice"
        or type(tile) is not int
        or tile <= 0
        or not corex_complete_view(source_type)
        or not corex_complete_view(result_type)
    ):
        return None
    source = source_type.tensor
    result = result_type.tensor
    if (
        source.dtype != result.dtype
        or source.rank != result.rank
        or result.rank < 2
        or not corex_token_rows(source.shape[0])
        or not corex_token_rows(result.shape[0])
        or (not result.shape[0].is_fixed and result.shape[0] != source.shape[0])
        or not all(axis.is_fixed for axis in source.shape[1:])
        or not all(axis.is_fixed for axis in result.shape[1:])
    ):
        return None
    width = prod(axis.fixed_value for axis in result.shape[1:]) * getattr(result.dtype, "lane_count", 1)
    if width <= 0:
        return None
    work = result.shape[0] * width
    upper = work.maximum if isinstance(work, Dimension) else work
    if upper is None or upper <= tile:
        return None
    return TaskLaunchRecipe(work, tile, "ordinary")


def corex_norm_stats_recipe(source_type, result_type, axis):
    if (
        type(axis) is not int
        or not corex_complete_view(source_type)
        or not corex_complete_view(result_type)
    ):
        return None
    source = source_type.tensor
    result = result_type.tensor
    if (
        axis < 1
        or axis >= source.rank
        or not corex_token_rows(source.shape[0])
        or not all(extent.is_fixed and extent.fixed_value > 0 for extent in source.shape[1:])
        or result.dtype != DType.FLOAT32
        or result.rank != source.rank + 1
        or result.shape[0].value not in (1, 2)
        or result.shape[1 : axis + 1] != source.shape[:axis]
        or not all(extent.value == 1 for extent in result.shape[axis + 1 :])
    ):
        return None
    outer_factor = prod((extent.fixed_value for extent in source.shape[1:axis]), start=1)
    work = source.shape[0] * outer_factor
    upper = work.maximum if isinstance(work, Dimension) else work
    if upper is None or upper <= 1:
        return None
    return TaskLaunchRecipe(work, 1, "ordinary")


def corex_norm_apply_recipe(input_type, stats_type, scale_type, bias_type, result_type, tile):
    if (
        type(tile) is not int
        or tile <= 0
        or tile & (tile - 1)
        or not all(
            corex_complete_view(value)
            for value in (input_type, stats_type, scale_type, bias_type, result_type)
        )
    ):
        return None
    source = input_type.tensor
    result = result_type.tensor
    if (
        result.rank < 2
        or source.shape != result.shape
        or not corex_token_rows(result.shape[0])
        or not all(extent.is_fixed and extent.fixed_value > 0 for extent in result.shape[1:])
    ):
        return None
    lanes = getattr(result.dtype, "lane_count", 1)
    if (
        getattr(source.dtype, "lane_count", 1) != lanes
        or getattr(source.dtype, "lanes", ()) != getattr(result.dtype, "lanes", ())
    ):
        return None
    width = prod(extent.fixed_value for extent in result.shape[1:]) * lanes
    work = result.shape[0] * width
    upper = work.maximum if isinstance(work, Dimension) else work
    if upper is None or upper <= tile:
        return None
    return TaskLaunchRecipe(work, tile, "ordinary")


def corex_staged_routing_recipe(source_type, bias_type, result_type, attrs):
    axis = attrs.get("axis", -1) if isinstance(attrs, Mapping) else None
    if (
        not isinstance(attrs, Mapping)
        or attrs.get("arithmetic", "standard") != "standard"
        or type(axis) is not int
        or axis not in (-1, 1)
        or not corex_complete_view(source_type)
        or not isinstance(result_type, TupleType)
        or len(result_type.fields) != 2
    ):
        return None
    values_type, indices_type = result_type.fields
    if not (corex_complete_view(values_type) and corex_complete_view(indices_type)):
        return None
    source = source_type.tensor
    values = values_type.tensor
    indices = indices_type.tensor
    if (
        source.rank != 2
        or source.dtype != DType.FLOAT32
        or not corex_token_rows(source.shape[0])
        or not source.shape[1].is_fixed
        or source.shape[1].fixed_value <= 0
        or values.rank != 2
        or indices.rank != 2
        or values.dtype != DType.FLOAT32
        or values.shape[0] != source.shape[0]
        or indices.shape[0] != source.shape[0]
        or not values.shape[1].is_fixed
        or indices.shape[1] != values.shape[1]
        or not 0 < values.shape[1].fixed_value <= source.shape[1].fixed_value
        or ("k" in attrs and (type(attrs["k"]) is not int or attrs["k"] != values.shape[1].fixed_value))
    ):
        return None
    if bias_type is not None and not isinstance(bias_type, NoneType):
        if not corex_complete_view(bias_type):
            return None
        bias = bias_type.tensor
        if bias.rank != 1 or bias.dtype != DType.FLOAT32 or bias.shape != (source.shape[1],):
            return None
    upper = source.shape[0].maximum if isinstance(source.shape[0], Dimension) else source.shape[0]
    if upper is None or upper <= 1:
        return None
    return TaskLaunchRecipe(source.shape[0], 1, "ordinary")
