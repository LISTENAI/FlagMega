# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical value transforms shared by paged-attention implementations."""

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import TensorType, logical_type
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh
from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type
from flagmega.ir.types import DataType, DType, VectorType


def vector_lane_count(dtype: DataType) -> int:
    return dtype.lane_count if isinstance(dtype, VectorType) else 1


def unpack_dim_to_scalar(value, value_type: TensorType, dim_axis: int):
    if not isinstance(value_type.dtype, VectorType):
        return value
    from flagmega.ir.ops.tensors.unpack import unpack_physical

    return unpack_physical(
        value,
        value_type.rank,
        value_type.dtype.lanes,
        (dim_axis, ) * len(value_type.dtype.lanes),
    )


def pack_dim_from_scalar(value, dtype: DataType, dim_axis: int):
    if not isinstance(dtype, VectorType):
        return value
    from flagmega.ir.ops.tensors.pack import pack_physical

    return pack_physical(
        value,
        value.ndim,
        dtype.lanes,
        (dim_axis, ) * len(dtype.lanes),
    )


def unpack_split_k_qkv_weight(
    packed,
    *,
    hidden_size: int,
    num_attention_heads: int,
    num_key_value_heads: int,
    head_dim: int,
    context_mesh_size: int,
    head_mesh_size: int,
    block_k: int,
    n_lane: int = 8,
    k_lane: int = 16,
):
    """Reverse the documented physical layout for reference evaluation."""

    q_size = num_attention_heads * head_dim
    kv_size = num_key_value_heads * head_dim
    mesh_size = context_mesh_size * head_mesh_size
    k_per_shard = hidden_size // context_mesh_size
    local_n = (q_size + 2 * kv_size) // head_mesh_size
    k_tiles = k_per_shard // block_k
    logical = packed.reshape(
        mesh_size, k_tiles, local_n // n_lane, block_k // k_lane, n_lane, k_lane)
    logical = logical.permute(0, 1, 2, 4, 3, 5).reshape(
        mesh_size, k_tiles, local_n, block_k)
    logical = logical.permute(0, 2, 1, 3).reshape(
        context_mesh_size, head_mesh_size, local_n, k_per_shard)
    q_local = logical[:, :, : q_size // head_mesh_size, :]
    kv_local = logical[:, :, q_size // head_mesh_size :, :]
    q_weight = q_local.permute(1, 2, 0, 3).reshape(q_size, hidden_size)
    kv_weight = kv_local.permute(1, 2, 0, 3).reshape(2 * kv_size, hidden_size)
    return q_weight, kv_weight[:kv_size], kv_weight[kv_size:]


def ordinary_paged_attention_supported(node, module):
    """Whether the source attention can lower to ordinary split-KV."""
    if not ordinary_paged_attention_domain(node, module):
        return False
    query, state = (logical_type(module.node_map[value].type) for value in node.inputs[:2])
    result = logical_type(node.type)
    if (node.attrs.get("probability_rounding", "normalized") != "normalized"
            or node.attrs.get("compute_profile", "default") != "default"
            or not isinstance(query, TensorType) or not isinstance(result, TensorType)
            or query.shape != result.shape or query.dtype != result.dtype):
        return False
    dtype = query.dtype.elem_type if isinstance(query.dtype, VectorType) else query.dtype
    if dtype not in {DType.BFLOAT16, DType.FLOAT16}:
        return False
    seq_axis, head_axis, dim_axis = (node.attrs["layout"].index(axis) for axis in ("seq", "head", "dim"))
    seq, heads, dim = (query.shape[axis] for axis in (seq_axis, head_axis, dim_axis))
    if (not seq.is_fixed or seq.fixed_value != 1 or not heads.is_fixed or heads.fixed_value < 1
            or not dim.is_fixed):
        return False
    try:
        cache = paged_attention_state_config_from_type(state)
    except IRSchemaError:
        return False
    if cache.is_ragged:
        return False
    lanes = query.dtype.lane_count if isinstance(query.dtype, VectorType) else 1
    return heads.fixed_value % cache.num_kv_heads == 0 and dim.fixed_value * lanes == cache.head_dim


def ordinary_paged_attention_domain(node, module):
    """Whether the node can run split-KV as an ordinary one-owner program."""
    return (effective_execution_mesh(module, node) in (None, ExecutionMesh.fixed((1,)))
            and node.metadata.get("kernel_program_kind", module.metadata.get("kernel_program_kind"))
            in (None, "ordinary"))
