# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Derive recurrent and cache configurations from typed entry signatures."""

from __future__ import annotations

from math import prod

from flagmega.errors import ArtifactError
from flagmega.ir import RefType, TensorType, VectorType
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig, gdn_state_config_from_type, is_ragged_gdn_type
from flagmega.ir.schemas.states.paged_attention import (
    PagedAttentionStateConfig,
    is_ragged_paged_type,
    paged_attention_state_config_from_type,
)
from flagmega.runtime.entries.tensor_abi import _fixed_shape, _single_tensor_output


def _gdn_state_config_from_entry(ir_module) -> GatedDeltaNetStateConfig:
    function = ir_module.function_map[ir_module.entry]
    state_types = [
        ir_module.node_map[value].type
        for value in function.parameters
        if isinstance(ir_module.node_map[value].type, RefType)
    ]
    if len(state_types) != 1:
        raise ArtifactError(
            "GDN runtime requires exactly one RefType entry parameter."
        )
    state_type = state_types[0]
    if is_ragged_gdn_type(state_type):
        return gdn_state_config_from_type(state_type)
    fields = dict(state_type.fields)
    try:
        convolution = fields["convolution"]
        recurrent = fields["recurrent"]
    except KeyError as error:
        raise ArtifactError(
            "GDN runtime state must contain convolution and recurrent fields."
        ) from error
    if not isinstance(convolution, TensorType) or not isinstance(recurrent, TensorType):
        raise ArtifactError("GDN runtime state fields must be tensors.")
    if not isinstance(convolution.dtype, VectorType) or not isinstance(recurrent.dtype, VectorType):
        raise ArtifactError("GDN runtime state fields must retain vector lanes.")
    conv_shape = _fixed_shape(convolution, "GDN convolution state")
    recurrent_shape = _fixed_shape(recurrent, "GDN recurrent state")
    if len(conv_shape) != 3 or len(recurrent_shape) != 4:
        raise ArtifactError("GDN runtime state has an unsupported rank.")
    convolution_lanes = tuple(int(value) for value in convolution.dtype.lanes)
    recurrent_lanes = tuple(int(value) for value in recurrent.dtype.lanes)
    num_layers, packed_conv_dim, history = conv_shape
    _, num_value_heads, value_head_dim, packed_key_dim = recurrent_shape
    conv_dim = packed_conv_dim * prod(convolution_lanes)
    key_head_dim = packed_key_dim * prod(recurrent_lanes)
    residual = conv_dim - num_value_heads * value_head_dim
    denominator = 2 * key_head_dim
    if residual <= 0 or residual % denominator:
        raise ArtifactError(
            "GDN state dimensions cannot recover an integral key-head count."
        )
    _, output_type = _single_tensor_output(ir_module)
    output_shape = _fixed_shape(output_type, "GDN entry output")
    if len(output_shape) != 2 or output_shape[0] != 1:
        raise ArtifactError("GDN entry output must have shape [1, hidden_size].")
    hidden_size = output_shape[1]
    return GatedDeltaNetStateConfig(
        num_layers=num_layers,
        num_key_heads=residual // denominator,
        num_value_heads=num_value_heads,
        key_head_dim=key_head_dim,
        value_head_dim=value_head_dim,
        conv_kernel_size=history + 1,
        hidden_size=hidden_size,
        convolution_lanes=convolution_lanes,
        recurrent_lanes=recurrent_lanes,
    )


def _paged_state_config_from_entry(ir_module) -> PagedAttentionStateConfig:
    function = ir_module.function_map[ir_module.entry]
    state_types = [
        ir_module.node_map[value].type
        for value in function.parameters
        if isinstance(ir_module.node_map[value].type, RefType)
        and any(name == "kv_caches" for name, _ in ir_module.node_map[value].type.fields)
    ]
    if len(state_types) != 1:
        raise ArtifactError(
            "Paged-attention runtime requires exactly one paged-cache RefType entry parameter."
        )
    if is_ragged_paged_type(state_types[0]):
        return paged_attention_state_config_from_type(state_types[0])
    fields = dict(state_types[0].fields)
    cache = fields.get("kv_caches")
    if not isinstance(cache, TensorType) or not isinstance(cache.dtype, VectorType):
        raise ArtifactError(
            "Paged-attention runtime requires a vectorized kv_caches tensor."
        )
    shape = _fixed_shape(cache, "Paged-attention KV cache")
    if len(shape) != 6 or shape[2] != 2:
        raise ArtifactError("Paged-attention KV cache has an unsupported layout.")
    lanes = prod(cache.dtype.lanes)
    return PagedAttentionStateConfig(
        num_layers=shape[1],
        num_kv_heads=shape[4],
        head_dim=shape[5] * lanes,
        block_size=shape[3],
        num_blocks=shape[0],
        lanes=lanes,
    )
