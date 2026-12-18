# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Select a backend-independent entry interface by its structural TIR ABI."""

from __future__ import annotations

from flagmega.ir import DType, RefType, TensorType, TupleType, logical_type, tensor_type
from flagmega.runtime.entries.composite_entry import CompositeModelEntry, _is_composite_model_entry
from flagmega.runtime.entries.paged_entries import PagedAttentionLayerEntry, PagedAttentionModelEntry
from flagmega.runtime.entries.tensor_abi import _named_tensor_outputs
from flagmega.runtime.entries.tensor_entries import GatedDeltaNetEntry, SingleTensorEntry


def _is_host_staged_decode_entry(ir_module) -> bool:
    function = ir_module.function_map[ir_module.entry]
    bank = ir_module.metadata.get("expert_bank")
    internal = set()
    if bank is not None:
        from flagmega.ir.bufferization.memory_pool import ExpertBank

        internal = ExpertBank.from_data(bank).roots.keys() - {"stage_base"}
    params = tuple(ir_module.node_map[node].type for node in function.parameters if node not in internal)
    outputs = tuple(ir_module.node_map[node].type for node in function.outputs)
    embedding = ir_module.metadata.get("host_token_embedding") is not None
    ple_end = len(params) - embedding
    table_count, extra = divmod(ple_end - 4, 2)
    if table_count < 0 or not (table_count or embedding) or extra or len(outputs) != 5 + table_count:
        return False
    gdn, paged, index = params[1:4]
    logits = logical_type(outputs[0])
    token = tensor_type(DType.INT32, (1,))
    return (
        logical_type(params[0]) == logical_type(outputs[1]) == token
        and isinstance(logits, TensorType) and logits.rank == 2
        and logits.shape[0].is_fixed and logits.shape[0].fixed_value == 1
        and isinstance(gdn, RefType)
        and {name for name, field in gdn.fields if isinstance(field, TensorType)} == {"convolution", "recurrent"}
        and len(gdn.fields) == 2
        and all(isinstance(cache, RefType) and cache.name == "paged_attention_kv_cache" for cache in (paged, index))
        and outputs[2:5] == params[1:4]
        and all(isinstance(logical_type(value), TensorType) for value in (*params[4:], *outputs[5:]))
        and tuple(map(logical_type, params[5:ple_end:2])) == tuple(map(logical_type, outputs[5:]))
    )


def entry_interface(ir_module):
    """Return the backend-independent invocation interface for an entry."""
    if _is_host_staged_decode_entry(ir_module):
        from flagmega.runtime.memory.host_staging import HostStagedDecodeEntry

        return HostStagedDecodeEntry
    if ir_module.metadata.get("expert_bank") is not None:
        return None
    function = ir_module.function_map[ir_module.entry]
    if _is_composite_model_entry(ir_module):
        return CompositeModelEntry
    if any(
        isinstance(ir_module.node_map[value].type, TupleType)
        for value in (*function.parameters, *function.outputs)
    ):
        # Aggregate entries expose flattened buffers through the general ABI.
        # Tensor/state convenience adapters require top-level named tensors;
        # a one-leaf tuple is still an aggregate, not a scalar tensor result.
        return None
    reference_types = tuple(
        ir_module.node_map[value].type
        for value in function.parameters
        if isinstance(ir_module.node_map[value].type, RefType)
    )
    if reference_types:
        tensor_parameters = tuple(
            logical_type(ir_module.node_map[value].type)
            for value in function.parameters
            if not isinstance(ir_module.node_map[value].type, RefType)
        )
        # State field names alone do not establish the convenience ABI. These
        # wrappers accept one int32 token, not arbitrary tensors or prefill
        # batches. Such entries expose the same kernel through the raw ABI.
        if (
            len(tensor_parameters) != 1
            or not isinstance(tensor_parameters[0], TensorType)
            or tensor_parameters[0].dtype != DType.INT32
            or not all(axis.is_fixed for axis in tensor_parameters[0].shape)
            or tuple(axis.fixed_value for axis in tensor_parameters[0].shape) != (1,)
        ):
            return None
    reference_fields = (
        frozenset(name for name, _ in reference_types[0].fields)
        if len(reference_types) == 1
        else frozenset()
    )
    if reference_fields == {"convolution", "recurrent"}:
        return GatedDeltaNetEntry
    if reference_fields == {
        "kv_caches",
        "query_start_loc",
        "seq_lens",
        "slot_mapping",
        "block_table",
    }:
        tensor_outputs = _named_tensor_outputs(ir_module)
        runtime_type = (
            PagedAttentionModelEntry
            if len(tensor_outputs) == 2
            else PagedAttentionLayerEntry
        )
        return runtime_type
    if not reference_types and len(_named_tensor_outputs(ir_module)) == 1:
        parameter_types = tuple(
            logical_type(ir_module.node_map[value].type)
            for value in function.parameters
        )
        if all(isinstance(value, TensorType) for value in parameter_types):
            return SingleTensorEntry
    return None
