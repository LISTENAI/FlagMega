# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Select a backend-independent entry interface by its structural TIR ABI."""

from __future__ import annotations

from flagmega.errors import ArtifactError
from flagmega.ir import DType, RefType, TensorType, TupleType, logical_type, tensor_type
from flagmega.ir.schemas.states.gdn import GDN_UPDATES_REF, is_ragged_gdn_type
from flagmega.ir.schemas.states.paged_attention import is_ragged_paged_type
from flagmega.ir.schemas.states.speculative_verify import GDN_TRACE_LAYOUT, split_verify_trace
from flagmega.runtime.entries.composite_entry import CompositeModelEntry, _is_composite_model_entry
from flagmega.runtime.entries.paged_entries import (
    PagedAttentionLayerEntry,
    PagedAttentionModelEntry,
    PagedAttentionPrefillEntry,
)
from flagmega.runtime.entries.tensor_abi import _named_tensor_outputs, _output_by_dtype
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
    tokens = int(ir_module.metadata.get("tokens_per_call") or 1)
    slots = int(ir_module.metadata.get("rollback_slots", tokens - 1))
    rows = 1 if tokens > 1 and not slots else tokens
    if slots:
        if (len(params) <= slots + 1 or getattr(params[-1], "name", None) != GDN_UPDATES_REF
                or any(value != params[1] for value in params[-slots - 1:-1])):
            return False
        params = params[:-slots - 1]
    kept = ir_module.metadata.get("prefill_kept_rows")
    if kept:
        rows_type, padding = (logical_type(value) for value in params[-2:])
        if (slots or rows_type != tensor_type(DType.INT32, (kept,)) or not isinstance(padding, TensorType)
                or padding.dtype != DType.FLOAT32 or padding.rank != 2 or padding.shape[0].fixed_value != tokens):
            return False
        params = params[:-2]
    ple_end = len(params) - embedding
    table_count, extra = divmod(ple_end - 4, 2)
    history_end = 5 + table_count
    aux_count = 2 if "dflash_tap_layers" in ir_module.metadata else 0
    if table_count < 0 or not (table_count or embedding) or extra:
        return False
    if tokens > 1:
        extra_outputs = len(outputs) - history_end - slots - (table_count if slots else 0) - 1
        if extra_outputs not in (0, 1):
            return False
        outputs = outputs[:history_end]
    elif len(outputs) != history_end + aux_count:
        return False
    gdn, paged, index = params[1:4]
    plain_gdn = split_verify_trace(gdn, GDN_TRACE_LAYOUT)[0] if isinstance(gdn, RefType) else gdn
    logits = logical_type(outputs[0])
    token = tensor_type(DType.INT32, (tokens,))
    ids = logical_type(params[0])
    host_staging_prefill = (
        tokens == 1 and aux_count == 2 and isinstance(ids, TensorType) and ids.dtype == DType.INT32
        and ids.rank == 1 and ids.shape[0].minimum is not None and ids.shape[0].minimum >= 2
        and not ids.shape[0].is_fixed
    )
    return (
        (ids == token or host_staging_prefill) and logical_type(outputs[1]) == tensor_type(DType.INT32, (rows,))
        and isinstance(logits, TensorType) and logits.rank == 2
        and logits.shape[0].is_fixed and logits.shape[0].fixed_value == rows
        and isinstance(plain_gdn, RefType)
        and {name for name, field in plain_gdn.fields if isinstance(field, TensorType)} == {"convolution", "recurrent"}
        and len(plain_gdn.fields) == 2
        and all(isinstance(cache, RefType) and cache.name == "paged_attention_kv_cache" for cache in (paged, index))
        and outputs[2:5] == params[1:4]
        and all(isinstance(logical_type(value), TensorType) for value in (*params[4:], *outputs[5:]))
        and tuple(map(logical_type, params[5:ple_end:2])) == tuple(map(logical_type, outputs[5:history_end]))
    )


def _paged_attention_interface(tensor_outputs, tokens):
    if tokens > 1:
        # The prefill ABI is structural too: last-token row logits only.
        try:
            _, logits_type = _output_by_dtype(tensor_outputs, DType.FLOAT32)
        except ArtifactError:
            return None
        if len(tensor_outputs) == 1 and logits_type.rank == 2 and logits_type.shape[0].is_fixed \
                and logits_type.shape[0].fixed_value == 1:
            return PagedAttentionPrefillEntry
        return None
    return (
        PagedAttentionModelEntry
        if len(tensor_outputs) == 2
        else PagedAttentionLayerEntry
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
    tokens = 1
    if reference_types:
        tensors = tuple(ir_module.node_map[value] for value in function.parameters
                        if not isinstance(ir_module.node_map[value].type, RefType))
        # State field names alone do not establish the convenience ABI. These
        # wrappers accept int32 token vectors, not arbitrary tensors. The
        # paged-attention entries carry several (input_ids, positions,
        # logits_indices); a multi-token chunk is the prefill adapter's logits
        # entry. Other entries expose the kernel through the raw ABI.
        token_types = tuple(logical_type(node.type) for node in tensors)
        if not token_types or any(
            not isinstance(token_type, TensorType)
            or token_type.dtype != DType.INT32
            or len(token_type.shape) != 1
            or not all(axis.is_fixed for axis in token_type.shape)
            or token_type.shape[0].fixed_value < 1
            for token_type in token_types
        ):
            return None
        tokens = token_types[0].shape[0].fixed_value
        scalar_token = tokens == 1
        if len(reference_types) == 1 and is_ragged_paged_type(reference_types[0]):
            names = tuple(node.attrs.get("name") for node in tensors)
            if not scalar_token or names not in {
                ("input_ids", "positions"), ("input_ids", "positions", "logits_indices"),
            }:
                return None
            fields = dict(reference_types[0].fields)
            if any(fields[key].shape != tensor_type(DType.INT32, (1,)).shape
                   for key in ("seq_lens", "slot_mapping")):
                return None
    reference_fields = (
        frozenset(name for name, _ in reference_types[0].fields)
        if len(reference_types) == 1
        else frozenset()
    )
    if reference_fields != {
        "kv_caches",
        "query_start_loc",
        "seq_lens",
        "slot_mapping",
        "block_table",
    } and tokens != 1:
        return None
    if reference_fields == {"convolution", "recurrent"}:
        return GatedDeltaNetEntry
    if len(reference_types) == 1 and is_ragged_gdn_type(reference_types[0]):
        state_slots = dict(reference_types[0].fields)["state_slots"]
        if state_slots.shape == tensor_type(DType.INT32, (1,)).shape:
            return GatedDeltaNetEntry
    if reference_fields == {
        "kv_caches",
        "query_start_loc",
        "seq_lens",
        "slot_mapping",
        "block_table",
    }:
        tensor_outputs = _named_tensor_outputs(ir_module)
        return _paged_attention_interface(tensor_outputs, tokens)
    if not reference_types and len(_named_tensor_outputs(ir_module)) == 1:
        parameter_types = tuple(
            logical_type(ir_module.node_map[value].type)
            for value in function.parameters
        )
        if all(isinstance(value, TensorType) for value in parameter_types):
            return SingleTensorEntry
    return None
