# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Composite decode state and its physical tensor bindings."""

from __future__ import annotations

from dataclasses import dataclass

from flagmega.errors import ArtifactError
from flagmega.ir import DistributedType, RefType, TensorType
from flagmega.ir.schemas.states.dsa_indexer import DsaIndexerStateConfig
from flagmega.runtime.states.dsa_indexer import DsaIndexerState
from flagmega.runtime.states.kda import KdaState
from flagmega.runtime.states.paged_attention import PagedAttentionState


@dataclass
class CompositeModelState:
    """Persistent state composed from first-class KDA and paged-cache objects."""

    kda: KdaState
    paged: PagedAttentionState
    next_kda: KdaState
    dsa: DsaIndexerState | None = None

    @property
    def tensor_states(self) -> dict[object, tuple[object, object]]:
        """Compatibility view; new callers should use ``state.kda``."""
        return {
            layer_id: (self.kda.convolution_layer(layer_id), self.kda.recurrent_layer(layer_id))
            for layer_id in self.kda.config.layer_ids
        }

    @property
    def next_tensor_states(self) -> dict[object, tuple[object, object]]:
        """Compatibility view; new callers should use ``state.next_kda``."""
        return {
            layer_id: (
                self.next_kda.convolution_layer(layer_id),
                self.next_kda.recurrent_layer(layer_id),
            )
            for layer_id in self.next_kda.config.layer_ids
        }


def _materialized_state_type(kind):
    if isinstance(kind, DistributedType):
        from flagmega.ir.types.distributed_inference import all_broadcast
        if kind.partial is not None or kind.exclusive is not None:
            raise ArtifactError("Composite persistent tensor state must be materialized and non-exclusive.")
        if all_broadcast(kind):
            return kind.tensor
    return kind


def _dsa_state_values(state: DsaIndexerState) -> dict[str, object]:
    return {
        "packed_states": state.packed_states,
        "seq_lens": state.seq_lens,
    }


def _dsa_state_config_from_entry(ir_module, value_id) -> DsaIndexerStateConfig:
    if value_id is None:
        raise ArtifactError("DSA state config requires an entry reference value.")
    value_type = ir_module.node_map[value_id].type
    if not isinstance(value_type, RefType) or value_type.name != "dsa_indexer_state":
        raise ArtifactError("Entry DSA state must use the dsa_indexer_state reference type.")
    fields = dict(value_type.fields)
    packed = fields.get("packed_states")
    seq_lens = fields.get("seq_lens")
    if not isinstance(packed, TensorType) or not isinstance(seq_lens, TensorType):
        raise ArtifactError("DSA state reference fields are malformed.")
    shape = tuple(d.fixed_value for d in packed.shape)
    if len(shape) != 3 or shape[2] < 3 or shape[2] % 2 == 0 or tuple(d.fixed_value for d in seq_lens.shape) != (1,):
        raise ArtifactError("DSA state reference has an invalid physical shape.")
    metadata = ir_module.metadata
    layer_ids = tuple(metadata.get("dsa_full_indexer_layers", ()))
    if len(layer_ids) != shape[0]:
        raise ArtifactError("DSA state layer metadata disagrees with the reference shape.")
    output_width = int(metadata.get("dsa_index_output_width", 0))
    if output_width <= 0:
        raise ArtifactError("DSA state metadata has no positive output width.")
    return DsaIndexerStateConfig(layer_ids, shape[1], (shape[2] - 1) // 2, output_width)


def _paged_state_values(state: PagedAttentionState) -> dict[str, object]:
    return {
        "kv_caches": state.kv_caches,
        "query_start_loc": state.query_start_loc,
        "seq_lens": state.seq_lens,
        "slot_mapping": state.slot_mapping,
        "block_table": state.block_table,
    }
