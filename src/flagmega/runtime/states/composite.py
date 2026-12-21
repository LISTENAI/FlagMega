# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Composite decode state and its physical tensor bindings."""

from __future__ import annotations

from dataclasses import dataclass

from flagmega.errors import ArtifactError, IRSchemaError
from flagmega.ir import DistributedType
from flagmega.ir.schemas.states.dsa_indexer import DsaIndexerStateConfig, dsa_indexer_state_config_from_type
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
    return state.tensor_fields()


def _dsa_state_config_from_entry(ir_module, value_id) -> DsaIndexerStateConfig:
    if value_id is None:
        raise ArtifactError("DSA state config requires an entry reference value.")
    metadata = ir_module.metadata
    try:
        return dsa_indexer_state_config_from_type(
            ir_module.node_map[value_id].type,
            layer_ids=metadata.get("dsa_full_indexer_layers"),
            output_width=metadata.get("dsa_index_output_width"),
        )
    except IRSchemaError as error:
        raise ArtifactError(f"Malformed DSA state entry ABI. {error}") from error


def _paged_state_values(state: PagedAttentionState) -> dict[str, object]:
    return state.tensor_fields()
