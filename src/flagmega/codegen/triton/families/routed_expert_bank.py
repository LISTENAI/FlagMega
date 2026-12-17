# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Packed routed-expert geometry derived from tensor extents and formats."""

from dataclasses import dataclass

from flagmega.codegen.triton.formats import require_block_format_trait
from flagmega.ir.bufferization.memory_pool import NVFP4ExpertLayout


@dataclass(frozen=True)
class RoutedExpertBankFamily:
    num_layers: int
    num_experts: int
    top_k: int
    hidden_dim: int
    intermediate_dim: int
    gate_weight_encoding: str
    up_weight_encoding: str
    down_weight_encoding: str

    @property
    def expert_bytes(self):
        if self.gate_weight_encoding == self.up_weight_encoding == self.down_weight_encoding == "NVFP4":
            return self._nvfp4.expert_bytes
        gate = require_block_format_trait(self.gate_weight_encoding)
        up = require_block_format_trait(self.up_weight_encoding)
        down = require_block_format_trait(self.down_weight_encoding)
        return (gate.stage_bytes(self.intermediate_dim, self.hidden_dim)
                + up.stage_bytes(self.intermediate_dim, self.hidden_dim)
                + down.stage_bytes(self.hidden_dim, self.intermediate_dim))

    @property
    def _nvfp4(self):
        return NVFP4ExpertLayout(self.num_layers, self.num_experts, self.top_k,
                                 self.hidden_dim, self.intermediate_dim, 0)

    @property
    def stage_bytes(self):
        if self.gate_weight_encoding == self.up_weight_encoding == self.down_weight_encoding == "NVFP4":
            return self.top_k * self._nvfp4.slot_bytes
        return self.top_k * ((self.expert_bytes + 127) // 128 * 128)


def routed_expert_bank_family(*, num_layers, num_experts, top_k, hidden_dim, intermediate_dim,
                              gate_weight_encoding, up_weight_encoding, down_weight_encoding):
    if min(num_layers, num_experts, top_k, hidden_dim, intermediate_dim) <= 0 or top_k > num_experts:
        raise ValueError("Invalid routed expert geometry")
    return RoutedExpertBankFamily(num_layers, num_experts, top_k, hidden_dim, intermediate_dim,
                                  gate_weight_encoding, up_weight_encoding, down_weight_encoding)
