# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Sparse experts call rendering for bufferized Triton."""

from __future__ import annotations

from flagmega.codegen.triton.renderers.moe.down import sparse_experts_down_call
from flagmega.codegen.triton.renderers.moe.fp32_router_logits import fp32_router_logits_call
from flagmega.codegen.triton.renderers.moe.gate_up import sparse_experts_gate_up_call
from flagmega.codegen.triton.renderers.moe.routed_bank_down import routed_bank_down_call
from flagmega.codegen.triton.renderers.moe.routed_bank_gate_up import routed_bank_gate_up_call
from flagmega.codegen.triton.renderers.moe.routes import sparse_experts_routes_call
from flagmega.codegen.triton.renderers.moe.routing import routing_call

__all__ = [
    "fp32_router_logits_call",
    "routed_bank_down_call",
    "routed_bank_gate_up_call",
    "routing_call",
    "sparse_experts_down_call",
    "sparse_experts_gate_up_call",
    "sparse_experts_routes_call",
]
