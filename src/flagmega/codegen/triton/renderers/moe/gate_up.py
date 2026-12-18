# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gate/up projection and SwiGLU over an owner's intermediate features."""

from flagmega.codegen.triton.layout.physical_access import emit_local_scalar_offset
from flagmega.codegen.triton.renderers.moe.pipeline import pipeline_context
from flagmega.codegen.triton.renderers.moe.sparse_common import last_axis_offset, stage_context
from flagmega.dialects.ftt.ops.sparse_experts import DispatchedExpertsGateUp
from flagmega.ir.ops.nn.moe.sparse_experts_gate_up import SparseExpertsGateUp


def sparse_experts_gate_up_call(raw):
    fused = raw["semantic_op"] == DispatchedExpertsGateUp.op_name
    definition = DispatchedExpertsGateUp if fused else SparseExpertsGateUp
    context, operands, result = stage_context(raw, definition, "gate_weight")
    weight_n = "_fm_n" if context["weight_encoding"] else "_fm_n[:, None]"
    weight_k = "0" if context["weight_encoding"] else "_fm_k[None, :]"
    name = "q" if fused else "dispatched"
    call = {
        **context,
        **pipeline_context(raw, context, operands, ("gate", "up")),
        "input_pointer": context["pointers"][name],
        "q_offset":
        last_axis_offset(operands[name]["abi"], ("_fm_token",) if fused else ("_fm_token", "_fm_route"), "_fm_k"),
        "gate_offset":
        emit_local_scalar_offset(operands["gate_weight"]["abi"], ("_fm_expert", weight_n, weight_k)),
        "up_offset":
        emit_local_scalar_offset(operands["up_weight"]["abi"], ("_fm_expert", weight_n, weight_k)),
        "result_offset":
        last_axis_offset(result["abi"], ("_fm_token", "_fm_route"), "_fm_n"),
    }
    if raw.get("variant") == "cooperative_wgmma":
        from flagmega.codegen.triton.renderers.moe.cooperative_gate_up import cooperative_gate_up_context
        return cooperative_gate_up_context(raw, call, operands, result)
    if raw.get("variant") == "complete_k_wgmma":
        from flagmega.codegen.triton.renderers.moe.complete_k_gate_up import complete_k_gate_up_context
        return complete_k_gate_up_context(raw, call, operands, result)
    return call
