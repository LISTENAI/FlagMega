# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Block log-decay scan on local heads, with per-buffer storage mapping."""

from flagmega.codegen.triton.layout.physical_access import emit_active_extent, emit_local_scalar_offset
from flagmega.codegen.triton.renderers.tensor.tensor_transform import _tensor_type
from flagmega.errors import CodegenError
from flagmega.ir import Node
from flagmega.ir.ops.nn.recurrent.delta_rule_log_prefix import DeltaRuleLogPrefix


def delta_rule_log_prefix_call(raw):
    from flagmega.codegen.triton.renderers.common import _buffer, _pointer
    from flagmega.codegen.triton.renderers.distributed.boxing import _canonical_writer_active

    alpha = _buffer(raw, "inputs", "alpha")
    result = _buffer(raw, "outputs", "result")
    attrs = DeltaRuleLogPrefix.normalize_attrs(raw["semantic_attrs"])
    source = Node("alpha", "builtin.var", (), _tensor_type(alpha["abi"]))
    if DeltaRuleLogPrefix.infer_type((source, ), attrs) != _tensor_type(result["abi"]):
        raise CodegenError("DeltaRuleLogPrefix result ABI disagrees with its block/head contract.")
    shape = alpha["abi"]["local_capacity_shape"]
    output_shape = result["abi"]["local_capacity_shape"]
    if any(not isinstance(value, int) for value in (*shape, *output_shape)):
        raise CodegenError("DeltaRuleLogPrefix grouped implementation requires static local extents.")
    return {
        "alpha": _pointer(alpha),
        "result": _pointer(result),
        "active_tokens": emit_active_extent(alpha["abi"], 0),
        "active_blocks": emit_active_extent(result["abi"], 0),
        "tokens": shape[0],
        "heads": shape[1],
        "blocks": output_shape[0],
        "block_size": attrs["block_size"],
        "scan_group_size": attrs["scan_group_size"],
        "scan_levels": attrs["scan_group_size"].bit_length() - 1,
        "epsilon": repr(attrs["epsilon"]),
        "fast_log2": attrs["log2_mode"] == "fast",
        "alpha_offset": emit_local_scalar_offset(alpha["abi"], ("_fm_token", "_fm_head")),
        "result_offset": emit_local_scalar_offset(result["abi"], ("_fm_block", "_fm_head", "_fm_row")),
        "writer_active": _canonical_writer_active(result["abi"]),
    }
