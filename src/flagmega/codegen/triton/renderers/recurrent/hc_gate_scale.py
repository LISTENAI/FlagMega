# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from math import prod

from flagmega.codegen.triton.layout.physical_access import (
    emit_local_scalar_offset,
    emit_triton_scalar_type,
)
from flagmega.codegen.triton.renderers.common import _buffer, _pointer, _static_shape
from flagmega.codegen.triton.renderers.distributed.boxing import _distributed_unique_writer_active
from flagmega.errors import CodegenError


def _hc_gate_scale_call(raw) -> dict[str, object]:
    inject = _buffer(raw, "inputs", "inject")
    value = _buffer(raw, "inputs", "value")
    result = _buffer(raw, "outputs", "result")
    result_abi = result["abi"]
    local_shape = _static_shape(result_abi, "local_capacity_shape")
    if len(local_shape) != 3:
        raise CodegenError("TIR hc_gate_scale requires a rank-three local output.")
    streams = local_shape[1]
    elements = local_shape[2]
    inject_abi = inject["abi"]
    value_abi = value["abi"]
    inject_shape = _static_shape(inject_abi, "local_capacity_shape")
    value_shape = _static_shape(value_abi, "local_capacity_shape")
    if len(inject_shape) != 2 or len(value_shape) != 2:
        raise CodegenError("TIR hc_gate_scale requires rank-two operands.")
    induction = "hc_gate_scale_offsets"
    token_index = f"({induction} // {streams * elements})"
    stream_index = f"(({induction} // {elements}) % {streams})"
    element_index = f"({induction} % {elements})"
    logical_shape = _static_shape(result_abi, "logical_shape")
    logical_total = prod(logical_shape) if len(logical_shape) == 3 else None
    if logical_total is None:
        raise CodegenError("TIR hc_gate_scale requires a static logical output shape.")
    attrs = raw.get("semantic_attrs", {})
    multiplier = float(attrs.get("gate_multiplier", 2.0))
    tile = int((raw.get("parameters") or {}).get("block_size", 1024))
    return {
        "inject": _pointer(inject),
        "value": _pointer(value),
        "result": _pointer(result),
        "active": f"{induction} < {logical_total}",
        "tile": tile,
        "gate_dtype": emit_triton_scalar_type(str(inject_abi["scalar_dtype"])),
        "result_dtype": emit_triton_scalar_type(str(result_abi["scalar_dtype"])),
        "inject_offset": emit_local_scalar_offset(
            inject_abi, (token_index, stream_index)),
        "value_offset": emit_local_scalar_offset(
            value_abi, (token_index, element_index)),
        "result_offset": emit_local_scalar_offset(
            result_abi, (token_index, stream_index, element_index)),
        "gate_multiplier": repr(multiplier),
        "local_capacity": int(prod(local_shape)),
        "writer_active": _distributed_unique_writer_active(result_abi),
    }