# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Mapping

from flagmega.codegen.triton.layout.physical_access import emit_local_scalar_offset
from flagmega.codegen.triton.renderers.common import _buffer, _pointer, _static_shape
from flagmega.errors import CodegenError
from flagmega.ir.formats.quantized import BLOCK_BYTES as GGUF_BLOCK_BYTES
from flagmega.ir.formats.quantized import BLOCK_ELEMENTS as GGUF_BLOCK_ELEMENTS


def _quantized_moe_decode_call(raw) -> dict[str, object]:
    formals = {str(item.get("formal")) for item in raw.get("inputs", ()) if isinstance(item, Mapping)}
    if "expert_bank" in formals:
        return _quantized_moe_packed_decode_call(raw)
    value = _buffer(raw, "inputs", "value")
    router = _buffer(raw, "inputs", "router_weight")
    gate = _buffer(raw, "inputs", "gate_weight")
    up = _buffer(raw, "inputs", "up_weight")
    down = _buffer(raw, "inputs", "down_weight")
    result = _buffer(raw, "outputs", "result")
    attrs = raw.get("semantic_attrs", {})
    gate_encoding = attrs.get("gate_weight_encoding")
    up_encoding = attrs.get("up_weight_encoding")
    down_encoding = attrs.get("down_weight_encoding")
    if gate_encoding != up_encoding:
        raise CodegenError("TIR QuantizedMoeDecode requires matching gate/up encodings.")
    if gate_encoding not in GGUF_BLOCK_BYTES or down_encoding not in GGUF_BLOCK_BYTES:
        raise CodegenError(
            f"Unsupported native GGUF MoE encodings {gate_encoding!r}/{down_encoding!r}."
        )
    value_shape = _static_shape(value["abi"], "logical_shape")
    result_local = _static_shape(result["abi"], "local_capacity_shape")
    if len(value_shape) != 2 or value_shape[0] < 1 or len(result_local) != 2:
        raise CodegenError("TIR QuantizedMoeDecode requires rank-two token rows.")
    # several rows (a prefill chunk) run the decode body once per row; rows must be contiguous hidden vectors
    if value_shape[0] != 1 and not all(_moe_contiguous_strides(b["abi"]) for b in (value, result)):
        raise CodegenError("TIR QuantizedMoeDecode multi-row calls need row-contiguous activations and results.")
    if value["abi"]["scalar_dtype"] != "bfloat16" or int(value["abi"].get("scalar_lane_count", 1)) != 1:
        raise CodegenError("TIR QuantizedMoeDecode requires scalar BF16 activations.")
    router_shape = _static_shape(router["abi"], "logical_shape")
    gate_shape = _static_shape(gate["abi"], "logical_shape")
    up_shape = _static_shape(up["abi"], "logical_shape")
    down_shape = _static_shape(down["abi"], "logical_shape")
    if any(len(shape) != 3 for shape in (gate_shape, up_shape, down_shape)) or len(router_shape) != 2:
        raise CodegenError("TIR QuantizedMoeDecode requires rank-two routing and rank-three expert banks.")
    hidden = value_shape[1]
    experts, intermediate, gate_row_bytes = gate_shape
    down_rows, down_columns, down_row_bytes = down_shape
    top_k = int(attrs["top_k"])
    if (
        router_shape != (experts, hidden)
        or up_shape != gate_shape
        or down_rows != experts
        or down_columns != hidden
        or intermediate <= 0
        or top_k <= 0
        or top_k > experts
    ):
        raise CodegenError("TIR QuantizedMoeDecode expert banks disagree with the decode-1 ABI.")
    elements = GGUF_BLOCK_ELEMENTS[gate_encoding]
    bytes_per_block = GGUF_BLOCK_BYTES[gate_encoding]
    if hidden % elements or gate_row_bytes != hidden // elements * bytes_per_block:
        raise CodegenError("TIR QuantizedMoeDecode gate/up rows must be whole packed blocks.")
    down_elements = GGUF_BLOCK_ELEMENTS[down_encoding]
    down_bytes_per_block = GGUF_BLOCK_BYTES[down_encoding]
    if intermediate % down_elements or down_row_bytes != intermediate // down_elements * down_bytes_per_block:
        raise CodegenError("TIR QuantizedMoeDecode down rows must be whole packed blocks.")
    if any(not _moe_contiguous_strides(binding["abi"]) for binding in (gate, up, down, router)):
        raise CodegenError("TIR QuantizedMoeDecode expert banks must be row-contiguous.")
    if experts % 4 or hidden % 4 or intermediate % 4:
        raise CodegenError(
            "TIR QuantizedMoeDecode requires experts/hidden/intermediate divisible by 4 "
            "for the cpu-worker multi-row kernel."
        )
    context = {
        "value": _pointer(value),
        "router_weight": _pointer(router),
        "gate_weight": _pointer(gate),
        "up_weight": _pointer(up),
        "down_weight": _pointer(down),
        "result": _pointer(result),
        "experts": experts,
        "intermediate": intermediate,
        "top_k": top_k,
        "hidden": hidden,
        "rows": value_shape[0],
        "gate_row_bytes": gate_row_bytes,
        "down_row_bytes": down_row_bytes,
        "router_groups": experts // 4,
        "gateup_groups": top_k * intermediate // 4,
        "hidden_groups": hidden // 4,
        "destination_offset": emit_local_scalar_offset(result["abi"], ("0", "0")),
        "weight_encoding": gate_encoding,
        "down_weight_encoding": down_encoding,
        "shared": False,
        "packed": False,
    }
    if "shared_gate_weight" in formals:
        context.update(_moe_shared_expert_context(raw, attrs, hidden))
    return context


def _quantized_moe_packed_decode_call(raw) -> dict[str, object]:
    """QuantizedMoePackedSharedDecode: one [experts, expert_bytes] packed bank."""
    from flagmega.ir.ops.nn.moe.quantized_moe_decode import packed_expert_layout

    value = _buffer(raw, "inputs", "value")
    router = _buffer(raw, "inputs", "router_weight")
    bank = _buffer(raw, "inputs", "expert_bank")
    result = _buffer(raw, "outputs", "result")
    attrs = raw.get("semantic_attrs", {})
    gate_encoding = attrs.get("gate_weight_encoding")
    down_encoding = attrs.get("down_weight_encoding")
    if gate_encoding != attrs.get("up_weight_encoding"):
        raise CodegenError("TIR QuantizedMoePackedSharedDecode requires matching gate/up encodings.")
    if gate_encoding not in GGUF_BLOCK_BYTES or down_encoding not in GGUF_BLOCK_BYTES:
        raise CodegenError(f"Unsupported native GGUF MoE encodings {gate_encoding!r}/{down_encoding!r}.")
    value_shape = _static_shape(value["abi"], "logical_shape")
    result_local = _static_shape(result["abi"], "local_capacity_shape")
    if len(value_shape) != 2 or value_shape[0] < 1 or len(result_local) != 2:
        raise CodegenError("TIR QuantizedMoePackedSharedDecode requires rank-two token rows.")
    # several rows (a prefill chunk) run the decode body once per row; rows must be contiguous hidden vectors
    if value_shape[0] != 1 and not all(_moe_contiguous_strides(b["abi"]) for b in (value, result)):
        raise CodegenError("TIR QuantizedMoePackedSharedDecode multi-row calls need row-contiguous "
                           "activations and results.")
    if value["abi"]["scalar_dtype"] != "bfloat16" or int(value["abi"].get("scalar_lane_count", 1)) != 1:
        raise CodegenError("TIR QuantizedMoePackedSharedDecode requires scalar BF16 activations.")
    hidden = value_shape[1]
    intermediate = int(attrs["intermediate_size"])
    top_k = int(attrs["top_k"])
    router_shape = _static_shape(router["abi"], "logical_shape")
    if len(router_shape) != 2 or router_shape[1] != hidden:
        raise CodegenError("TIR QuantizedMoePackedSharedDecode router must be [experts, hidden].")
    experts = router_shape[0]
    if hidden % GGUF_BLOCK_ELEMENTS[gate_encoding] or intermediate % GGUF_BLOCK_ELEMENTS[down_encoding]:
        raise CodegenError("TIR QuantizedMoePackedSharedDecode expert rows must be whole packed blocks.")
    gate_row_bytes, down_row_bytes, down_offset, expert_bytes = packed_expert_layout(
        hidden, intermediate, gate_encoding, down_encoding)
    if _static_shape(bank["abi"], "logical_shape") != (experts, expert_bytes):
        raise CodegenError(
            f"TIR QuantizedMoePackedSharedDecode expert bank must be [{experts}, {expert_bytes}] bytes.")
    if any(not _moe_contiguous_strides(binding["abi"]) for binding in (bank, router)):
        raise CodegenError("TIR QuantizedMoePackedSharedDecode expert bank must be row-contiguous.")
    if not 0 < top_k <= experts or experts % 4 or hidden % 4 or intermediate % 4:
        raise CodegenError(
            "TIR QuantizedMoePackedSharedDecode requires 0 < top_k <= experts and experts/hidden/intermediate "
            "divisible by 4 for the cpu-worker multi-row kernel."
        )
    context = {
        "value": _pointer(value),
        "router_weight": _pointer(router),
        "expert_bank": _pointer(bank),
        "result": _pointer(result),
        "experts": experts,
        "intermediate": intermediate,
        "top_k": top_k,
        "hidden": hidden,
        "rows": value_shape[0],
        "gate_row_bytes": gate_row_bytes,
        "down_row_bytes": down_row_bytes,
        "down_offset": down_offset,
        "expert_bytes": expert_bytes,
        "router_groups": experts // 4,
        "gateup_groups": top_k * intermediate // 4,
        "hidden_groups": hidden // 4,
        "destination_offset": emit_local_scalar_offset(result["abi"], ("0", "0")),
        "weight_encoding": gate_encoding,
        "down_weight_encoding": down_encoding,
        "shared": False,
        "packed": True,
    }
    context.update(_moe_shared_expert_context(raw, attrs, hidden))
    return context


def _moe_shared_expert_context(raw, attrs, hidden: int) -> dict[str, object]:
    """The shared expert rides the routed kernel's phases as one extra slot."""
    shared_gate = _buffer(raw, "inputs", "shared_gate_weight")
    shared_up = _buffer(raw, "inputs", "shared_up_weight")
    shared_down = _buffer(raw, "inputs", "shared_down_weight")
    gate_row = _buffer(raw, "inputs", "shared_gate_row")
    gate_encoding = attrs.get("shared_gate_weight_encoding")
    up_encoding = attrs.get("shared_up_weight_encoding")
    down_encoding = attrs.get("shared_down_weight_encoding")
    if gate_encoding != up_encoding:
        raise CodegenError("TIR QuantizedMoeSharedDecode requires matching shared gate/up encodings.")
    if gate_encoding not in GGUF_BLOCK_BYTES or down_encoding not in GGUF_BLOCK_BYTES:
        raise CodegenError(
            f"Unsupported native GGUF shared expert encodings {gate_encoding!r}/{down_encoding!r}."
        )
    gate_shape = _static_shape(shared_gate["abi"], "logical_shape")
    down_shape = _static_shape(shared_down["abi"], "logical_shape")
    row_shape = _static_shape(gate_row["abi"], "logical_shape")
    if (len(gate_shape) != 2 or len(down_shape) != 2
            or _static_shape(shared_up["abi"], "logical_shape") != gate_shape or row_shape != (1, hidden)):
        raise CodegenError("TIR QuantizedMoeSharedDecode shared expert weights disagree with the decode-1 ABI.")
    if gate_row["abi"]["scalar_dtype"] != "bfloat16" or int(gate_row["abi"].get("scalar_lane_count", 1)) != 1:
        raise CodegenError("TIR QuantizedMoeSharedDecode requires a scalar BF16 shared gate row.")
    shared_intermediate, shared_gate_row_bytes = gate_shape
    down_rows, shared_down_row_bytes = down_shape
    if shared_gate_row_bytes != hidden // GGUF_BLOCK_ELEMENTS[gate_encoding] * GGUF_BLOCK_BYTES[gate_encoding] \
            or hidden % GGUF_BLOCK_ELEMENTS[gate_encoding]:
        raise CodegenError("TIR QuantizedMoeSharedDecode shared gate/up rows must be whole packed blocks.")
    down_elements = GGUF_BLOCK_ELEMENTS[down_encoding]
    if (down_rows != hidden or shared_intermediate % down_elements
            or shared_down_row_bytes != shared_intermediate // down_elements * GGUF_BLOCK_BYTES[down_encoding]):
        raise CodegenError("TIR QuantizedMoeSharedDecode shared down rows must be whole packed blocks.")
    if any(not _moe_contiguous_strides(binding["abi"]) for binding in (shared_gate, shared_up, shared_down, gate_row)):
        raise CodegenError("TIR QuantizedMoeSharedDecode shared expert weights must be row-contiguous.")
    if shared_intermediate % 4:
        raise CodegenError(
            "TIR QuantizedMoeSharedDecode requires the shared intermediate size divisible by 4 "
            "for the cpu-worker multi-row kernel."
        )
    return {
        "shared": True,
        "shared_gate_weight": _pointer(shared_gate),
        "shared_up_weight": _pointer(shared_up),
        "shared_down_weight": _pointer(shared_down),
        "shared_gate_row": _pointer(gate_row),
        "shared_intermediate": shared_intermediate,
        "shared_gate_row_bytes": shared_gate_row_bytes,
        "shared_down_row_bytes": shared_down_row_bytes,
        "shared_gateup_groups": shared_intermediate // 4,
        "shared_weight_encoding": gate_encoding,
        "shared_down_weight_encoding": down_encoding,
    }


def _moe_contiguous_strides(abi: Mapping[str, object]) -> bool:
    shape = abi.get("logical_shape", ())
    strides = abi.get("scalar_storage_strides", ())
    if (not isinstance(shape, tuple) or not isinstance(strides, tuple)
            or len(shape) != len(strides) or not shape):
        return False
    expected = 1
    for extent, stride in zip(reversed(shape), reversed(strides), strict=True):
        if stride != expected:
            return False
        expected *= int(extent)
    return True