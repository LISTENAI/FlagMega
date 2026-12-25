# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SpacemiT K3 packed-weight execution operators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import prod

from flagmega.dialects.hardware.spacemit.k3.ops.pack_panel import PANEL_KINDS, packed_panel_nbytes
from flagmega.errors import IRSchemaError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import SBP, DistributedType, DType, IRType, Node, TupleType, tensor_type
from flagmega.ir.formats.block_scaled import normalize_output_lanes
from flagmega.ir.formats.quantized import BLOCK_BYTES, block_elements
from flagmega.ir.ops.core import (
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    variadic_input_parameter,
)
from flagmega.ir.types import VectorType
from flagmega.ir.types.distributed_inference import placement_of, tensor_of
from flagmega.ir.types.type_pattern import has_rank, is_ref, is_tensor

_DTYPE_BY_NAME = {
    "float32": DType.FLOAT32,
    "bfloat16": DType.BFLOAT16,
    "uint8": DType.UINT8,
}


def _normalize_shape(value: object, rank: tuple[int, ...], label: str) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or len(value) not in rank:
        raise IRSchemaError(f"{label} requires shape with rank in {rank}.")
    dims = tuple(int(d) for d in value)
    if any(d <= 0 for d in dims):
        raise IRSchemaError(f"{label} requires positive static weight dimensions.")
    return dims


def _check_packed_tensor(packed_type: IRType, weight_shape: tuple[int, ...], weight_dtype: DType,
                         panel_kind: str, label: str) -> None:
    packed = tensor_of(packed_type)
    expected = packed_panel_nbytes(weight_shape, weight_dtype, panel_kind)
    if packed.dtype != DType.UINT8 or packed.rank != 1 or packed.shape[0].fixed_value != expected:
        raise IRSchemaError(
            f"{label} expects UINT8[{expected}] for {panel_kind} ({weight_shape}, {weight_dtype.value}), "
            f"got {packed}."
        )


def _broadcast_distributed(result: IRType, types: Sequence[IRType]) -> IRType:
    placement = placement_of(*types)
    if placement is None:
        return result
    tensor = tensor_of(result)
    return DistributedType(tensor, tuple(SBP.broadcast() for _ in tensor.shape), placement)


@op_definition(
    "spacemit_k3.packed_matmul",
    namespace="spacemit_k3",
    functional_name="packed_matmul",
    display_name="SpacemitK3.PackedMatMul",
)
class PackedMatMul(OpDefinition):
    """Matrix multiplication consuming a compile-time packed K3 dense panel."""

    a = input_parameter(is_tensor() & has_rank(2), memory_effect=MemoryEffect.CHIP_READ)
    b = input_parameter(is_tensor() & has_rank(1), memory_effect=MemoryEffect.CHIP_READ)
    transpose_a = attribute_parameter(default=False)
    transpose_b = attribute_parameter(default=True)
    weight_shape = attribute_parameter()
    weight_dtype = attribute_parameter()
    panel_kind = attribute_parameter()
    result_memory_effects = (MemoryEffect.CHIP_WRITE,)
    supports_broadcast_lifting = False
    const_evaluable = False

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        if type(attrs["transpose_a"]) is not bool or attrs["transpose_a"] or attrs["transpose_b"] is not True:
            raise IRSchemaError("PackedMatMul requires transpose_a=False and transpose_b=True.")
        shape = _normalize_shape(attrs["weight_shape"], (2,), "PackedMatMul")
        dtype_name = attrs["weight_dtype"]
        if dtype_name not in ("bfloat16", "float32"):
            raise IRSchemaError(f"PackedMatMul weight_dtype must be bfloat16 or float32, got {dtype_name!r}.")
        kind = attrs["panel_kind"]
        if kind not in ("bf16_ime2", "bf16_ime2_dual_q8", "bf16_outer", "bf16_panel_v2",
                        "f32_panel", "dense_q8", "dense_q8_tail"):
            raise IRSchemaError(f"Unsupported PackedMatMul panel_kind {kind!r}.")
        return {
            "transpose_a": False,
            "transpose_b": True,
            "weight_shape": shape,
            "weight_dtype": dtype_name,
            "panel_kind": kind,
        }

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        a_type, b_type = (node.type for node in inputs)
        a = tensor_of(a_type)
        n, k = attrs["weight_shape"]
        if a.dtype != DType.FLOAT32 or a.shape[1].fixed_value != k:
            raise IRSchemaError(f"PackedMatMul expects FP32 input with K={k}, got {a}.")
        _check_packed_tensor(b_type, (n, k), _DTYPE_BY_NAME[attrs["weight_dtype"]], attrs["panel_kind"], "PackedMatMul")
        result = tensor_type(DType.FLOAT32, (a.shape[0], n))
        return _broadcast_distributed(result, (a_type, b_type))


@op_definition(
    "spacemit_k3.packed_block_scaled_matmul",
    namespace="spacemit_k3",
    functional_name="packed_block_scaled_matmul",
    display_name="SpacemitK3.PackedBlockScaledMatMul",
)
class PackedBlockScaledMatMul(OpDefinition):
    """Block-scaled matmul consuming a compile-time packed K3 Q4_K/Q8_0 panel."""

    value = input_parameter(is_tensor() & has_rank(2), memory_effect=MemoryEffect.CHIP_READ)
    weight = input_parameter(is_tensor() & has_rank(1), memory_effect=MemoryEffect.CHIP_READ)
    weight_encoding = attribute_parameter()
    activation_quantization = attribute_parameter(default="ggml_q8_1")
    weight_shape = attribute_parameter()
    panel_kind = attribute_parameter()
    output_lanes = attribute_parameter(default=())
    result_memory_effects = (MemoryEffect.CHIP_WRITE,)
    supports_broadcast_lifting = False
    const_evaluable = False

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        encoding = attrs["weight_encoding"]
        if encoding not in ("Q4_K", "Q8_0"):
            raise IRSchemaError(f"PackedBlockScaledMatMul supports Q4_K or Q8_0, got {encoding!r}.")
        act_quant = attrs["activation_quantization"]
        if not isinstance(act_quant, str):
            raise IRSchemaError("PackedBlockScaledMatMul activation_quantization must be a string.")
        shape = _normalize_shape(attrs["weight_shape"], (2,), "PackedBlockScaledMatMul")
        kind = attrs["panel_kind"]
        allowed = ("q4_panel_v2",) if encoding == "Q4_K" else ("q8_panel_v2", "q8_panel_v2_tail")
        if kind not in allowed:
            raise IRSchemaError(f"PackedBlockScaledMatMul {encoding} requires panel_kind in {allowed}, got {kind!r}.")
        lanes = normalize_output_lanes(attrs.get("output_lanes", ()), "PackedBlockScaledMatMul")
        return {
            "weight_encoding": encoding,
            "activation_quantization": act_quant,
            "weight_shape": shape,
            "panel_kind": kind,
            "output_lanes": lanes,
        }

    @classmethod
    def ir_attrs(cls, attrs: Mapping[str, object]) -> Mapping[str, object]:
        return {key: value for key, value in attrs.items() if key != "output_lanes" or value}

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        a_type, w_type = (node.type for node in inputs)
        a = tensor_of(a_type)
        rows, stride = attrs["weight_shape"]
        encoding = attrs["weight_encoding"]
        block = block_elements(encoding)
        expected_k = (stride // BLOCK_BYTES[encoding]) * block
        if a.dtype != DType.FLOAT32 or stride % BLOCK_BYTES[encoding] or a.shape[1].fixed_value != expected_k:
            raise IRSchemaError(f"PackedBlockScaledMatMul expects FP32 input with K={expected_k}, got {a}.")
        _check_packed_tensor(w_type, (rows, stride), DType.UINT8, attrs["panel_kind"], "PackedBlockScaledMatMul")
        lanes = tuple(attrs.get("output_lanes", ()))
        if lanes:
            lane_count = prod(lanes)
            if rows % lane_count:
                raise IRSchemaError("PackedBlockScaledMatMul N must be divisible by output_lanes.")
            result = tensor_type(VectorType(DType.FLOAT32, lanes), (a.shape[0], rows // lane_count))
        else:
            result = tensor_type(DType.FLOAT32, (a.shape[0], rows))
        return _broadcast_distributed(result, (a_type, w_type))


@op_definition(
    "spacemit_k3.packed_routed_bank_gate_up",
    namespace="spacemit_k3",
    functional_name="packed_routed_bank_gate_up",
    display_name="SpacemitK3.PackedRoutedBankGateUp",
)
class PackedRoutedBankGateUp(OpDefinition):
    """Routed SwiGLU gate/up consuming compile-time packed K3 Q4PanelV2 banks."""

    value = input_parameter(is_tensor() & has_rank(2), memory_effect=MemoryEffect.CHIP_READ)
    router_expert_ids = input_parameter(is_tensor() & has_rank(2), memory_effect=MemoryEffect.CHIP_READ)
    gate_weight = input_parameter(is_tensor() & has_rank(1), memory_effect=MemoryEffect.CHIP_READ)
    up_weight = input_parameter(is_tensor() & has_rank(1), memory_effect=MemoryEffect.CHIP_READ)
    weight_encoding = attribute_parameter(default="Q4_K")
    activation_quantization = attribute_parameter(default="ggml_q8_1")
    weight_shape = attribute_parameter()
    panel_kind = attribute_parameter(default="q4_panel_v2")
    result_memory_effects = (MemoryEffect.CHIP_WRITE,)
    supports_broadcast_lifting = False
    const_evaluable = False

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        if attrs["weight_encoding"] != "Q4_K" or attrs["panel_kind"] != "q4_panel_v2":
            raise IRSchemaError("PackedRoutedBankGateUp requires Q4_K and q4_panel_v2.")
        shape = _normalize_shape(attrs["weight_shape"], (3,), "PackedRoutedBankGateUp")
        return {
            "weight_encoding": "Q4_K",
            "activation_quantization": str(attrs["activation_quantization"]),
            "weight_shape": shape,
            "panel_kind": "q4_panel_v2",
        }

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        types = tuple(node.type for node in inputs)
        value, ids = tensor_of(types[0]), tensor_of(types[1])
        experts, rows, stride = attrs["weight_shape"]
        width = (stride // BLOCK_BYTES["Q4_K"]) * block_elements("Q4_K")
        if (value.dtype != DType.FLOAT32 or ids.dtype not in (DType.INT32, DType.INT64)
                or value.shape[0] != ids.shape[0] or value.shape[1].fixed_value != width
                or ids.shape[1].fixed_value is None or ids.shape[1].fixed_value > experts):
            raise IRSchemaError("PackedRoutedBankGateUp input shape or dtype mismatch.")
        _check_packed_tensor(types[2], (experts, rows, stride), DType.UINT8, "q4_panel_v2", "PackedRoutedBankGateUp")
        _check_packed_tensor(types[3], (experts, rows, stride), DType.UINT8, "q4_panel_v2", "PackedRoutedBankGateUp")
        result = tensor_type(DType.FLOAT32, (value.shape[0] * ids.shape[1], rows))
        return _broadcast_distributed(result, types)


@op_definition(
    "spacemit_k3.packed_routed_bank_down",
    namespace="spacemit_k3",
    functional_name="packed_routed_bank_down",
    display_name="SpacemitK3.PackedRoutedBankDown",
)
class PackedRoutedBankDown(OpDefinition):
    """Routed down projection consuming a compile-time packed K3 Q4PanelV2 bank."""

    value = input_parameter(is_tensor() & has_rank(2), memory_effect=MemoryEffect.CHIP_READ)
    router_expert_ids = input_parameter(is_tensor() & has_rank(2), memory_effect=MemoryEffect.CHIP_READ)
    down_weight = input_parameter(is_tensor() & has_rank(1), memory_effect=MemoryEffect.CHIP_READ)
    router_expert_weights = input_parameter(is_tensor() & has_rank(2), memory_effect=MemoryEffect.CHIP_READ)
    weight_encoding = attribute_parameter(default="Q4_K")
    activation_quantization = attribute_parameter(default="ggml_q8_1")
    weight_shape = attribute_parameter()
    panel_kind = attribute_parameter(default="q4_panel_v2")
    result_memory_effects = (MemoryEffect.CHIP_WRITE,)
    supports_broadcast_lifting = False
    const_evaluable = False

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        if attrs["weight_encoding"] != "Q4_K" or attrs["panel_kind"] != "q4_panel_v2":
            raise IRSchemaError("PackedRoutedBankDown requires Q4_K and q4_panel_v2.")
        shape = _normalize_shape(attrs["weight_shape"], (3,), "PackedRoutedBankDown")
        return {
            "weight_encoding": "Q4_K",
            "activation_quantization": str(attrs["activation_quantization"]),
            "weight_shape": shape,
            "panel_kind": "q4_panel_v2",
        }

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        types = tuple(node.type for node in inputs)
        value, ids, down_type, scores = tensor_of(types[0]), tensor_of(types[1]), types[2], tensor_of(types[3])
        experts, rows, stride = attrs["weight_shape"]
        width = (stride // BLOCK_BYTES["Q4_K"]) * block_elements("Q4_K")
        if (value.dtype != DType.FLOAT32 or ids.dtype not in (DType.INT32, DType.INT64)
                or scores.dtype != DType.FLOAT32 or scores.shape != ids.shape
                or value.shape[0] != ids.shape[0] * ids.shape[1] or value.shape[1].fixed_value != width
                or ids.shape[1].fixed_value is None or ids.shape[1].fixed_value > experts):
            raise IRSchemaError("PackedRoutedBankDown input shape or dtype mismatch.")
        _check_packed_tensor(down_type, (experts, rows, stride), DType.UINT8, "q4_panel_v2", "PackedRoutedBankDown")
        result = tensor_type(DType.FLOAT32, (ids.shape[0], rows))
        return _broadcast_distributed(result, types)


@op_definition(
    "spacemit_k3.packed_gdn_convolution",
    namespace="spacemit_k3",
    functional_name="packed_gdn_convolution",
    display_name="SpacemitK3.PackedGdnConvolution",
)
class PackedGdnConvolution(OpDefinition):
    """GDN depthwise convolution consuming a compile-time 8-lane packed weight."""

    functional_optional_operand = "state_out"
    qkv = input_parameter(is_tensor() & has_rank(2))
    state = input_parameter(is_ref(), memory_effect=MemoryEffect.for_fields(convolution=MemoryEffect.READ_WRITE))
    conv_weight = input_parameter(is_tensor() & (has_rank(2) | has_rank(3)))
    state_out = variadic_input_parameter(is_ref(), memory_effect=MemoryEffect.for_fields(
        convolution=MemoryEffect.WRITE))
    conv_kernel_size = attribute_parameter()
    round_products = attribute_parameter(default=True)
    round_before_activation = attribute_parameter(default=True)
    accumulation_order = attribute_parameter(default="current_first")
    panel_kind = attribute_parameter(default="gdn_conv")
    supports_broadcast_lifting = False
    const_evaluable = False

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        kernel = int(attrs["conv_kernel_size"])
        if kernel != 4 or attrs["panel_kind"] != "gdn_conv":
            raise IRSchemaError("PackedGdnConvolution requires conv_kernel_size=4 and panel_kind='gdn_conv'.")
        if attrs["accumulation_order"] not in ("current_first", "chronological"):
            raise IRSchemaError("PackedGdnConvolution accumulation_order must be current_first or chronological.")
        return {
            "conv_kernel_size": 4,
            "round_products": bool(attrs["round_products"]),
            "round_before_activation": bool(attrs["round_before_activation"]),
            "accumulation_order": attrs["accumulation_order"],
            "panel_kind": "gdn_conv",
        }

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        qkv_type = cls.qkv.type_of(inputs)
        state_type = cls.state.type_of(inputs)
        output_types = cls.state_out.type_of(inputs)
        if output_types not in ((), (state_type,)):
            raise IRSchemaError("PackedGdnConvolution accepts at most one state_out matching state.")
        weight = tensor_of(cls.conv_weight.type_of(inputs))
        qkv = tensor_of(qkv_type)
        valid_shape = (
            (weight.rank == 2 and weight.shape[1].fixed_value == 4)
            or (weight.rank == 3 and weight.shape[1].fixed_value == 1 and weight.shape[2].fixed_value == 4)
        )
        if weight.dtype != DType.FLOAT32 or not valid_shape or qkv.shape[1] != weight.shape[0]:
            raise IRSchemaError("PackedGdnConvolution weight shape or dtype mismatch.")
        if weight.shape[0].fixed_value is None or weight.shape[0].fixed_value % 8:
            raise IRSchemaError("PackedGdnConvolution requires channel count divisible by 8.")
        return TupleType((qkv_type, state_type))


assert PANEL_KINDS  # keep explicit import referenced
