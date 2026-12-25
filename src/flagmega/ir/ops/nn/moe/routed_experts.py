# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Typed inputs, outputs and memory effects of staged routed expert programs."""


from flagmega.errors import IRSchemaError
from flagmega.ir.bufferization.memory_pool import NVFP4_GROUP_SIZE, STAGE_SLOT_BYTES, NVFP4ExpertLayout
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import DistributedType, DType, logical_type, tensor_type
from flagmega.ir.ops.core import (
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    variadic_input_parameter,
)
from flagmega.ir.types.dim_expr import is_bounded_rows
from flagmega.ir.types.distributed_inference import all_broadcast, broadcast_ir_type
from flagmega.ir.types.type_pattern import is_tensor

PACKET_PROFILE = "ggml-cuda-q8_1-input-sum/v1"
ENCODING_IDS = {"IQ3_S": 21, "IQ4_XS": 23, "Q6_K": 14}
BLOCK_BYTES = {"IQ3_S": 110, "IQ4_XS": 136, "Q6_K": 210}
DOWN_ENCODINGS = ("IQ4_XS", "Q6_K")
BLOCK_K = 256
PACKET_K = 32
PACKET_BYTES = 36
ROUTED_ACC_SCALE = 2**18
STAGE_ALIGNMENT = 128
GATHER_TILE_BYTES = 4096


def expert_extent(hidden_dim, intermediate_dim, gate_up_encoding, down_encoding):
    return (2 * intermediate_dim * _row_bytes(hidden_dim, gate_up_encoding)
            + hidden_dim * _row_bytes(intermediate_dim, down_encoding))


def gather_extent(attrs):
    """Use the explicit component shape, or cover the whole staging slot."""
    hidden = attrs.get("hidden_dim")
    intermediate = attrs.get("intermediate_dim")
    gate = attrs.get("gate_weight_encoding")
    down = attrs.get("down_weight_encoding")
    if all(value is None for value in (hidden, intermediate, gate, down)):
        return attrs["stage_slot_bytes"]
    if gate == down == "NVFP4":
        return _nvfp4_extent(hidden, intermediate)
    _require_multiple(hidden, BLOCK_K, "Hidden width")
    _require_multiple(intermediate, BLOCK_K, "Intermediate width")
    if down not in DOWN_ENCODINGS:
        raise IRSchemaError("Unsupported routed down encoding.")
    return expert_extent(hidden, intermediate, gate, down)


def _nvfp4_extent(hidden, intermediate):
    _require_multiple(hidden, NVFP4_GROUP_SIZE, "Hidden width")
    _require_multiple(intermediate, NVFP4_GROUP_SIZE, "Intermediate width")
    component = NVFP4ExpertLayout.component_bytes
    return 2 * component(intermediate, hidden) + component(hidden, intermediate)


def _require_multiple(value, multiple, name):
    if type(value) is not int or value <= 0 or value % multiple:
        raise IRSchemaError(f"{name} must be a positive multiple of {multiple}.")


def _row_bytes(width, encoding):
    _require_multiple(width, BLOCK_K, "Projection input width")
    if not isinstance(encoding, str) or encoding not in ENCODING_IDS:
        raise IRSchemaError(f"Unsupported routed weight encoding {encoding!r}.")
    return width // BLOCK_K * BLOCK_BYTES[encoding]


def _route_shapes(layers, offsets, ids, layer):
    num_layers, _ = layers
    offset_layers, experts, _ = offsets
    _, top_k = ids
    if type(layer) is not int or not 0 <= layer < num_layers:
        raise IRSchemaError("Routed layer ID is outside the layer descriptor table.")
    if num_layers != offset_layers or top_k > experts:
        raise IRSchemaError("Routed descriptor tables or route count disagree.")
    return top_k


def _stage_slot(stage_bytes, top_k, component_bytes):
    slot, remainder = divmod(stage_bytes, top_k)
    _require_multiple(slot, STAGE_ALIGNMENT, "Stage slot bytes")
    if remainder or slot < component_bytes:
        raise IRSchemaError("Routed stage arena must provide one complete aligned slot per route.")
    return slot


class _RoutedStage(OpDefinition):
    supports_broadcast_lifting = False
    const_evaluable = False
    result_memory_effects = (MemoryEffect.CHIP_WRITE,)
    result_alignment = 4
    dynamic_tokens = False

    @classmethod
    def infer_type(cls, inputs, attrs):
        attrs = cls.normalize_attrs(attrs)
        placement = None
        types = tuple(node.type for node in inputs)
        if any(isinstance(value, DistributedType) for value in types):
            placement = next(value.placement for value in types if isinstance(value, DistributedType))
            if (any(count != 1 for count in placement.hierarchy)
                    or not all(isinstance(value, DistributedType) and value.placement == placement
                               and all_broadcast(value) for value in types)):
                raise IRSchemaError(f"{cls.op_name} requires one complete buffer owner.")
        shapes = []
        for parameter, (dtype, pattern, _) in zip(cls.input_parameters[:len(cls.operands)], cls.operands, strict=True):
            value = logical_type(parameter.type_of(inputs))
            dimensions = getattr(value, "shape", ())
            dynamic = cls.dynamic_tokens and parameter.name in {"ids", "scores", "hidden"}
            if len(dimensions) != len(pattern) or any(
                (not d.is_fixed or d.fixed_value <= 0) and not
                (dynamic and axis == 0 and d.minimum is not None and d.maximum is not None)
                for axis, d in enumerate(dimensions)
            ):
                raise IRSchemaError(f"{cls.op_name} requires a valid shape for {parameter.name}.")
            shape = tuple(d.fixed_value if d.is_fixed else d for d in dimensions)
            if cls.dynamic_tokens and parameter.name == "hidden" and value.dtype == DType.BFLOAT16:
                dtype = DType.BFLOAT16
            if value != tensor_type(dtype, shape) or any(
                fixed is not None and dim != fixed for dim, fixed in zip(shape, pattern, strict=True)
            ):
                raise IRSchemaError(
                    f"{cls.op_name} requires contiguous scalar {dtype.value}{pattern} for {parameter.name}."
                )
            shapes.append(shape)
        result = tensor_type(cls.result_dtype, cls.result_shape(*shapes, **attrs))
        return broadcast_ir_type(result, placement) if placement is not None else result


def _read():
    return input_parameter(is_tensor(), memory_effect=MemoryEffect.CHIP_READ)


# None denotes a positive, static extent supplied by the connected tensor.
# Bank ownership and component offsets are verified by the bank loader.
IDS = (DType.INT32, (1, None), 4)
LAYERS = (DType.INT64, (None, 18), 8)
OFFSETS = (DType.INT64, (None, None, 2), 8)
ARENA = (DType.UINT8, (None,), STAGE_ALIGNMENT)
HIDDEN_Q8 = (DType.UINT8, (1, None, PACKET_BYTES), 4)
ROUTE_Q8 = (DType.UINT8, (None, None, PACKET_BYTES), 4)
GATE_UP = (DType.FLOAT32, (2, None, None), 4)
PARTS = (DType.FLOAT32, (None, None), 4)


@op_definition("nn.routed_experts_hidden_q8", namespace="nn", functional_name="routed_experts_hidden_q8")
class RoutedExpertsHiddenQ8(_RoutedStage):
    hidden = _read()
    operands = ((DType.FLOAT32, (1, None), 4),)
    result_dtype = DType.UINT8

    @staticmethod
    def result_shape(hidden):
        _, width = hidden
        _require_multiple(width, 128, "Hidden width")
        return 1, width // PACKET_K, PACKET_BYTES


@op_definition("nn.routed_experts_gather", namespace="nn", functional_name="routed_experts_gather")
class RoutedExpertsGather(_RoutedStage):
    cold_mapped_base = _read()
    layer_desc = _read()
    expert_offsets = _read()
    ids = _read()
    layer_id = attribute_parameter()
    stage_slot_bytes = attribute_parameter(default=STAGE_SLOT_BYTES)
    hidden_dim = attribute_parameter(default=None)
    intermediate_dim = attribute_parameter(default=None)
    gate_weight_encoding = attribute_parameter(default=None)
    down_weight_encoding = attribute_parameter(default=None)
    operands = (ARENA, LAYERS, OFFSETS, IDS)
    result_dtype = DType.UINT8
    result_alignment = STAGE_ALIGNMENT

    @staticmethod
    def result_shape(_cold, layers, offsets, ids, *, layer_id, stage_slot_bytes, **geometry):
        top_k = _route_shapes(layers, offsets, ids, layer_id)
        _require_multiple(stage_slot_bytes, STAGE_ALIGNMENT, "Stage slot bytes")
        extent = gather_extent(dict(geometry, stage_slot_bytes=stage_slot_bytes))
        if stage_slot_bytes < extent:
            raise IRSchemaError("Routed gather slot is smaller than one packed expert.")
        return (top_k * stage_slot_bytes,)


@op_definition("nn.routed_experts_gate_up", namespace="nn", functional_name="routed_experts_gate_up")
class RoutedExpertsGateUp(_RoutedStage):
    resident_base = _read()
    stage_base = _read()
    layer_desc = _read()
    expert_offsets = _read()
    ids = _read()
    packets = _read()
    # The loader verifies the 512 little-endian words against the pinned digest.
    iq3s_grid = _read()
    layer_id = attribute_parameter()
    gate_weight_encoding = attribute_parameter()
    up_weight_encoding = attribute_parameter()
    intermediate_dim = attribute_parameter(default=512)
    operands = (ARENA, ARENA, LAYERS, OFFSETS, IDS, HIDDEN_Q8, (DType.INT32, (512,), 4))
    result_dtype = DType.FLOAT32

    @staticmethod
    def result_shape(_resident, stage, layers, offsets, ids, packets, _grid, *,
                     layer_id, gate_weight_encoding, up_weight_encoding, intermediate_dim):
        top_k = _route_shapes(layers, offsets, ids, layer_id)
        _require_multiple(intermediate_dim, 128, "Intermediate width")
        if gate_weight_encoding != up_weight_encoding:
            raise IRSchemaError("Routed gate and up weights require the same encoding.")
        row_bytes = _row_bytes(packets[1] * PACKET_K, gate_weight_encoding)
        _stage_slot(stage[0], top_k, 2 * intermediate_dim * row_bytes)
        return 2, top_k, intermediate_dim


@op_definition("nn.routed_experts_swiglu_q8", namespace="nn", functional_name="routed_experts_swiglu_q8")
class RoutedExpertsSwiGLUQ8(_RoutedStage):
    gate_up = _read()
    operands = (GATE_UP,)
    result_dtype = DType.UINT8

    @staticmethod
    def result_shape(gate_up):
        _, top_k, intermediate = gate_up
        _require_multiple(intermediate, 128, "Intermediate width")
        return top_k, intermediate // PACKET_K, PACKET_BYTES


@op_definition("nn.routed_experts_down", namespace="nn", functional_name="routed_experts_down")
class RoutedExpertsDown(_RoutedStage):
    resident_base = _read()
    stage_base = _read()
    layer_desc = _read()
    expert_offsets = _read()
    ids = _read()
    packets = _read()
    layer_id = attribute_parameter()
    down_weight_encoding = attribute_parameter()
    hidden_dim = attribute_parameter(default=2048)
    operands = (ARENA, ARENA, LAYERS, OFFSETS, IDS, ROUTE_Q8)
    result_dtype = DType.FLOAT32

    @staticmethod
    def result_shape(_resident, stage, layers, offsets, ids, packets, *,
                     layer_id, down_weight_encoding, hidden_dim):
        top_k = _route_shapes(layers, offsets, ids, layer_id)
        _require_multiple(hidden_dim, 128, "Hidden width")
        if packets[0] != top_k or down_weight_encoding not in DOWN_ENCODINGS:
            raise IRSchemaError("Routed down projection requires packets per route and a supported encoding.")
        row_bytes = _row_bytes(packets[1] * PACKET_K, down_weight_encoding)
        _stage_slot(stage[0], top_k, hidden_dim * row_bytes)
        return top_k, hidden_dim


@op_definition("nn.routed_experts_nvfp4_gate_up", namespace="nn", functional_name="routed_experts_nvfp4_gate_up")
class RoutedExpertsNVFP4GateUp(_RoutedStage):
    resident_base = _read()
    stage_base = _read()
    layer_desc = _read()
    expert_offsets = _read()
    ids = _read()
    hidden = _read()
    layer_id = attribute_parameter()
    intermediate_dim = attribute_parameter()
    preactivated = attribute_parameter(default=False)
    operands = (ARENA, ARENA, LAYERS, OFFSETS, IDS, (DType.FLOAT32, (1, None), 4))
    result_dtype = DType.FLOAT32

    @staticmethod
    def result_shape(_resident, stage, layers, offsets, ids, hidden, *, layer_id, intermediate_dim, preactivated=False):
        if type(preactivated) is not bool:
            raise IRSchemaError("NVFP4 preactivated must be boolean.")
        top_k = _route_shapes(layers, offsets, ids, layer_id)
        _stage_slot(stage[0], top_k, _nvfp4_extent(hidden[1], intermediate_dim))
        return (1 if preactivated else 2), top_k, intermediate_dim

    @classmethod
    def ir_attrs(cls, attrs):
        return {key: value for key, value in attrs.items() if key != "preactivated" or value}


@op_definition("nn.routed_experts_nvfp4_down", namespace="nn", functional_name="routed_experts_nvfp4_down")
class RoutedExpertsNVFP4Down(_RoutedStage):
    resident_base = _read()
    stage_base = _read()
    layer_desc = _read()
    expert_offsets = _read()
    ids = _read()
    gate_up = _read()
    layer_id = attribute_parameter()
    hidden_dim = attribute_parameter()
    operands = (ARENA, ARENA, LAYERS, OFFSETS, IDS, (DType.FLOAT32, (None, None, None), 4))
    result_dtype = DType.FLOAT32

    @staticmethod
    def result_shape(_resident, stage, layers, offsets, ids, gate_up, *, layer_id, hidden_dim):
        top_k = _route_shapes(layers, offsets, ids, layer_id)
        if gate_up[0] not in (1, 2) or gate_up[1] != top_k:
            raise IRSchemaError("NVFP4 down projection requires gate/up activations for every route.")
        _stage_slot(stage[0], top_k, _nvfp4_extent(hidden_dim, gate_up[2]))
        return top_k, hidden_dim


@op_definition("nn.routed_experts_combine", namespace="nn", functional_name="routed_experts_combine")
class RoutedExpertsCombine(_RoutedStage):
    parts = _read()
    scores = _read()
    operands = (PARTS, (DType.FLOAT32, (1, None), 4))
    result_dtype = DType.FLOAT32

    @classmethod
    def infer_type(cls, inputs, attrs):
        parts, scores = (logical_type(node.type) for node in inputs)
        if parts.dtype not in (DType.FLOAT32, DType.BFLOAT16):
            raise IRSchemaError("Routed combine requires FP32 or BF16 parts.")
        shape = routed_parts_shape(parts, scores, parts_dtype=parts.dtype)
        if isinstance(inputs[0].type, DistributedType) or isinstance(inputs[1].type, DistributedType):
            lhs, rhs = (node.type for node in inputs)
            if (not all(isinstance(value, DistributedType) and all_broadcast(value) for value in (lhs, rhs))
                    or lhs.placement != rhs.placement or lhs.placement.size != 1):
                raise IRSchemaError("Routed combine requires one complete buffer owner.")
            return broadcast_ir_type(tensor_type(DType.FLOAT32, shape), lhs.placement)
        return tensor_type(DType.FLOAT32, shape)


def routed_parts_shape(parts, scores, *, parts_dtype=DType.FLOAT32):
    if scores.rank != 2 or parts.rank not in (2, 3):
        raise IRSchemaError("Routed combine requires rank-two scores and flat or rank-three parts.")
    tokens, routes = scores.shape
    width = parts.shape[-1]
    if (not is_bounded_rows(tokens) or not routes.fixed_value or not width.fixed_value
            or parts.shape not in ((tokens * routes, width), (tokens, routes, width))
            or parts != tensor_type(parts_dtype, parts.shape)
            or scores != tensor_type(DType.FLOAT32, (tokens, routes))):
        raise IRSchemaError("Routed combine requires contiguous parts and one FP32 score per token and route.")
    return tokens, width


def ordered_combine(parts, scores=None, *, zero_start=False):
    if scores is not None:
        rows, routes = scores.shape
        parts = parts.reshape(rows, routes, parts.shape[-1])
    result = parts[:, 0, :]
    if scores is not None:
        result = result * scores[:, 0:1]
    if zero_start:
        result = 0.0 + result
    for route in range(1, parts.shape[1]):
        part = parts[:, route, :]
        if scores is not None:
            part = part * scores[:, route:route + 1]
        result = result + part
    return result


@op_definition("nn.routed_experts_nvfp4_grouped", namespace="nn", functional_name="routed_experts_nvfp4_grouped")
class RoutedExpertsNVFP4Grouped(_RoutedStage):
    resident_base = _read()
    cold_mapped_base = _read()
    layer_desc = _read()
    expert_offsets = _read()
    ids = _read()
    scores = _read()
    hidden = _read()
    layer_index = variadic_input_parameter(is_tensor())
    functional_optional_operand = "layer_index"
    layer_id = attribute_parameter(default=None)
    intermediate_dim = attribute_parameter()
    preactivated = attribute_parameter(default=False)
    return_parts = attribute_parameter(default=False)
    preweighted_parts = attribute_parameter(default=False)
    fixed_point = attribute_parameter(default=False)
    operands = (ARENA, ARENA, LAYERS, OFFSETS, (DType.INT32, (None, None), 4),
                (DType.FLOAT32, (None, None), 4), (DType.FLOAT32, (None, None), 4))
    result_dtype = DType.FLOAT32
    dynamic_tokens = True

    @classmethod
    def infer_type(cls, inputs, attrs):
        layer_inputs = inputs[len(cls.operands):]
        layer_id = attrs.get("layer_id")
        if layer_inputs:
            if (len(layer_inputs) != 1 or layer_id is not None
                    or logical_type(layer_inputs[0].type) != tensor_type(DType.INT32, ())):
                raise IRSchemaError("Grouped NVFP4 requires one scalar int32 layer operand.")
        elif layer_id is None:
            raise IRSchemaError("Grouped NVFP4 requires a layer ID.")
        result = super().infer_type(inputs, attrs)
        if attrs.get("fixed_point"):
            accumulation = tensor_type(DType.INT32, logical_type(result).shape)
            return (broadcast_ir_type(accumulation, result.placement)
                    if isinstance(result, DistributedType) else accumulation)
        if not attrs.get("return_parts"):
            return result
        tokens, routes = logical_type(inputs[4].type).shape
        width = logical_type(result).shape[1]
        parts = (tensor_type(DType.FLOAT32, (tokens, routes, width)) if attrs.get("preweighted_parts")
                 else tensor_type(DType.BFLOAT16, (tokens * routes, width)))
        return broadcast_ir_type(parts, result.placement) if isinstance(result, DistributedType) else parts

    @classmethod
    def ir_attrs(cls, attrs):
        flags = ("return_parts", "preweighted_parts", "fixed_point")
        return {key: value for key, value in attrs.items() if key not in flags or value}

    @staticmethod
    def result_shape(_resident, _cold, layers, offsets, ids, scores, hidden, *, layer_id,
                     intermediate_dim, preactivated=False, return_parts=False, preweighted_parts=False,
                     fixed_point=False):
        if (any(type(flag) is not bool for flag in (preactivated, return_parts, preweighted_parts, fixed_point))
                or preweighted_parts and not return_parts or fixed_point and return_parts):
            raise IRSchemaError("Grouped NVFP4 projection flags must be boolean.")
        _route_shapes(layers, offsets, ids, 0 if layer_id is None else layer_id)
        _require_multiple(intermediate_dim, 128, "Grouped NVFP4 intermediate width")
        _require_multiple(hidden[1], 128, "Grouped NVFP4 hidden width")
        tokens = tensor_type(DType.INT32, (ids[0],)).shape[0]
        if (ids != scores or ids[0] != hidden[0] or not 1 <= tokens.minimum <= tokens.maximum <= 65536
                or offsets[1] > 256 or ids[1] > 8
                or hidden[1] & (hidden[1] - 1) or intermediate_dim & (intermediate_dim - 1)):
            raise IRSchemaError("Grouped NVFP4 requires matching token and route axes and power-of-two widths.")
        if tokens.maximum * ids[1] * max(hidden[1], intermediate_dim) > 1 << 31:
            raise IRSchemaError("Grouped NVFP4 route buffers exceed signed int32 element indexing.")
        if fixed_point and (tokens.minimum < 17 or (ids[1], offsets[1], hidden[1], intermediate_dim)
                            != (8, 256, 2048, 512)):
            raise IRSchemaError("Fixed-point routed accumulation requires prefill with eight NVFP4 routes.")
        return hidden


ROUTED_STAGES = {
    stage.op_name: stage for stage in (
        RoutedExpertsHiddenQ8, RoutedExpertsGather, RoutedExpertsGateUp,
        RoutedExpertsSwiGLUQ8, RoutedExpertsDown, RoutedExpertsCombine,
        RoutedExpertsNVFP4GateUp, RoutedExpertsNVFP4Down, RoutedExpertsNVFP4Grouped,
    )
}
