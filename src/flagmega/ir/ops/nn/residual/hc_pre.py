# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Grouped stream normalization and low-rank gating."""

from math import isfinite, prod

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DistributedType, NoneType, TupleType, logical_type, tensor_type
from flagmega.ir.formats.quantized import BLOCK_BYTES, decode_native_rows
from flagmega.ir.ops.core import OpDefinition, PythonCall, attribute_parameter, input_parameter, op_definition
from flagmega.ir.types import DType
from flagmega.ir.types.distributed_inference import all_broadcast, broadcast_ir_type, placement_of, tensor_of
from flagmega.ir.types.type_pattern import has_rank, is_none, is_tensor


def _broadcast_result(inputs, result):
    types = tuple(node.type for node in inputs)
    placement = placement_of(*types)
    if placement is not None:
        if any(not all_broadcast(t) for t in types if isinstance(t, DistributedType)):
            raise IRSchemaError("Grouped stream operations require complete replicated inputs.")
        return broadcast_ir_type(result, placement)
    return result


def _f32_matrix(value):
    tensor = tensor_of(value)
    if tensor.rank != 2 or tensor.dtype != DType.FLOAT32 or not tensor.shape[1].is_fixed:
        raise IRSchemaError("Grouped stream operations require FP32 matrices with fixed feature width.")
    return tensor


def _positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise IRSchemaError(f"{name} must be a positive integer.")
    return value


def _finite(attrs, names):
    for name in names:
        value = attrs[name]
        if type(value) not in (int, float) or not isfinite(value):
            raise IRSchemaError(f"{name} must be a finite number.")
        attrs[name] = float(value)
    return attrs


def _numpy_f32(value, np):
    if value.dtype == np.uint16:
        return (value.astype(np.uint32) << 16).view(np.float32)
    return value.astype(np.float32, copy=False)


def _numpy_sigmoid(value, np):
    # Use a bounded exponential for both signs.
    magnitude = np.exp(-np.abs(value))
    inverse = 1 / (1 + magnitude)
    return np.where(value >= 0, inverse, magnitude * inverse)


@op_definition("nn.hc_pre_norm", namespace="nn", functional_name="hc_pre_norm", display_name="NN.HcPreNorm")
class HcPreNorm(OpDefinition):
    @classmethod
    def construct_functional(cls, streams, residual, norm_weight, **kwargs):
        from flagmega.ir.ops.builtin.none import NoneValue

        return cls.construct(streams, NoneValue.construct() if residual is None else residual, norm_weight, **kwargs)

    streams = input_parameter(is_tensor() & has_rank(2))
    residual = input_parameter((is_tensor() & has_rank(2)) | is_none())
    norm_weight = input_parameter(is_tensor())
    hc_count = attribute_parameter()
    epsilon = attribute_parameter()
    weight_bias = attribute_parameter(default=0.0)
    output_dtype = attribute_parameter(default="float32")
    const_evaluable = True
    numpy_materializable = True

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = _finite(super().normalize_attrs(attributes), ("epsilon", "weight_bias"))
        _positive_int(attrs["hc_count"], "hc_count")
        if attrs["epsilon"] <= 0 or attrs["output_dtype"] not in (DType.FLOAT32, DType.BFLOAT16):
            raise IRSchemaError("HcPreNorm requires positive epsilon and FP32 or BF16 output.")
        attrs["output_dtype"] = DType(attrs["output_dtype"]).value
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        streams = _f32_matrix(cls.streams.type_of(inputs))
        residual_type = cls.residual.type_of(inputs)
        residual = not isinstance(residual_type, NoneType)
        if residual and tensor_of(residual_type) != streams:
            raise IRSchemaError("HcPreNorm residual must match streams.")
        weight = tensor_of(cls.norm_weight.type_of(inputs))
        tokens, extent = streams.shape
        width = extent.fixed_value
        count = attrs["hc_count"]
        sizes = {width}
        if tokens.is_fixed:
            sizes.add(tokens.fixed_value * width)
        if (width < count or width % count or weight.dtype not in (DType.FLOAT32, DType.BFLOAT16)
                or not all(d.is_fixed for d in weight.shape)
                or prod(d.fixed_value for d in weight.shape) not in sizes):
            raise IRSchemaError("HcPreNorm weights must cover the packed stream width.")
        output = tensor_type(attrs["output_dtype"], streams.shape)
        return _broadcast_result(inputs, TupleType((streams, output)) if residual else output)

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        streams, residual, weight = arguments
        attrs, np = node.attrs, context.numpy
        updated = streams if residual is None else streams + residual
        groups = updated.reshape(updated.shape[0], attrs["hc_count"], -1)
        variance = np.sum(groups * groups, axis=-1, keepdims=True) / groups.shape[-1]
        normalized = groups * np.reciprocal(np.sqrt(variance + attrs["epsilon"]))
        affine = _numpy_f32(weight, np).reshape(-1, updated.shape[-1]) + attrs["weight_bias"]
        output = normalized.reshape(updated.shape) * affine
        if attrs["output_dtype"] == "bfloat16":
            bits = output.view(np.uint32)
            output = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
        return output if residual is None else (updated, output)


@op_definition(
    "nn.hc_pre_down_gate", namespace="nn", functional_name="hc_pre_down_gate", display_name="NN.HcPreDownGate"
)
class HcPreDownGate(OpDefinition):
    down = input_parameter(is_tensor() & has_rank(2))
    up_rank = attribute_parameter()
    down_scale = attribute_parameter(default=0.25)
    inject_in_scale = attribute_parameter(default=0.25)
    inject_out_scale = attribute_parameter(default=2.0)
    const_evaluable = True
    numpy_materializable = True

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = _finite(super().normalize_attrs(attributes), ("down_scale", "inject_in_scale", "inject_out_scale"))
        _positive_int(attrs["up_rank"], "up_rank")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        down = _f32_matrix(inputs[0].type)
        tokens, rank = down.shape
        up_rank = attrs["up_rank"]
        if rank.fixed_value < up_rank:
            raise IRSchemaError("HcPreDownGate up_rank exceeds the down projection rank.")
        up = tensor_type("float32", (tokens, up_rank))
        if rank.fixed_value > up_rank:
            inject = tensor_type("float32", (tokens, rank.fixed_value - up_rank))
            up = TupleType((up, inject))
        return _broadcast_result(inputs, up)

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        down, = arguments
        attrs = node.attrs
        up_rank = attrs["up_rank"]
        scaled = down[:, :up_rank] * attrs["down_scale"]
        up = scaled * _numpy_sigmoid(scaled, context.numpy)
        if down.shape[1] == up_rank:
            return up
        inject = _numpy_sigmoid(down[:, up_rank:] * attrs["inject_in_scale"], context.numpy)
        return up, inject * attrs["inject_out_scale"]


@op_definition("nn.hc_pre_collapse", namespace="nn", functional_name="hc_pre_collapse", display_name="NN.HcPreCollapse")
class HcPreCollapse(OpDefinition):
    norm_x = input_parameter(is_tensor() & has_rank(2))
    up = input_parameter(is_tensor() & has_rank(2))
    hc_count = attribute_parameter()
    stream_scale = attribute_parameter()
    const_evaluable = True
    numpy_materializable = True

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = _finite(super().normalize_attrs(attributes), ("stream_scale",))
        _positive_int(attrs["hc_count"], "hc_count")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        norm, up = (_f32_matrix(node.type) for node in inputs)
        tokens, extent = norm.shape
        width = extent.fixed_value
        count = attrs["hc_count"]
        if norm != up or width < count or width % count:
            raise IRSchemaError("HcPreCollapse requires matching inputs with one equal-width group per stream.")
        return _broadcast_result(inputs, tensor_type("float32", (tokens, width // count)))

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        norm, up = arguments
        shape = (norm.shape[0], node.attrs["hc_count"], -1)
        return (norm * _numpy_sigmoid(up, context.numpy)).reshape(shape).sum(axis=1) * node.attrs["stream_scale"]


_HC_COUNT = 4
_HC_WIDTH = 2048
_HC_RANK = 256
_HC_DOWN_TILE = 8
_HC_UP_TILE = 16
_HC_PACKED = _HC_COUNT * _HC_WIDTH
_Q4_BYTES = BLOCK_BYTES["Q4_0"]
_TILED_U8 = "tiled_transposed"
_TILED_F16 = "tiled_transposed_f16_codes"
_TILED_LAYOUTS = (_TILED_U8, _TILED_F16)


def _hc_weight_layout(attrs):
    if attrs["weight_layout"] not in ("legacy", *_TILED_LAYOUTS):
        raise IRSchemaError("Unsupported packed HC Q4_0 weight layout.")
    return attrs


def _packed_row_bytes(k, layout):
    return k // 32 * (34 if layout == _TILED_F16 else _Q4_BYTES)


class _HcProjection(OpDefinition):
    @classmethod
    def python_call(cls, node):
        call = super().python_call(node)
        return PythonCall(f"fm.get_definition({cls.op_name!r}).construct", call.positional, call.keywords)


def _decode_planar(weight, context, k, tile=None, layout="legacy"):
    rows = weight.shape[0]
    groups = k // 32
    code_count = rows * groups * 16
    code_bytes = code_count * (2 if layout == _TILED_F16 else 1)
    codes, scales = weight.flatten().split((code_bytes, rows * groups * 2))
    if layout == _TILED_F16:
        codes = (codes.view(context.torch.float16) - 256).to(context.torch.uint8)
    if tile is not None:
        codes = codes.reshape(rows // tile, groups, 16, tile).permute(0, 3, 1, 2)
        scales = scales.reshape(rows // tile, groups, tile, 2).permute(0, 2, 1, 3)
    blocks = context.torch.cat((scales.reshape(rows, groups, 2), codes.reshape(rows, groups, 16)), dim=2)
    return decode_native_rows(blocks.flatten(1), "Q4_0")


@op_definition("nn.hc_norm_down_gate")
class HcNormDownGate(_HcProjection):
    streams = input_parameter(is_tensor())
    residual = input_parameter(is_tensor() | is_none())
    norm_weight = input_parameter(is_tensor())
    down_weight = input_parameter(is_tensor())
    epsilon = attribute_parameter()
    weight_bias = attribute_parameter()
    down_scale = attribute_parameter()
    weight_layout = attribute_parameter(default="legacy")

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = _finite(super().normalize_attrs(attributes), ("epsilon", "weight_bias", "down_scale"))
        if attrs["epsilon"] <= 0:
            raise IRSchemaError("HC RMS epsilon must be positive.")
        return _hc_weight_layout(attrs)

    @classmethod
    def infer_type(cls, inputs, attrs):
        streams, residual, weight, down = (logical_type(node.type) for node in inputs)
        packed = tensor_type("float32", (1, _HC_PACKED))
        rows = down.shape[0].value if down.rank == 2 else None
        if (streams != packed or residual not in (packed, NoneType())
                or any(not dim.is_fixed for dim in weight.shape)
                or prod(dim.fixed_value for dim in weight.shape) != _HC_PACKED
                or weight.dtype not in (DType.FLOAT32, DType.BFLOAT16)
                or rows not in (_HC_RANK, _HC_RANK + _HC_COUNT)
                or down != tensor_type("uint8", (rows, _packed_row_bytes(_HC_PACKED, attrs["weight_layout"])))):
            raise IRSchemaError("HC normalization and down projection require the packed single-row decode ABI.")
        fields = [packed, tensor_type("float32", (1, _HC_RANK))]
        if rows > _HC_RANK:
            fields.append(tensor_type("float32", (1, _HC_COUNT)))
        if residual == packed:
            fields.append(packed)
        return _broadcast_result(inputs, TupleType(tuple(fields)))


@op_definition("nn.hc_up_collapse")
class HcUpCollapse(_HcProjection):
    norm_x = input_parameter(is_tensor())
    head = input_parameter(is_tensor())
    up_weight = input_parameter(is_tensor())
    stream_scale = attribute_parameter()
    weight_layout = attribute_parameter(default="legacy")

    @classmethod
    def normalize_attrs(cls, attributes):
        return _hc_weight_layout(_finite(super().normalize_attrs(attributes), ("stream_scale",)))

    @classmethod
    def infer_type(cls, inputs, attrs):
        norm, head, weight = (logical_type(node.type) for node in inputs)
        if (norm != tensor_type("float32", (1, _HC_PACKED))
                or head != tensor_type("float32", (1, _HC_RANK))
                or weight != tensor_type("uint8", (_HC_PACKED, _packed_row_bytes(_HC_RANK, attrs["weight_layout"])))):
            raise IRSchemaError("HC up projection and collapse require the packed single-row decode ABI.")
        return _broadcast_result(inputs, tensor_type("float32", (1, _HC_WIDTH)))
