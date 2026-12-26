# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Grouped stream normalization and low-rank gating."""

from math import isfinite, prod

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DistributedType, NoneType, TupleType, logical_type, tensor_type
from flagmega.ir.formats.quantized import BLOCK_BYTES, decode_native_rows
from flagmega.ir.ops.core import (
    OpDefinition,
    PythonCall,
    attribute_parameter,
    input_parameter,
    op_definition,
    variadic_input_parameter,
)
from flagmega.ir.ops.nn.moe.routed_experts import ROUTED_ACC_SCALE, ordered_combine, routed_parts_shape
from flagmega.ir.types import DType
from flagmega.ir.types.dim_expr import dim_min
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


def _numpy_bf16(value, np):
    bits = value.view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def _numpy_sigmoid(value, np):
    # Use a bounded exponential for both signs.
    magnitude = np.exp(-np.abs(value))
    inverse = 1 / (1 + magnitude)
    return np.where(value >= 0, inverse, magnitude * inverse)


def _normalize_residual_rounding(attrs):
    if type(attrs["round_residual_product"]) is not bool:
        raise IRSchemaError("Residual multiplication rounding must be boolean.")
    if not attrs["round_residual_product"]:
        del attrs["round_residual_product"]
    return attrs


@op_definition("nn.hc_pre_norm", namespace="nn", functional_name="hc_pre_norm", display_name="NN.HcPreNorm")
class HcPreNorm(OpDefinition):
    @classmethod
    def construct_functional(cls, streams, residual, norm_weight, *injection, **kwargs):
        from flagmega.ir.ops.builtin.none import NoneValue

        return cls.construct(
            streams, NoneValue.construct() if residual is None else residual, norm_weight, *injection, **kwargs,
        )

    streams = input_parameter(is_tensor() & (has_rank(2) | has_rank(3)))
    residual = input_parameter((is_tensor() & (has_rank(2) | has_rank(3))) | is_none())
    norm_weight = input_parameter(is_tensor())
    injection = variadic_input_parameter(is_tensor() & has_rank(2))
    hc_count = attribute_parameter()
    epsilon = attribute_parameter()
    weight_bias = attribute_parameter(default=0.0)
    output_dtype = attribute_parameter(default="float32")
    round_residual_product = attribute_parameter(default=False)
    round_output_bf16 = attribute_parameter(default=False)
    emit_inv_rms = attribute_parameter(default=False)
    inplace_output_parameters = (streams, None)
    const_evaluable = True
    numpy_materializable = True

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = _finite(super().normalize_attrs(attributes), ("epsilon", "weight_bias"))
        _positive_int(attrs["hc_count"], "hc_count")
        if attrs["epsilon"] <= 0 or attrs["output_dtype"] not in (DType.FLOAT32, DType.BFLOAT16):
            raise IRSchemaError("HcPreNorm requires positive epsilon and FP32 or BF16 output.")
        attrs["output_dtype"] = DType(attrs["output_dtype"]).value
        if type(attrs["round_output_bf16"]) is not bool:
            raise IRSchemaError("HcPreNorm stream rounding must be boolean.")
        if not attrs["round_output_bf16"]:
            del attrs["round_output_bf16"]
        if type(attrs["emit_inv_rms"]) is not bool:
            raise IRSchemaError("HcPreNorm inverse RMS output flag must be boolean.")
        if not attrs["emit_inv_rms"]:
            del attrs["emit_inv_rms"]
        return _normalize_residual_rounding(attrs)

    @classmethod
    def infer_type(cls, inputs, attrs):
        streams = tensor_of(cls.streams.type_of(inputs))
        count = attrs["hc_count"]
        tokens, *features = streams.shape
        if (streams.dtype not in (DType.FLOAT32, DType.BFLOAT16) or not all(axis.is_fixed for axis in features)
                or (streams.rank == 3 and (features[0].fixed_value != count
                                           or tokens.minimum is None or tokens.minimum < 2))):
            raise IRSchemaError("HcPreNorm requires FP32 or BF16 streams with fixed feature dimensions.")
        residual_type = cls.residual.type_of(inputs)
        residual = not isinstance(residual_type, NoneType)
        width = prod(axis.fixed_value for axis in features)
        inj_types = cls.injection.type_of(inputs)
        if len(inj_types) not in (0, 1, 3, 4):
            raise IRSchemaError("HcPreNorm requires gates alone or with shared logits and routed values.")
        if len(inj_types) >= 3:
            logit, routed, *route_scores = map(tensor_of, inj_types[1:])
            if route_scores:
                matches = (routed.dtype in (DType.FLOAT32, DType.BFLOAT16)
                           and routed_parts_shape(routed, route_scores[0], parts_dtype=routed.dtype)
                           == tensor_type(DType.FLOAT32, (tokens, width // count)).shape)
            else:
                matches = (routed.dtype in (DType.FLOAT32, DType.INT32)
                           and routed == tensor_type(routed.dtype, (tokens, width // count)))
            if not matches or logit != tensor_type(DType.FLOAT32, (tokens, 1)):
                raise IRSchemaError("HcPreNorm routed injection requires matching logits and routed rows.")
        if inj_types:
            inj = tensor_of(inj_types[0])
            delta_dtypes = (DType.FLOAT32, DType.BFLOAT16) if len(inj_types) >= 3 else (DType.FLOAT32,)
            if (not residual or inj.dtype != DType.FLOAT32
                    or inj.shape[0] != tokens or inj.shape[1].value != count
                    or all(tensor_of(residual_type) != tensor_type(dtype, (tokens, width // count))
                           for dtype in delta_dtypes)):
                raise IRSchemaError("HcPreNorm hyper-injection requires FP32 value and injection rows.")
        elif residual and tensor_of(residual_type) != streams:
            raise IRSchemaError("HcPreNorm residual must match streams.")
        weight = tensor_of(cls.norm_weight.type_of(inputs))
        sizes = {width}
        if tokens.is_fixed:
            sizes.add(tokens.fixed_value * width)
        if (width < count or width % count or weight.dtype not in (DType.FLOAT32, DType.BFLOAT16)
                or not all(d.is_fixed for d in weight.shape)
                or prod(d.fixed_value for d in weight.shape) not in sizes):
            raise IRSchemaError("HcPreNorm weights must cover the packed stream width.")
        output = tensor_type("float32", (tokens, count)) if attrs.get("emit_inv_rms") else tensor_type(
            attrs["output_dtype"], (tokens, width),
        )
        return _broadcast_result(inputs, TupleType((streams, output)) if residual else output)

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        streams, residual, weight, *injection = arguments
        attrs, np = node.attrs, context.numpy
        native_bf16 = streams.dtype == np.uint16
        streams = _numpy_f32(streams, np)
        residual = None if residual is None else _numpy_f32(residual, np)
        if len(injection) >= 3:
            _, logit, routed, *route_scores = injection
            if route_scores:
                routed = ordered_combine(_numpy_f32(routed, np), route_scores[0], zero_start=routed.dtype == np.uint16)
            elif routed.dtype == np.int32:
                routed = routed.astype(np.float32) * (1.0 / ROUTED_ACC_SCALE)
            residual = (1.0 / (1.0 + np.exp(-logit))) * residual + routed
        if injection:
            updated = (
                streams.reshape(streams.shape[0], attrs["hc_count"], -1)
                + injection[0][:, :, None] * residual[:, None, :]
            ).reshape(streams.shape)
        else:
            updated = streams if residual is None else streams + residual
        if residual is not None and (native_bf16 or attrs.get("round_output_bf16")):
            updated = _numpy_bf16(updated, np)
            if not native_bf16:
                updated = _numpy_f32(updated, np)
        groups = _numpy_f32(updated, np).reshape(updated.shape[0], attrs["hc_count"], -1)
        variance = np.sum(groups * groups, axis=-1, keepdims=True) / groups.shape[-1]
        inverse = np.reciprocal(np.sqrt(variance + attrs["epsilon"]))
        if attrs.get("emit_inv_rms"):
            output = inverse.squeeze(-1)
            return output if residual is None else (updated, output)
        normalized = groups * inverse
        affine = _numpy_f32(weight, np).reshape(-1, groups.shape[1] * groups.shape[2]) + attrs["weight_bias"]
        output = normalized.reshape(updated.shape[0], -1) * affine
        if attrs["output_dtype"] == "bfloat16":
            output = _numpy_bf16(output, np)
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
        norm = tensor_of(inputs[0].type)
        up = _f32_matrix(inputs[1].type)
        if norm.rank != 2 or norm.dtype not in (DType.FLOAT32, DType.BFLOAT16) or not norm.shape[1].is_fixed:
            raise IRSchemaError("HcPreCollapse requires FP32 or BF16 norm_x with fixed feature width.")
        tokens, extent = norm.shape
        width = extent.fixed_value
        count = attrs["hc_count"]
        if norm.shape != up.shape or width < count or width % count:
            raise IRSchemaError("HcPreCollapse requires matching inputs with one equal-width group per stream.")
        return _broadcast_result(inputs, tensor_type("float32", (tokens, width // count)))

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        norm, up = arguments
        norm = _numpy_f32(norm, context.numpy)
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


@op_definition(
    "nn.hc8_up_collapse", namespace="nn", functional_name="hc8_up_collapse", display_name="NN.Hc8UpCollapse"
)
class Hc8UpCollapse(OpDefinition):
    norm_x = input_parameter(is_tensor() & (has_rank(2) | has_rank(3)))
    head = input_parameter(is_tensor() & has_rank(2))
    up_weight = input_parameter(is_tensor() & has_rank(2))
    up_scale = input_parameter(is_tensor() & has_rank(2))
    reconstruction = variadic_input_parameter(is_tensor())
    hc_count = attribute_parameter()
    stream_scale = attribute_parameter()
    capture_tap = attribute_parameter(default=False)
    tap_window = attribute_parameter(default=None)
    output_dtype = attribute_parameter(default="float32")
    weight_bias = attribute_parameter(default=0.0)
    const_evaluable = True
    numpy_materializable = True

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = _finite(super().normalize_attrs(attributes), ("stream_scale", "weight_bias"))
        _positive_int(attrs["hc_count"], "hc_count")
        if type(attrs["capture_tap"]) is not bool:
            raise IRSchemaError("Hc8UpCollapse capture_tap must be boolean.")
        if attrs["output_dtype"] not in (DType.FLOAT32, DType.BFLOAT16):
            raise IRSchemaError("Hc8UpCollapse mixed output must be FP32 or BF16.")
        attrs["output_dtype"] = DType(attrs["output_dtype"]).value
        if attrs["output_dtype"] == "float32":
            del attrs["output_dtype"]
        window = attrs.get("tap_window")
        if window is None:
            attrs.pop("tap_window", None)
        elif not attrs["capture_tap"] or type(window) is not int or window <= 0:
            raise IRSchemaError("Hc8UpCollapse tap_window requires a positive row count and capture_tap.")
        if not attrs["weight_bias"]:
            del attrs["weight_bias"]
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        norm = tensor_of(inputs[0].type)
        head = _f32_matrix(inputs[1].type)
        weight = tensor_of(inputs[2].type)
        scale = tensor_of(inputs[3].type)
        count = attrs["hc_count"]
        if (norm.dtype not in (DType.FLOAT32, DType.BFLOAT16)
                or not all(dim.is_fixed for dim in norm.shape[1:]) or norm.shape[0] != head.shape[0]):
            raise IRSchemaError("Hc8UpCollapse requires matched norm_x and head token dimensions.")
        tokens = norm.shape[0]
        packed = prod(dim.fixed_value for dim in norm.shape[1:])
        reconstruction = cls.reconstruction.type_of(inputs)
        if reconstruction:
            sizes = {packed}
            if tokens.is_fixed:
                sizes.add(tokens.fixed_value * packed)
            if len(reconstruction) != 2 or norm.dtype != DType.BFLOAT16:
                raise IRSchemaError("Hc8UpCollapse reconstruction requires BF16 streams, inverse RMS and weights.")
            inverse, affine = map(tensor_of, reconstruction)
            if (inverse != tensor_type("float32", (tokens, count))
                    or affine.dtype not in (DType.FLOAT32, DType.BFLOAT16)
                    or not all(dim.is_fixed for dim in affine.shape)
                    or prod(dim.fixed_value for dim in affine.shape) not in sizes):
                raise IRSchemaError("Hc8UpCollapse requires matching inverse RMS and normalization weights.")
        elif norm.rank != 2:
            raise IRSchemaError("Hc8UpCollapse norm_x must be a matrix.")
        rank = head.shape[1].fixed_value
        if (packed < count or packed % count or rank % 32
                or weight != tensor_type("uint8", (packed, rank))
                or scale != tensor_type("float16", (packed, rank // 32))):
            raise IRSchemaError("Hc8UpCollapse requires block-32 INT8 up weights with FP16 scales.")
        shape = (tokens, packed // count)
        mixed = tensor_type(attrs.get("output_dtype", "float32"), shape)
        tap_rows = dim_min(tokens, attrs["tap_window"]) if "tap_window" in attrs else tokens
        capture = tensor_type("bfloat16", (tap_rows, shape[1]))
        result = TupleType((mixed, capture)) if attrs["capture_tap"] else mixed
        return _broadcast_result(inputs, result)

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        norm, head, weight, scale, *reconstruction = arguments
        np = context.numpy
        norm_f32 = _numpy_f32(norm, np)
        if reconstruction:
            inverse, affine = reconstruction
            grouped = norm_f32.reshape(norm.shape[0], node.attrs["hc_count"], -1)
            flat = (grouped * inverse[:, :, None]).reshape(norm.shape[0], -1)
            flat *= _numpy_f32(affine, np).reshape(-1, flat.shape[1]) + node.attrs.get("weight_bias", 0.0)
            norm_f32 = _numpy_f32(_numpy_bf16(flat, np), np)
        codes = weight.view(np.int8).astype(np.float32).reshape(weight.shape[0], -1, 32)
        w = (codes * scale.astype(np.float32)[:, :, None]).reshape(weight.shape)
        up = head.astype(np.float32) @ w.T
        shape = (norm_f32.shape[0], node.attrs["hc_count"], -1)
        mixed = (norm_f32 * _numpy_sigmoid(up, np)).reshape(shape).sum(axis=1) * node.attrs["stream_scale"]
        bf16 = _numpy_bf16(mixed, np)
        if node.attrs.get("output_dtype") == "bfloat16":
            mixed = bf16
        if node.attrs.get("capture_tap"):
            return mixed, bf16[-node.attrs.get("tap_window", len(bf16)):]
        return mixed


@op_definition("nn.hc_up_collapse_rows")
class HcUpCollapseRows(_HcProjection):
    """The up projection of a prefill chunk (FP16 operands, FP32 sums), its sigmoid gate and the stream collapse."""

    streams = input_parameter(is_tensor())
    inverse = input_parameter(is_tensor())
    norm_weight = input_parameter(is_tensor())
    head = input_parameter(is_tensor())
    up_weight = input_parameter(is_tensor())
    hc_count = attribute_parameter()
    stream_scale = attribute_parameter()
    weight_bias = attribute_parameter(default=0.0)
    weight_encoding = attribute_parameter(default="Q4_0X8")

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = _finite(super().normalize_attrs(attributes), ("stream_scale", "weight_bias"))
        if attrs["hc_count"] != _HC_COUNT or attrs["weight_encoding"] != "Q4_0X8":
            raise IRSchemaError("HC up projection and collapse over rows needs four streams and Q4_0X8 weights.")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        streams, inverse, affine, head, weight = (logical_type(node.type) for node in inputs)
        if (streams.rank != 2 or head.rank != 2 or not affine.shape
                or any(not dim.is_fixed or dim.fixed_value <= 0
                       for tensor in (streams, affine, head) for dim in tensor.shape)):
            raise IRSchemaError("HC up projection and collapse over rows requires positive static dense ranks.")
        tokens, packed = streams.shape
        rank = head.shape[1]
        if (streams.dtype != DType.FLOAT32 or inverse != tensor_type("float32", (tokens, _HC_COUNT))
                or affine.dtype not in (DType.FLOAT32, DType.BFLOAT16)
                or prod(dim.fixed_value for dim in affine.shape) != packed.fixed_value
                or head.dtype not in (DType.FLOAT16, DType.FLOAT32) or head.shape[0] != tokens
                or packed.fixed_value % _HC_COUNT or rank.fixed_value % 256
                or weight != tensor_type("uint8", (packed, rank.fixed_value // 256 * 144))):
            raise IRSchemaError("HC up projection and collapse over rows needs matching dense rows.")
        return _broadcast_result(inputs, tensor_type("float32", (tokens, packed.fixed_value // _HC_COUNT)))


@op_definition("nn.hc_inject_norm_rows")
class HcInjectNormRows(_HcProjection):
    """Optional gated injection, then (updated streams?, FP16 normalized streams, inverse RMS per stream)."""

    streams = input_parameter(is_tensor())
    value = input_parameter(is_tensor() | is_none())
    injection = input_parameter(is_tensor() | is_none())
    norm_weight = input_parameter(is_tensor())
    hc_count = attribute_parameter()
    epsilon = attribute_parameter()
    weight_bias = attribute_parameter(default=0.0)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = _finite(super().normalize_attrs(attributes), ("epsilon", "weight_bias"))
        if attrs["hc_count"] != _HC_COUNT or attrs["epsilon"] <= 0:
            raise IRSchemaError("HC injection and norm over rows needs four streams and a positive epsilon.")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        streams, value, injection, affine = (logical_type(node.type) for node in inputs)
        if (streams.rank != 2 or not affine.shape
                or any(not dim.is_fixed or dim.fixed_value <= 0
                       for tensor in (streams, affine) for dim in tensor.shape)):
            raise IRSchemaError("HC injection and norm over rows requires positive static dense ranks.")
        tokens, packed = streams.shape
        inject = not isinstance(value, NoneType)
        if (streams.dtype != DType.FLOAT32 or packed.fixed_value % _HC_COUNT
                or affine.dtype not in (DType.FLOAT32, DType.BFLOAT16)
                or prod(dim.fixed_value for dim in affine.shape) != packed.fixed_value
                or inject != (not isinstance(injection, NoneType))
                or inject and (value != tensor_type("float32", (tokens, packed.fixed_value // _HC_COUNT))
                               or injection != tensor_type("float32", (tokens, _HC_COUNT)))):
            raise IRSchemaError("HC injection and norm over rows needs matching dense FP32 rows.")
        outputs = (tensor_type("float16", streams.shape), tensor_type("float32", (tokens, _HC_COUNT)))
        return _broadcast_result(inputs, TupleType((streams, *outputs) if inject else outputs))


@op_definition("nn.hc_inject_routed_rows")
class HcInjectRoutedRows(_HcProjection):
    """streams[t, s] + (sum over routes of rows[t * routes + r] + shared[t] * shared_gate[t]) * injection[t, s]."""

    streams = input_parameter(is_tensor())
    rows = input_parameter(is_tensor())
    shared = input_parameter(is_tensor())
    shared_gate = input_parameter(is_tensor())
    injection = input_parameter(is_tensor())

    @classmethod
    def infer_type(cls, inputs, attrs):
        streams, rows, shared, gate, injection = (logical_type(node.type) for node in inputs)
        if (streams.rank != 2 or rows.rank != 2
                or any(not dim.is_fixed or dim.fixed_value <= 0
                       for tensor in (streams, rows) for dim in tensor.shape)):
            raise IRSchemaError("Injection of routed rows requires positive static 2D streams and rows.")
        tokens, packed = (dim.fixed_value for dim in streams.shape)
        width = packed // _HC_COUNT
        if (streams.dtype != DType.FLOAT32 or packed % _HC_COUNT or rows.shape[0].fixed_value % tokens
                or rows.dtype not in (DType.FLOAT32, DType.FLOAT16)
                or rows != tensor_type(rows.dtype, (rows.shape[0], width))
                or shared != tensor_type("float32", (tokens, width))
                or gate != tensor_type("float32", (tokens, 1))
                or injection != tensor_type("float32", (tokens, _HC_COUNT))):
            raise IRSchemaError("Injection of routed rows needs matching dense rows (FP32/FP16 routes).")
        return _broadcast_result(inputs, streams)


@op_definition("nn.hc8_pre_mix", namespace="nn", functional_name="hc8_pre_mix", display_name="NN.Hc8PreMix")
class Hc8PreMix(OpDefinition):
    """Normalize and mix a small token batch with block-32 INT8 stream projections."""

    streams = input_parameter(is_tensor() & has_rank(2))
    residual = input_parameter((is_tensor() & has_rank(2)) | is_none())
    injection = input_parameter((is_tensor() & has_rank(2)) | is_none())
    norm_weight = input_parameter(is_tensor())
    down_weight = input_parameter(is_tensor() & has_rank(2))
    down_scale = input_parameter(is_tensor() & has_rank(2))
    up_weight = input_parameter(is_tensor() & has_rank(2))
    up_scale = input_parameter(is_tensor() & has_rank(2))
    epsilon = attribute_parameter()
    weight_bias = attribute_parameter(default=0.0)
    stream_scale = attribute_parameter()
    capture_tap = attribute_parameter(default=False)
    round_residual_product = attribute_parameter(default=False)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = _finite(super().normalize_attrs(attributes), ("epsilon", "weight_bias", "stream_scale"))
        if attrs["epsilon"] <= 0 or type(attrs["capture_tap"]) is not bool:
            raise IRSchemaError("HC8 pre-mix requires positive epsilon and a boolean tap flag.")
        return _normalize_residual_rounding(attrs)

    @classmethod
    def infer_type(cls, inputs, attrs):
        streams, residual, injection, affine, down, down_scale, up, up_scale = (
            logical_type(node.type) for node in inputs
        )
        from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T
        from flagmega.ir.types.dim_expr import is_bounded_rows

        tokens = streams.shape[0]
        updated = tensor_type("float32", (tokens, _HC_PACKED))
        mixed = tensor_type("float32", (tokens, _HC_WIDTH))
        gates = tensor_type("float32", (tokens, _HC_COUNT))
        has_residual = not isinstance(residual, NoneType)
        rows = down.shape[0].fixed_value
        if (not is_bounded_rows(tokens, max_rows=MAX_SMALL_T) or streams != updated
                or (has_residual and (residual != mixed or injection != gates))
                or (not has_residual and not isinstance(injection, NoneType))
                or affine.dtype not in (DType.FLOAT32, DType.BFLOAT16)
                or any(not dim.is_fixed for dim in affine.shape)
                or prod(dim.fixed_value for dim in affine.shape) != _HC_PACKED
                or rows not in (_HC_RANK, _HC_RANK + _HC_COUNT)
                or down != tensor_type("uint8", (rows, _HC_PACKED))
                or down_scale != tensor_type("float16", (rows, _HC_PACKED // 32))
                or up != tensor_type("uint8", (_HC_PACKED, _HC_RANK))
                or up_scale != tensor_type("float16", (_HC_PACKED, _HC_RANK // 32))):
            raise IRSchemaError("HC8 pre-mix requires bounded token rows, four streams and block-32 INT8 weights.")
        fields = [mixed]
        if attrs["capture_tap"]:
            fields.append(tensor_type("bfloat16", (tokens, _HC_WIDTH)))
        if rows > _HC_RANK:
            fields.append(gates)
        if has_residual:
            fields.append(updated)
        return _broadcast_result(inputs, TupleType(tuple(fields)))
