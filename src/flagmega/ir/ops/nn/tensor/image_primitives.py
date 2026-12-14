# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Static tensor primitives for text conditioning and image generation."""

from math import isfinite, sqrt

from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import all_broadcast, broadcast_ir_type, placement_of, tensor_of
from flagmega.ir.model import DistributedType, TupleType, tensor_type
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition, variadic_input_parameter
from flagmega.ir.type_pattern import is_tensor
from flagmega.ir.types import DType


def _fixed(node, dtype=DType.BFLOAT16, rank=None):
    if isinstance(node.type, DistributedType) and not all_broadcast(node.type):
        raise IRSchemaError("Static tensor primitives require broadcast placement.")
    value = tensor_of(node.type)
    if (value.dtype != dtype
            or rank is not None and value.rank != rank
            or any(not dim.is_fixed or dim.fixed_value <= 0 for dim in value.shape)):
        raise IRSchemaError(f"Expected a static rank-{rank} {dtype.value} tensor, got {value}.")
    return tuple(dim.fixed_value for dim in value.shape)


def dequantize_e2m1(packed, block_scale, tensor_scale, *, swizzled, dtype):
    """Decode high-nibble-first E2M1 with Comfy Kitchen's output-dtype rounding."""
    import torch

    rows, byte_k = packed.shape
    groups = byte_k // 8
    codes = torch.stack((packed >> 4, packed & 15), dim=-1).long()
    lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.,
                        -0., -.5, -1., -1.5, -2., -3., -4., -6.],
                       dtype=dtype, device=packed.device)
    scale = block_scale.to(dtype)
    if swizzled:
        padded_n, padded_g = scale.shape
        scale = (scale.reshape(padded_n // 128, padded_g // 4, 32, 4, 4)
                 .transpose(2, 3).reshape(padded_n // 128, padded_g // 4, 128, 4)
                 .transpose(1, 2).reshape(padded_n, padded_g))[:rows, :groups]
    scale = tensor_scale.to(dtype) * scale
    return (lut[codes].reshape(rows, groups, 16) * scale.unsqueeze(-1)).reshape(rows, byte_k * 2)


@op_definition("nn.block_scaled_fp4_matmul", namespace="nn", functional_name="block_scaled_fp4_matmul")
class BlockScaledFP4MatMul(OpDefinition):
    value = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    block_scale = input_parameter(is_tensor())
    tensor_scale = input_parameter(is_tensor())
    swizzled = attribute_parameter()

    @classmethod
    def infer_type(cls, inputs, attrs):
        m, k = _fixed(inputs[0], rank=2)
        n, byte_k = _fixed(inputs[1], DType.UINT8, 2)
        scale_shape = _fixed(inputs[2], DType.FLOAT8_E4M3FN, 2)
        _fixed(inputs[3], DType.FLOAT32, 0)
        if type(attrs["swizzled"]) is not bool or k % 16 or k != 2 * byte_k:
            raise IRSchemaError("BlockScaledFP4MatMul requires high-nibble-first E2M1 in groups of 16.")
        groups = k // 16
        expected = ((n + 127) // 128 * 128, (groups + 3) // 4 * 4) if attrs["swizzled"] else (n, groups)
        if scale_shape != expected:
            raise IRSchemaError(f"Expected FP4 block scales {expected}, got {scale_shape}.")
        return tensor_type(DType.BFLOAT16, (m, n))

    @classmethod
    def evaluate(cls, node, arguments, context):
        x, packed, block_scale, tensor_scale = arguments
        weight = dequantize_e2m1(packed, block_scale, tensor_scale,
                                swizzled=node.attrs["swizzled"], dtype=x.dtype)
        return context.torch.nn.functional.linear(x, weight)


@op_definition("nn.row_normalize", namespace="nn", functional_name="row_normalize")
class RowNormalize(OpDefinition):
    value = input_parameter(is_tensor())
    weight = variadic_input_parameter(is_tensor())
    mode = attribute_parameter()
    epsilon = attribute_parameter()
    weight_offset = attribute_parameter(default=0.)
    round_before_weight = attribute_parameter(default=False)
    apply_silu = attribute_parameter(default=False)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        if attrs["apply_silu"] is False:
            del attrs["apply_silu"]
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        shape = _fixed(inputs[0])
        if not shape or len(inputs) > 2 or len(inputs) == 2 and _fixed(inputs[1], rank=1) != shape[-1:]:
            raise IRSchemaError("RowNormalize expects an optional weight on the last axis.")
        if (attrs["mode"] not in ("layer", "rms", "l2_scaled") or not isfinite(attrs["epsilon"])
                or attrs["epsilon"] <= 0 or not isfinite(attrs["weight_offset"])
                or type(attrs["round_before_weight"]) is not bool
                or type(attrs.get("apply_silu", False)) is not bool):
            raise IRSchemaError("Invalid row normalization attributes.")
        return tensor_type(DType.BFLOAT16, shape)

    @classmethod
    def evaluate(cls, node, arguments, context):
        value, *weight = arguments
        x = value.float()
        epsilon = node.attrs["epsilon"]
        mode = node.attrs["mode"]
        if mode == "l2_scaled":
            x = (x / x.norm(dim=-1, keepdim=True).clamp_min(epsilon)).to(value.dtype)
            x = x * sqrt(x.shape[-1])
        else:
            x = _layer_or_rms(x, mode, epsilon)
            if node.attrs["round_before_weight"]:
                x = x.to(value.dtype)
        if weight:
            scale = weight[0]
            if node.attrs["weight_offset"]:
                scale = scale.float() + node.attrs["weight_offset"]
            x = x * scale
        x = x.to(value.dtype)
        if node.attrs.get("apply_silu", False):
            x = x.float()
            x = x * x.sigmoid()
        return x.to(value.dtype)


@op_definition("nn.pointwise_activation", namespace="nn", functional_name="pointwise_activation")
class PointwiseActivation(OpDefinition):
    value = input_parameter(is_tensor())
    mode = attribute_parameter()

    @classmethod
    def infer_type(cls, inputs, attrs):
        if attrs["mode"] not in ("tanh", "gelu_tanh", "clamp_unit"):
            raise IRSchemaError("Unsupported pointwise activation.")
        return tensor_type(DType.BFLOAT16, _fixed(inputs[0]))

    @classmethod
    def evaluate(cls, node, arguments, context):
        value, = arguments
        if node.attrs["mode"] == "tanh":
            return value.tanh()
        if node.attrs["mode"] == "clamp_unit":
            return value.clamp(-1, 1)
        return context.torch.nn.functional.gelu(value, approximate="tanh")


@op_definition("nn.rotary_pairs", namespace="nn", functional_name="rotary_pairs")
class RotaryPairs(OpDefinition):
    value = input_parameter(is_tensor())
    table = input_parameter(is_tensor())
    interleaved = attribute_parameter()
    round_products = attribute_parameter(default=False)

    @classmethod
    def infer_type(cls, inputs, attrs):
        tokens, heads, width = _fixed(inputs[0], rank=3)
        if (width % 2 or _fixed(inputs[1], DType.FLOAT32, 3) != (tokens, 2, width // 2)
                or any(type(attrs[key]) is not bool for key in ("interleaved", "round_products"))):
            raise IRSchemaError("RotaryPairs expects a FP32 [tokens, 2, head_dim/2] cosine/sine table.")
        return tensor_type(DType.BFLOAT16, (tokens, heads, width))

    @classmethod
    def evaluate(cls, node, arguments, context):
        x, table = arguments
        torch = context.torch
        if node.attrs["interleaved"]:
            a, b = x[..., ::2], x[..., 1::2]
        else:
            a, b = x.chunk(2, dim=-1)
        cos, sin = (table[:, None, axis] for axis in range(2))
        if node.attrs["round_products"]:
            cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        real = a * cos - b * sin
        imag = b * cos + a * sin
        result = (torch.stack((real, imag), dim=-1).flatten(-2) if node.attrs["interleaved"]
                  else torch.cat((real, imag), dim=-1))
        return result.to(x.dtype)


@op_definition("nn.sequence_attention", namespace="nn", functional_name="sequence_attention")
class SequenceAttention(OpDefinition):
    query = input_parameter(is_tensor())
    key = input_parameter(is_tensor())
    value = input_parameter(is_tensor())
    prefix_kv = variadic_input_parameter(is_tensor())
    causal = attribute_parameter(default=False)

    @classmethod
    def infer_type(cls, inputs, attrs):
        if len(inputs) not in (3, 5):
            raise IRSchemaError("SequenceAttention expects key/value and an optional prefix key/value pair.")
        q, h, d = _fixed(inputs[0], rank=3)
        k, kv, kd = _fixed(inputs[1], rank=3)
        if (type(attrs["causal"]) is not bool or attrs["causal"] and q != k or h % kv or d != kd
                or _fixed(inputs[2], rank=3) != (k, kv, d)):
            raise IRSchemaError("Incompatible token-major sequence-attention shapes or mask.")
        if len(inputs) == 5:
            if attrs["causal"] or _fixed(inputs[3], rank=3)[1:] != (kv, d):
                raise IRSchemaError("Prefix sequence attention requires non-causal matching K/V heads and width.")
            pk = _fixed(inputs[3], rank=3)
            if _fixed(inputs[4], rank=3) != pk:
                raise IRSchemaError("Prefix key and value shapes must match.")
        return tensor_type(DType.BFLOAT16, (q, h, d))

    @classmethod
    def evaluate(cls, node, arguments, context):
        q, k, v, *prefix = arguments
        if prefix:
            pk, pv = prefix
            k = context.torch.cat((pk, k), dim=0)
            v = context.torch.cat((pv, v), dim=0)
        q, k, v = (x.transpose(0, 1).unsqueeze(0) for x in (q, k, v))
        grouped = q.shape[1] // k.shape[1]
        if grouped > 1:
            k, v = (x.repeat_interleave(grouped, dim=1) for x in (k, v))
        out = context.torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=node.attrs["causal"])
        return out.squeeze(0).transpose(0, 1).contiguous()


@op_definition("nn.timestep_features", namespace="nn", functional_name="timestep_features")
class TimestepFeatures(OpDefinition):
    sigma = input_parameter(is_tensor())
    width = attribute_parameter()
    max_period = attribute_parameter(default=10_000.)
    timestep_scale = attribute_parameter(default=1000.)

    @classmethod
    def infer_type(cls, inputs, attrs):
        count, = _fixed(inputs[0], DType.FLOAT32, 1)
        width = attrs["width"]
        if (type(width) is not int or width < 2 or width % 2 or not isfinite(attrs["max_period"])
                or attrs["max_period"] <= 0 or not isfinite(attrs["timestep_scale"])
                or attrs["timestep_scale"] <= 0):
            raise IRSchemaError("Invalid sinusoidal timestep features.")
        return tensor_type(DType.BFLOAT16, (count, width))

    @classmethod
    def evaluate(cls, node, arguments, context):
        from math import log

        torch = context.torch
        sigma, = arguments
        half = node.attrs["width"] // 2
        scale = node.attrs["timestep_scale"]
        # Preserve the upstream BF16 timestep round trip.
        t = ((sigma * scale).bfloat16() / scale).float() * scale
        freq = torch.exp(torch.arange(half, dtype=torch.float32, device=sigma.device)
                         * (-log(node.attrs["max_period"]) / half))
        angles = t[:, None] * freq
        return torch.cat((angles.cos(), angles.sin()), -1).bfloat16()


@op_definition("nn.causal_conv_frame", namespace="nn", functional_name="causal_conv_frame")
class CausalConvFrame(OpDefinition):
    value = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    bias = input_parameter(is_tensor())

    residual = variadic_input_parameter(is_tensor())
    weight_layout = attribute_parameter(default="oihw")

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        if attrs["weight_layout"] == "oihw":
            del attrs["weight_layout"]
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        h, w, c = _fixed(inputs[0], rank=3)
        weights = _fixed(inputs[1])
        layout = attrs.get("weight_layout", "oihw")
        if layout == "hwio" and len(weights) == 4:
            kh, kw, channels, out = weights
        elif layout == "oihw" and len(weights) in (4, 5):
            out, channels, *kernel = weights
            kh, kw = kernel[-2:]
        else:
            raise IRSchemaError("Expected HWIO or OIHW/OITHW convolution weights.")
        shape = h, w, out
        if (c != channels or kh % 2 != 1 or kw % 2 != 1
                or _fixed(inputs[2], rank=1) != (out,) or len(inputs) > 4
                or len(inputs) == 4 and _fixed(inputs[3], rank=3) != shape):
            raise IRSchemaError("Incompatible convolution channels, spatial kernel, or residual.")
        return tensor_type(DType.BFLOAT16, shape)

    @classmethod
    def evaluate(cls, node, arguments, context):
        x, w, bias, *residual = arguments
        if node.attrs.get("weight_layout", "oihw") == "hwio":
            w = w.permute(3, 2, 0, 1)
        elif w.ndim == 5:
            # T=1 with a zero causal past uses only the last temporal tap.
            w = w[:, :, -1]
        value = context.torch.nn.functional.conv2d(
            x.permute(2, 0, 1)[None], w, bias, padding=(w.shape[-2] // 2, w.shape[-1] // 2))
        value = value[0].permute(1, 2, 0).contiguous()
        if residual:
            value = (value.float() + residual[0].float()).to(x.dtype)
        return value


@op_definition("nn.spatial_upsample", namespace="nn", functional_name="spatial_upsample")
class SpatialUpsample(OpDefinition):
    value = input_parameter(is_tensor())
    factor = attribute_parameter(default=2)
    temporal_factor = attribute_parameter(default=1)
    channels = attribute_parameter(default=None)

    @classmethod
    def infer_type(cls, inputs, attrs):
        h, w, c = _fixed(inputs[0], rank=3)
        f, t, out = attrs["factor"], attrs["temporal_factor"], attrs["channels"]
        if any(type(i) is not int or i <= 0 for i in (f, t)):
            raise IRSchemaError("Upsample factors must be positive integers.")
        if out is not None and (type(out) is not int or out <= 0 or out * t * f * f % c):
            raise IRSchemaError("Invalid duplicate/subpixel upsample channel ratio.")
        return tensor_type(DType.BFLOAT16, (h * f, w * f, c if out is None else out))

    @classmethod
    def evaluate(cls, node, arguments, context):
        x, = arguments
        f, t, out = (node.attrs[k] for k in ("factor", "temporal_factor", "channels"))
        if out is None:
            return x.repeat_interleave(f, 0).repeat_interleave(f, 1)
        h, w, c = x.shape
        x = x.repeat_interleave(out * t * f * f // c, -1).reshape(h, w, out, t, f, f)
        return x[:, :, :, -1].permute(0, 3, 1, 4, 2).reshape(h * f, w * f, out)


@op_definition("nn.dense_projection", namespace="nn", functional_name="dense_projection")
class DenseProjection(OpDefinition):
    value = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    apply_silu = attribute_parameter(default=False)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        if attrs["apply_silu"] is False:
            del attrs["apply_silu"]
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        m, k = _fixed(inputs[0], rank=2)
        n, weight_k = _fixed(inputs[1], rank=2)
        if k != weight_k:
            raise IRSchemaError("DenseProjection input and weight widths must match.")
        if type(attrs.get("apply_silu", False)) is not bool:
            raise IRSchemaError("DenseProjection apply_silu must be a boolean.")
        return tensor_type(DType.BFLOAT16, (m, n))

    @classmethod
    def evaluate(cls, node, arguments, context):
        functional = context.torch.nn.functional
        projected = functional.linear(*arguments)
        if node.attrs.get("apply_silu"):
            return functional.silu(projected.bfloat16())
        return projected


@op_definition("nn.channels_first_image", namespace="nn", functional_name="channels_first_image")
class ChannelsFirstImage(OpDefinition):
    value = input_parameter(is_tensor())

    @classmethod
    def infer_type(cls, inputs, attrs):
        h, w, c = _fixed(inputs[0], rank=3)
        return tensor_type(DType.BFLOAT16, (1, c, h, w))

    @classmethod
    def evaluate(cls, node, arguments, context):
        return arguments[0].permute(2, 0, 1).unsqueeze(0).contiguous()


def _static_result(inputs, result):
    placement = placement_of(*(node.type for node in inputs))
    return result if placement is None else broadcast_ir_type(result, placement)


def _row_operand(node, width):
    if _fixed(node) not in ((width,), (1, width)):
        raise IRSchemaError("Expected a row operand of shape [width] or [1, width].")


def _positive_epsilon(attrs):
    epsilon = attrs["epsilon"]
    if type(epsilon) not in (float, int) or not isfinite(epsilon) or epsilon <= 0:
        raise IRSchemaError("Expected a positive finite normalization epsilon.")


def _scale_value(scale, offset):
    if offset:
        scale = (scale.float() + offset).to(scale.dtype)
    return scale.float()


def _check_scale_offset(attrs):
    offset = attrs["scale_offset"]
    if type(offset) not in (float, int) or not isfinite(offset):
        raise IRSchemaError("Expected a finite normalization scale offset.")


def _layer_or_rms(x, mode, epsilon):
    if mode == "layer":
        x = x - x.mean(dim=-1, keepdim=True)
    return x * (x.square().mean(dim=-1, keepdim=True) + epsilon).rsqrt()


def _gated_residual(residual, update, gate):
    product = (update.float() * gate.float()).to(residual.dtype)
    return (residual.float() + product.float()).to(residual.dtype)


def _residual_shape(inputs):
    shape = _fixed(inputs[0], rank=2)
    if _fixed(inputs[1], rank=2) != shape:
        raise IRSchemaError("Residual and update must have identical shapes.")
    _row_operand(inputs[2], shape[-1])
    return shape


def _producer_partials(attrs):
    partials = attrs.get("amax_partials", 0)
    if type(partials) is not int or partials not in (0, 128, 256, 512, 1024):
        raise IRSchemaError("Expected 0, 128, 256, 512, or 1024 producer amax partials.")
    return partials


def _partitioned_amax(tile_max, partials, torch):
    padded = torch.nn.functional.pad(tile_max, (0, -tile_max.numel() % partials))
    return padded.reshape(-1, partials).amax(dim=0)


@op_definition("nn.row_norm_scale", namespace="nn", functional_name="row_norm_scale")
class RowNormScale(OpDefinition):
    value = input_parameter(is_tensor())
    scale = input_parameter(is_tensor())
    mode = attribute_parameter(default="layer")
    epsilon = attribute_parameter(default=1e-6)
    round_before_scale = attribute_parameter(default=True)
    scale_offset = attribute_parameter(default=0.)
    amax_partials = attribute_parameter(default=0)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        if _producer_partials(attrs) == 0:
            del attrs["amax_partials"]
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        partials = _producer_partials(attrs)
        shape = _fixed(inputs[0])
        if len(shape) < 2:
            raise IRSchemaError("RowNormScale needs at least two dimensions.")
        _row_operand(inputs[1], shape[-1])
        _positive_epsilon(attrs)
        _check_scale_offset(attrs)
        if attrs["mode"] not in ("layer", "rms") or type(attrs["round_before_scale"]) is not bool:
            raise IRSchemaError("Invalid row normalization attributes.")
        result = tensor_type(DType.BFLOAT16, shape)
        if partials:
            if len(shape) != 2:
                raise IRSchemaError("RowNormScale amax partials require a rank-2 input.")
            result = TupleType((result, tensor_type(DType.FLOAT32, (partials,))))
        return _static_result(inputs, result)

    @classmethod
    def evaluate(cls, node, arguments, context):
        value, scale = arguments
        norm = _layer_or_rms(value.float(), node.attrs["mode"], node.attrs["epsilon"])
        if node.attrs["round_before_scale"]:
            norm = norm.to(value.dtype).float()
        scaled = (norm * _scale_value(scale, node.attrs["scale_offset"])).to(value.dtype)
        if partials := node.attrs.get("amax_partials", 0):
            return scaled, _partitioned_amax(scaled.float().abs().amax(dim=-1), partials, context.torch)
        return scaled


@op_definition("nn.qk_rms_norm_rope", namespace="nn", functional_name="qk_rms_norm_rope")
class QKRMSNormRoPE(OpDefinition):
    query = input_parameter(is_tensor())
    key = input_parameter(is_tensor())
    q_weight = input_parameter(is_tensor())
    k_weight = input_parameter(is_tensor())
    table = input_parameter(is_tensor())
    epsilon = attribute_parameter(default=1e-6)
    round_before_weight = attribute_parameter(default=True)
    weight_offset = attribute_parameter(default=0.)
    interleaved = attribute_parameter(default=True)
    round_products = attribute_parameter(default=False)

    @classmethod
    def infer_type(cls, inputs, attrs):
        query, key, q_weight, k_weight, table = inputs
        _positive_epsilon(attrs)
        offset = attrs["weight_offset"]
        if (type(attrs["round_before_weight"]) is not bool
                or type(offset) not in (float, int) or not isfinite(offset)):
            raise IRSchemaError("Invalid RMS normalization attributes.")
        q_type = RotaryPairs.infer_type((query, table), attrs)
        k_type = RotaryPairs.infer_type((key, table), attrs)
        width = q_type.shape[-1].fixed_value
        if any(_fixed(weight, rank=1) != (width,) for weight in (q_weight, k_weight)):
            raise IRSchemaError("RMS normalization weights must match the head width.")
        return _static_result(inputs, TupleType((q_type, k_type)))

    @classmethod
    def evaluate(cls, node, arguments, context):
        query, key, q_weight, k_weight, table = arguments
        outputs = []
        for value, weight in ((query, q_weight), (key, k_weight)):
            norm = _layer_or_rms(value.float(), "rms", node.attrs["epsilon"])
            if node.attrs["round_before_weight"]:
                norm = norm.to(value.dtype).float()
            normalized = (norm * (weight.float() + node.attrs["weight_offset"])).to(value.dtype)
            outputs.append(RotaryPairs.evaluate(node, (normalized, table), context))
        return tuple(outputs)


@op_definition("nn.gated_residual_norm_scale", namespace="nn", functional_name="gated_residual_norm_scale")
class GatedResidualNormScale(OpDefinition):
    residual_in = input_parameter(is_tensor())
    update = input_parameter(is_tensor())
    gate = input_parameter(is_tensor())
    scale = input_parameter(is_tensor())
    epsilon = attribute_parameter(default=1e-6)
    scale_offset = attribute_parameter(default=0.)
    amax_partials = attribute_parameter(default=0)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        if _producer_partials(attrs) == 0:
            del attrs["amax_partials"]
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        partials = _producer_partials(attrs)
        shape = _residual_shape(inputs)
        _row_operand(inputs[3], shape[-1])
        _positive_epsilon(attrs)
        _check_scale_offset(attrs)
        result = tensor_type(DType.BFLOAT16, shape)
        fields = (result, result)
        if partials:
            fields += (tensor_type(DType.FLOAT32, (partials,)),)
        return _static_result(inputs, TupleType(fields))

    @classmethod
    def evaluate(cls, node, arguments, context):
        residual_in, update, gate, scale = arguments
        residual = _gated_residual(residual_in, update, gate)
        norm = _layer_or_rms(residual.float(), "layer", node.attrs["epsilon"]).to(residual.dtype)
        scaled = (norm.float() * _scale_value(scale, node.attrs["scale_offset"])).to(residual.dtype)
        if partials := node.attrs.get("amax_partials", 0):
            return residual, scaled, _partitioned_amax(scaled.float().abs().amax(dim=-1), partials, context.torch)
        return residual, scaled


@op_definition("nn.strided_swiglu", namespace="nn", functional_name="strided_swiglu")
class StridedSwiGLU(OpDefinition):
    source = input_parameter(is_tensor())
    up = variadic_input_parameter(is_tensor())
    amax_partials = attribute_parameter(default=0)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        if _producer_partials(attrs) == 0:
            del attrs["amax_partials"]
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        partials = _producer_partials(attrs)
        rows, width = _fixed(inputs[0], rank=2)
        if len(inputs) == 1 and width % 2 == 0:
            width //= 2
        elif len(inputs) != 2 or _fixed(inputs[1], rank=2) != (rows, width):
            raise IRSchemaError("StridedSwiGLU expects packed halves or two equally shaped tensors.")
        result = tensor_type(DType.BFLOAT16, (rows, width))
        if partials:
            result = TupleType((result, tensor_type(DType.FLOAT32, (partials,))))
        return _static_result(inputs, result)

    @classmethod
    def evaluate(cls, node, arguments, context):
        source, *up = arguments
        gate, value = (source, up[0]) if up else source.chunk(2, dim=-1)
        activation = context.torch.nn.functional.silu(gate.float()).to(gate.dtype)
        out = (activation.float() * value.float()).to(value.dtype)
        if partials := node.attrs.get("amax_partials", 0):
            width = out.shape[1]
            tile = min(1024, 1 << (width - 1).bit_length())
            padded = context.torch.nn.functional.pad(out.float().abs(), (0, -width % tile))
            return out, _partitioned_amax(padded.reshape(-1, tile).amax(dim=-1), partials, context.torch)
        return out


@op_definition("nn.gated_residual_add", namespace="nn", functional_name="gated_residual_add")
class GatedResidualAdd(OpDefinition):
    residual_in = input_parameter(is_tensor())
    update = input_parameter(is_tensor())
    gate = input_parameter(is_tensor())

    @classmethod
    def infer_type(cls, inputs, attrs):
        return _static_result(inputs, tensor_type(DType.BFLOAT16, _residual_shape(inputs)))

    @classmethod
    def evaluate(cls, node, arguments, context):
        return _gated_residual(*arguments)


OP_NAMES = frozenset(definition.op_name for definition in (
    BlockScaledFP4MatMul,
    DenseProjection,
    ChannelsFirstImage,
    RowNormalize,
    PointwiseActivation,
    RotaryPairs,
    SequenceAttention,
    TimestepFeatures,
    CausalConvFrame,
    SpatialUpsample,
    RowNormScale,
    QKRMSNormRoPE,
    GatedResidualNormScale,
    StridedSwiGLU,
    GatedResidualAdd,
))
