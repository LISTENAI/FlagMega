# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Batch-one packed GDN state update with a Q8_1 output."""

import math
from dataclasses import dataclass
from types import SimpleNamespace

from flagmega.errors import IRSchemaError
from flagmega.ir.block_formats import require_block_format_trait
from flagmega.ir.distributed_inference import all_broadcast, broadcast_type, placement_of, tensor_of
from flagmega.ir.memory_effect import MemoryEffect
from flagmega.ir.model import DType, TupleType, effect, tensor_type
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition, variadic_input_parameter
from flagmega.ir.type_pattern import is_ref, is_tensor
from flagmega.ir.types import VectorType

from .gdn_convolution import gated_delta_net_convolution
from .gdn_recurrent_core import gated_delta_net_recurrent_core

BF16_F32 = (DType.BFLOAT16, DType.FLOAT32)
STATE_VIEWS = {
    "convolution": (VectorType(DType.BFLOAT16, (8,)), (1, 1280, 3)),
    "recurrent": (VectorType(DType.FLOAT32, (4,)), (1, 48, 128, 32)),
}
CONV_WEIGHT_SHAPES = ((10240, 4), (10240, 1, 4))
GDN_ROWS = range(1, 7)


@dataclass(frozen=True)
class GdnGeometry:
    rows: int
    conv_channels: int
    conv_kernel_size: int
    num_key_heads: int
    num_value_heads: int
    key_dim: int
    value_dim: int
    hidden_k: int
    conv_lanes: int = 8
    state_lanes: int = 4
    value_major_state: bool = True

    @property
    def value_width(self):
        return self.num_value_heads * self.value_dim

    @property
    def state_views(self):
        state_shape = ((self.value_dim, self.key_dim // self.state_lanes) if self.value_major_state
                       else (self.key_dim, self.value_dim // self.state_lanes))
        return {
            "convolution": (VectorType(DType.BFLOAT16, (self.conv_lanes,)),
                            (1, self.conv_channels // self.conv_lanes, self.conv_kernel_size - 1)),
            "recurrent": (VectorType(DType.FLOAT32, (self.state_lanes,)), (1, self.num_value_heads, *state_shape)),
        }

    @property
    def tensor_views(self):
        heads = self.num_value_heads
        row_bytes = require_block_format_trait("IQ4_XS").row_bytes(self.hidden_k)
        return {
            "qkv": (DType.BFLOAT16, (self.rows, self.conv_channels)),
            "z": (DType.BFLOAT16, (self.rows, self.value_width)),
            "projection_input": (DType.BFLOAT16, (self.rows, self.hidden_k)),
            "b_weight": (DType.UINT8, (heads, row_bytes)),
            "a_weight": (DType.UINT8, (heads, row_bytes)),
            "a_log": (BF16_F32, (heads,)),
            "dt_bias": (BF16_F32, (heads,)),
            "norm_weight": (BF16_F32, (self.value_dim,)),
        }

    @property
    def conv_weight_shapes(self):
        return ((self.conv_channels, self.conv_kernel_size), (self.conv_channels, 1, self.conv_kernel_size))

    @property
    def q8_view(self):
        return DType.UINT8, (self.rows, self.value_width // 32, 36)


def geometry_from_shapes(qkv, z, projection, conv_state, rec_state, conv_lanes, state_lanes):
    if (len(qkv) != 2 or len(z) != 2 or len(projection) != 2 or len(conv_state) != 3 or len(rec_state) != 4
            or any(type(dim) is not int or dim < 1 for shape in (qkv, z, projection, conv_state, rec_state)
                   for dim in shape)):
        raise IRSchemaError("Fused GDN requires positive static operand and state dimensions.")
    rows, channels = qkv
    heads = rec_state[1]
    value_dim, remainder = divmod(z[1], heads)
    value_major = rec_state[2] == value_dim
    key_dim = rec_state[3] * state_lanes if value_major else rec_state[2]
    if (not value_major and rec_state[3] * state_lanes != value_dim) or remainder:
        raise IRSchemaError("Fused GDN value geometry does not match recurrent state.")
    qk_width = channels - z[1]
    keys, remainder = divmod(qk_width, 2 * key_dim)
    hidden_k = projection[1]
    if (z[0] != rows or projection[0] != rows or conv_state[0] != 1 or rec_state[0] != 1
            or channels != conv_state[1] * conv_lanes or remainder or keys < 1 or heads % keys
            or key_dim < 32 or key_dim & (key_dim - 1) or value_dim < 32 or value_dim & (value_dim - 1)
            or hidden_k % 256):
        raise IRSchemaError("Invalid fused GDN head ratio, state geometry or K256 projection alignment.")
    return GdnGeometry(rows, channels, conv_state[2] + 1, keys, heads, key_dim, value_dim,
                       hidden_k, conv_lanes, state_lanes, value_major)


def geometry_from_types(state, qkv, z, projection):
    if tuple(name for name, _ in state.fields) != ("convolution", "recurrent"):
        raise IRSchemaError("Fused GDN requires convolution and recurrent state fields.")
    convolution, recurrent = (tensor_of(value) for _, value in state.fields)
    for value, dtype in zip((convolution, recurrent), (DType.BFLOAT16, DType.FLOAT32), strict=True):
        if not isinstance(value.dtype, VectorType) or value.dtype.elem_type != dtype or len(value.dtype.lanes) != 1:
            raise IRSchemaError("Fused GDN requires vectorized BF16 history and FP32 recurrent state.")
    shapes = [tuple(dim.fixed_value if dim.is_fixed else None for dim in tensor_of(value).shape)
              for value in (qkv, z, projection, convolution, recurrent)]
    geometry = geometry_from_shapes(*shapes, convolution.dtype.lane_count, recurrent.dtype.lane_count)
    if any(value != tensor_type(*spec) for value, spec in zip(
            (convolution, recurrent), geometry.state_views.values(), strict=True)):
        raise IRSchemaError("Fused GDN state fields must use contiguous storage.")
    return geometry


def tensor_views_for(rows):
    return GdnGeometry(rows, 10240, 4, 16, 48, 128, 128, 5120).tensor_views


def q8_view_for(rows):
    return GdnGeometry(rows, 10240, 4, 16, 48, 128, 128, 5120).q8_view


TENSOR_VIEWS = tensor_views_for(1)
Q8_VIEW = q8_view_for(1)
CONV_ATTRS = ("round_products", "round_before_activation", "accumulation_order")
RECURRENT_ATTRS = ("epsilon", "qk_norm_mode", "qk_norm_epsilon", "round_beta", "round_core",
                   "output_gate", "value_head_order")


@op_definition("nn.gdn_fused_q8", namespace="nn", functional_name="gdn_fused_q8",
               display_name="NN.GDNFusedQ8")
class GdnFusedQ8(OpDefinition):
    state = input_parameter(is_ref(), memory_effect=MemoryEffect.for_fields(
        convolution=MemoryEffect.READ_WRITE, recurrent=MemoryEffect.READ_WRITE))
    qkv = input_parameter(is_tensor())
    conv_weight = input_parameter(is_tensor())
    z = input_parameter(is_tensor())
    projection_input = input_parameter(is_tensor())
    b_weight = input_parameter(is_tensor())
    a_weight = input_parameter(is_tensor())
    a_log = input_parameter(is_tensor())
    dt_bias = input_parameter(is_tensor())
    norm_weight = input_parameter(is_tensor())
    state_out = variadic_input_parameter(is_ref(), memory_effect=MemoryEffect.for_fields(
        convolution=MemoryEffect.WRITE, recurrent=MemoryEffect.WRITE))

    round_products = attribute_parameter(default=True)
    round_before_activation = attribute_parameter(default=True)
    accumulation_order = attribute_parameter(default="current_first")
    epsilon = attribute_parameter(default=1e-6)
    qk_norm_mode = attribute_parameter(default="clamp")
    qk_norm_epsilon = attribute_parameter(default=1e-12)
    round_beta = attribute_parameter(default=True)
    round_core = attribute_parameter(default=False)
    output_gate = attribute_parameter(default="silu")
    value_head_order = attribute_parameter(default="tiled")

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        for name in ("round_products", "round_before_activation", "round_beta", "round_core"):
            if not isinstance(attrs[name], bool):
                raise IRSchemaError(f"Fused GDN {name} must be boolean.")
        for name, allowed in (
            ("accumulation_order", ("current_first", "chronological")),
            ("qk_norm_mode", ("clamp", "add")),
            ("output_gate", ("silu", "sigmoid")),
            ("value_head_order", ("tiled", "grouped")),
        ):
            if attrs[name] not in allowed:
                raise IRSchemaError(f"Unsupported fused GDN {name}.")
        for name in ("epsilon", "qk_norm_epsilon"):
            if not isinstance(attrs[name], (int, float)) or not math.isfinite(attrs[name]) or attrs[name] <= 0:
                raise IRSchemaError(f"Fused GDN {name} must be finite and positive.")
            attrs[name] = float(attrs[name])
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        state_type = cls.state.type_of(inputs)
        output_types = cls.state_out.type_of(inputs)
        if output_types not in ((), (state_type,)):
            raise IRSchemaError("GDN accepts at most one state_out with the same type as state.")
        types = {formal.name: formal.type_of(inputs) for formal in cls.input_parameters[1:-1]}
        placement = placement_of(*types.values())
        if placement is not None and (placement.size != 1 or not all(map(all_broadcast, types.values()))):
            raise IRSchemaError("Fused GDN requires broadcast tensor operands on one chip.")
        geometry = geometry_from_types(state_type, types["qkv"], types["z"], types["projection_input"])
        for name, (dtype, shape) in geometry.tensor_views.items():
            dtypes = dtype if isinstance(dtype, tuple) else (dtype,)
            if all(tensor_of(types[name]) != tensor_type(dt, shape) for dt in dtypes):
                raise IRSchemaError(f"Invalid fused GDN tensor {name}.")
        if all(tensor_of(types["conv_weight"]) != tensor_type(dtype, shape)
               for dtype in BF16_F32 for shape in geometry.conv_weight_shapes):
            raise IRSchemaError("Fused GDN convolution weights must match the history taps and channels.")
        result = tensor_type(*geometry.q8_view)
        return TupleType((broadcast_type(result, placement) if placement else result, state_type))

    @classmethod
    def infer_effect(cls, inputs, attrs):
        return effect("read_write", "gated_delta_net_state")

    @classmethod
    def evaluate(cls, node, arguments, context):
        from flagmega.evaluator.iq4_q8 import evaluate_prepare
        from flagmega.ir.ops.math._iq4_q8 import Q8Contract

        state, qkv, weight, z, x, wb, wa, a_log, dt, gamma, *outputs = arguments
        state_out = outputs[0] if outputs else None
        value_heads = a_log.numel()
        value_dim = gamma.numel()
        key_dim = state.config.key_head_dim
        value_width = value_heads * value_dim
        key_heads = (qkv.shape[-1] - value_width) // (2 * key_dim)
        qkv, _ = gated_delta_net_convolution(
            qkv=qkv, state=state, conv_weight=weight, conv_kernel_size=weight.shape[-1], torch=context.torch, state_out=state_out,
            **{name: node.attrs[name] for name in CONV_ATTRS},
        )
        attrs = {name: node.attrs[name] for name in RECURRENT_ATTRS}
        attrs.update(num_key_heads=key_heads, num_value_heads=value_heads, key_head_dim=key_dim, value_head_dim=value_dim,
                     a_weight_encoding="IQ4_XS", b_weight_encoding="IQ4_XS")
        output, state = gated_delta_net_recurrent_core(
            state=state, qkv=qkv, z=z, projection_input=x, b_weight=wb, a_weight=wa,
            a_log=a_log, dt_bias=dt, norm_weight=gamma, attrs=attrs, torch=context.torch, state_out=state_out,
        )
        q8 = SimpleNamespace(attrs={"logical_k": value_width, "padded_k": value_width, "group_count": value_width // 32,
                                    "numerical_profile": Q8Contract.numerical_profile.default})
        return evaluate_prepare(q8, output, context), state


def native_geometry_supported(geometry):
    return (
        geometry.conv_lanes == 8 and geometry.state_lanes == 4 and geometry.value_major_state
    )
